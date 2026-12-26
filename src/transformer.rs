// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Pre-LN transformer pieces of the encoder–decoder families (Whisper, Moonshine, Cohere), on the
//! GPU and in transcribe.cpp's tensor names. Encoder blocks `x += out(attn(LN x))`, `x +=
//! fc2(GELU(fc1(LN x)))` and a final LayerNorm. The decoder runs one token per pass: its embedding
//! (plus a learned position), layers of causal self-attention over a K/V cache, cross-attention
//! over the encoder output and an FFN, a final LayerNorm and logits from the tied embedding.
//! Caches are F16, as Whisper's reference keeps them. Whisper has biases on q, v, the outputs and
//! the LayerNorms; Moonshine has none, rotates part of q and k (RoPE) and gates its decoder FFN
//! (SwiGLU). Cohere's decoder is Moonshine's with RMS norms, all of q and k rotated as GPT-NeoX
//! does, an RMS norm on each head of q and k in both attentions, and fewer K/V heads than q heads
//! in the self-attention (grouped-query attention).

use crate::conformer;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{
  AttendArgs, AttentionArgs, Buffer, Channels, Epilogue, Gpu, Linear, PackArgs, Pass, RmsNormArgs,
  attend_len,
};

/// What normalizes a block's input.
#[derive(Clone, Copy, PartialEq)]
pub enum Norm {
  /// A LayerNorm.
  Layer,
  /// An RMS norm with `eps` (Cohere's decoder).
  Rms { eps: f32 },
}

/// The positions a decoder attends from.
#[derive(Clone, Copy, PartialEq)]
pub enum Position {
  /// Learned positions `[context][d]` (Whisper).
  Learned,
  /// Rotary, `dims` per head; `neox` pairs (i, i + dims / 2), GPT-NeoX's (the diarizer), not
  /// (2i, 2i + 1).
  Rope { dims: usize, neox: bool },
}

/// The decoder's feed-forward.
#[derive(Clone, Copy, PartialEq)]
pub enum Ffn {
  /// `fc2(GELU(fc1 x))`.
  Gelu,
  /// SwiGLU (Cohere): `down(SiLU(gate x) · up x)`, the first projection giving `[x | gate]`.
  SwiGlu,
}

impl Ffn {
  /// Whether the first projection is 2·d_ff wide and its halves are SwiGLU'd.
  pub fn gated(self) -> bool {
    matches!(self, Self::SwiGlu)
  }
}

#[derive(Clone, Copy)]
pub struct Config {
  pub d: usize,
  pub heads: usize,
  pub layers: usize,
  pub d_ff: usize,
  /// Biases on q, v, the attention outputs and the LayerNorms (Whisper).
  pub bias: bool,
  pub position: Position,
  pub ffn: Ffn,
  /// The decoder self-attention's K/V heads: fewer than `heads` (Cohere) share each among
  /// `heads / kv_heads` q heads.
  pub kv_heads: usize,
  pub norm: Norm,
}

impl Config {
  pub fn head_dim(&self) -> usize {
    self.d / self.heads
  }

  /// The self-attention's K (or V) floats per position.
  pub fn kv_dim(&self) -> usize {
    self.kv_heads * self.head_dim()
  }

  /// The eps of an RMS norm, 0 for a LayerNorm.
  pub fn eps(&self) -> f32 {
    match self.norm {
      Norm::Rms { eps } => eps,
      Norm::Layer => 0.0,
    }
  }

  /// Fails on shapes the kernels don't take: one place for every family's config.
  pub fn check(&self) -> Result<()> {
    let (d, heads, kv) = (self.d, self.heads, self.kv_heads);
    if d == 0 || heads == 0 || !d.is_multiple_of(heads) {
      bail!("unsupported transformer shape: d_model {d}, {heads} heads");
    }
    if kv == 0 || !heads.is_multiple_of(kv) {
      bail!("unsupported transformer shape: {heads} heads, {kv} K/V heads");
    }
    if let Position::Rope { dims, .. } = self.position
      && (dims > self.head_dim() || !dims.is_multiple_of(2))
    {
      bail!("unsupported rotary dims {dims} for a head of {}", self.head_dim());
    }
    Ok(())
  }
}

/// A LayerNorm `{name}.weight`, with `.bias` when `bias`, else none (zeros).
pub fn norm(gpu: &Gpu, g: &Gguf, name: &str, d: usize, bias: bool) -> Result<Channels> {
  let t = |p: &str| g.tensor(&format!("{name}.{p}"), &[d])?.to_f32();
  gpu.channels(&t("weight")?, &if bias { t("bias")? } else { vec![0.0; d] })
}

/// `{prefix}.{name}` for `names` stacked, each `d` to its width; with `bias`, each has its bias,
/// zeros for a k without one (Whisper's).
fn stacked(
  gpu: &Gpu,
  g: &Gguf,
  prefix: &str,
  names: &[(&str, usize)],
  d: usize,
  bias: bool,
) -> Result<Linear> {
  let tensor = |n: &str, p: &str, dims: &[usize]| g.tensor(&format!("{prefix}.{n}.{p}"), dims);
  let w = names.iter().map(|&(n, w)| tensor(n, "weight", &[d, w])).collect::<Result<Vec<_>>>()?;
  let mut b = Vec::new();
  for &(n, w) in names.iter().filter(|_| bias) {
    let none = n == "k" && g.dims(&format!("{prefix}.k.bias")).is_err();
    b.extend(if none { vec![0.0; w] } else { tensor(n, "bias", &[w])?.to_f32()? });
  }
  gpu.linear(&w, &b)
}

/// The rotary table of `positions` from 0 for heads of `hd`, as transcribe.cpp's `rope_tables`
/// computes it: per position the hd / 2 cosines of `pos · θ^(−2i/hd)`, then as many sines, the
/// frequencies and the angles in f32, cos and sin in f64.
pub fn rope_table(theta: f32, hd: usize, positions: usize) -> Vec<f32> {
  let mut out = Vec::with_capacity(positions * hd);
  rope_table_extend(&mut out, theta, hd, positions);
  out
}

/// Extends `table` in place so it holds at least `positions` rows of `hd` floats.
pub fn rope_table_extend(table: &mut Vec<f32>, theta: f32, hd: usize, positions: usize) {
  let have = table.len() / hd;
  if have >= positions {
    return;
  }
  let inv: Vec<f32> = (0..hd / 2)
    .map(|i| 1.0 / (theta as f64).powf((2 * i) as f32 as f64 / hd as f32 as f64) as f32)
    .collect();
  table.reserve((positions - have) * hd);
  for pos in have..positions {
    let angles = inv.iter().map(|f| (pos as f32 * f) as f64);
    table.extend(angles.clone().map(|a| a.cos() as f32).chain(angles.map(|a| a.sin() as f32)));
  }
}

/// Loads `load(i)` for each of `n` layers in waves of at most 8 concurrent threads (the caller
/// plus up to 7 workers), as repacking and uploading dominate load time. Running in waves keeps a
/// layer count past a crafted file's layers failing on the first missing one without spawning a
/// thread per layer (54 threads at once made glibc's per-thread arenas grow).
pub(crate) fn parallel<T: Send>(
  n: usize,
  load: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
  let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
  let mut out = Vec::new();
  for start in (0..n).step_by(workers) {
    let len = (n - start).min(workers);
    if len == 1 {
      out.push(load(start)?);
      continue;
    }
    std::thread::scope(|s| {
      let load = &load;
      let handles: Vec<_> = (start + 1..start + len).map(|i| s.spawn(move || load(i))).collect();
      let first = load(start)?;
      out.reserve(len);
      out.push(first);
      for h in handles {
        match h.join() {
          Ok(r) => out.push(r?),
          Err(panic) => std::panic::resume_unwind(panic),
        }
      }
      Ok::<_, crate::Error>(())
    })?;
  }
  Ok(out)
}

/// Encoder activations: `x` the residual stream `[t][d]`, then scratch; `y` the output after
/// `Encoder::record`; `qkv` `[t][3·d]`; `h` the FFN hidden `[t][d_ff]`; `s` `Gpu::scores_len`
/// floats.
pub struct Buffers {
  pub x: Buffer,
  pub y: Buffer,
  pub qkv: Buffer,
  pub h: Buffer,
  pub s: Buffer,
}

/// The encoder blocks: `load` reads Whisper's and Moonshine's, the diarizer builds its own.
pub struct Encoder {
  pub cfg: Config,
  pub blocks: Vec<Block>,
  pub norm: Channels,
}

/// `qkv` is `[q | k | v]`.
pub struct Block {
  pub norm_attn: Channels,
  pub qkv: Linear,
  pub out: Linear,
  pub norm_ffn: Channels,
  pub fc1: Linear,
  pub fc2: Linear,
}

impl Encoder {
  /// The blocks `enc.blocks.{i}` and the final LayerNorm `last` (`enc.final_norm`).
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config, last: &str) -> Result<Self> {
    cfg.check()?;
    let (d, f, bias) = (cfg.d, cfg.d_ff, cfg.bias);
    let blocks = parallel(cfg.layers, |i| {
      let p = |n: &str| format!("enc.blocks.{i}.{n}");
      let linear = |n: &str, dims: &[usize], b| conformer::linear(gpu, g, &[p(n)], dims, b);
      Ok(Block {
        norm_attn: norm(gpu, g, &p("norm_attn"), d, bias)?,
        qkv: stacked(gpu, g, &p("attn"), &[("q", d), ("k", d), ("v", d)], d, bias)?,
        out: linear("attn.out", &[d, d], bias)?,
        norm_ffn: norm(gpu, g, &p("norm_ffn"), d, bias)?,
        fc1: linear("ffn.fc1", &[d, f], true)?,
        fc2: linear("ffn.fc2", &[f, d], true)?,
      })
    })?;
    gpu.prepare_gemms();
    Ok(Self { blocks, norm: norm(gpu, g, last, d, bias)?, cfg })
  }

  /// Records the blocks over `t` rows of `b.x`, then the final LayerNorm into `b.y`. With rotary
  /// dims, `rope` is the table of `Pass::rope` from position 0.
  pub fn record(&self, p: &mut Pass, b: &Buffers, t: usize, rope: Option<&Buffer>) {
    let (d, heads, hd) = (self.cfg.d, self.cfg.heads, self.cfg.head_dim());
    p.layers(&self.blocks, |p, k| {
      p.layer_norm(&b.x, &k.norm_attn, &b.y, t, d, None);
      p.gemm(&b.y, &k.qkv, &b.qkv, t, Epilogue::Bias);
      if let Some(table) = rope {
        let Position::Rope { dims, neox } = self.cfg.position else { unreachable!() };
        p.rope(table, &b.qkv, t, 0, [heads, hd, dims], neox);
      }
      p.attention(
        &b.qkv,
        Pass::attention_packed(),
        &b.s,
        &b.y,
        AttentionArgs { t, heads, head_dim: hd },
      );
      p.gemm(&b.y, &k.out, &b.x, t, Epilogue::Residual(1.0));
      p.layer_norm(&b.x, &k.norm_ffn, &b.y, t, d, None);
      p.gemm(&b.y, &k.fc1, &b.h, t, Epilogue::Gelu);
      p.gemm(&b.h, &k.fc2, &b.x, t, Epilogue::Residual(1.0));
      &b.x
    });
    p.layer_norm(&b.x, &self.norm, &b.y, t, d, None);
  }

  /// Records the blocks over `chunks` independent sequences of `t` frames stacked in `b.x`
  /// (`chunks * t` rows), then the final LayerNorm into `b.y`. Requires no RoPE and
  /// `gpu.supports_batched_attention(self.cfg.head_dim())`.
  pub fn record_batched(&self, p: &mut Pass, b: &Buffers, t: usize, chunks: usize) {
    let (d, heads, hd) = (self.cfg.d, self.cfg.heads, self.cfg.head_dim());
    let rows = t * chunks;
    p.layers(&self.blocks, |p, k| {
      p.layer_norm(&b.x, &k.norm_attn, &b.y, rows, d, None);
      p.gemm(&b.y, &k.qkv, &b.qkv, rows, Epilogue::Bias);
      p.attention_batched(&b.qkv, &b.y, t, chunks, heads, hd);
      p.gemm(&b.y, &k.out, &b.x, rows, Epilogue::Residual(1.0));
      p.layer_norm(&b.x, &k.norm_ffn, &b.y, rows, d, None);
      p.gemm(&b.y, &k.fc1, &b.h, rows, Epilogue::Gelu);
      p.gemm(&b.h, &k.fc2, &b.x, rows, Epilogue::Residual(1.0));
      &b.x
    });
    p.layer_norm(&b.x, &self.norm, &b.y, rows, d, None);
  }
}

pub struct Decoder {
  pub cfg: Config,
  pub vocab: usize,
  /// Positions of the self-attention cache.
  pub context: usize,
  layers: Vec<Layer>,
  norm: Channels,
  /// The token embedding, also the output layer (no bias).
  embed: Linear,
  /// Learned positions `[context][d]`, or one row of zeros with rotary dims.
  positions: Buffer,
}

/// `qkv` is `[q | k | v]`, k and v `kv_dim` wide.
struct Layer {
  norm_self: Channels,
  qkv: Linear,
  self_out: Linear,
  norm_cross: Channels,
  cross_q: Linear,
  /// `[k | v]` of the encoder output.
  cross_kv: Linear,
  cross_out: Linear,
  norm_ffn: Channels,
  fc1: Linear,
  fc2: Linear,
  /// Cohere's norms of the heads of self-attention q and k, then of cross-attention q and k,
  /// head_dim each.
  heads: Option<Buffer>,
}

/// One token's activations and the caches, F16 in `Pass::pack`'s layout.
pub struct Steps {
  x: Buffer,
  y: Buffer,
  qkv: Buffer,
  /// fc1's output: `[x | gate]` when gated, SwiGLU'd in place.
  h: Buffer,
  att: Buffer,
  /// `Pass::attend`'s scratch.
  part: Buffer,
  pub logits: Buffer,
  /// Per layer `[context][kv_dim]` words.
  own: Vec<Buffer>,
  /// Per layer `[encoder frames][d]` words.
  cross: Vec<Buffer>,
}

/// Per-step inputs for [`Decoder::record_step`].
#[derive(Clone, Copy)]
pub(crate) struct StepArgs<'a> {
  pub token: (&'a Buffer, usize),
  pub pos: usize,
  pub frames: usize,
  pub rope: Option<&'a Buffer>,
  pub logits: bool,
}

impl Decoder {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config, vocab: usize, context: usize) -> Result<Self> {
    cfg.check()?;
    let (d, f, bias, kv) = (cfg.d, cfg.d_ff, cfg.bias, cfg.kv_dim());
    let up = if cfg.ffn.gated() { 2 * f } else { f };
    let layers = |i: usize| {
      let p = |n: &str| format!("dec.blocks.{i}.{n}");
      let linear = |n: &str, dims: &[usize], b| conformer::linear(gpu, g, &[p(n)], dims, b);
      let (fc1, fc2, heads) = match cfg.norm {
        Norm::Rms { .. } => {
          let w = |n: &str| g.tensor(&p(&format!("{n}_norm.weight")), &[cfg.head_dim()])?.to_f32();
          let heads = ["self_attn.q", "self_attn.k", "cross_attn.q", "cross_attn.k"].map(w);
          let gated = [p("ffn.up_proj"), p("ffn.gate_proj")];
          (
            conformer::linear(gpu, g, &gated, &[d, f], false)?,
            linear("ffn.down_proj", &[f, d], false)?,
            Some(gpu.upload(&heads.into_iter().collect::<Result<Vec<_>>>()?.concat())?),
          )
        }
        Norm::Layer => {
          (linear("ffn.fc1", &[d, up], true)?, linear("ffn.fc2", &[f, d], true)?, None)
        }
      };
      Ok(Layer {
        norm_self: norm(gpu, g, &p("norm_self"), d, bias)?,
        qkv: stacked(gpu, g, &p("self_attn"), &[("q", d), ("k", kv), ("v", kv)], d, bias)?,
        self_out: linear("self_attn.out", &[d, d], bias)?,
        norm_cross: norm(gpu, g, &p("norm_cross"), d, bias)?,
        cross_q: linear("cross_attn.q", &[d, d], bias)?,
        cross_kv: stacked(gpu, g, &p("cross_attn"), &[("k", d), ("v", d)], d, bias)?,
        cross_out: linear("cross_attn.out", &[d, d], bias)?,
        norm_ffn: norm(
          gpu,
          g,
          &p(match cfg.norm {
            Norm::Rms { .. } => "norm_ff",
            Norm::Layer => "norm_ffn",
          }),
          d,
          bias,
        )?,
        fc1,
        fc2,
        heads,
      })
    };
    let embed = match cfg.norm {
      Norm::Rms { .. } => "dec.embed.token.weight",
      Norm::Layer => "dec.token_embd.weight",
    };
    let (layers, embed) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layers));
      let embed = gpu.linear(&[g.tensor(embed, &[d, vocab])?], &[]);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?))
    })?;
    let positions = match cfg.position {
      Position::Learned => g.tensor("dec.pos_emb.weight", &[d, context])?.to_f32()?,
      Position::Rope { .. } => vec![0.0; d],
    };
    Ok(Self {
      layers,
      norm: norm(gpu, g, "dec.final_norm", d, bias)?,
      embed,
      positions: gpu.upload(&positions)?,
      vocab,
      context,
      cfg,
    })
  }

  pub fn steps(&self, gpu: &Gpu, frames: usize) -> Steps {
    let c = &self.cfg;
    let cache = |words: usize| (0..c.layers).map(|_| gpu.buffer(words)).collect();
    Steps {
      x: gpu.buffer(c.d),
      y: gpu.buffer(c.d),
      qkv: gpu.buffer(3 * c.d),
      h: gpu.buffer(if c.ffn.gated() { 2 * c.d_ff } else { c.d_ff }),
      att: gpu.buffer(c.d),
      part: gpu.buffer(attend_len(frames.max(self.context), c.heads, c.head_dim())),
      logits: gpu.buffer(self.embed.width()),
      own: cache(self.context * c.kv_dim()),
      cross: cache(frames * c.d),
    }
  }

  /// Records the cross-attention K and V of every layer from the encoder output `enc` (`t` rows),
  /// through `scratch` (`t` × 2·d floats).
  pub fn record_cross(&self, p: &mut Pass, b: &Steps, enc: &Buffer, scratch: &Buffer, t: usize) {
    let (d, heads, hd) = (self.cfg.d, self.cfg.heads, self.cfg.head_dim());
    for (l, cache) in self.layers.iter().zip(&b.cross) {
      p.gemm(enc, &l.cross_kv, scratch, t, Epilogue::Bias);
      if let Some(w) = &l.heads {
        p.head_norm(scratch, (w, 3 * hd), t, [2 * d, 0, heads, hd], self.cfg.eps(), None);
      }
      p.pack(scratch, cache, PackArgs { src: [0, 2 * d], rows: t, d, cache: [t, 0] });
    }
  }

  /// Records the decoder on a token at position `args.pos`, attending to `args.frames` encoder
  /// frames; with `args.logits`, they end up in `b.logits`. The token is `ids[i]` (u32 bits) when
  /// the step runs. With rotary dims, `args.rope` is the table of `Pass::rope` from position 0.
  pub fn record_step(&self, p: &mut Pass, b: &Steps, args: StepArgs<'_>) {
    let StepArgs { token, pos, frames, rope, logits } = args;
    let c = &self.cfg;
    let (d, heads, hd, f, kv) = (c.d, c.heads, c.head_dim(), c.d_ff, c.kv_dim());
    let at = match c.position {
      Position::Learned => pos * d,
      Position::Rope { .. } => 0,
    };
    let norm = |p: &mut Pass, x: &Buffer, n: &Channels| match c.norm {
      Norm::Rms { eps } => p.rms_norm(x, n, &b.y, None, RmsNormArgs { rows: 1, cols: d, eps }),
      Norm::Layer => p.layer_norm_row(x, n, &b.y, d),
    };
    let eps = c.eps();
    p.embed(&self.embed, &self.positions, &b.x, token, at);
    for (l, (own, cross)) in self.layers.iter().zip(b.own.iter().zip(&b.cross)) {
      norm(p, &b.x, &l.norm_self);
      p.gemv(&b.y, &l.qkv, &b.qkv, Epilogue::Bias, 0);
      match (&l.heads, rope) {
        (Some(w), rope) => {
          let rope = rope.map(|table| (table, pos));
          p.qk_norm(&b.qkv, w, 1, [0, heads, c.kv_heads, hd], eps, rope);
        }
        (None, Some(table)) => {
          let Position::Rope { dims, neox } = c.position else { unreachable!() };
          p.rope(table, &b.qkv, 1, pos, [heads, hd, dims], neox);
        }
        (None, None) => {}
      }
      // k and v (2·kv_dim floats from d) into the cache at `pos`.
      p.pack(&b.qkv, own, PackArgs { src: [d, 0], rows: 1, d: kv, cache: [self.context, pos] });
      let group = heads / c.kv_heads;
      p.attend(
        &b.qkv,
        own,
        &b.part,
        &b.att,
        AttendArgs { cache: [pos + 1, self.context], heads: [heads, hd, group] },
      );
      p.gemv(&b.att, &l.self_out, &b.x, Epilogue::Residual(1.0), 0);
      norm(p, &b.x, &l.norm_cross);
      p.gemv(&b.y, &l.cross_q, &b.qkv, Epilogue::Bias, 0);
      if let Some(w) = &l.heads {
        p.head_norm(&b.qkv, (w, 2 * hd), 1, [0, 0, heads, hd], eps, None);
      }
      p.attend(
        &b.qkv,
        cross,
        &b.part,
        &b.att,
        AttendArgs { cache: [frames, frames], heads: [heads, hd, 1] },
      );
      p.gemv(&b.att, &l.cross_out, &b.x, Epilogue::Residual(1.0), 0);
      norm(p, &b.x, &l.norm_ffn);
      let act = if c.ffn.gated() { Epilogue::Bias } else { Epilogue::Gelu };
      p.gemv(&b.y, &l.fc1, &b.h, act, 0);
      if c.ffn.gated() {
        p.swiglu(&b.h, f);
      }
      p.gemv(&b.h, &l.fc2, &b.x, Epilogue::Residual(1.0), 0);
    }
    if logits {
      norm(p, &b.x, &self.norm);
      p.gemv(&b.y, &self.embed, &b.logits, Epilogue::Bias, 0);
    }
  }
}

#[cfg(test)]
mod tests {
  use std::sync::atomic::{AtomicUsize, Ordering};

  use super::parallel;
  use crate::error::Error;

  #[test]
  fn parallel_empty_and_single() {
    assert_eq!(parallel(0, Ok).unwrap(), Vec::<usize>::new());
    let caller = std::thread::current().id();
    let seen = parallel(1, |i| {
      assert_eq!(std::thread::current().id(), caller);
      Ok(i + 7)
    })
    .unwrap();
    assert_eq!(seen, vec![7]);
  }

  #[test]
  fn parallel_preserves_order_across_waves() {
    let got = parallel(19, |i| Ok(i * 3 + 1)).unwrap();
    let expected: Vec<usize> = (0..19).map(|i| i * 3 + 1).collect();
    assert_eq!(got, expected);
  }

  #[test]
  fn parallel_reports_first_error_and_stops_on_crafted_count() {
    let calls = AtomicUsize::new(0);
    let err = parallel(usize::MAX, |i| {
      calls.fetch_add(1, Ordering::Relaxed);
      if i >= 2 { Err(Error::Model(format!("missing layer {i}"))) } else { Ok(i) }
    })
    .unwrap_err();
    assert_eq!(err.to_string(), "invalid model: missing layer 2");
    assert!(calls.load(Ordering::Relaxed) <= 8);
  }

  #[test]
  fn parallel_propagates_worker_panic() {
    let res = std::panic::catch_unwind(|| {
      let _ = parallel(4, |i| {
        if i == 2 {
          panic!("boom");
        }
        Ok(i)
      });
    });
    assert!(res.is_err());
  }
}
