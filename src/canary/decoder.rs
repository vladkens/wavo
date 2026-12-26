// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Canary's 8-layer pre-LN Transformer decoder on the GPU, a batch of tokens per pass: the token
//! embedding plus its sinusoidal position, a LayerNorm, then per layer causal self-attention over
//! a K/V cache, cross-attention over the encoder output (its K/V cached once) and a ReLU FFN, a
//! final LayerNorm and the output head. It follows the shape of [`crate::transformer`]'s decoder
//! with Canary's tensor names and no rotary, grouped-query or gated variants.

use super::Config;
use crate::conformer;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{
  AttendArgs, Buffer, Channels, Epilogue, Gpu, Groups, Linear, PackArgs, Pass, attend_len,
};
use crate::transformer::norm;

/// Steps recorded per pass: each step's token stays on the GPU, so a pass reads back once.
const AHEAD: usize = 4;

pub struct Decoder {
  cfg: Config,
  layers: Vec<Layer>,
  embed_norm: Channels,
  norm: Channels,
  embed: Linear,
  positions: Buffer,
  head: Linear,
}

/// `qkv` is `[q | k | v]`.
struct Layer {
  norm1: Channels,
  self_qkv: Linear,
  self_out: Linear,
  norm2: Channels,
  cross_q: Linear,
  cross_kv: Linear,
  cross_out: Linear,
  norm3: Channels,
  up: Linear,
  down: Linear,
}

/// One token's activations and the caches, F16 in `Pass::pack`'s layout.
struct Steps {
  x: Buffer,
  y: Buffer,
  qkv: Buffer,
  h: Buffer,
  att: Buffer,
  /// `Pass::attend`'s scratch.
  part: Buffer,
  logits: Buffer,
  /// The cross-attention K/V of the encoder output before packing.
  scratch: Buffer,
  /// Per layer `[context][2·d]` words.
  own: Vec<Buffer>,
  /// Per layer `[frames][2·d]` words.
  cross: Vec<Buffer>,
}

/// A decoding's buffers and the bind groups recorded over them: one list per kind of pass.
pub struct State {
  steps: Steps,
  /// Token ids as u32 bits, a slot per position, and the next token after each step.
  ids: Buffer,
  read: Buffer,
  cross_groups: Groups,
  groups: Groups,
}

/// `{prefix}.{name}` for `names` stacked along the output, each `d` to its width, with its bias.
fn stacked(gpu: &Gpu, g: &Gguf, prefix: &str, names: &[(&str, usize)], d: usize) -> Result<Linear> {
  let tensor = |n: &str, p: &str, dims: &[usize]| g.tensor(&format!("{prefix}.{n}.{p}"), dims);
  let w = names.iter().map(|&(n, w)| tensor(n, "weight", &[d, w])).collect::<Result<Vec<_>>>()?;
  let b = names
    .iter()
    .map(|&(n, w)| tensor(n, "bias", &[w]).and_then(|t| t.to_f32()))
    .collect::<Result<Vec<_>>>()?
    .concat();
  gpu.linear(&w, &b)
}

/// Appends the tokens a batch produced, `got` from slot `first` on, up to the first EOS or the
/// end of the context; returns whether decoding stops there.
fn push_batch(out: &mut Vec<usize>, got: &[f32], first: usize, context: usize, eos: usize) -> bool {
  for (k, &v) in got.iter().enumerate() {
    let slot = first + k;
    let token = v.to_bits() as usize;
    if slot >= context || token == eos {
      return true;
    }
    out.push(token);
  }
  false
}

impl Decoder {
  pub fn new(gpu: &Gpu, g: &Gguf, cfg: &Config) -> Result<Self> {
    let (d, vocab, context) = (cfg.d, cfg.vocab, cfg.context);
    let layers = crate::transformer::parallel(cfg.dec_layers, |i| {
      let p = |n: &str| format!("dec.layer.{i}.{n}");
      let linear = |n: &str, dims: &[usize]| conformer::linear(gpu, g, &[p(n)], dims, true);
      Ok(Layer {
        norm1: norm(gpu, g, &p("norm1"), d, true)?,
        self_qkv: stacked(gpu, g, &p("self_attn"), &[("q", d), ("k", d), ("v", d)], d)?,
        self_out: linear("self_attn.o", &[d, d])?,
        norm2: norm(gpu, g, &p("norm2"), d, true)?,
        cross_q: linear("cross_attn.q", &[d, d])?,
        cross_kv: stacked(gpu, g, &p("cross_attn"), &[("k", d), ("v", d)], d)?,
        cross_out: linear("cross_attn.o", &[d, d])?,
        norm3: norm(gpu, g, &p("norm3"), d, true)?,
        up: linear("ffn.up", &[d, cfg.dec_ff])?,
        down: linear("ffn.down", &[cfg.dec_ff, d])?,
      })
    })?;
    gpu.prepare_gemms();
    Ok(Self {
      layers,
      embed_norm: norm(gpu, g, "dec.embed.norm", d, true)?,
      norm: norm(gpu, g, "dec.norm", d, true)?,
      embed: gpu.linear(&[g.tensor("dec.embed.token.weight", &[d, vocab])?], &[])?,
      positions: gpu.upload(&g.tensor("dec.embed.pos_enc", &[d, context])?.to_f32()?)?,
      head: conformer::linear(gpu, g, &["dec.head".into()], &[d, vocab], true)?,
      cfg: *cfg,
    })
  }

  /// Greedily decodes from `prompt` over the encoder output `enc` (`frames` rows), until `eos`
  /// or the decoder's context is full; returns the generated tokens without the EOS.
  pub fn generate(
    &self,
    gpu: &Gpu,
    enc: &Buffer,
    frames: usize,
    prompt: &[usize],
    eos: usize,
  ) -> Result<Vec<usize>> {
    let c = &self.cfg;
    let mut state = self.state(gpu, frames);
    {
      // The cross-attention K/V of every layer, once per encoder output.
      let State { steps, cross_groups, read, .. } = &mut state;
      gpu
        .run(cross_groups, &steps.logits, read, 1, |p| self.record_cross(p, steps, enc, frames))?;
    }

    // The prompt fills the first slots of `ids`: a step reads its slot and leaves the next token
    // in the slot after it, so a slot is a position and the token chain stays on the GPU.
    let last = match prompt.len().checked_sub(1) {
      Some(last) if last < c.context => last,
      _ => return Ok(Vec::new()),
    };
    let State { steps, ids, read, groups, .. } = &mut state;
    let (steps, ids, read) = (&*steps, &*ids, &*read);
    let groups = &mut *groups;
    let bits: Vec<f32> = prompt.iter().map(|&t| f32::from_bits(t as u32)).collect();
    gpu.write(ids, &bits);

    // The prompt's steps and the first batch in one pass: only the last prompt step needs its
    // token, since the ones before it are known.
    let n0 = AHEAD.min(c.context - last);
    let got = gpu.run(&mut Groups::new(), ids, read, last + n0 + 1, |pass| {
      for i in 0..last {
        self.record_step(pass, steps, (ids, i), i, frames);
      }
      self.record_steps(pass, steps, ids, last, n0, frames);
    })?;
    let mut out = Vec::with_capacity(c.context - prompt.len());
    if push_batch(&mut out, &got[last + 1..], last + 1, c.context, eos) {
      return Ok(out);
    }

    // Each pass runs a batch of steps, and the CPU records the next batch while the GPU runs it.
    let record = |groups: &mut Groups, pos: usize, n: usize| {
      gpu.record(groups, ids, read, pos + n + 1, |pass| {
        self.record_steps(pass, steps, ids, pos, n, frames)
      })
    };
    let mut pos = last + n0;
    if pos < c.context {
      let mut n = AHEAD.min(c.context - pos);
      let mut rec = record(groups, pos, n);
      loop {
        let next_pos = pos + n;
        let next_n = AHEAD.min(c.context - next_pos);
        let mut next = None;
        let got = gpu.finish(rec, || {
          if next_n > 0 {
            next = Some(record(&mut *groups, next_pos, next_n));
          }
        })?;
        if push_batch(&mut out, &got[pos + 1..], pos + 1, c.context, eos) {
          return Ok(out);
        }
        pos = next_pos;
        match next {
          Some(r) if pos < c.context => {
            rec = r;
            n = next_n;
          }
          _ => break,
        }
      }
    }
    Ok(out)
  }

  fn state(&self, gpu: &Gpu, frames: usize) -> State {
    let c = &self.cfg;
    let (d, heads, hd) = (c.d, c.dec_heads, c.d / c.dec_heads);
    let cache = |words: usize| (0..c.dec_layers).map(|_| gpu.buffer(words)).collect();
    State {
      steps: Steps {
        x: gpu.buffer(d),
        y: gpu.buffer(d),
        qkv: gpu.buffer(3 * d),
        h: gpu.buffer(c.dec_ff),
        att: gpu.buffer(d),
        part: gpu.buffer(attend_len(frames.max(c.context), heads, hd)),
        logits: gpu.buffer(c.vocab),
        scratch: gpu.buffer(frames * 2 * d),
        own: cache(c.context * 2 * d),
        cross: cache(frames * 2 * d),
      },
      ids: gpu.buffer(c.context + 1),
      read: gpu.readback(c.context + 1),
      cross_groups: Groups::new(),
      groups: Groups::new(),
    }
  }

  /// Records the cross-attention K and V of every layer from the encoder output `enc`.
  fn record_cross(&self, p: &mut Pass, b: &Steps, enc: &Buffer, t: usize) {
    let d = self.cfg.d;
    for (l, cache) in self.layers.iter().zip(&b.cross) {
      p.gemm(enc, &l.cross_kv, &b.scratch, t, Epilogue::Bias);
      p.pack(&b.scratch, cache, PackArgs { src: [0, 2 * d], rows: t, d, cache: [t, 0] });
    }
  }

  /// Records `n` steps from position `pos`: step `k` reads its token from `ids[pos + k]` and
  /// leaves the next one in `ids[pos + k + 1]`.
  fn record_steps(
    &self,
    p: &mut Pass,
    b: &Steps,
    ids: &Buffer,
    pos: usize,
    n: usize,
    frames: usize,
  ) {
    for k in 0..n {
      self.record_step(p, b, (ids, pos + k), pos + k, frames);
      p.argmax(&b.logits, (ids, pos + k + 1), self.cfg.vocab);
    }
  }

  fn record_step(
    &self,
    p: &mut Pass,
    b: &Steps,
    token: (&Buffer, usize),
    pos: usize,
    frames: usize,
  ) {
    let c = &self.cfg;
    let (d, heads, hd, _f) = (c.d, c.dec_heads, c.d / c.dec_heads, c.dec_ff);
    p.embed(&self.embed, &self.positions, &b.x, token, pos * d);
    // The embedded row is normed into y; from here y is the residual stream and x its scratch.
    p.layer_norm_row(&b.x, &self.embed_norm, &b.y, d);
    for (l, (own, cross)) in self.layers.iter().zip(b.own.iter().zip(&b.cross)) {
      p.layer_norm_row(&b.y, &l.norm1, &b.x, d);
      p.gemv(&b.x, &l.self_qkv, &b.qkv, Epilogue::Bias, 0);
      p.pack(&b.qkv, own, PackArgs { src: [d, 0], rows: 1, d, cache: [c.context, pos] });
      p.attend(
        &b.qkv,
        own,
        &b.part,
        &b.att,
        AttendArgs { cache: [pos + 1, c.context], heads: [heads, hd, 1] },
      );
      p.gemv(&b.att, &l.self_out, &b.y, Epilogue::Residual(1.0), 0);

      p.layer_norm_row(&b.y, &l.norm2, &b.x, d);
      p.gemv(&b.x, &l.cross_q, &b.qkv, Epilogue::Bias, 0);
      p.attend(
        &b.qkv,
        cross,
        &b.part,
        &b.att,
        AttendArgs { cache: [frames, frames], heads: [heads, hd, 1] },
      );
      p.gemv(&b.att, &l.cross_out, &b.y, Epilogue::Residual(1.0), 0);

      p.layer_norm_row(&b.y, &l.norm3, &b.x, d);
      p.gemv(&b.x, &l.up, &b.h, Epilogue::Relu, 0);
      p.gemv(&b.h, &l.down, &b.y, Epilogue::Residual(1.0), 0);
    }

    p.layer_norm_row(&b.y, &self.norm, &b.x, d);
    p.gemv(&b.x, &self.head, &b.logits, Epilogue::Bias, 0);
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn tokens(ids: &[usize]) -> Vec<f32> {
    ids.iter().map(|&id| f32::from_bits(id as u32)).collect()
  }

  #[test]
  fn batch_keeps_all_tokens() {
    let mut out = Vec::new();
    assert!(!push_batch(&mut out, &tokens(&[5, 6]), 10, 100, 3));
    assert_eq!(out, [5, 6]);
  }

  #[test]
  fn batch_stops_at_eos_without_emitting_it() {
    let mut out = Vec::new();
    assert!(push_batch(&mut out, &tokens(&[5, 3, 9]), 10, 100, 3));
    assert_eq!(out, [5], "the EOS and the tokens after it are dropped");
  }

  #[test]
  fn batch_stops_at_the_context() {
    let mut out = Vec::new();
    assert!(push_batch(&mut out, &tokens(&[5, 6, 7]), 98, 100, 3));
    assert_eq!(out, [5, 6], "only slots below the context are emitted");
  }
}
