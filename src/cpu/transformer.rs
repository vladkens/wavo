// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The pre-LN transformer of `src/transformer.rs` (Whisper, Moonshine, Cohere) on the CPU: the
//! encoder blocks and the decoder, one token per step, with its caches in f32 rounded to f16 as
//! the GPU keeps them.

use half::f16;

use super::gemm::{Linear, gemm, gemv};
use super::ops::{attend, attention, head_norm, layer_norm, rms_norm, rope, silu};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::transformer::Config;

/// LayerNorm weights and biases.
pub type Norm = (Vec<f32>, Vec<f32>);

/// A LayerNorm `{name}.weight`, with `.bias` when `bias`, else zeros.
pub fn norm(g: &Gguf, name: &str, d: usize, bias: bool) -> Result<Norm> {
  let t = |p: &str| g.tensor(&format!("{name}.{p}"), &[d])?.to_f32();
  Ok((t("weight")?, if bias { t("bias")? } else { vec![0.0; d] }))
}

fn n(n: &Norm) -> (&[f32], &[f32]) {
  (&n.0, &n.1)
}

/// `{prefix}.{name}` for `names` stacked, `[d] → [width]` each; with `bias`, each has its bias,
/// zeros for a k without one (Whisper's).
fn stacked(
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

  Linear::new(&w, b)
}

/// `name`, `dims` (ggml order), with its bias when `bias`.
pub fn linear(g: &Gguf, name: &str, dims: &[usize], bias: bool) -> Result<Linear> {
  let b = match bias {
    true => g.tensor(&format!("{name}.bias"), &dims[dims.len() - 1..])?.to_f32()?,
    false => Vec::new(),
  };
  Linear::new(&[g.tensor(&format!("{name}.weight"), dims)?], b)
}

/// Rows `[k | v]` of `kv`, each `d` wide, into `cache` (of `cols` positions, K's heads then V's,
/// each `[cols][hd]`) at positions `col..`, rounded to f16 as the GPU's cache keeps them.
pub fn pack(kv: &[f32], cache: &mut [f32], [cols, col]: [usize; 2], d: usize, hd: usize) {
  for (j, row) in kv.chunks_exact(2 * d).enumerate() {
    for (h, x) in row.chunks_exact(hd).enumerate() {
      let at = (h * cols + col + j) * hd;
      for (c, x) in cache[at..][..hd].iter_mut().zip(x) {
        *c = f16::from_f32(*x).to_f32();
      }
    }
  }
}

pub(crate) use crate::transformer::parallel;

pub struct Encoder {
  pub cfg: Config,
  pub blocks: Vec<Block>,
  /// The final LayerNorm.
  pub norm: Norm,
}

pub struct Block {
  pub norm_attn: Norm,
  pub qkv: Linear,
  pub out: Linear,
  pub norm_ffn: Norm,
  pub fc1: Linear,
  pub fc2: Linear,
}

impl Encoder {
  /// The blocks `enc.blocks.{i}` and the final LayerNorm `last` (`enc.final_norm`).
  pub fn load(g: &Gguf, cfg: Config, last: &str) -> Result<Self> {
    let (d, f, bias) = (cfg.d, cfg.d_ff, cfg.bias);
    let blocks = parallel(cfg.layers, |i| {
      let p = |n: &str| format!("enc.blocks.{i}.{n}");
      Ok(Block {
        norm_attn: norm(g, &p("norm_attn"), d, bias)?,
        qkv: stacked(g, &p("attn"), &[("q", d), ("k", d), ("v", d)], d, bias)?,
        out: linear(g, &p("attn.out"), &[d, d], bias)?,
        norm_ffn: norm(g, &p("norm_ffn"), d, bias)?,
        fc1: linear(g, &p("ffn.fc1"), &[d, f], true)?,
        fc2: linear(g, &p("ffn.fc2"), &[f, d], true)?,
      })
    })?;
    Ok(Self { blocks, norm: norm(g, last, d, bias)?, cfg })
  }

  /// The blocks over `x` `[t][d]`, then the final LayerNorm. With rotary dims, `rope` is the table
  /// of `ops::rope` from position 0.
  pub fn run(&self, mut x: Vec<f32>, t: usize, table: Option<&[f32]>) -> Vec<f32> {
    let c = &self.cfg;
    let (d, hd) = (c.d, c.head_dim());
    let mut y = vec![0.0; t * d];
    let mut qkv = vec![0.0; t * 3 * d];
    let mut h = vec![0.0; t * c.d_ff];
    for k in &self.blocks {
      layer_norm(&x, n(&k.norm_attn), &mut y, None);
      gemm(&y, &k.qkv, &mut qkv, t, Epilogue::Bias);
      if let Some(table) = table {
        let crate::transformer::Position::Rope { dims, neox } = c.position else { unreachable!() };
        rope(&mut qkv, table, [c.heads, hd, dims], neox);
      }

      attention(&qkv, 3 * d, &qkv[2 * d..], 3 * d, &mut y, t, c.heads);
      gemm(&y, &k.out, &mut x, t, Epilogue::Residual(1.0));
      layer_norm(&x, n(&k.norm_ffn), &mut y, None);
      gemm(&y, &k.fc1, &mut h, t, Epilogue::Gelu);
      gemm(&h, &k.fc2, &mut x, t, Epilogue::Residual(1.0));
    }

    layer_norm(&x, n(&self.norm), &mut y, None);
    y
  }
}

pub struct Decoder {
  pub cfg: Config,
  pub vocab: usize,
  /// Positions of the self-attention cache.
  pub context: usize,
  layers: Vec<Layer>,
  norm: Norm,
  /// The token embedding, also the output layer.
  embed: Linear,
  /// Learned positions `[context][d]`, empty with rotary dims.
  positions: Vec<f32>,
}

struct Layer {
  norm_self: Norm,
  qkv: Linear,
  self_out: Linear,
  norm_cross: Norm,
  cross_q: Linear,
  /// `[k | v]` of the encoder output.
  cross_kv: Linear,
  cross_out: Linear,
  norm_ffn: Norm,
  fc1: Linear,
  fc2: Linear,
  /// Cohere's norms of the heads of self-attention q and k, then of cross-attention q and k.
  heads: Option<[Vec<f32>; 4]>,
}

/// The caches of a decoding, per layer K then V, each `[heads][positions][head_dim]` (the
/// self-attention's of its K/V heads), and the scratch of a step, reused across tokens.
pub struct Cache {
  own: Vec<Vec<f32>>,
  cross: Vec<Vec<f32>>,
  frames: usize,
  step: Step,
}

/// The scratch of one `Decoder::step`, kept and reused so a warm step allocates nothing.
#[derive(Default)]
struct Step {
  /// The residual stream, the token's embedding at first.
  x: Vec<f32>,
  /// The norm output.
  y: Vec<f32>,
  /// `[q | k | v]`.
  qkv: Vec<f32>,
  /// The attention output.
  att: Vec<f32>,
  /// The feed-forward's hidden row (`[x | gate]` when gated).
  h: Vec<f32>,
}

impl Step {
  /// `v` as `n` zeroed floats: no allocation once it has the capacity.
  fn take(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    v.clear();
    v.resize(n, 0.0);
    v
  }
}

impl Decoder {
  pub fn load(g: &Gguf, cfg: Config, vocab: usize, context: usize) -> Result<Self> {
    cfg.check()?;
    let (d, f, bias, kv) = (cfg.d, cfg.d_ff, cfg.bias, cfg.kv_dim());
    let up = if cfg.ffn.gated() { 2 * f } else { f };
    let layers = |i: usize| {
      let p = |n: &str| format!("dec.blocks.{i}.{n}");
      let (fc1, fc2, heads) = match cfg.norm {
        crate::transformer::Norm::Rms { .. } => {
          let w = |n: &str| g.tensor(&p(&format!("{n}_norm.weight")), &[cfg.head_dim()])?.to_f32();
          let heads =
            [w("self_attn.q")?, w("self_attn.k")?, w("cross_attn.q")?, w("cross_attn.k")?];
          let gated =
            ["up_proj", "gate_proj"].map(|n| g.tensor(&p(&format!("ffn.{n}.weight")), &[d, f]));
          let gated = Linear::new(&gated.into_iter().collect::<Result<Vec<_>>>()?, Vec::new())?;
          (gated, linear(g, &p("ffn.down_proj"), &[f, d], false)?, Some(heads))
        }
        crate::transformer::Norm::Layer => (
          linear(g, &p("ffn.fc1"), &[d, up], true)?,
          linear(g, &p("ffn.fc2"), &[f, d], true)?,
          None,
        ),
      };
      Ok(Layer {
        norm_self: norm(g, &p("norm_self"), d, bias)?,
        qkv: stacked(g, &p("self_attn"), &[("q", d), ("k", kv), ("v", kv)], d, bias)?,
        self_out: linear(g, &p("self_attn.out"), &[d, d], bias)?,
        norm_cross: norm(g, &p("norm_cross"), d, bias)?,
        cross_q: linear(g, &p("cross_attn.q"), &[d, d], bias)?,
        cross_kv: stacked(g, &p("cross_attn"), &[("k", d), ("v", d)], d, bias)?,
        cross_out: linear(g, &p("cross_attn.out"), &[d, d], bias)?,
        norm_ffn: norm(
          g,
          &p(match cfg.norm {
            crate::transformer::Norm::Rms { .. } => "norm_ff",
            crate::transformer::Norm::Layer => "norm_ffn",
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
      crate::transformer::Norm::Rms { .. } => "dec.embed.token",
      crate::transformer::Norm::Layer => "dec.token_embd",
    };
    let (layers, embed) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layers));
      let embed = linear(g, embed, &[d, vocab], false);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?))
    })?;
    let positions = match cfg.position {
      crate::transformer::Position::Learned => {
        g.tensor("dec.pos_emb.weight", &[d, context])?.to_f32()?
      }
      crate::transformer::Position::Rope { .. } => Vec::new(),
    };
    Ok(Self {
      layers,
      norm: norm(g, "dec.final_norm", d, bias)?,
      embed,
      positions,
      vocab,
      context,
      cfg,
    })
  }

  /// The caches for a decoding over the encoder output `enc` (`t` rows): every layer's
  /// cross-attention K and V, and an empty self-attention cache.
  pub fn cache(&self, enc: &[f32], t: usize) -> Cache {
    let c = &self.cfg;
    let (d, hd) = (c.d, c.head_dim());
    let mut kv = vec![0.0; t * 2 * d];
    let cross = (self.layers.iter())
      .map(|l| {
        gemm(enc, &l.cross_kv, &mut kv, t, Epilogue::Bias);
        if let Some(w) = &l.heads {
          head_norm(&mut kv, [2 * d, 0, c.heads], &w[3], c.eps(), None);
        }
        let mut cache = vec![0.0; t * 2 * d];
        pack(&kv, &mut cache, [t, 0], d, hd);
        cache
      })
      .collect();
    let own = (0..c.layers).map(|_| vec![0.0; self.context * 2 * c.kv_dim()]).collect();
    Cache { own, cross, frames: t, step: Step::default() }
  }

  /// The decoder on `token` at position `pos`; returns the logits, or nothing without `logits`.
  /// With rotary dims, `table` is the table of `ops::rope` from position 0.
  pub fn step(
    &self,
    c: &mut Cache,
    token: usize,
    pos: usize,
    table: Option<&[f32]>,
    logits: bool,
  ) -> Vec<f32> {
    let cfg = &self.cfg;
    let (d, heads, hd, f, kv) = (cfg.d, cfg.heads, cfg.head_dim(), cfg.d_ff, cfg.kv_dim());
    let frames = c.frames;
    let s = &mut c.step;
    let x = Step::take(&mut s.x, d);
    self.embed.row_into(token, x);
    if matches!(cfg.position, crate::transformer::Position::Learned) {
      x.iter_mut().zip(&self.positions[pos * d..]).for_each(|(x, p)| *x += p);
    }

    let norm = |x: &[f32], w: &Norm, y: &mut [f32]| match cfg.norm {
      crate::transformer::Norm::Rms { eps } => rms_norm(x, &w.0, y, eps),
      crate::transformer::Norm::Layer => layer_norm(x, n(w), y, None),
    };
    let eps = cfg.eps();
    let y = Step::take(&mut s.y, d);
    let qkv = Step::take(&mut s.qkv, d + 2 * kv);
    let att = Step::take(&mut s.att, d);
    let h = Step::take(&mut s.h, if cfg.ffn.gated() { 2 * f } else { f });
    for (l, (own, cross)) in self.layers.iter().zip(c.own.iter_mut().zip(&c.cross)) {
      norm(x, &l.norm_self, y);
      gemv(y, &l.qkv, qkv, Epilogue::Bias);
      match (&l.heads, table) {
        (Some(w), table) => {
          let table = table.map(|t| &t[pos * hd..]);
          head_norm(qkv, [d + 2 * kv, 0, heads], &w[0], eps, table);
          head_norm(qkv, [d + 2 * kv, d, cfg.kv_heads], &w[1], eps, table);
        }
        (None, Some(table)) => {
          let crate::transformer::Position::Rope { dims, neox } = cfg.position else {
            unreachable!()
          };
          rope(qkv, &table[pos * dims..], [heads, hd, dims], neox);
        }
        (None, None) => {}
      }

      pack(&qkv[d..], own, [self.context, pos], kv, hd);
      let group = heads / cfg.kv_heads;
      attend(&qkv[..d], own, [self.context, pos + 1], att, heads, group);
      gemv(att, &l.self_out, x, Epilogue::Residual(1.0));
      norm(x, &l.norm_cross, y);
      gemv(y, &l.cross_q, &mut qkv[..d], Epilogue::Bias);
      if let Some(w) = &l.heads {
        head_norm(&mut qkv[..d], [d, 0, heads], &w[2], eps, None);
      }
      attend(&qkv[..d], cross, [frames, frames], att, heads, 1);
      gemv(att, &l.cross_out, x, Epilogue::Residual(1.0));
      norm(x, &l.norm_ffn, y);
      gemv(y, &l.fc1, h, if cfg.ffn.gated() { Epilogue::Bias } else { Epilogue::Gelu });
      if cfg.ffn.gated() {
        // SwiGLU: [x | gate] to SiLU(gate) · x.
        let (x, gate) = h.split_at_mut(f);
        x.iter_mut().zip(&*gate).for_each(|(x, g)| *x *= silu(*g));
      }

      gemv(&h[..f], &l.fc2, x, Epilogue::Residual(1.0));
    }

    if !logits {
      return Vec::new();
    }

    norm(x, &self.norm, y);
    let mut logits = vec![0.0; self.vocab];
    gemv(y, &self.embed, &mut logits, Epilogue::Bias);
    logits
  }
}
