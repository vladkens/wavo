// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder and the LM on the CPU, as `encoder.rs` and `lm.rs` run them on the GPU, the cache
//! in f32 rounded to f16 as the GPU keeps it.

use super::encoder::Config;
use super::lm;
use crate::cpu::gemm::{Linear, gemm, gemv};
use crate::cpu::ops::{attend, head_norm, im2col2d, rms_norm, silu};
use crate::cpu::transformer::{Encoder as Blocks, linear, pack, parallel};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::transformer;

pub struct Encoder {
  cfg: Config,
  conv: [Linear; 3],
  conv_out: Linear,
  blocks: Blocks,
  proj1: Linear,
  proj2: Linear,
}

impl Encoder {
  pub fn load(g: &Gguf, cfg: Config, blocks: transformer::Config) -> Result<Self> {
    let (d, ch) = (blocks.d, cfg.ch);
    let conv = |i: usize, from: usize| {
      let name = format!("enc.conv.{i}");
      let bias = g.tensor(&format!("{name}.bias"), &[ch])?.to_f32()?;
      Linear::new(&[g.tensor(&format!("{name}.weight"), &[3, 3, from, ch])?], bias)
    };
    Ok(Self {
      conv: [conv(0, 1)?, conv(1, ch)?, conv(2, ch)?],
      conv_out: linear(g, "enc.conv_out", &[ch * cfg.bands(), d], false)?,
      blocks: Blocks::load(g, blocks, "enc.ln_post")?,
      proj1: linear(g, "enc.proj1", &[d, d], true)?,
      proj2: linear(g, "enc.proj2", &[d, cfg.out], true)?,
      cfg,
    })
  }

  /// Encodes `mel` `[chunks · chunk][mels]` (the last chunk zero-padded) with `positions` a chunk's
  /// rows' positions into `t` rows of the LM's width.
  pub fn run(&self, mel: &[f32], positions: &[f32], t: usize) -> Vec<f32> {
    let (c, d) = (&self.cfg, self.blocks.cfg.d);
    let rows = Config::rows(c.chunk);
    let mut flat = Vec::new();
    for chunk in mel.chunks_exact(c.chunk * c.mels) {
      let (mut x, mut shape) = (chunk.to_vec(), [c.chunk, c.mels, 1]);
      for conv in &self.conv {
        let (col, t, f) = im2col2d(&x, shape, 2, [1, 1, 1], true);
        x = vec![0.0; t * f * c.ch];
        gemm(&col, conv, &mut x, t * f, Epilogue::Gelu);
        shape = [t, f, c.ch];
      }
      // [t][f][ch] → [t][ch · f].
      let [t, f, ch] = shape;
      for i in 0..t {
        flat.extend((0..ch * f).map(|e| x[(i * f + e % f) * ch + e / f]));
      }
    }
    let chunks = mel.len() / (c.chunk * c.mels);
    let mut x: Vec<f32> = positions.iter().copied().cycle().take(chunks * rows * d).collect();
    gemm(&flat, &self.conv_out, &mut x, chunks * rows, Epilogue::Residual(1.0));
    x.truncate(t * d);
    let y = self.blocks.run(x, t, None);
    let mut h = vec![0.0; t * d];
    gemm(&y, &self.proj1, &mut h, t, Epilogue::Gelu);
    let mut out = vec![0.0; t * c.out];
    gemm(&h, &self.proj2, &mut out, t, Epilogue::Bias);
    out
  }
}

pub struct Lm {
  cfg: lm::Config,
  vocab: usize,
  layers: Vec<Layer>,
  norm: Vec<f32>,
  embed: Linear,
}

/// `qkv` is `[q | k | v]`, `up` `[up | gate]`.
struct Layer {
  norm_attn: Vec<f32>,
  qkv: Linear,
  q_norm: Vec<f32>,
  k_norm: Vec<f32>,
  out: Linear,
  norm_ffn: Vec<f32>,
  up: Linear,
  down: Linear,
}

/// Per layer the cache of `cols` positions: K's heads, then V's, each `[cols][hd]`.
pub struct Cache {
  kv: Vec<Vec<f32>>,
  cols: usize,
}

impl Lm {
  pub fn load(g: &Gguf, cfg: lm::Config, vocab: usize) -> Result<Self> {
    Self::load_with(g, cfg, vocab, "dec.token_embd.weight", "dec.output_norm.weight", |i, n| {
      format!("dec.blocks.{i}.{n}.weight")
    })
  }

  /// Loads a Qwen3 LM whose tensors follow custom names (`layer_name(i, key)` receives
  /// `norm_attn`, `attn.q`, `attn.k`, `attn.v`, `attn.q_norm`, `attn.k_norm`, `attn.o`,
  /// `norm_ffn`, `ffn.up`, `ffn.gate`, `ffn.down`).
  pub fn load_with(
    g: &Gguf,
    cfg: lm::Config,
    vocab: usize,
    embed_name: &str,
    norm_name: &str,
    layer_name: impl Fn(usize, &str) -> String + Sync,
  ) -> Result<Self> {
    cfg.check()?;
    let (d, f) = (cfg.d, cfg.d_ff);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&layer_name(i, n), dims);
      let qkv =
        [w("attn.q", &[d, cfg.q()])?, w("attn.k", &[d, cfg.kv()])?, w("attn.v", &[d, cfg.kv()])?];
      Ok(Layer {
        norm_attn: w("norm_attn", &[d])?.to_f32()?,
        qkv: Linear::new(&qkv, Vec::new())?,
        q_norm: w("attn.q_norm", &[cfg.hd])?.to_f32()?,
        k_norm: w("attn.k_norm", &[cfg.hd])?.to_f32()?,
        out: Linear::new(&[w("attn.o", &[cfg.q(), d])?], Vec::new())?,
        norm_ffn: w("norm_ffn", &[d])?.to_f32()?,
        up: Linear::new(&[w("ffn.up", &[d, f])?, w("ffn.gate", &[d, f])?], Vec::new())?,
        down: Linear::new(&[w("ffn.down", &[f, d])?], Vec::new())?,
      })
    };
    let (layers, embed) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = Linear::new(&[g.tensor(embed_name, &[d, vocab])?], Vec::new());
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?))
    })?;
    let norm = g.tensor(norm_name, &[d])?.to_f32()?;
    Ok(Self { cfg, vocab, layers, norm, embed })
  }

  pub fn cache(&self, cols: usize) -> Cache {
    Cache { kv: (0..self.cfg.layers).map(|_| vec![0.0; cols * 2 * self.cfg.kv()]).collect(), cols }
  }

  /// The embeddings of `ids`, `[ids][d]`.
  pub fn embed(&self, ids: &[u32]) -> Vec<f32> {
    ids.iter().flat_map(|&id| self.embed.row(id as usize)).collect()
  }

  /// The layers over the rows of `x` `[rows][d]` at positions `pos..`, with `table` the rotary
  /// table from position 0: their K and V go to the cache, each row attending to the positions up
  /// to its own. Returns the last row's logits when `logits`.
  pub fn rows(
    &self,
    c: &mut Cache,
    mut x: Vec<f32>,
    pos: usize,
    table: &[f32],
    logits: bool,
  ) -> Vec<f32> {
    let cfg = &self.cfg;
    let (d, q, kv, hd, f) = (cfg.d, cfg.q(), cfg.kv(), cfg.hd, cfg.d_ff);
    let (stride, rows) = (cfg.qkv(), x.len() / d);
    let table = &table[pos * hd..][..rows * hd];
    let (mut y, mut qkv) = (vec![0.0; rows * d], vec![0.0; rows * stride]);
    let (mut att, mut h) = (vec![0.0; rows * q], vec![0.0; rows * 2 * f]);
    let mut g = vec![0.0; rows * f];
    // A step's one row through gemv, as the GPU's.
    let mm = |a: &[f32], l: &Linear, c: &mut [f32], e: Epilogue| match rows {
      1 => gemv(a, l, c, e),
      _ => gemm(a, l, c, rows, e),
    };
    for (l, cache) in self.layers.iter().zip(&mut c.kv) {
      rms_norm(&x, &l.norm_attn, &mut y, cfg.eps);
      mm(&y, &l.qkv, &mut qkv, Epilogue::Bias);
      head_norm(&mut qkv, [stride, 0, cfg.heads], &l.q_norm, cfg.eps, Some(table));
      head_norm(&mut qkv, [stride, q, cfg.kv_heads], &l.k_norm, cfg.eps, Some(table));
      for (r, row) in qkv.chunks_exact(stride).enumerate() {
        pack(&row[q..], cache, [c.cols, pos + r], kv, hd);
      }
      let group = cfg.heads / cfg.kv_heads;
      for (r, (row, o)) in qkv.chunks_exact(stride).zip(att.chunks_exact_mut(q)).enumerate() {
        attend(&row[..q], cache, [c.cols, pos + r + 1], o, cfg.heads, group);
      }
      mm(&att, &l.out, &mut x, Epilogue::Residual(1.0));
      rms_norm(&x, &l.norm_ffn, &mut y, cfg.eps);
      mm(&y, &l.up, &mut h, Epilogue::Bias);
      for (h, g) in h.chunks_exact(2 * f).zip(g.chunks_exact_mut(f)) {
        g.iter_mut().zip(&h[..f]).zip(&h[f..]).for_each(|((g, x), gate)| *g = silu(*gate) * x);
      }
      mm(&g, &l.down, &mut x, Epilogue::Residual(1.0));
    }
    if !logits {
      return Vec::new();
    }
    let last = &x[(rows - 1) * d..];
    rms_norm(last, &self.norm, &mut y[..d], cfg.eps);
    let mut out = vec![0.0; self.vocab];
    gemv(&y[..d], &self.embed, &mut out, Epilogue::Bias);
    out
  }

  /// The logits after `token` at position `pos`.
  pub fn step(&self, c: &mut Cache, token: u32, pos: usize, table: &[f32]) -> Vec<f32> {
    self.rows(c, self.embed(&[token]), pos, table, true)
  }
}
