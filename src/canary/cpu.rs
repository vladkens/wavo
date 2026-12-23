// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The Canary encoder and decoder on the CPU, as `encoder.rs` and `decoder.rs` run them on the
//! GPU: the FastConformer blocks through the shared CPU Conformer, and the pre-LN Transformer
//! decoder with its caches in f32 rounded to f16 as the GPU keeps them.

use super::{Config, argmax, encoder_config};
use crate::conformer::{SubsamplingKind, rel_positions};
use crate::cpu::conformer::{Conformer, Subsampling};
use crate::cpu::gemm::{Linear, gemm, gemv};
use crate::cpu::ops::{attend, layer_norm};
use crate::cpu::transformer::{Norm, pack};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Epilogue, pos_rows};
use crate::parakeet::frontend::MELS;
use crate::transformer::parallel;

/// The encoder: the 8× conv subsampling and the Conformer blocks.
pub struct Encoder {
  subsampling: Subsampling,
  conformer: Conformer,
}

impl Encoder {
  pub fn new(g: &Gguf, cfg: &Config) -> Result<Self> {
    Ok(Self {
      subsampling: Subsampling::load(g, [cfg.ch, MELS, cfg.d], SubsamplingKind::Parakeet)?,
      conformer: Conformer::load(g, encoder_config(cfg))?,
    })
  }

  /// Encodes `mel` `[mel frames][MELS]` of which the first `valid` frames are speech, into `t`
  /// encoder frames.
  pub fn run(&self, mel: &[f32], valid: usize, t: usize) -> Vec<f32> {
    let x = self.subsampling.run(mel, valid, t);
    let d = self.conformer.cfg.d;
    self.conformer.run(x, t, &rel_positions(d, t as i64 + 15, pos_rows(t)))
  }
}

/// `name`, `dims` (ggml order), with its bias.
fn linear(g: &Gguf, name: &str, dims: &[usize]) -> Result<Linear> {
  let b = g.tensor(&format!("{name}.bias"), &dims[dims.len() - 1..])?.to_f32()?;
  Linear::new(&[g.tensor(&format!("{name}.weight"), dims)?], b)
}

/// `{prefix}.{name}` for `names` stacked along the output, each `d` to its width, with its bias.
fn stacked(g: &Gguf, prefix: &str, names: &[(&str, usize)], d: usize) -> Result<Linear> {
  let tensor = |n: &str, p: &str, dims: &[usize]| g.tensor(&format!("{prefix}.{n}.{p}"), dims);
  let w = names.iter().map(|&(n, w)| tensor(n, "weight", &[d, w])).collect::<Result<Vec<_>>>()?;
  let b = names
    .iter()
    .map(|&(n, w)| tensor(n, "bias", &[w]).and_then(|t| t.to_f32()))
    .collect::<Result<Vec<_>>>()?
    .concat();
  Linear::new(&w, b)
}

fn n((w, b): &Norm) -> (&[f32], &[f32]) {
  (w, b)
}

pub struct Decoder {
  cfg: Config,
  layers: Vec<Layer>,
  embed_norm: Norm,
  norm: Norm,
  embed: Linear,
  /// Sinusoidal positions `[context][d]`.
  positions: Vec<f32>,
  head: Linear,
}

struct Layer {
  norm1: Norm,
  self_qkv: Linear,
  self_out: Linear,
  norm2: Norm,
  cross_q: Linear,
  cross_kv: Linear,
  cross_out: Linear,
  norm3: Norm,
  up: Linear,
  down: Linear,
}

/// The caches of a decoding, per layer K then V, each `[heads][positions][head_dim]`.
pub struct Cache {
  own: Vec<Vec<f32>>,
  cross: Vec<Vec<f32>>,
  frames: usize,
}

impl Decoder {
  pub fn new(g: &Gguf, cfg: &Config) -> Result<Self> {
    let d = cfg.d;
    let layers = parallel(cfg.dec_layers, |i| {
      let p = |n: &str| format!("dec.layer.{i}.{n}");
      Ok(Layer {
        norm1: crate::cpu::transformer::norm(g, &p("norm1"), d, true)?,
        self_qkv: stacked(g, &p("self_attn"), &[("q", d), ("k", d), ("v", d)], d)?,
        self_out: linear(g, &p("self_attn.o"), &[d, d])?,
        norm2: crate::cpu::transformer::norm(g, &p("norm2"), d, true)?,
        cross_q: linear(g, &p("cross_attn.q"), &[d, d])?,
        cross_kv: stacked(g, &p("cross_attn"), &[("k", d), ("v", d)], d)?,
        cross_out: linear(g, &p("cross_attn.o"), &[d, d])?,
        norm3: crate::cpu::transformer::norm(g, &p("norm3"), d, true)?,
        up: linear(g, &p("ffn.up"), &[d, cfg.dec_ff])?,
        down: linear(g, &p("ffn.down"), &[cfg.dec_ff, d])?,
      })
    })?;
    Ok(Self {
      layers,
      embed_norm: crate::cpu::transformer::norm(g, "dec.embed.norm", d, true)?,
      norm: crate::cpu::transformer::norm(g, "dec.norm", d, true)?,
      embed: Linear::new(&[g.tensor("dec.embed.token.weight", &[d, cfg.vocab])?], Vec::new())?,
      positions: g.tensor("dec.embed.pos_enc", &[d, cfg.context])?.to_f32()?,
      head: linear(g, "dec.head", &[d, cfg.vocab])?,
      cfg: *cfg,
    })
  }

  /// Greedily decodes from `prompt` over the encoder output `enc` (`frames` rows), until `eos`
  /// or the decoder's context is full; returns the generated tokens without the EOS.
  pub fn generate(
    &self,
    enc: &[f32],
    frames: usize,
    prompt: &[usize],
    eos: usize,
  ) -> Result<Vec<usize>> {
    let mut cache = self.cache(enc, frames);
    let mut pos = 0;
    let mut logits = Vec::new();
    for &token in prompt {
      logits = self.step(&mut cache, token, pos);
      pos += 1;
    }

    let mut out = Vec::new();
    while pos < self.cfg.context {
      let next = argmax(&logits);
      if next == eos {
        break;
      }
      out.push(next);
      logits = self.step(&mut cache, next, pos);
      pos += 1;
    }
    Ok(out)
  }

  /// The caches for a decoding over the encoder output `enc` (`t` rows).
  fn cache(&self, enc: &[f32], t: usize) -> Cache {
    let (d, hd) = (self.cfg.d, self.cfg.d / self.cfg.dec_heads);
    let mut kv = vec![0.0; t * 2 * d];
    let cross = self
      .layers
      .iter()
      .map(|l| {
        gemm(enc, &l.cross_kv, &mut kv, t, Epilogue::Bias);
        let mut cache = vec![0.0; t * 2 * d];
        pack(&kv, &mut cache, [t, 0], d, hd);
        cache
      })
      .collect();
    let own = (0..self.cfg.dec_layers).map(|_| vec![0.0; self.cfg.context * 2 * d]).collect();
    Cache { own, cross, frames: t }
  }

  /// The decoder on `token` at position `pos`; returns the logits.
  fn step(&self, c: &mut Cache, token: usize, pos: usize) -> Vec<f32> {
    let cfg = &self.cfg;
    let (d, heads, hd, f) = (cfg.d, cfg.dec_heads, cfg.d / cfg.dec_heads, cfg.dec_ff);
    let mut x = self.embed.row(token);
    x.iter_mut().zip(&self.positions[pos * d..]).for_each(|(x, p)| *x += p);
    let mut y = vec![0.0; d];
    layer_norm(&x, n(&self.embed_norm), &mut y, None);
    std::mem::swap(&mut x, &mut y);

    let mut qkv = vec![0.0; 3 * d];
    let mut att = vec![0.0; d];
    let mut h = vec![0.0; f];
    for (l, (own, cross)) in self.layers.iter().zip(c.own.iter_mut().zip(&c.cross)) {
      layer_norm(&x, n(&l.norm1), &mut y, None);
      gemv(&y, &l.self_qkv, &mut qkv, Epilogue::Bias);
      pack(&qkv[d..], own, [cfg.context, pos], d, hd);
      attend(&qkv[..d], own, [cfg.context, pos + 1], &mut att, heads, 1);
      gemv(&att, &l.self_out, &mut x, Epilogue::Residual(1.0));

      layer_norm(&x, n(&l.norm2), &mut y, None);
      gemv(&y, &l.cross_q, &mut qkv[..d], Epilogue::Bias);
      attend(&qkv[..d], cross, [c.frames, c.frames], &mut att, heads, 1);
      gemv(&att, &l.cross_out, &mut x, Epilogue::Residual(1.0));

      layer_norm(&x, n(&l.norm3), &mut y, None);
      gemv(&y, &l.up, &mut h, Epilogue::Relu);
      gemv(&h, &l.down, &mut x, Epilogue::Residual(1.0));
    }

    layer_norm(&x, n(&self.norm), &mut y, None);
    let mut logits = vec![0.0; cfg.vocab];
    gemv(&y, &self.head, &mut logits, Epilogue::Bias);
    logits
  }
}
