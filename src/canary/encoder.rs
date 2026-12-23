// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Canary's FastConformer encoder on the GPU: NeMo's 8× subsampling of the mel image by three
//! stride-2 convs, then 32 Conformer blocks with Transformer-XL relative positions, a BatchNorm in
//! the conv module and a LayerNorm after each block. It reuses the shared Conformer code; the mel
//! frontend is [`crate::parakeet::frontend`]'s, which Canary shares.

use super::{Config, encoder_config, encoder_frames};
use crate::conformer::{self, Buffers, Conformer, Subsampling, SubsamplingKind};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Gpu, Groups, Pass, pos_rows};
use crate::parakeet::frontend::MELS;

pub struct Encoder {
  subsampling: Subsampling,
  conformer: Conformer,
}

impl Encoder {
  pub fn new(gpu: &Gpu, g: &Gguf, cfg: &Config) -> Result<Self> {
    Ok(Self {
      subsampling: Subsampling::load(gpu, g, [cfg.ch, MELS, cfg.d], SubsamplingKind::Parakeet)?,
      conformer: Conformer::load(gpu, g, encoder_config(cfg))?,
    })
  }

  /// Encodes `mel` `[mel frames][MELS]` of which the first `valid` frames are speech, and returns
  /// the encoder output `[encoder_frames][d]`.
  pub fn run(&self, gpu: &Gpu, mel: &[f32], valid: usize) -> Result<Vec<f32>> {
    let mel_frames = mel.len() / MELS;
    let t = encoder_frames(mel_frames);
    let c = &self.conformer.cfg;
    let d = c.d;
    let n = pos_rows(t);
    let [chunk, third] = self.subsampling.lens(t);
    let bufs = Buffers {
      x: gpu.buffer(t * d),
      y: gpu.buffer(t * d),
      h: gpu.buffer((t * c.d_ff).max(third)),
      qk: gpu.buffer((t * 4 * d).max(chunk).max(third)),
      s: gpu.buffer(gpu.scores_len(t, c.heads, c.head_dim(), true)),
      yr: gpu.buffer(((n + 64) * d).max(chunk)),
      pos: gpu.buffer(n * d),
    };
    gpu.write(&bufs.pos, &conformer::rel_positions(d, t as i64 + 15, n));
    let mel_buf = gpu.buffer(mel.len());
    gpu.write(&mel_buf, mel);
    // Every block has a LayerNorm after it, so the blocks' output is in `y` after an odd number
    // of them and back in `x` after an even one (each swaps its two buffers).
    let out = if c.layers.is_multiple_of(2) { &bufs.x } else { &bufs.y };
    let read = gpu.readback(t * d);
    let mut groups = Groups::new();
    gpu.run(&mut groups, out, &read, t * d, |p: &mut Pass| {
      self.subsampling.record(p, &bufs, &mel_buf, [mel_frames, valid], t);
      self.conformer.record(p, &bufs, t);
    })
  }
}
