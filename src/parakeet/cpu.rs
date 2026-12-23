// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder on the CPU, as `encoder.rs` runs it on the GPU: the 8× conv subsampling, the
//! Conformer blocks with relative positions and the joint's encoder projection.

use super::encoder_frames;
use super::frontend::MELS;
use crate::conformer::{self, SubsamplingKind, rel_positions};
use crate::cpu::conformer::{Conformer, Subsampling};
use crate::cpu::gemm::{Linear, gemm};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Epilogue, pos_rows};

pub struct Encoder {
  subsampling: Subsampling,
  conformer: Conformer,
  joint: Linear,
}

impl Encoder {
  pub fn new(g: &Gguf, cfg: conformer::Config, ch: usize, joint: usize) -> Result<Self> {
    let d = cfg.d;
    let bias = g.tensor("joint.enc.bias", &[joint])?.to_f32()?;
    Ok(Self {
      subsampling: Subsampling::load(g, [ch, MELS, d], SubsamplingKind::Parakeet)?,
      conformer: Conformer::load(g, cfg)?,
      joint: Linear::new(&[g.tensor("joint.enc.weight", &[d, joint])?], bias)?,
    })
  }

  /// Encodes `mel` `[mel frames][MELS]` and returns the joint's encoder projections, one row per
  /// encoder frame (`encoder_frames`), with their width. With `valid` less than the mel frames,
  /// the frames past it are padding, masked as `encoder.rs` masks them.
  pub fn run(&self, mel: &[f32], valid: usize) -> (Vec<f32>, usize) {
    let (t, d) = (encoder_frames(mel.len() / MELS), self.conformer.cfg.d);
    let x = self.subsampling.run(mel, valid, t);
    let x = self.conformer.run(x, t, &rel_positions(d, t as i64 + 15, pos_rows(t)));
    let mut out = vec![0.0; t * self.joint.n];
    gemm(&x, &self.joint, &mut out, t, Epilogue::Bias);
    (out, self.joint.n)
  }
}
