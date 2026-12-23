// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder on the CPU, as `encoder.rs` runs it on the GPU.

use crate::conformer::{self, SubsamplingKind};
use crate::cpu::conformer::{Conformer, Subsampling};
use crate::cpu::gemm::{Linear, gemm};
use crate::cpu::ops::rms_norm;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::parakeet::frontend::MELS;

pub struct Encoder {
  subsampling: Subsampling,
  conformer: Conformer,
  norm: Vec<f32>,
  proj: Linear,
}

impl Encoder {
  /// `ch` subsampling channels; the decoder is `out` wide.
  pub fn load(g: &Gguf, cfg: conformer::Config, ch: usize, out: usize) -> Result<Self> {
    let d = cfg.d;
    Ok(Self {
      subsampling: Subsampling::load(g, [ch, MELS, d], SubsamplingKind::Cohere)?,
      conformer: Conformer::load(g, cfg)?,
      norm: g.tensor("enc.final_norm.weight", &[d])?.to_f32()?,
      proj: Linear::new(&[g.tensor("enc_dec_proj.weight", &[d, out])?], Vec::new())?,
    })
  }

  /// The encoder over `mel` `[mel frames][MELS]`, `valid` of them, into `t` rows of the decoder's
  /// width, with `table` the rotary table from position 0.
  pub fn run(&self, mel: &[f32], valid: usize, t: usize, table: &[f32]) -> Vec<f32> {
    let c = &self.conformer.cfg;
    let x = self.subsampling.run(mel, valid, t);
    let x = self.conformer.run(x, t, table);
    let mut y = vec![0.0; t * c.d];
    rms_norm(&x, &self.norm, &mut y, c.rms.unwrap_or(0.0));
    let mut out = vec![0.0; t * self.proj.n];
    gemm(&y, &self.proj, &mut out, t, Epilogue::Bias);
    out
  }
}
