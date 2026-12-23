// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The perception encoder on the CPU, as `encoder.rs` runs it on the GPU: the FastConformer
//! subsampling and relative-position blocks, then the perception projection.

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
  proj: Linear,
}

impl Encoder {
  pub fn load(g: &Gguf, cfg: conformer::Config, ch: usize, out: usize, bias: bool) -> Result<Self> {
    let d = cfg.d;
    let b = if bias { g.tensor("enc.proj.bias", &[out])?.to_f32()? } else { Vec::new() };
    Ok(Self {
      subsampling: Subsampling::load(g, [ch, MELS, d], SubsamplingKind::Parakeet)?,
      conformer: Conformer::load(g, cfg)?,
      proj: Linear::new(&[g.tensor("enc.proj.weight", &[d, out])?], b)?,
    })
  }

  /// Encodes `mel` `[mel frames][MELS]` into the perception rows `[encoder frames][width]`.
  pub fn run(&self, mel: &[f32]) -> Vec<f32> {
    let t = encoder_frames(mel.len() / MELS);
    let d = self.conformer.cfg.d;
    let x = self.subsampling.run(mel, mel.len() / MELS, t);
    let x = self.conformer.run(x, t, &rel_positions(d, t as i64 + 15, pos_rows(t)));
    let mut out = vec![0.0; t * self.proj.n];
    gemm(&x, &self.proj, &mut out, t, Epilogue::Bias);
    out
  }
}
