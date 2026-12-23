// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder on the GPU: Parakeet's 8× subsampling with SiLU, the Conformer blocks with RMS
//! norms, SwiGLU FFNs and normed rotary attention, a final RMS norm, and the projection to the
//! decoder's width (`enc_dec_proj`).

use crate::conformer::{self, Buffers, Conformer, Subsampling, SubsamplingKind};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Linear, Pass};
use crate::parakeet::frontend::MELS;

pub struct Encoder {
  subsampling: Subsampling,
  pub conformer: Conformer,
  norm: Channels,
  proj: Linear,
}

impl Encoder {
  /// `ch` subsampling channels; the decoder is `out` wide.
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: conformer::Config, ch: usize, out: usize) -> Result<Self> {
    let d = cfg.d;
    Ok(Self {
      subsampling: Subsampling::load(gpu, g, [ch, MELS, d], SubsamplingKind::Cohere)?,
      conformer: Conformer::load(gpu, g, cfg)?,
      norm: gpu.channels(&g.tensor("enc.final_norm.weight", &[d])?.to_f32()?, &vec![0.0; d])?,
      proj: conformer::linear(gpu, g, &["enc_dec_proj".into()], &[d, out], false)?,
    })
  }

  /// Buffers for up to `frames` encoder frames, `qk` also `[frames][2·out]` for the decoder's
  /// cross-attention K and V, and `pos` the rotary table of `table`'s rows.
  pub fn buffers(&self, gpu: &Gpu, frames: usize, out: usize, table: &[f32]) -> Buffers {
    let c = &self.conformer.cfg;
    let (d, hd) = (c.d, c.head_dim());
    let [chunk, third] = self.subsampling.lens(frames);
    let qk = frames * (3 * d).max(2 * c.d_ff).max(2 * out);
    let pos = gpu.buffer(frames * hd);
    gpu.write(&pos, &table[..frames * hd]);
    Buffers {
      x: gpu.buffer(frames * d),
      y: gpu.buffer(frames * d),
      h: gpu.buffer((frames * c.d_ff).max(third)),
      qk: gpu.buffer(qk.max(chunk).max(third)),
      s: gpu.buffer(gpu.scores_len(frames, c.heads, hd, false)),
      yr: gpu.buffer(chunk),
      pos,
    }
  }

  /// Records the encoder over `mel` `[mel frames][MELS]` into `t` rows of `out`. `frames` are the
  /// mel frames and the valid ones of them: past those, each subsampling conv's output is zero
  /// (the masks of transcribe.cpp's `encoder.cpp`), and `t` is the valid encoder frames, those the
  /// reference's masks let the blocks see.
  pub fn record(
    &self,
    p: &mut Pass,
    b: &Buffers,
    mel: &Buffer,
    frames: [usize; 2],
    t: usize,
    out: &Buffer,
  ) {
    let c = &self.conformer.cfg;
    self.subsampling.record(p, b, mel, frames, t);
    let x = self.conformer.record(p, b, t);
    p.rms_norm(x, &self.norm, &b.y, None, t, c.d, c.rms.unwrap_or(0.0));
    p.gemm(&b.y, &self.proj, out, t, Epilogue::Bias);
  }
}
