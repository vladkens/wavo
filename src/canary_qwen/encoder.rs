// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Perception encoder on the GPU: the FastConformer of `src/parakeet/` (8× conv subsampling by
//! `conformer::Subsampling`, relative-position blocks by `conformer::Conformer`) followed by the
//! perception projection to the decoder's width. All dispatches of a call go into one compute pass
//! over a preallocated arena.

use std::sync::{Mutex, PoisonError};

use super::encoder_frames;
use super::frontend::MELS;
use crate::conformer::{self, Buffers, Conformer, Subsampling};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Epilogue, Gpu, Groups, Linear, Pass, pos_rows};

pub struct Encoder {
  subsampling: Subsampling,
  conformer: Conformer,
  /// `enc.proj`: d_model to the decoder's width, with its bias.
  proj: Linear,
  arena: Mutex<Option<Arena>>,
}

/// Activations for up to `frames` encoder frames, and the bind groups recorded over them.
struct Arena {
  frames: usize,
  bufs: Buffers,
  /// Sinusoidal positions for `frames`: `pos_rows(frames)` rows of d, row r is position
  /// `frames + 15 − r`. A call over t frames takes its `pos_rows(t)` rows from row `frames − t`.
  table: Vec<f32>,
  mel: Buffer,
  out: Buffer,
  read: Buffer,
  groups: Groups,
}

impl Encoder {
  pub fn load(
    gpu: &Gpu,
    g: &Gguf,
    cfg: conformer::Config,
    ch: usize,
    out: usize,
    bias: bool,
  ) -> Result<Self> {
    let d = cfg.d;
    Ok(Self {
      subsampling: Subsampling::load(gpu, g, [ch, MELS, d], false)?,
      conformer: Conformer::load(gpu, g, cfg)?,
      proj: conformer::linear(gpu, g, &["enc.proj".into()], &[d, out], bias)?,
      arena: Mutex::new(None),
    })
  }

  /// Encodes `mel` `[mel frames][MELS]` and returns the perception rows, one per encoder frame
  /// (`encoder_frames`), of the returned width (the decoder's hidden size).
  pub fn run(&self, gpu: &Gpu, mel: &[f32]) -> Result<(Vec<f32>, usize)> {
    let mel_frames = mel.len() / MELS;
    let t = encoder_frames(mel_frames);
    let (d, width) = (self.conformer.cfg.d, self.proj.width());
    let mut arena = self.arena.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a) if a.frames >= t => arena.insert(a),
      old => {
        drop(old);
        arena.insert(self.arena(gpu, t.next_multiple_of(64))?)
      }
    };
    gpu.write(&a.mel, mel);
    gpu.write(&a.bufs.pos, &a.table[(a.frames - t) * d..][..pos_rows(t) * d]);
    let Arena { bufs, mel, out, read, groups, .. } = a;
    let frames = [mel_frames, mel_frames];
    let out = gpu.run(groups, out, read, t * width, |p| self.record(p, bufs, mel, out, frames))?;
    Ok((out, width))
  }

  /// `frames` are the mel frames and the valid ones of them.
  fn record(&self, p: &mut Pass, b: &Buffers, mel: &Buffer, out: &Buffer, frames: [usize; 2]) {
    let t = encoder_frames(frames[0]);
    self.subsampling.record(p, b, mel, frames, t);
    let x = self.conformer.record(p, b, t);
    p.gemm(x, &self.proj, out, t, Epilogue::Bias);
  }

  fn arena(&self, gpu: &Gpu, frames: usize) -> Result<Arena> {
    let c = &self.conformer.cfg;
    let (d, n) = (c.d, pos_rows(frames));
    let table = conformer::rel_positions(d, frames as i64 + 15, n);
    let [chunk, third] = self.subsampling.lens(frames);
    let bufs = Buffers {
      x: gpu.buffer(frames * d),
      y: gpu.buffer(frames * d),
      h: gpu.buffer((frames * c.d_ff).max(third)),
      qk: gpu.buffer((frames * 4 * d).max(chunk).max(third)),
      s: gpu.buffer(gpu.scores_len(frames, c.heads, c.head_dim(), true)),
      yr: gpu.buffer(((n + 64) * d).max(chunk)),
      pos: gpu.buffer(n * d),
    };
    Ok(Arena {
      frames,
      bufs,
      table,
      mel: gpu.buffer(8 * frames * MELS),
      out: gpu.buffer(frames * self.proj.width()),
      read: gpu.readback(frames * self.proj.width()),
      groups: Vec::new(),
    })
  }
}
