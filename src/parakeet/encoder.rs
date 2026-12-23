// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Encoder on the GPU: 8× subsampling of the mel image `[t][freq]` by 3×3 stride-2 convs (conv0 +
//! ReLU, depthwise conv2, pointwise conv3 + ReLU, depthwise conv5, pointwise conv6 + ReLU),
//! flattened to `[t][channel · 16 + freq]` and projected to d_model, then the Conformer blocks with
//! relative positions, then the joint's encoder projection. All dispatches of a call go into one
//! compute pass over a preallocated arena.

use std::sync::{Mutex, PoisonError};

use super::encoder_frames;
use super::frontend::MELS;
use crate::conformer::{self, Buffers, Conformer, Subsampling};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Epilogue, Gpu, Groups, Linear, Pass, half, pos_rows};

pub struct Encoder {
  subsampling: Subsampling,
  conformer: Conformer,
  joint: Linear,
  arena: Mutex<Option<Arena>>,
}

/// Activations for up to `frames` encoder frames, and the bind groups recorded over them. The
/// block buffers also hold the subsampling: `yr` a chunk of conv2's output, `qk` of conv3's and
/// conv6's output, `h` conv5's and the flattened output.
struct Arena {
  frames: usize,
  bufs: Buffers,
  /// Sinusoidal positions for `frames`: `pos_rows(frames)` rows of d, row r is position
  /// `frames + 15 − r`. A call over t frames takes its `pos_rows(t)` rows from row `frames − t`.
  pos_table: Buffer,
  mel: Buffer,
  out: Buffer,
  read: Buffer,
  groups: Groups,
}

/// Position rows to copy from the arena's table into `Buffers::pos`.
#[derive(Clone, Copy)]
struct PosSlice<'a> {
  table: &'a Buffer,
  start_row: usize,
  rows: usize,
}

impl Encoder {
  pub fn new(gpu: &Gpu, g: &Gguf, cfg: conformer::Config, ch: usize, joint: usize) -> Result<Self> {
    let d = cfg.d;
    Ok(Self {
      subsampling: Subsampling::load(gpu, g, [ch, MELS, d], false)?,
      conformer: Conformer::load(gpu, g, cfg)?,
      joint: conformer::linear(gpu, g, &["joint.enc".into()], &[d, joint], true)?,
      arena: Mutex::new(None),
    })
  }

  /// Encodes `mel` `[mel frames][MELS]` and returns the joint's encoder projections, one row per
  /// encoder frame (`encoder_frames`), in rows of the returned width (the joint's size padded to a
  /// multiple of 64). With `valid` less than the mel frames, the frames past it are padding, as
  /// transcribe.cpp's kestrel length masking has it: the subsampling masks its outputs past their
  /// valid lengths.
  pub fn run(&self, gpu: &Gpu, mel: &[f32], valid: usize) -> Result<(Vec<f32>, usize)> {
    let mel_frames = mel.len() / MELS;
    let (t, width) = (encoder_frames(mel_frames), self.joint.width());
    // Sized for all mel frames: the buffers hold 8 of them per encoder frame.
    let all = half(half(half(mel_frames)));
    let mut arena = self.arena.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a) if a.frames >= all => arena.insert(a),
      old => {
        drop(old);
        arena.insert(self.arena(gpu, all.next_multiple_of(64))?)
      }
    };
    gpu.write(&a.mel, mel);
    let start_row = a.frames - t;
    let rows = pos_rows(t);
    debug_assert!(start_row + rows <= pos_rows(a.frames));
    let Arena { bufs, pos_table, mel, out, read, groups, .. } = a;
    let pos = PosSlice { table: pos_table, start_row, rows };
    let frames = [mel_frames, valid];
    let out =
      gpu.run(groups, out, read, t * width, |p| self.record(p, bufs, pos, mel, out, frames))?;
    Ok((out, width))
  }

  /// `frames` are the mel frames and the valid ones of them; `pos` selects this call's rows from
  /// the arena's position table.
  fn record(
    &self,
    p: &mut Pass,
    b: &Buffers,
    pos: PosSlice<'_>,
    mel: &Buffer,
    out: &Buffer,
    frames: [usize; 2],
  ) {
    let t = encoder_frames(frames[0]);
    p.copy_rows(pos.table, &b.pos, &[(pos.start_row, 0, pos.rows)], self.conformer.cfg.d);
    self.subsampling.record(p, b, mel, frames, t);
    let x = self.conformer.record(p, b, t);
    p.gemm(x, &self.joint, out, t, Epilogue::Bias);
  }

  fn arena(&self, gpu: &Gpu, frames: usize) -> Result<Arena> {
    let c = &self.conformer.cfg;
    let (d, n) = (c.d, pos_rows(frames));
    let positions = conformer::rel_positions(d, frames as i64 + 15, n);
    debug_assert_eq!(positions.len(), n * d);
    let pos_table = gpu.buffer(positions.len());
    gpu.write(&pos_table, &positions);
    let [chunk, third] = self.subsampling.lens(frames);
    let width = self.joint.width();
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
      pos_table,
      mel: gpu.buffer(8 * frames * MELS),
      out: gpu.buffer(frames * width),
      read: gpu.readback(frames * width),
      groups: Groups::new(),
    })
  }
}
