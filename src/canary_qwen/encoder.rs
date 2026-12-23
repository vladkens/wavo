// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Perception encoder on the GPU: the FastConformer of `src/parakeet/` (8× conv subsampling by
//! `conformer::Subsampling`, relative-position blocks by `conformer::Conformer`) followed by the
//! perception projection to the decoder's width. All dispatches of a call go into one compute pass
//! over a preallocated arena.

use std::sync::{Mutex, PoisonError};

use super::encoder_frames;
use super::frontend::MELS;
use crate::conformer::{self, Buffers, Conformer, Subsampling, SubsamplingKind};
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
  pos_table: Buffer,
  mel: Buffer,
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
      subsampling: Subsampling::load(gpu, g, [ch, MELS, d], SubsamplingKind::Parakeet)?,
      conformer: Conformer::load(gpu, g, cfg)?,
      proj: conformer::linear(gpu, g, &["enc.proj".into()], &[d, out], bias)?,
      arena: Mutex::new(None),
    })
  }

  /// Output width of the perception projection (must match the decoder's hidden size).
  pub fn width(&self) -> usize {
    self.proj.width()
  }

  /// Encodes `mel` `[mel frames][MELS]` and writes the perception rows directly into `dst` on the
  /// GPU (eliminating an encoder→CPU→decoder round-trip). `dst` must hold at least
  /// `encoder_frames(mel.len() / MELS) * self.width()` floats and `read` at least one float.
  pub fn run_into(&self, gpu: &Gpu, mel: &[f32], dst: &Buffer, read: &Buffer) -> Result<()> {
    let mel_frames = mel.len() / MELS;
    let t = encoder_frames(mel_frames);
    let mut arena = self.arena.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a) if a.frames >= t => arena.insert(a),
      old => {
        drop(old);
        arena.insert(self.arena(gpu, t.next_multiple_of(64))?)
      }
    };
    gpu.write(&a.mel, mel);
    let start_row = a.frames - t;
    let rows = pos_rows(t);
    debug_assert!(start_row + rows <= pos_rows(a.frames));
    let Arena { bufs, pos_table, mel, groups, .. } = a;
    let pos = PosSlice { table: pos_table, start_row, rows };
    let frames = [mel_frames, mel_frames];
    let _ = gpu.run(groups, dst, read, 1, |p| self.record(p, bufs, pos, mel, dst, frames))?;
    Ok(())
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
    p.gemm(x, &self.proj, out, t, Epilogue::Bias);
  }

  fn arena(&self, gpu: &Gpu, frames: usize) -> Result<Arena> {
    let c = &self.conformer.cfg;
    let (d, n) = (c.d, pos_rows(frames));
    let positions = conformer::rel_positions(d, frames as i64 + 15, n);
    debug_assert_eq!(positions.len(), n * d);
    let pos_table = gpu.buffer(positions.len());
    gpu.write(&pos_table, &positions);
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
    Ok(Arena { frames, bufs, pos_table, mel: gpu.buffer(8 * frames * MELS), groups: Groups::new() })
  }
}
