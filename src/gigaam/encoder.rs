// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Encoder on the GPU: two conv1d (kernel 5, or 3 for the VAD, stride 2) + ReLU subsampling, the
//! Conformer blocks with rotary attention, then the head's linear layer (the RNN-T joint's encoder
//! projection or the CTC logits). All dispatches of a call go into one compute pass over a
//! preallocated arena.

use crate::conformer::{self, Buffers, Conformer};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{ArenaSlot, Buffer, Epilogue, Gpu, Groups, Linear, Pass, half};

pub struct Encoder {
  mels: usize,
  /// The subsampling convs' kernel.
  subs: usize,
  /// RoPE base: GigaAM passes `pos_emb_max_len` (5000) as theta.
  theta: f64,
  conv0: Linear,
  conv2: Linear,
  conformer: Conformer,
  head: Linear,
  /// The head's outputs; its GEMM computes them padded to `head.width()`.
  outputs: usize,
  arena: ArenaSlot<Arena>,
}

/// Activations for up to `frames` encoder frames, and the bind groups recorded over them. The
/// block buffers also hold the subsampling: `h` the im2col columns, `qk` the first conv's output.
struct Arena {
  frames: usize,
  bufs: Buffers,
  mel: Buffer,
  out: Buffer,
  read: Buffer,
  groups: Groups,
}

impl Encoder {
  /// `(mels, subs)` are the mel bands and the subsampling convs' kernel; `head` names the last
  /// linear layer and gives its weight's dims.
  pub fn new(
    gpu: &Gpu,
    g: &Gguf,
    cfg: conformer::Config,
    (mels, subs): (usize, usize),
    theta: f64,
    head: (&str, &[usize]),
  ) -> Result<Self> {
    let d = cfg.d;
    let linear = |name: &str, dims: &[usize]| conformer::linear(gpu, g, &[name.into()], dims, true);
    Ok(Self {
      mels,
      subs,
      theta,
      conv0: linear("enc.pre_encode.conv.0", &[subs, mels, d])?,
      conv2: linear("enc.pre_encode.conv.2", &[subs, d, d])?,
      conformer: Conformer::load(gpu, g, cfg)?,
      head: {
        let (w, b) = super::head(g, head.0, head.1)?;
        gpu.linear(&[w], &b)?
      },
      outputs: head.1[head.1.len() - 1],
      arena: ArenaSlot::new(),
    })
  }

  /// Encodes `mel` `[mel frames][mels]` and returns the head's outputs `[frames][outputs]`.
  pub fn run(&self, gpu: &Gpu, mel: &[f32]) -> Result<Vec<f32>> {
    let mel_frames = mel.len() / self.mels;
    let (frames, width) = (half(half(mel_frames)), self.head.width());
    let mut arena = self
      .arena
      .get_or_rebuild(|a| a.frames >= frames, || self.arena(gpu, frames.next_multiple_of(64)));
    let a = arena.as_mut().expect("the arena is built when missing");
    gpu.write(&a.mel, mel);
    let out = gpu.run(&mut a.groups, &a.out, &a.read, frames * width, |p| {
      self.record(p, &a.bufs, &a.mel, &a.out, mel_frames)
    })?;
    if width == self.outputs {
      return Ok(out);
    }
    Ok(out.chunks_exact(width).flat_map(|row| &row[..self.outputs]).copied().collect())
  }

  fn record(&self, p: &mut Pass, b: &Buffers, mel: &Buffer, out: &Buffer, mel_frames: usize) {
    let d = self.conformer.cfg.d;
    let t1 = half(mel_frames);
    let t = half(t1);
    let conv = [self.subs, 2, self.subs / 2];
    p.im2col(mel, &b.h, mel_frames, self.mels, conv);
    p.gemm(&b.h, &self.conv0, &b.qk, t1, Epilogue::Relu);
    p.im2col(&b.qk, &b.h, t1, d, conv);
    p.gemm(&b.h, &self.conv2, &b.x, t, Epilogue::Relu);
    let x = self.conformer.record(p, b, t);
    p.gemm(x, &self.head, out, t, Epilogue::Bias);
  }

  fn arena(&self, gpu: &Gpu, frames: usize) -> Arena {
    let c = &self.conformer.cfg;
    let (d, hd) = (c.d, c.head_dim());
    let width = self.head.width();
    let positions = super::rope(frames, hd, self.theta);
    let pos = gpu.buffer(positions.len());
    gpu.write(&pos, &positions);
    let bufs = Buffers {
      x: gpu.buffer(frames * d),
      y: gpu.buffer(frames * d),
      // Also the im2col columns of both convs: frames rows of subs·d, 2·frames rows of subs·mels.
      h: gpu.buffer(frames * c.d_ff.max(self.subs * d).max(2 * self.subs * self.mels)),
      // Also the first conv's output: 2·frames rows of d.
      qk: gpu.buffer(frames * 2 * d),
      s: gpu.buffer(gpu.scores_len(frames, c.heads, hd, false)),
      yr: gpu.buffer(frames * d),
      pos,
    };
    Arena {
      frames,
      bufs,
      mel: gpu.buffer(4 * frames * self.mels),
      out: gpu.buffer(frames * width),
      read: gpu.readback(frames * width),
      groups: Groups::new(),
    }
  }
}
