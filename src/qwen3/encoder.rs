// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The audio encoder on the GPU: per chunk of mel frames three 3×3 stride-2 convs + GELU over the
//! `[frames][mels]` image (the weights' taps transposed, as PyTorch convolves `[mels][frames]`),
//! flattened channel-major and projected (`conv_out`) onto the chunk's sinusoidal positions; then
//! Whisper's blocks with `ln_post` over all rows, and `proj1` + GELU, `proj2` to the LM's width.

use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Epilogue, Gpu, Linear, Pass, half};
use crate::transformer::{self, Encoder as Blocks};

/// Chunks whose convs run at once: the second conv's columns take ~14 MB per chunk.
const GROUP: usize = 4;

#[derive(Clone, Copy)]
pub struct Config {
  pub mels: usize,
  /// Mel frames per chunk (`n_window · 2`).
  pub chunk: usize,
  /// Channels of the convs.
  pub ch: usize,
  /// The LM's width.
  pub out: usize,
}

impl Config {
  /// Rows of a chunk of `frames` mel frames.
  pub fn rows(frames: usize) -> usize {
    half(half(half(frames)))
  }

  /// Mel bands after the convs.
  pub fn bands(&self) -> usize {
    Self::rows(self.mels)
  }
}

pub struct Encoder {
  pub cfg: Config,
  conv: [Linear; 3],
  conv_out: Linear,
  pub blocks: Blocks,
  proj1: Linear,
  proj2: Linear,
}

/// Activations for up to `chunks` chunks.
pub struct Buffers {
  pub chunks: usize,
  /// `[chunks · chunk][mels]`, the last chunk zero-padded.
  pub mel: Buffer,
  /// A group's conv columns, then its outputs in `a` and `b`.
  col: Buffer,
  a: Buffer,
  b: Buffer,
  /// The flattened conv outputs `[chunks · rows][ch · bands]`.
  flat: Buffer,
  /// `t.x` starts with the positions of every chunk's rows.
  pub t: transformer::Buffers,
}

impl Encoder {
  /// `cfg.ch` must be a multiple of 32, so the convs' outputs are as wide.
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config, blocks: transformer::Config) -> Result<Self> {
    let (d, ch) = (blocks.d, cfg.ch);
    let conv = |i: usize, from: usize| {
      let name = format!("enc.conv.{i}");
      let bias = g.tensor(&format!("{name}.bias"), &[ch])?.to_f32()?;
      gpu.conv(g.tensor(&format!("{name}.weight"), &[3, 3, from, ch])?, &bias)
    };
    let linear = |name: &str, dims: &[usize], bias: bool| {
      crate::conformer::linear(gpu, g, &[name.into()], dims, bias)
    };
    Ok(Self {
      conv: [conv(0, 1)?, conv(1, ch)?, conv(2, ch)?],
      conv_out: linear("enc.conv_out", &[ch * cfg.bands(), d], false)?,
      blocks: Blocks::load(gpu, g, blocks, "enc.ln_post")?,
      proj1: linear("enc.proj1", &[d, d], true)?,
      proj2: linear("enc.proj2", &[d, cfg.out], true)?,
      cfg,
    })
  }

  pub fn buffers(&self, gpu: &Gpu, chunks: usize) -> Buffers {
    let (c, b) = (&self.cfg, &self.blocks.cfg);
    let (h1, w1) = (half(c.chunk), half(c.mels));
    let (h2, w2) = (half(h1), half(w1));
    let width = self.conv[0].width();
    // The second conv's columns are the widest; the first's are 32 wide.
    let col = GROUP * (h2 * w2 * (9 * c.ch).next_multiple_of(32)).max(h1 * w1 * 32);
    let rows = (chunks * Config::rows(c.chunk)).next_multiple_of(64);
    Buffers {
      chunks,
      mel: gpu.buffer(chunks * c.chunk * c.mels),
      col: gpu.buffer(col),
      a: gpu.buffer(GROUP * h1 * w1 * width),
      b: gpu.buffer(GROUP * h2 * w2 * width),
      flat: gpu.buffer(rows * c.ch * c.bands()),
      t: transformer::Buffers {
        x: gpu.buffer(rows * b.d),
        y: gpu.buffer(rows * b.d),
        qkv: gpu.buffer(rows * 3 * b.d),
        h: gpu.buffer(rows * b.d_ff.max(b.d)),
        s: gpu.buffer(gpu.scores_len(rows, b.heads, b.head_dim(), false)),
      },
    }
  }

  /// Records the encoder over `chunks` chunks of `b.mel` into the first `t` rows of `out` (the LM's
  /// width); `b.t.x` must hold the positions of `chunks` chunks' rows.
  pub fn record(&self, p: &mut Pass, b: &Buffers, chunks: usize, t: usize, out: &Buffer) {
    let c = &self.cfg;
    let rows = Config::rows(c.chunk);
    for first in (0..chunks).step_by(GROUP) {
      let n = GROUP.min(chunks - first);
      let pads = [1, 1, 1];
      let [t1, f1] = p.im2col2d(&b.mel, &b.col, [c.chunk, c.mels, 1, 1], 2, pads, [first, n], true);
      p.gemm(&b.col, &self.conv[0], &b.a, n * t1 * f1, Epilogue::Gelu);
      let shape = [t1, f1, c.ch, self.conv[0].width()];
      let [t2, f2] = p.im2col2d(&b.a, &b.col, shape, 2, pads, [0, n], true);
      p.gemm(&b.col, &self.conv[1], &b.b, n * t2 * f2, Epilogue::Gelu);
      let shape = [t2, f2, c.ch, self.conv[1].width()];
      let [t3, f3] = p.im2col2d(&b.b, &b.col, shape, 2, pads, [0, n], true);
      p.gemm(&b.col, &self.conv[2], &b.a, n * t3 * f3, Epilogue::Gelu);
      p.flatten(&b.a, (&b.flat, first * rows), n * t3, f3, c.ch);
    }
    let a = &b.t;
    p.gemm(&b.flat, &self.conv_out, &a.x, chunks * rows, Epilogue::Residual(1.0));
    self.blocks.record(p, a, t, None);
    p.gemm(&a.y, &self.proj1, &a.h, t, Epilogue::Gelu);
    p.gemm(&a.h, &self.proj2, out, t, Epilogue::Bias);
  }
}
