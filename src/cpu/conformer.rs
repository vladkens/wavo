// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The Conformer blocks of `src/conformer.rs` on the CPU, with rotary attention (GigaAM), relative
//! positions (Parakeet) or normed heads (Cohere), and the 8× subsampling.

use super::gemm::{Linear, NR, gemm};
use super::ops::{attention, conv_glu, head_norm, layer_norm, relative_attention, rms_norm, silu};
use super::par_each;
use crate::conformer::{Attention, Config, batch_norm};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{ConvNorm, Epilogue, half, pos_rows};

pub struct Conformer {
  pub cfg: Config,
  blocks: Vec<Block>,
}

/// Per-channel weights and biases.
type Channels = (Vec<f32>, Vec<f32>);

struct Block {
  norm_ff1: Channels,
  ff1: [Linear; 2],
  norm_attn: Channels,
  mhsa: Mhsa,
  out: Linear,
  norm_conv: Channels,
  pw1: Linear,
  /// Depthwise taps `[kernel][d]` and bias.
  dw: Channels,
  conv_norm: Channels,
  pw2: Linear,
  norm_ff2: Channels,
  ff2: [Linear; 2],
  norm_out: Option<Channels>,
}

enum Mhsa {
  /// `linear_q` stacked over `linear_k`: both take the rotated input.
  Rotary { qk: Linear, v: Linear },
  /// `[q | k | v]`, `linear_pos`, and the position biases u and v `[heads][head_dim]`.
  Relative { qkv: Linear, pos: Linear, uv: Channels },
  /// `[q | k | v]`, and the norms of q's and k's heads.
  Normed { qkv: Linear, norms: Channels },
}

/// Activations `[t][…]` of a call.
struct Buffers {
  x: Vec<f32>,
  y: Vec<f32>,
  /// FFN hidden `[t][d_ff]`; also v (rotary).
  h: Vec<f32>,
  /// `[t][q | k]` (rotary) or `[t][q | k | v]` (relative, normed); also the pointwise1 output
  /// `[t][2·d]` and a gated FFN's `[t][up | gate]`.
  qk: Vec<f32>,
  /// Rotary: the normalized rows rotated. Relative: the projected positions `[pos_rows(t)][d]`.
  yr: Vec<f32>,
}

impl Conformer {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    if !cfg.head_dim().is_multiple_of(NR) {
      bail!("the CPU runs attention heads of a multiple of {NR} dims");
    }

    let c = &cfg;
    let blocks = std::thread::scope(|s| {
      let threads: Vec<_> = (0..c.layers).map(|i| s.spawn(move || Block::load(g, c, i))).collect();
      threads.into_iter().map(|t| t.join().unwrap()).collect::<Result<Vec<_>>>()
    })?;
    Ok(Self { cfg, blocks })
  }

  /// The blocks over `x` `[t][d]`, with `pos` per frame head_dim / 2 cosines, then as many sines
  /// (rotary, normed), or the sinusoidal table `[pos_rows(t)][d]`, row r position t + 15 − r
  /// (relative).
  pub fn run(&self, x: Vec<f32>, t: usize, pos: &[f32]) -> Vec<f32> {
    let c = &self.cfg;
    let (qk, yr) = match c.attention {
      Attention::Rotary => (2 * t * c.d, t),
      Attention::Relative => (3 * t * c.d, pos_rows(t)),
      Attention::Normed => (3 * t * c.d, 0),
    };
    let ffn = if c.gated { 2 * t * c.d_ff } else { 0 };
    let mut b = Buffers {
      y: vec![0.0; t * c.d],
      h: vec![0.0; t * c.d_ff.max(c.d)],
      qk: vec![0.0; qk.max(ffn)],
      yr: vec![0.0; yr * c.d],
      x,
    };
    for block in &self.blocks {
      block.run(c, &mut b, t, pos);
      // A block with a norm after it leaves its output in y.
      if block.norm_out.is_some() {
        std::mem::swap(&mut b.x, &mut b.y);
      }
    }

    b.x
  }
}

/// A `Channels`' weights and biases as slices.
fn n(c: &Channels) -> (&[f32], &[f32]) {
  (&c.0, &c.1)
}

impl Block {
  fn load(g: &Gguf, c: &Config, i: usize) -> Result<Self> {
    let (d, f) = (c.d, c.d_ff);
    let p = |name: &str| format!("enc.blocks.{i}.{name}");
    let f32s = |name: &str, dims: &[usize]| g.tensor(&p(name), dims)?.to_f32();
    let linear = |names: &[&str], dims: &[usize]| {
      let w = names.iter().map(|n| g.tensor(&p(&format!("{n}.weight")), dims));
      let mut b = Vec::new();
      for n in names.iter().filter(|_| c.bias) {
        b.extend(f32s(&format!("{n}.bias"), &dims[dims.len() - 1..])?);
      }

      Linear::new(&w.collect::<Result<Vec<_>>>()?, b)
    };
    // An RMS norm's bias is unused: zeros.
    let norm = |n: &str| {
      let b = if c.rms.is_some() { vec![0.0; d] } else { f32s(&format!("{n}.bias"), &[d])? };
      Ok::<_, crate::Error>((f32s(&format!("{n}.weight"), &[d])?, b))
    };
    // Cohere's pointwise convs are stored as linear layers.
    let pw = |n: &str, out: usize| match c.rms {
      Some(_) => linear(&[n], &[d, out]),
      None => linear(&[n], &[1, d, out]),
    };
    let ffn = |n: &str| match c.gated {
      true => Ok::<_, crate::Error>([
        linear(&[&format!("{n}.up_proj"), &format!("{n}.gate_proj")], &[d, f])?,
        linear(&[&format!("{n}.down_proj")], &[f, d])?,
      ]),
      false => Ok([
        linear(&[&format!("{n}.linear1")], &[d, f])?,
        linear(&[&format!("{n}.linear2")], &[f, d])?,
      ]),
    };
    let conv_norm = match c.conv_norm {
      ConvNorm::LayerNorm => norm("conv.ln")?,
      ConvNorm::Affine => batch_norm(g, &p("conv.bn"), d)?,
    };
    let dw_b = if c.bias { f32s("conv.depthwise.bias", &[d])? } else { vec![0.0; d] };
    // `[d][kernel]` in the file, `[kernel][d]` here so a tap runs over the channels.
    let w = f32s("conv.depthwise.weight", &[c.kernel, 1, d])?;
    let taps = (0..c.kernel).flat_map(|k| w.iter().skip(k).step_by(c.kernel).copied()).collect();
    let mhsa = match c.attention {
      Attention::Rotary => Mhsa::Rotary {
        qk: linear(&["attn.linear_q", "attn.linear_k"], &[d, d])?,
        v: linear(&["attn.linear_v"], &[d, d])?,
      },
      Attention::Relative => {
        let uv = |n: &str| f32s(&format!("attn.pos_bias_{n}"), &[c.head_dim(), c.heads]);
        Mhsa::Relative {
          qkv: linear(&["attn.linear_q", "attn.linear_k", "attn.linear_v"], &[d, d])?,
          pos: Linear::new(&[g.tensor(&p("attn.linear_pos.weight"), &[d, d])?], Vec::new())?,
          uv: (uv("u")?, uv("v")?),
        }
      }
      Attention::Normed => {
        let names = ["attn.linear_q", "attn.linear_k", "attn.linear_v"];
        let w = names.map(|n| g.tensor(&p(&format!("{n}.weight")), &[d, d]));
        let norm = |n: &str| f32s(&format!("attn.{n}_norm.weight"), &[c.head_dim()]);
        Mhsa::Normed {
          qkv: Linear::new(&w.into_iter().collect::<Result<Vec<_>>>()?, Vec::new())?,
          norms: (norm("q")?, norm("k")?),
        }
      }
    };
    Ok(Self {
      norm_ff1: norm("norm_ff1")?,
      ff1: ffn("ff1")?,
      norm_attn: norm("norm_attn")?,
      mhsa,
      out: linear(&["attn.linear_out"], &[d, d])?,
      norm_conv: norm("norm_conv")?,
      pw1: pw("conv.pointwise1", 2 * d)?,
      dw: (taps, dw_b),
      conv_norm,
      pw2: pw("conv.pointwise2", d)?,
      norm_ff2: norm("norm_ff2")?,
      ff2: ffn("ff2")?,
      norm_out: if c.rms.is_some() { None } else { Some(norm("norm_out")?) },
    })
  }

  /// The block from `b.x` into `b.y`, or in place with no norm after it; `b.x` is scratch.
  fn run(&self, c: &Config, b: &mut Buffers, t: usize, pos: &[f32]) {
    let (d, f) = (c.d, c.d_ff);
    let Buffers { x, y, h, qk, yr } = b;
    let (y, h) = (&mut y[..t * d], &mut h[..t * f]);
    let norm = |x: &[f32], w: &Channels, y: &mut [f32]| match c.rms {
      Some(eps) => rms_norm(x, &w.0, y, eps),
      None => layer_norm(x, n(w), y, None),
    };
    let ffn =
      |x: &mut [f32], y: &[f32], h: &mut [f32], qk: &mut [f32], [up, down]: &[Linear; 2]| {
        if c.gated {
          let gu = &mut qk[..t * 2 * f];
          gemm(y, up, gu, t, Epilogue::Bias);
          for (h, gu) in h.chunks_exact_mut(f).zip(gu.chunks_exact(2 * f)) {
            let (u, g) = gu.split_at(f);
            h.iter_mut().zip(u).zip(g).for_each(|((h, u), g)| *h = silu(*g) * u);
          }
        } else {
          gemm(y, up, h, t, Epilogue::Silu);
        }
        gemm(h, down, x, t, Epilogue::Residual(0.5));
      };

    norm(x, &self.norm_ff1, y);
    ffn(x, y, h, qk, &self.ff1);

    match &self.mhsa {
      Mhsa::Rotary { qk: w, v: wv } => {
        let (qk, yr) = (&mut qk[..t * 2 * d], &mut yr[..t * d]);
        layer_norm(x, n(&self.norm_attn), y, Some((pos, yr, c.head_dim())));
        gemm(yr, w, qk, t, Epilogue::Bias);
        let v = &mut h[..t * d];
        gemm(y, wv, v, t, Epilogue::Bias);
        attention(qk, 2 * d, v, d, y, t, c.heads);
      }
      Mhsa::Relative { qkv, pos: wp, uv } => {
        let (qkv_out, p) = (&mut qk[..t * 3 * d], &mut yr[..pos_rows(t) * d]);
        layer_norm(x, n(&self.norm_attn), y, None);
        gemm(y, qkv, qkv_out, t, Epilogue::Bias);
        gemm(pos, wp, p, pos_rows(t), Epilogue::Bias);
        relative_attention(qkv_out, p, n(uv), y, t, c.heads);
      }
      Mhsa::Normed { qkv, norms } => {
        let qkv_out = &mut qk[..t * 3 * d];
        norm(x, &self.norm_attn, y);
        gemm(y, qkv, qkv_out, t, Epilogue::Bias);
        let eps = c.rms.unwrap_or(0.0);
        head_norm(qkv_out, [3 * d, 0, c.heads], &norms.0, eps, Some(pos));
        head_norm(qkv_out, [3 * d, d, c.heads], &norms.1, eps, Some(pos));
        attention(qkv_out, 3 * d, &qkv_out[2 * d..], 3 * d, y, t, c.heads);
      }
    }

    gemm(y, &self.out, x, t, Epilogue::Residual(1.0));

    let pw1 = &mut qk[..t * 2 * d];
    norm(x, &self.norm_conv, y);
    gemm(y, &self.pw1, pw1, t, Epilogue::Bias);
    conv_glu(pw1, n(&self.dw), n(&self.conv_norm), c.conv_norm == ConvNorm::LayerNorm, y);
    gemm(y, &self.pw2, x, t, Epilogue::Residual(1.0));

    norm(x, &self.norm_ff2, y);
    ffn(x, y, h, qk, &self.ff2);

    // The block output is norm_out(x), not the residual stream.
    if let Some(out) = &self.norm_out {
      layer_norm(x, n(out), y, None);
    }
  }
}

/// The subsampling runs in chunks of this many encoder frames, so conv2's and conv3's outputs (4×
/// the blocks' activations) never exist whole.
const CHUNK: usize = 64;

/// A 3×3 conv's taps `[9][ch]` (time tap, then frequency tap) and biases.
type Taps = (Vec<f32>, Vec<f32>);

/// The 8× subsampling of `src/conformer.rs` on the CPU (Parakeet, Cohere).
pub struct Subsampling {
  ch: usize,
  mels: usize,
  conv0: Taps,
  conv2: Taps,
  conv3: Linear,
  conv5: Taps,
  conv6: Linear,
  out: Linear,
  /// Cohere's: SiLU, and conv3's outputs past their valid rows are zero, as the others'.
  cohere: bool,
}

impl Subsampling {
  pub fn load(g: &Gguf, [ch, mels, d]: [usize; 3], cohere: bool) -> Result<Self> {
    let f32s = |name: String, dims: &[usize]| g.tensor(&name, dims)?.to_f32();
    // Weights from [ch][time tap][frequency tap] to [tap][ch].
    let conv = |i: usize| {
      let p = format!("enc.pre_encode.conv.{i}");
      let w = f32s(format!("{p}.weight"), &[3, 3, 1, ch])?;
      let w = (0..9 * ch).map(|e| w[e % ch * 9 + e / ch]).collect();
      Ok::<_, crate::Error>((w, f32s(format!("{p}.bias"), &[ch])?))
    };
    let linear = |name: &str, dims: &[usize]| {
      let bias = f32s(format!("{name}.bias"), &dims[dims.len() - 1..])?;
      Linear::new(&[g.tensor(&format!("{name}.weight"), dims)?], bias)
    };
    Ok(Self {
      ch,
      mels,
      conv0: conv(0)?,
      conv2: conv(2)?,
      conv3: linear("enc.pre_encode.conv.3", &[1, 1, ch, ch])?,
      conv5: conv(5)?,
      conv6: linear("enc.pre_encode.conv.6", &[1, 1, ch, ch])?,
      out: linear("enc.pre_encode.out", &[ch * half(half(half(mels))), d])?,
      cohere,
    })
  }

  /// The subsampling of `mel` `[mel frames][mels]` into `t` frames `[t][d]`. With `valid` less
  /// than the mel frames, the frames past it are padding, masked as the GPU masks them.
  pub fn run(&self, mel: &[f32], valid: usize, t: usize) -> Vec<f32> {
    let (ch, mels) = (self.ch, self.mels);
    let t2 = half(half(if self.cohere { valid } else { mel.len() / mels }));
    let (f2, f) = (half(half(mels)), half(half(half(mels))));
    let act = if self.cohere { Epilogue::Silu } else { Epilogue::Relu };
    // A chunk of conv2's output rows from 2·t0 − 1 on, then conv3's.
    let mut a = vec![0.0; (2 * CHUNK + 1) * f2 * ch];
    let mut b = vec![0.0; a.len()];
    let mut h = vec![0.0; t * f * ch];
    for t0 in (0..t).step_by(CHUNK) {
      let n = CHUNK.min(t - t0);
      let rows = 2 * n + 1;
      let (a, b) = (&mut a[..rows * f2 * ch], &mut b[..rows * f2 * ch]);
      self.first(mel, valid, a, t0);
      gemm(a, &self.conv3, b, rows * f2, act);
      depthwise(b, &self.conv5, [t2, f2, ch], &mut h[t0 * f * ch..][..n * f * ch], t0);
    }

    let mut y = vec![0.0; h.len()];
    gemm(&h, &self.conv6, &mut y, t * f, act);
    // [t][f][ch] to [t][ch · f].
    for (h, y) in h.chunks_exact_mut(f * ch).zip(y.chunks_exact(f * ch)) {
      for (e, h) in h.iter_mut().enumerate() {
        *h = y[e % f * ch + e / f];
      }
    }

    let mut x = vec![0.0; t * self.out.n];
    gemm(&h, &self.out, &mut x, t, Epilogue::Bias);
    x
  }

  /// conv0 + ReLU (or SiLU) over the valid mel frames, then conv2, into `y`: its output rows from
  /// 2·`t0` − 1 on `[rows][mels / 4][ch]`, those from ⌈valid / 4⌉ on zero, as if masked. conv0's
  /// rows are computed per output row and never stored whole.
  fn first(&self, mel: &[f32], valid: usize, y: &mut [f32], t0: usize) {
    let (ch, mels) = (self.ch, self.mels);
    let (t1, f1) = (half(valid), half(mels));
    let f2 = half(f1);
    let ((w0, b0), (w2, b2)) = (&self.conv0, &self.conv2);
    par_each(
      y.chunks_exact_mut(f2 * ch).enumerate(),
      || vec![0.0; 3 * f1 * ch],
      |c0, (k, y)| {
        // Output row 2·t0 + k − 1 reads conv0's rows 4·t0 + 2·k − 3.., zero outside 0..t1.
        for (i, row) in c0.chunks_exact_mut(f1 * ch).enumerate() {
          let r = (4 * t0 + 2 * k + i).wrapping_sub(3);
          if r >= t1 {
            row.fill(0.0);
            continue;
          }

          for (c, px) in row.chunks_exact_mut(ch).enumerate() {
            px.copy_from_slice(b0);
            for (tap, w) in w0.chunks_exact(ch).enumerate() {
              let (tm, fm) = ((2 * r + tap / 3).wrapping_sub(1), (2 * c + tap % 3).wrapping_sub(1));
              let x = if tm < valid && fm < mels { mel[tm * mels + fm] } else { 0.0 };
              px.iter_mut().zip(w).for_each(|(p, w)| *p += w * x);
            }

            match self.cohere {
              true => px.iter_mut().for_each(|p| *p = silu(*p)),
              false => px.iter_mut().for_each(|p| *p = p.max(0.0)),
            }
          }
        }

        let masked = 2 * t0 + k > half(t1);
        for (fo, y) in y.chunks_exact_mut(ch).enumerate() {
          if masked {
            y.fill(0.0);
            continue;
          }

          y.copy_from_slice(b2);
          for (tap, w) in w2.chunks_exact(ch).enumerate() {
            let Some(c) = (2 * fo + tap % 3).checked_sub(1).filter(|&c| c < f1) else { continue };
            let x = &c0[(tap / 3 * f1 + c) * ch..][..ch];
            y.iter_mut().zip(w).zip(x).for_each(|((y, w), x)| *y += w * x);
          }
        }
      },
    );
  }
}

/// Depthwise 3×3 conv, stride 2, padding 1, + bias over the image `[t][f][ch]` into the output
/// rows t0.. that `y` `[rows][⌈f/2⌉][ch]` holds; `x` holds the image's rows from 2·t0 − 1 on.
fn depthwise(x: &[f32], (w, b): &Taps, image: [usize; 3], y: &mut [f32], t0: usize) {
  let [t, f, ch] = image;
  par_each(
    y.chunks_exact_mut(half(f) * ch).enumerate(),
    || (),
    |_, (k, y)| {
      for (fo, y) in y.chunks_exact_mut(ch).enumerate() {
        y.copy_from_slice(b);
        for (tap, w) in w.chunks_exact(ch).enumerate() {
          // Input row 2·(t0 + k) − 1 + tap / 3 is row 2·k + tap / 3 of `x`.
          let (ti, fi) = (2 * (t0 + k) + tap / 3, 2 * fo + tap % 3);
          if ti < 1 || ti > t || fi < 1 || fi > f {
            continue;
          }

          let x = &x[((2 * k + tap / 3) * f + fi - 1) * ch..][..ch];
          y.iter_mut().zip(w).zip(x).for_each(|((y, w), x)| *y += w * x);
        }
      }
    },
  );
}
