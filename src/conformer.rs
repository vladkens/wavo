// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Conformer blocks on the GPU, shared by the families: `x += ½·ffn(LN x)`, `x += mhsa(LN x)`,
//! `x += conv(LN x)`, `x += ½·ffn(LN x)`, `x = LN x`. The conv module is pointwise1, GLU,
//! depthwise conv, a norm (LayerNorm, or BatchNorm folded into a per-channel affine at load), SiLU
//! and pointwise2. The attention is rotary (GigaAM), with relative positions (Parakeet), or rotary
//! after an RMS norm of each head of q and k (Cohere, whose norms are RMS norms, its FFNs SwiGLU,
//! and which has no norm after a block). Also NeMo's 8× subsampling of a mel image (Parakeet,
//! Cohere).

use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{
  AttentionArgs, Buffer, Channels, ConvGluArgs, ConvNorm, DepthwiseArgs, Epilogue, Gpu, Linear,
  Pass, RmsNormArgs, half, pos_rows,
};

#[derive(Clone, Copy)]
pub enum Attention {
  /// Rotary embedding on q and k.
  Rotary,
  /// Transformer-XL relative positions with learned biases u and v, no layer biases.
  Relative,
  /// An RMS norm of each head of q and k, then rotary embedding of GPT-NeoX's pairs; no q, k and
  /// v biases (Cohere).
  Normed,
}

#[derive(Clone, Copy)]
pub struct Config {
  pub layers: usize,
  pub d: usize,
  pub heads: usize,
  pub d_ff: usize,
  /// Depthwise conv kernel: odd, centred.
  pub kernel: usize,
  pub conv_norm: ConvNorm,
  pub attention: Attention,
  /// Linear and conv layers have biases.
  pub bias: bool,
  /// RMS norms with this eps in place of LayerNorms, and none after each block (Cohere).
  pub rms: Option<f32>,
  /// SwiGLU FFNs, `down(SiLU(gate(x)) · up(x))` (Cohere), in place of `linear2(SiLU(linear1(x)))`.
  pub gated: bool,
}

impl Config {
  /// Reads `stt.<arch>.encoder.*`; the family picks the attention and whether layers have biases.
  pub fn load(g: &Gguf, arch: &str, attention: Attention, bias: bool) -> Result<Self> {
    let key = |name: &str| format!("stt.{arch}.encoder.{name}");
    let u = |name: &str| g.get::<u32>(&key(name)).map(|v| v as usize);
    let conv_norm = match g.get::<&str>(&key("conv_norm_type"))? {
      "layer_norm" => ConvNorm::LayerNorm,
      "batch_norm" => ConvNorm::Affine,
      other => bail!("unsupported conv_norm_type {other:?}"),
    };
    let cfg = Self {
      layers: u("n_layers")?,
      d: u("d_model")?,
      heads: u("n_heads")?,
      d_ff: u("d_ff")?,
      kernel: u("conv_kernel")?,
      conv_norm,
      attention,
      bias,
      rms: None,
      gated: false,
    };
    cfg.check()?;
    Ok(cfg)
  }

  /// Fails on shapes the kernels don't take.
  pub fn check(&self) -> Result<()> {
    if self.heads == 0 || self.d == 0 {
      bail!("unsupported attention shape: d_model {}, {} heads", self.d, self.heads);
    }
    let (d, heads, hd) = (self.d, self.heads, self.head_dim());
    // LayerNorms, the conv module's too, keep a row of up to 1024 channels in shared memory.
    let layer_norm = self.rms.is_none() || self.conv_norm == ConvNorm::LayerNorm;
    if !d.is_multiple_of(heads) || !hd.is_multiple_of(2) || layer_norm && d > 1024 {
      bail!("unsupported attention shape: d_model {d}, {heads} heads");
    }
    if self.kernel.is_multiple_of(2) {
      bail!("conv kernel {}: only odd kernels are supported", self.kernel);
    }
    Ok(())
  }

  pub fn head_dim(&self) -> usize {
    self.d / self.heads
  }
}

/// Activations of the blocks. A family allocates them for its longest input so far and may use
/// them for its subsampling too.
pub struct Buffers {
  /// The blocks' input `[t][d]`.
  pub x: Buffer,
  pub y: Buffer,
  /// FFN hidden `[t][d_ff]`; also v for rotary attention.
  pub h: Buffer,
  /// Attention projections, `[t][q | k]` (rotary), `[t][q + u | k | v | q + v]` (relative) or
  /// `[t][q | k | v]` (normed); also the pointwise1 output `[t][2·d]` and a gated FFN's `[t][up |
  /// gate]`.
  pub qk: Buffer,
  /// Attention scores: `Gpu::scores_len` floats.
  pub s: Buffer,
  /// Rotary: the normalized rows rotated `[t][d]`. Relative: the projected positions
  /// `[pos_rows(t) + 64][d]`.
  pub yr: Buffer,
  /// Rotary and normed: per frame head_dim / 2 cosines, then as many sines. Relative: the
  /// sinusoidal position table `[pos_rows(t)][d]` (row r is position t + 15 − r).
  pub pos: Buffer,
}

pub struct Conformer {
  pub cfg: Config,
  blocks: Vec<Block>,
}

impl Conformer {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    // Repacking and uploading dominate load time, so blocks load in parallel.
    let c = &cfg;
    let blocks = crate::transformer::parallel(c.layers, |i| Block::load(gpu, g, c, i))?;
    gpu.prepare_gemms();
    Ok(Self { cfg, blocks })
  }

  /// Records the blocks over `t` frames of `b.x`; returns the buffer that holds their output.
  pub fn record<'b>(&self, p: &mut Pass, b: &'b Buffers, t: usize) -> &'b Buffer {
    let (mut x, mut y) = (&b.x, &b.y);
    p.layers(&self.blocks, |p, k| {
      k.record(p, &self.cfg, b, x, y, t);
      // A block with a norm after it leaves its output in y.
      if k.norm_out.is_some() {
        std::mem::swap(&mut x, &mut y);
      }
      x
    });
    x
  }
}

/// The linear layer `{name}.weight` with ggml `dims`, several names stacked along the output, with
/// their `{name}.bias` when `bias`.
pub fn linear(gpu: &Gpu, g: &Gguf, names: &[String], dims: &[usize], bias: bool) -> Result<Linear> {
  let w = names.iter().map(|p| g.tensor(&format!("{p}.weight"), dims));
  let mut b = Vec::new();
  for p in names.iter().filter(|_| bias) {
    b.extend(g.tensor(&format!("{p}.bias"), &dims[dims.len() - 1..])?.to_f32()?);
  }
  gpu.linear(&w.collect::<Result<Vec<_>>>()?, &b)
}

/// BatchNorm `{prefix}.weight`, `.bias`, `.running_mean` and `.running_var` over `d` channels
/// (eps 1e-5) as a per-channel `x·scale + shift`, as `fuse_batch_norm` in transcribe.cpp's
/// `src/arch/parakeet/model.cpp`.
pub fn batch_norm(g: &Gguf, prefix: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>)> {
  let bn = |name: &str| g.tensor(&format!("{prefix}.{name}"), &[d])?.to_f32();
  let (w, b) = (bn("weight")?, bn("bias")?);
  let (mean, var) = (bn("running_mean")?, bn("running_var")?);
  let scale: Vec<f32> = w.iter().zip(&var).map(|(w, v)| w / (v + 1e-5).sqrt()).collect();
  let shift = b.iter().zip(&mean).zip(&scale).map(|((b, m), s)| b - m * s).collect();
  Ok((scale, shift))
}

/// The sinusoidal table of relative positions `first`, `first − 1`, … for `rows` rows of `d`,
/// in f32 as transcribe.cpp's `src/arch/parakeet/model.cpp` computes it: [2k] = sin(pos·d_k),
/// [2k + 1] = cos(pos·d_k).
pub fn rel_positions(d: usize, first: i64, rows: usize) -> Vec<f32> {
  let div: Vec<f32> =
    (0..d / 2).map(|k| ((2 * k) as f32 * (-10000f32.ln() / d as f32)).exp()).collect();
  (0..rows)
    .flat_map(|r| {
      let pos = (first - r as i64) as f32;
      div.iter().flat_map(move |dk| [(pos * dk).sin(), (pos * dk).cos()])
    })
    .collect()
}

/// The FFNs are `[linear1, linear2]`, or gated `[up | gate, down]`.
struct Block {
  norm_ff1: Channels,
  ff1: [Linear; 2],
  norm_attn: Channels,
  mhsa: Mhsa,
  out: Linear,
  norm_conv: Channels,
  pw1: Linear,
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
  /// `[q | k | v]` with biases `[pos_bias_u | 0 | 0]` and q again with `pos_bias_v`, and
  /// `linear_pos`.
  Relative { qkv: Linear, pos: Linear },
  /// `[q | k | v]`, and the norms of q's and k's heads `[q_norm | k_norm]`.
  Normed { qkv: Linear, norms: Buffer },
}

impl Block {
  fn load(gpu: &Gpu, g: &Gguf, c: &Config, i: usize) -> Result<Self> {
    let (d, f) = (c.d, c.d_ff);
    let p = |name: &str| format!("enc.blocks.{i}.{name}");
    let linear = |names: &[&str], dims: &[usize]| {
      linear(gpu, g, &names.iter().map(|n| p(n)).collect::<Vec<_>>(), dims, c.bias)
    };
    let f32s = |name: &str, dims: &[usize]| g.tensor(&p(name), dims)?.to_f32();
    // An RMS norm's bias is unused: zeros.
    let norm = |n: &str| {
      let b = if c.rms.is_some() { vec![0.0; d] } else { f32s(&format!("{n}.bias"), &[d])? };
      gpu.channels(&f32s(&format!("{n}.weight"), &[d])?, &b)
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
    let mhsa = match c.attention {
      Attention::Rotary => Mhsa::Rotary {
        qk: linear(&["attn.linear_q", "attn.linear_k"], &[d, d])?,
        v: linear(&["attn.linear_v"], &[d, d])?,
      },
      Attention::Relative => {
        let w = ["q", "k", "v"].map(|n| g.tensor(&p(&format!("attn.linear_{n}.weight")), &[d, d]));
        let uv = |n: &str| f32s(&format!("attn.pos_bias_{n}"), &[c.head_dim(), c.heads]);
        let (u, v) = (uv("u")?, uv("v")?);
        // The kernel reads q twice: with u for the keys, and with v for the positions. Each is a
        // fresh q·W, so both carry q's own bias; k and v are written once.
        let bias = if c.bias {
          let b = |n: &str| f32s(&format!("attn.linear_{n}.bias"), &[d]);
          let add =
            |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| *a + *b).collect::<Vec<_>>();
          let (bq, bk, bv) = (b("q")?, b("k")?, b("v")?);
          [add(&u, &bq), bk, bv, add(&v, &bq)].concat()
        } else {
          [u, vec![0.0; 2 * d], v].concat()
        };
        Mhsa::Relative {
          qkv: gpu.linear(&w.into_iter().collect::<Result<Vec<_>>>()?, &bias)?,
          pos: self::linear(gpu, g, &[p("attn.linear_pos")], &[d, d], false)?,
        }
      }
      Attention::Normed => {
        let names = ["q", "k", "v"].map(|n| p(&format!("attn.linear_{n}")));
        let norm = |n: &str| f32s(&format!("attn.{n}_norm.weight"), &[c.head_dim()]);
        Mhsa::Normed {
          qkv: self::linear(gpu, g, &names, &[d, d], false)?,
          norms: gpu.upload(&[norm("q")?, norm("k")?].concat())?,
        }
      }
    };
    let conv_norm = match c.conv_norm {
      ConvNorm::LayerNorm => norm("conv.ln")?,
      ConvNorm::Affine => {
        let (scale, shift) = batch_norm(g, &p("conv.bn"), d)?;
        gpu.channels(&scale, &shift)?
      }
    };
    let dw_b = if c.bias { f32s("conv.depthwise.bias", &[d])? } else { vec![0.0; d] };
    let dw = gpu.channels(&f32s("conv.depthwise.weight", &[c.kernel, 1, d])?, &dw_b)?;
    Ok(Self {
      norm_ff1: norm("norm_ff1")?,
      ff1: ffn("ff1")?,
      norm_attn: norm("norm_attn")?,
      mhsa,
      out: linear(&["attn.linear_out"], &[d, d])?,
      norm_conv: norm("norm_conv")?,
      pw1: pw("conv.pointwise1", 2 * d)?,
      dw,
      conv_norm,
      pw2: pw("conv.pointwise2", d)?,
      norm_ff2: norm("norm_ff2")?,
      ff2: ffn("ff2")?,
      norm_out: if c.rms.is_some() { None } else { Some(norm("norm_out")?) },
    })
  }

  /// Records the block from `x` into `y`, or in place with no norm after it; `x` is scratch.
  fn record(&self, p: &mut Pass, c: &Config, b: &Buffers, x: &Buffer, y: &Buffer, t: usize) {
    let (d, hd) = (c.d, c.head_dim());
    let norm = |p: &mut Pass, n: &Channels| match c.rms {
      Some(eps) => p.rms_norm(x, n, y, None, RmsNormArgs { rows: t, cols: d, eps }),
      None => p.layer_norm(x, n, y, t, d, None),
    };
    let ffn = |p: &mut Pass, [up, down]: &[Linear; 2]| match c.gated {
      true => {
        p.gemm(y, up, &b.qk, t, Epilogue::Bias);
        p.swiglu_rows(&b.qk, &b.h, t, c.d_ff);
        p.gemm(&b.h, down, x, t, Epilogue::Residual(0.5));
      }
      false => {
        p.gemm(y, up, &b.h, t, Epilogue::Silu);
        p.gemm(&b.h, down, x, t, Epilogue::Residual(0.5));
      }
    };
    norm(p, &self.norm_ff1);
    ffn(p, &self.ff1);

    match &self.mhsa {
      Mhsa::Rotary { qk, v } => {
        p.layer_norm(x, &self.norm_attn, y, t, d, Some((&b.pos, &b.yr, hd)));
        p.gemm(&b.yr, qk, &b.qk, t, Epilogue::Bias);
        p.gemm(y, v, &b.h, t, Epilogue::Bias);
        p.attention(
          &b.qk,
          Pass::attention_split(&b.h),
          &b.s,
          y,
          AttentionArgs { t, heads: c.heads, head_dim: hd },
        );
      }
      Mhsa::Relative { qkv, pos } => {
        p.layer_norm(x, &self.norm_attn, y, t, d, None);
        p.gemm(y, qkv, &b.qk, t, Epilogue::Bias);
        p.gemm(&b.pos, pos, &b.yr, pos_rows(t), Epilogue::Bias);
        p.attention(
          &b.qk,
          Pass::attention_relative(&b.yr),
          &b.s,
          y,
          AttentionArgs { t, heads: c.heads, head_dim: hd },
        );
      }
      Mhsa::Normed { qkv, norms } => {
        norm(p, &self.norm_attn);
        p.gemm(y, qkv, &b.qk, t, Epilogue::Bias);
        let eps = c.rms.unwrap_or(0.0);
        let rope = Some((&b.pos, 0));
        p.qk_norm(&b.qk, norms, t, [3 * d, c.heads, c.heads, hd], eps, rope);
        p.attention(
          &b.qk,
          Pass::attention_packed(),
          &b.s,
          y,
          AttentionArgs { t, heads: c.heads, head_dim: hd },
        );
      }
    }
    p.gemm(y, &self.out, x, t, Epilogue::Residual(1.0));

    norm(p, &self.norm_conv);
    p.gemm(y, &self.pw1, &b.qk, t, Epilogue::Bias);
    p.conv_glu(
      &b.qk,
      &self.dw,
      &self.conv_norm,
      y,
      ConvGluArgs { kernel: c.kernel, norm: c.conv_norm, t, ch: d },
    );
    p.gemm(y, &self.pw2, x, t, Epilogue::Residual(1.0));

    norm(p, &self.norm_ff2);
    ffn(p, &self.ff2);

    // The block output is norm_out(x), not the residual stream.
    if let Some(n) = &self.norm_out {
      p.layer_norm(x, n, y, t, d, None);
    }
  }
}

/// Subsampling convs run in this many chunks of output rows, so their outputs (4× the blocks'
/// activations) never exist whole.
const CHUNKS: usize = 8;

/// Whose subsampling it is: Parakeet's or Cohere's.
#[derive(Clone, Copy, PartialEq)]
pub enum SubsamplingKind {
  /// ReLU, and conv3's outputs past the valid rows are the padded ones.
  Parakeet,
  /// SiLU, and conv3's outputs past their valid rows are zero, as the others'.
  Cohere,
}

impl SubsamplingKind {
  fn cohere(self) -> bool {
    matches!(self, Self::Cohere)
  }
}

/// NeMo's 8× subsampling of a mel image `[t][mels]` by 3×3 stride-2 convs: conv0 + act, depthwise
/// conv2, pointwise conv3 + act, depthwise conv5, pointwise conv6 + act, flattened to `[t][channel
/// · mels / 8 + freq]` and projected to d. The activation is ReLU (Parakeet) or SiLU (Cohere).
pub struct Subsampling {
  /// Channels.
  pub ch: usize,
  mels: usize,
  conv0: Channels,
  conv2: Channels,
  conv3: Linear,
  conv5: Channels,
  conv6: Linear,
  out: Linear,
  kind: SubsamplingKind,
}

impl Subsampling {
  pub fn load(
    gpu: &Gpu,
    g: &Gguf,
    [ch, mels, d]: [usize; 3],
    kind: SubsamplingKind,
  ) -> Result<Self> {
    let f32s = |name: String, dims: &[usize]| g.tensor(&name, dims)?.to_f32();
    // Weights from [ch][time tap][frequency tap] to [tap][ch].
    let conv = |i: usize| {
      let p = format!("enc.pre_encode.conv.{i}");
      let w = f32s(format!("{p}.weight"), &[3, 3, 1, ch])?;
      let w: Vec<f32> = (0..9 * ch).map(|e| w[e % ch * 9 + e / ch]).collect();
      gpu.channels(&w, &f32s(format!("{p}.bias"), &[ch])?)
    };
    let linear = |name: &str, dims: &[usize]| linear(gpu, g, &[name.into()], dims, true);
    Ok(Self {
      ch,
      mels,
      conv0: conv(0)?,
      conv2: conv(2)?,
      conv3: linear("enc.pre_encode.conv.3", &[1, 1, ch, ch])?,
      conv5: conv(5)?,
      conv6: linear("enc.pre_encode.conv.6", &[1, 1, ch, ch])?,
      out: linear("enc.pre_encode.out", &[ch * half(half(half(mels))), d])?,
      kind,
    })
  }

  /// The floats `record` needs in `Buffers::yr` and `qk` (a chunk of the first two outputs, the
  /// third output) and in `h` (the third output) for up to `frames` output frames.
  pub fn lens(&self, frames: usize) -> [usize; 2] {
    let chunk = (2 * frames / CHUNKS + 1) * half(half(self.mels)) * self.ch;
    [chunk, frames * half(half(half(self.mels))) * self.ch]
  }

  /// Records the subsampling of `mel` `[mel frames][mels]` into `t` frames of `b.x`, through
  /// `b.yr`, `b.qk` and `b.h`. `frames` are the mel frames and the valid ones of them: the frames
  /// past those are padding, and each conv's output past its valid length is zero, as
  /// transcribe.cpp's masking has it; with Parakeet's but conv3's.
  pub fn record(&self, p: &mut Pass, b: &Buffers, mel: &Buffer, frames: [usize; 2], t: usize) {
    let (ch, mels, [mel_frames, valid]) = (self.ch, self.mels, frames);
    // The first conv's output past its valid rows is zero, as is the second's: the fused kernel
    // sees the valid mel frames only (the frame past them is zero) and zeroes conv2's rows past
    // its own. conv5 sees conv3's output of those rows (or zeros, Cohere), then zero padding.
    let cohere = self.kind.cohere();
    let t2 = half(half(if cohere { valid } else { mel_frames }));
    let (f2, f) = (half(half(mels)), half(half(half(mels))));
    let act = if cohere { Epilogue::Silu } else { Epilogue::Relu };
    // Always CHUNKS chunks, some maybe empty, so the dispatches match the cached bind groups.
    let c = t.div_ceil(CHUNKS);
    for t0 in (0..CHUNKS).map(|i| i * c) {
      let n = c.min(t.saturating_sub(t0));
      let rows = if n == 0 { 0 } else { 2 * n + 1 };
      let first = Some((&self.conv0, cohere));
      p.depthwise(
        mel,
        first,
        &self.conv2,
        &b.yr,
        DepthwiseArgs { image: [valid, mels, ch], t0, rows },
      );
      p.gemm(&b.yr, &self.conv3, &b.qk, rows * f2, act);
      p.depthwise(
        &b.qk,
        None,
        &self.conv5,
        &b.h,
        DepthwiseArgs { image: [t2, f2, ch], t0, rows: n },
      );
    }
    p.gemm(&b.h, &self.conv6, &b.qk, t * f, act);
    p.flatten(&b.qk, (&b.h, 0), t, f, ch);
    p.gemm(&b.h, &self.out, &b.x, t, Epilogue::Bias);
  }
}
