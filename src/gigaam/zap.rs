// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM's Zapformer encoder (GigaAM-v4, GigaAM-Multilingual-v2), offline full context on the
//! CPU, as `ai-sage/GigaAM-v4`'s `modeling_gigaam.py` runs it: a Conv2d frontend (three 3×3
//! convs, the last two with stride 2, and a causal ConvNeXt block), then stacks of layers at
//! their own frame rate (consecutive frames concatenated), each stack between an orthogonal
//! projection and its transpose with a weighted bypass, a final RMS norm, and for the
//! multilingual model the language's FiLM after every n-th layer and a late-fusion MLP.
//!
//! Activations are `[frames][channels]`; the frontend's are `[time][freq][channels]`.

use std::sync::{Mutex, PoisonError};

use crate::cpu::gemm::{Linear, gemm};
use crate::cpu::{ops, par_each};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{self, Epilogue, half};

/// The layers' activation: SiLU (GigaAM-v4) or Swish (Multilingual-v2).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
  Silu,
  /// SwishR: `silu(0.6832·x − 0.3160) − 0.01290·x + 0.1332`.
  SwishR,
  /// SwishL (the ConvNeXt block): `silu(0.6395·x − 2.0870) − 0.02101·x + 0.2303`.
  SwishL,
}

impl Act {
  fn apply(self, x: f32) -> f32 {
    match self {
      Act::Silu => ops::silu(x),
      Act::SwishR => ops::swish_r(x),
      Act::SwishL => ops::swish_l(x),
    }
  }

  /// The GEMM epilogue that applies it.
  fn epilogue(self) -> Epilogue {
    match self {
      Act::Silu => Epilogue::Silu,
      Act::SwishR => Epilogue::SwishR,
      Act::SwishL => Epilogue::SwishL,
    }
  }

  /// `zap.wgsl`'s code for it.
  fn code(self) -> u32 {
    match self {
      Act::Silu => 0,
      Act::SwishR => 1,
      Act::SwishL => 2,
    }
  }

  /// The ConvNeXt block's: SwishL where the layers have SwishR.
  fn convnext(self) -> Act {
    if self == Act::Silu { Act::Silu } else { Act::SwishL }
  }
}

/// One stack's shape.
#[derive(Clone, Debug)]
pub struct Stage {
  pub layers: usize,
  pub dim: usize,
  pub heads: usize,
  pub qdim: usize,
  pub vdim: usize,
  pub ff: usize,
  /// Depthwise conv kernel; 0: the layers have no conv module and no second feed-forward.
  pub kernel: usize,
  /// Frames concatenated into one at this stack's rate.
  pub ds: usize,
  pub input_scale: f32,
  /// The bypass weights: the projected input's, then each layer's.
  pub residual: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Config {
  pub d: usize,
  pub mels: usize,
  /// Frontend channels of the three convs.
  pub channels: [usize; 3],
  pub stages: Vec<Stage>,
  pub act: Act,
  pub out_scale: f32,
  pub out_eps: f32,
  pub rope_base: f64,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("stt.gigaam.encoder.type", &["zapformer"])?;
    g.check("stt.gigaam.encoder.causal_frontend", &[true])?;
    let key = |k: &str| format!("stt.gigaam.encoder.{k}");
    let arr = |k: &str| -> Result<Vec<usize>> {
      Ok(g.array::<u32>(&key(k))?.into_iter().map(|v| v as usize).collect())
    };
    // GigaAM-v4's files from transcribe.cpp's proposed converter have no key: SiLU.
    let act = match g.optional::<&str>(&key("activation"))?.unwrap_or("silu") {
      "silu" => Act::Silu,
      "swish" => Act::SwishR,
      other => {
        bail!("stt.gigaam.encoder.activation is {other:?}, only silu and swish are supported")
      }
    };
    let ch = arr("frontend_channels")?;
    let (layers, dims, heads, qd, vd) = (
      arr("stage_layers")?,
      arr("stage_dims")?,
      arr("stage_heads")?,
      arr("stage_qdim")?,
      arr("stage_vdim")?,
    );
    let (ff, kernel, ds) =
      (arr("stage_ff_mult")?, arr("stage_conv_kernel")?, arr("stage_downsampling")?);
    let scales = g.array::<f32>(&key("stage_input_scales"))?;
    let n = layers.len();
    if ch.len() != 3
      || [&dims, &heads, &qd, &vd, &ff, &kernel, &ds].iter().any(|v| v.len() != n)
      || scales.len() != n
    {
      bail!("zapformer: stage arrays of different lengths");
    }
    let d = g.get::<u32>(&key("d_model"))? as usize;
    let mut stages = Vec::new();
    for s in 0..n {
      let residual = g.array::<f32>(&key(&format!("stage_{s}.residual_scales")))?;
      if residual.len() != layers[s] + 1
        || kernel[s] % 2 == 0 && kernel[s] != 0
        || qd[s] % 2 != 0
        || qd[s] != vd[s]
      {
        bail!("zapformer: stage {s} has an unsupported shape");
      }
      stages.push(Stage {
        layers: layers[s],
        dim: dims[s],
        heads: heads[s],
        qdim: qd[s],
        vdim: vd[s],
        ff: ff[s] * dims[s],
        kernel: kernel[s],
        ds: ds[s],
        input_scale: scales[s],
        residual,
      });
    }
    Ok(Self {
      d,
      mels: g.get::<u32>("stt.frontend.num_mels")? as usize,
      channels: [ch[0], ch[1], ch[2]],
      stages,
      act,
      out_scale: g.get::<f32>(&key("out_norm.scale"))?,
      out_eps: g.get::<f32>(&key("out_norm.eps"))?,
      rope_base: g.get::<f32>(&key("rope_base"))? as f64,
    })
  }

  /// Mel bands after the two stride-2 convs: (f − 3) / 2 + 1 twice.
  pub fn freq_out(&self) -> usize {
    ((self.mels - 3) / 2 + 1 - 3) / 2 + 1
  }
}

/// The interleaved rotary table of a stack: per position `qdim / 2` cosines, then as many sines,
/// `θ_i = pos / base^(2i / qdim)` in f32 as `RoPETable` builds it.
pub fn rope(frames: usize, qdim: usize, base: f64) -> Vec<f32> {
  let inv: Vec<f32> =
    (0..qdim / 2).map(|i| (1.0 / base.powf(2.0 * i as f64 / qdim as f64)) as f32).collect();
  (0..frames)
    .flat_map(|t| {
      let a: Vec<f32> = inv.iter().map(|f| t as f32 * f).collect();
      let cos = a.iter().map(|a| a.cos());
      cos.chain(a.iter().map(|a| a.sin())).collect::<Vec<_>>()
    })
    .collect()
}

/// FiLM per layer: its global index, `1 + γ` and `β`.
type Film = Vec<(usize, Vec<f32>, Vec<f32>)>;

/// The language conditioning of one language: per FiLM layer (global index) `(1 + γ, β)`, and the
/// bias of the late fusion's first layer with the embedding's part folded in. The fusion's layers
/// are `lang.fusion.0` (the frames' part of its input) and `lang.fusion.1`.
pub struct Language {
  pub film: Film,
  pub hidden: usize,
  pub bias: Vec<f32>,
}

impl Language {
  /// `code` `None` is the model's `auto` slot (0); a code is slot `1 + its index`.
  pub fn load(g: &Gguf, layer_dims: &[usize], code: Option<&str>) -> Result<Option<Self>> {
    let Some(codes) =
      g.optional_array::<&str>("stt.gigaam.language.codes").ok().filter(|c| !c.is_empty())
    else {
      return Ok(None);
    };
    let e = g.get::<u32>("stt.gigaam.language.embedding_dim")? as usize;
    let slot = match code {
      None => 0,
      Some(c) => {
        1 + codes.iter().position(|x| *x == c).ok_or_else(|| crate::Error::Language(c.into()))?
      }
    };
    let slots = g.dims("lang.embed.weight")?[1];
    if slot >= slots {
      bail!("language slot {slot} of {slots}");
    }
    let table = g.tensor("lang.embed.weight", &[e, slots])?.to_f32()?;
    let emb = &table[slot * e..][..e];
    let mut film = Vec::new();
    for l in g.array::<u32>("stt.gigaam.language.film_layers")? {
      let l = l as usize;
      let w = layer_dims[l];
      let wt = g.tensor(&format!("lang.film.{l}.weight"), &[e, 2 * w])?.to_f32()?;
      let b = g.tensor(&format!("lang.film.{l}.bias"), &[2 * w])?.to_f32()?;
      let gb: Vec<f32> =
        (0..2 * w).map(|o| b[o] + crate::cpu::dot(&wt[o * e..][..e], emb)).collect();
      film.push((l, gb[..w].iter().map(|g| 1.0 + g).collect(), gb[w..].to_vec()));
    }
    let hidden = g.dims("lang.fusion.0.bias")?[0];
    let we = g.tensor("lang.fusion.0.emb.weight", &[e, hidden])?.to_f32()?;
    let b0 = g.tensor("lang.fusion.0.bias", &[hidden])?.to_f32()?;
    let bias = (0..hidden).map(|o| b0[o] + crate::cpu::dot(&we[o * e..][..e], emb)).collect();
    Ok(Some(Self { film, hidden, bias }))
  }
}

fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + ops::exp(-x))
}

/// RMS norm of each row (eps 1e-6) times `w`, as `RMSNormTorch`.
fn rms_norm(x: &[f32], w: &[f32], y: &mut [f32]) {
  let d = w.len();
  for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / d as f32;
    let r = 1.0 / (ms + 1e-6).sqrt();
    for ((y, x), w) in y.iter_mut().zip(x).zip(w) {
      *y = x * r * w;
    }
  }
}

/// Columns of a 3×3 conv over `x` `[t][f][ch]` with stride `s` in both axes, `pt` zero frames
/// before and `pb` after in time and `pf` bands on both sides: rows `[t'][f']` of
/// `ch · 9`, column `c · 9 + 3a + b` (a PyTorch Conv2d weight `[out][ch][3][3]` flattened).
fn im2col2d(
  x: &[f32],
  [t, f, ch]: [usize; 3],
  s: usize,
  [pt, pb, pf]: [usize; 3],
) -> (Vec<f32>, usize, usize) {
  let to = (t + pt + pb - 3) / s + 1;
  let fo = (f + 2 * pf - 3) / s + 1;
  let mut col = vec![0.0; to * fo * ch * 9];
  let width = ch * 9;
  par_each(
    col.chunks_mut(fo * width).enumerate(),
    || (),
    |_, (i, rows)| {
      for (j, row) in rows.chunks_exact_mut(width).enumerate() {
        for a in 0..3 {
          let ti = s * i + a;
          if ti < pt || ti - pt >= t {
            continue;
          }
          for b in 0..3 {
            let fi = s * j + b;
            if fi < pf || fi - pf >= f {
              continue;
            }
            let src = &x[((ti - pt) * f + fi - pf) * ch..][..ch];
            for (c, v) in src.iter().enumerate() {
              row[c * 9 + 3 * a + b] = *v;
            }
          }
        }
      }
    },
  );
  (col, to, fo)
}

fn linear(g: &Gguf, name: &str, k: usize, n: usize, bias: bool) -> Result<Linear> {
  let w = g.tensor(&format!("{name}.weight"), &[k, n])?;
  let b = if bias { g.tensor(&format!("{name}.bias"), &[n])?.to_f32()? } else { Vec::new() };
  Linear::new(&[w], b)
}

/// A 2D conv weight `[out][ch][3][3]` (ggml dims `[3, 3, ch, out]`) as a linear layer over
/// `im2col2d`'s columns.
fn conv2d(g: &Gguf, name: &str, ch: usize, out: usize) -> Result<Linear> {
  let w = g.tensor(&format!("{name}.weight"), &[3, 3, ch, out])?;
  let bias = g.tensor(&format!("{name}.bias"), &[out])?.to_f32()?;
  Linear::new(&[w], bias)
}

fn vector(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
  g.tensor(name, &[n])?.to_f32()
}

struct Front {
  conv: [Linear; 3],
  /// ConvNeXt depthwise taps `[ch][3][3]` and bias.
  dw: (Vec<f32>, Vec<f32>),
  pw1: Linear,
  pw2: Linear,
  out: Linear,
}

struct Conv {
  inp: Linear,
  /// Depthwise taps `[kernel][dim]` and bias.
  taps: Vec<f32>,
  bias: Vec<f32>,
  mean: Vec<f32>,
  out: Linear,
}

struct Layer {
  ff1: [Linear; 2],
  in_norm: Vec<f32>,
  qk: Linear,
  vg: Linear,
  out: Linear,
  conv: Option<Conv>,
  ff2: Option<[Linear; 2]>,
  norm: Vec<f32>,
}

struct Stack {
  proj: Linear,
  proj_out: Linear,
  layers: Vec<Layer>,
}

pub struct Encoder {
  pub cfg: Config,
  front: Front,
  stacks: Vec<Stack>,
  /// FiLM per layer, and the late fusion.
  lang: Option<(Film, [Linear; 2])>,
  /// The RNN-T joint's encoder projection.
  head: Linear,
}

impl Layer {
  fn load(g: &Gguf, p: &str, st: &Stage) -> Result<Self> {
    let (e, f) = (st.dim, st.ff);
    let (hq, hv) = (st.heads * st.qdim, st.heads * st.vdim);
    let ff = |n: &str| -> Result<[Linear; 2]> {
      Ok([
        linear(g, &format!("{p}.{n}.in"), e, f, true)?,
        linear(g, &format!("{p}.{n}.out"), f, e, true)?,
      ])
    };
    let conv = if st.kernel > 0 {
      let w = g.tensor(&format!("{p}.conv.dw.weight"), &[st.kernel, 1, e])?.to_f32()?;
      let k = st.kernel;
      let taps =
        (0..k).flat_map(|i| w.iter().skip(i).step_by(k).copied().collect::<Vec<_>>()).collect();
      Some(Conv {
        inp: linear(g, &format!("{p}.conv_in"), e, 2 * e, true)?,
        taps,
        bias: vector(g, &format!("{p}.conv.dw.bias"), e)?,
        mean: vector(g, &format!("{p}.conv.weighted_mean.weight"), e)?,
        out: linear(g, &format!("{p}.conv_out"), e, e, true)?,
      })
    } else {
      None
    };
    Ok(Self {
      ff1: ff("ff1")?,
      in_norm: vector(g, &format!("{p}.attn.in_norm.weight"), e)?,
      qk: linear(g, &format!("{p}.attn.qk_in"), e, 2 * hq, true)?,
      vg: linear(g, &format!("{p}.attn.vg_in"), e, 3 * hv, true)?,
      out: linear(g, &format!("{p}.attn.out"), hv, e, true)?,
      ff2: if st.kernel > 0 { Some(ff("ff2")?) } else { None },
      conv,
      norm: vector(g, &format!("{p}.out_norm.weight"), e)?,
    })
  }

  /// The layer over `x` `[t][e]` in place.
  fn run(&self, st: &Stage, act: Act, x: &mut Vec<f32>, t: usize, table: &[f32]) {
    let e = st.dim;
    let res = x.clone();
    // x += ff1(x)
    let mut h = vec![0.0; t * st.ff];
    gemm(x, &self.ff1[0], &mut h, t, act.epilogue());
    gemm(&h, &self.ff1[1], x, t, Epilogue::Residual(1.0));

    // Attention: q and k from the normalized layer input, v and the gates from x.
    let (hq, hv) = (st.heads * st.qdim, st.heads * st.vdim);
    let mut n = vec![0.0; t * e];
    rms_norm(&res, &self.in_norm, &mut n);
    let mut qk = vec![0.0; t * 2 * hq];
    gemm(&n, &self.qk, &mut qk, t, Epilogue::Bias);
    let half = st.qdim / 2;
    for (row, tab) in qk.chunks_exact_mut(2 * hq).zip(table.chunks_exact(st.qdim)) {
      let (cos, sin) = tab.split_at(half);
      for head in row.chunks_exact_mut(st.qdim) {
        for i in 0..half {
          let (a, b) = (head[2 * i], head[2 * i + 1]);
          head[2 * i] = a * cos[i] - b * sin[i];
          head[2 * i + 1] = a * sin[i] + b * cos[i];
        }
      }
    }
    let mut vg = vec![0.0; t * 3 * hv];
    gemm(x, &self.vg, &mut vg, t, Epilogue::Bias);
    for row in vg.chunks_exact_mut(3 * hv) {
      let (v, rest) = row.split_at_mut(hv);
      for (v, g) in v.iter_mut().zip(&rest[..hv]) {
        *v *= sigmoid(*g);
      }
    }
    let mut o = vec![0.0; t * hv];
    ops::attention(&qk, 2 * hq, &vg, 3 * hv, &mut o, t, st.heads);
    for (row, g) in o.chunks_exact_mut(hv).zip(vg.chunks_exact(3 * hv)) {
      row.iter_mut().zip(&g[2 * hv..]).for_each(|(o, g)| *o *= sigmoid(*g));
    }
    gemm(&o, &self.out, x, t, Epilogue::Residual(1.0));

    if let Some(c) = &self.conv {
      let mut ag = vec![0.0; t * 2 * e];
      gemm(x, &c.inp, &mut ag, t, Epilogue::Bias);
      // The global branch: the mean over frames, weighted per channel.
      let mut mean = vec![0.0; e];
      for row in ag.chunks_exact(2 * e) {
        mean.iter_mut().zip(&row[..e]).for_each(|(m, v)| *m += v);
      }
      mean.iter_mut().zip(&c.mean).for_each(|(m, w)| *m = *m / t as f32 * w);
      let k = st.kernel;
      let ctx = (k - 1) / 2;
      let mut z = vec![0.0; t * e];
      for (i, z) in z.chunks_exact_mut(e).enumerate() {
        z.copy_from_slice(&c.bias);
        for tap in 0..k {
          let j = i + tap;
          if j < ctx || j - ctx >= t {
            continue;
          }
          let src = &ag[(j - ctx) * 2 * e..][..e];
          for ((z, w), v) in z.iter_mut().zip(&c.taps[tap * e..][..e]).zip(src) {
            *z += w * v;
          }
        }
        let gate = &ag[i * 2 * e + e..][..e];
        for ((z, m), g) in z.iter_mut().zip(&mean).zip(gate) {
          *z = act.apply((*z + m) * sigmoid(*g));
        }
      }
      gemm(&z, &c.out, x, t, Epilogue::Residual(1.0));
    }
    if let Some(ff2) = &self.ff2 {
      gemm(x, &ff2[0], &mut h, t, act.epilogue());
      gemm(&h, &ff2[1], x, t, Epilogue::Residual(1.0));
    }
    for (x, r) in x.iter_mut().zip(&res) {
      *x = r + 0.25 * (*x - r);
    }
    let mut y = vec![0.0; t * e];
    rms_norm(x, &self.norm, &mut y);
    *x = y;
  }
}

impl Encoder {
  pub fn new(
    g: &Gguf,
    cfg: Config,
    language: Option<&str>,
    head: (&str, &[usize]),
  ) -> Result<Self> {
    let [c1, c2, c3] = cfg.channels;
    let fo = cfg.freq_out();
    let dw = (
      g.tensor("enc.frontend.convnext.conv.dw.weight", &[3, 3, 1, c3])?.to_f32()?,
      vector(g, "enc.frontend.convnext.conv.dw.bias", c3)?,
    );
    let pw = |n: &str, k: usize, o: usize| {
      let w = g.tensor(&format!("enc.frontend.convnext.conv.{n}.weight"), &[1, 1, k, o])?;
      Linear::new(&[w], vector(g, &format!("enc.frontend.convnext.conv.{n}.bias"), o)?)
    };
    let front = Front {
      conv: [
        conv2d(g, "enc.frontend.conv.0", 1, c1)?,
        conv2d(g, "enc.frontend.conv.1", c1, c2)?,
        conv2d(g, "enc.frontend.conv.2", c2, c3)?,
      ],
      dw,
      pw1: pw("pw1", c3, 3 * c3)?,
      pw2: pw("pw2", 3 * c3, c3)?,
      out: linear(g, "enc.frontend.out", c3 * fo, cfg.d, true)?,
    };
    let mut stacks = Vec::new();
    let mut layer_dims = Vec::new();
    for (s, st) in cfg.stages.iter().enumerate() {
      let p = format!("enc.stages.{s}");
      let wide = st.ds * cfg.d;
      let layers = (0..st.layers)
        .map(|l| Layer::load(g, &format!("{p}.layers.{l}"), st))
        .collect::<Result<Vec<_>>>()?;
      layer_dims.extend(std::iter::repeat_n(st.dim, st.layers));
      stacks.push(Stack {
        proj: linear(g, &format!("{p}.proj"), wide, st.dim, false)?,
        proj_out: linear(g, &format!("{p}.proj_out"), st.dim, wide, false)?,
        layers,
      });
    }
    let lang = match Language::load(g, &layer_dims, language)? {
      Some(l) => {
        let first = Linear::new(&[g.tensor("lang.fusion.0.weight", &[cfg.d, l.hidden])?], l.bias)?;
        Some((l.film, [first, linear(g, "lang.fusion.1", l.hidden, cfg.d, true)?]))
      }
      None => None,
    };
    let head = linear(g, head.0, head.1[0], head.1[1], true)?;
    Ok(Self { cfg, front, stacks, lang, head })
  }

  /// Encodes `mel` `[mel frames][mels]` and returns the joint's encoder projection
  /// `[frames][joint]`.
  pub fn run(&self, mel: &[f32]) -> Vec<f32> {
    let c = &self.cfg;
    let (t0, f0) = (mel.len() / c.mels, c.mels);
    let [c1, c2, c3] = c.channels;
    let fr = &self.front;
    let act = c.act;
    let (col, t1, f1) = im2col2d(mel, [t0, f0, 1], 1, [2, 0, 1]);
    let mut x = vec![0.0; t1 * f1 * c1];
    gemm(&col, &fr.conv[0], &mut x, t1 * f1, act.epilogue());
    let (col, t2, f2) = im2col2d(&x, [t1, f1, c1], 2, [1, 1, 0]);
    let mut x = vec![0.0; t2 * f2 * c2];
    gemm(&col, &fr.conv[1], &mut x, t2 * f2, act.epilogue());
    let (col, t, f) = im2col2d(&x, [t2, f2, c2], 2, [1, 1, 0]);
    let mut x = vec![0.0; t * f * c3];
    gemm(&col, &fr.conv[2], &mut x, t * f, act.epilogue());

    // ConvNeXt: causal depthwise 3×3 (2 frames before, 1 band each side), pointwise ×3, back.
    let mut y = vec![0.0; t * f * c3];
    for i in 0..t {
      for j in 0..f {
        let out = &mut y[(i * f + j) * c3..][..c3];
        out.copy_from_slice(&fr.dw.1);
        for a in 0..3 {
          let ti = i + a;
          if ti < 2 {
            continue;
          }
          for b in 0..3 {
            let fi = j + b;
            if fi < 1 || fi > f {
              continue;
            }
            let src = &x[((ti - 2) * f + fi - 1) * c3..][..c3];
            for (ch, (o, v)) in out.iter_mut().zip(src).enumerate() {
              *o += fr.dw.0[ch * 9 + 3 * a + b] * v;
            }
          }
        }
      }
    }
    let mut h = vec![0.0; t * f * 3 * c3];
    gemm(&y, &fr.pw1, &mut h, t * f, act.convnext().epilogue());
    gemm(&h, &fr.pw2, &mut x, t * f, Epilogue::Residual(1.0));
    // [t][f][c] → [t][c][f], as the frontend flattens channels then bands.
    let mut flat = vec![0.0; t * c3 * f];
    for i in 0..t {
      for j in 0..f {
        for ch in 0..c3 {
          flat[(i * c3 + ch) * f + j] = x[(i * f + j) * c3 + ch];
        }
      }
    }
    let ds_max = c.stages.iter().map(|s| s.ds).max().unwrap_or(1);
    let tp = t.next_multiple_of(ds_max);
    let d = c.d;
    let mut x = vec![0.0; tp * d];
    gemm(&flat, &fr.out, &mut x[..t * d], t, Epilogue::Bias);

    let mut global = 0;
    for (st, stack) in c.stages.iter().zip(&self.stacks) {
      if st.ds > 1 {
        x[t * d..].iter_mut().for_each(|v| *v = 0.0);
      }
      // At a stack's rate a frame is ds frames, the last ones zero past the audio.
      let ts = t.div_ceil(st.ds);
      let table = rope(ts, st.qdim, c.rope_base);
      let mut hcur = vec![0.0; ts * st.dim];
      gemm(&x, &stack.proj, &mut hcur, ts, Epilogue::Bias);
      let mut bypass: Vec<f32> = hcur.iter().map(|v| v * st.residual[0]).collect();
      hcur.iter_mut().for_each(|v| *v *= st.input_scale);
      for (i, layer) in stack.layers.iter().enumerate() {
        layer.run(st, act, &mut hcur, ts, &table);
        if let Some(lang) = &self.lang
          && let Some((_, gamma, beta)) = lang.0.iter().find(|f| f.0 == global)
        {
          for row in hcur.chunks_exact_mut(st.dim) {
            for ((v, g), b) in row.iter_mut().zip(gamma).zip(beta) {
              *v = *v * g + b;
            }
          }
        }
        let w = st.residual[i + 1];
        bypass.iter_mut().zip(&hcur).for_each(|(b, v)| *b += w * v);
        global += 1;
      }
      gemm(&bypass, &stack.proj_out, &mut x, ts, Epilogue::Residual(1.0));
    }
    x.truncate(t * d);
    for row in x.chunks_exact_mut(d) {
      let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
      let r = c.out_scale / (ms + c.out_eps * c.out_eps).sqrt();
      row.iter_mut().for_each(|v| *v *= r);
    }
    if let Some(lang) = &self.lang {
      let [f0l, f1l] = &lang.1;
      let mut h = vec![0.0; t * f0l.n];
      gemm(&x, f0l, &mut h, t, Epilogue::Relu);
      gemm(&h, f1l, &mut x, t, Epilogue::Residual(1.0));
    }
    let mut out = vec![0.0; t * self.head.n];
    gemm(&x, &self.head, &mut out, t, Epilogue::Bias);
    out
  }
}

/// The ConvNeXt depthwise taps `[ch][3][3]` of the frontend and per-channel weights on the GPU.
struct GpuFront {
  conv: [gpu::Linear; 3],
  dw: gpu::Channels,
  pw1: gpu::Linear,
  pw2: gpu::Linear,
  out: gpu::Linear,
}

struct GpuLayer {
  ff1: [gpu::Linear; 2],
  in_norm: gpu::Channels,
  qk: gpu::Linear,
  vg: gpu::Linear,
  out: gpu::Linear,
  /// conv_in, the depthwise taps `[kernel][dim]` and bias, the weighted mean's weights, conv_out.
  conv: Option<(gpu::Linear, gpu::Channels, gpu::Channels, gpu::Linear)>,
  ff2: Option<[gpu::Linear; 2]>,
  /// The output norm's weight with the language's FiLM folded in: `(w·(1 + γ), β)`.
  norm: gpu::Channels,
}

struct GpuStack {
  proj: gpu::Linear,
  proj_out: gpu::Linear,
  layers: Vec<GpuLayer>,
}

/// The encoder on the GPU: the same steps as `Encoder`, all in one compute pass over an arena.
pub struct Gpu {
  cfg: Config,
  front: GpuFront,
  stacks: Vec<GpuStack>,
  out_norm: gpu::Channels,
  fusion: Option<[gpu::Linear; 2]>,
  head: gpu::Linear,
  outputs: usize,
  arena: Mutex<Option<Arena>>,
}

/// Activations for up to `frames` encoder frames, and the bind groups recorded over them.
struct Arena {
  frames: usize,
  mel: gpu::Buffer,
  /// Frontend columns and hidden rows, the feed-forward hidden, the late fusion's hidden.
  big: gpu::Buffer,
  /// The frontend's activations.
  fa: gpu::Buffer,
  fb: gpu::Buffer,
  /// The frames `[tp][d]` between the stacks.
  x: gpu::Buffer,
  /// A stack's bypass, a layer's input (and output), its working copy, the normalized input.
  byp: gpu::Buffer,
  l: gpu::Buffer,
  y: gpu::Buffer,
  n: gpu::Buffer,
  qk: gpu::Buffer,
  vg: gpu::Buffer,
  v: gpu::Buffer,
  o: gpu::Buffer,
  og: gpu::Buffer,
  ag: gpu::Buffer,
  mean: gpu::Buffer,
  z: gpu::Buffer,
  s: gpu::Buffer,
  /// Per stack the rotary table.
  pos: Vec<gpu::Buffer>,
  out: gpu::Buffer,
  read: gpu::Buffer,
  groups: gpu::Groups,
}

impl Gpu {
  pub fn new(
    gpu: &gpu::Gpu,
    g: &Gguf,
    cfg: Config,
    language: Option<&str>,
    head: (&str, &[usize]),
  ) -> Result<Self> {
    let [c1, c2, c3] = cfg.channels;
    let fo = cfg.freq_out();
    let lin = |name: &str, dims: &[usize], bias: bool| {
      crate::conformer::linear(gpu, g, &[name.into()], dims, bias)
    };
    let conv = |name: &str, ch: usize, out: usize| {
      let w = g.tensor(&format!("{name}.weight"), &[3, 3, ch, out])?;
      gpu.conv(w, &vector(g, &format!("{name}.bias"), out)?)
    };
    let front = GpuFront {
      conv: [
        conv("enc.frontend.conv.0", 1, c1)?,
        conv("enc.frontend.conv.1", c1, c2)?,
        conv("enc.frontend.conv.2", c2, c3)?,
      ],
      dw: gpu.channels(
        &g.tensor("enc.frontend.convnext.conv.dw.weight", &[3, 3, 1, c3])?.to_f32()?,
        &vector(g, "enc.frontend.convnext.conv.dw.bias", c3)?,
      )?,
      pw1: lin("enc.frontend.convnext.conv.pw1", &[1, 1, c3, 3 * c3], true)?,
      pw2: lin("enc.frontend.convnext.conv.pw2", &[1, 1, 3 * c3, c3], true)?,
      out: lin("enc.frontend.out", &[c3 * fo, cfg.d], true)?,
    };
    let layer_dims: Vec<usize> =
      cfg.stages.iter().flat_map(|s| std::iter::repeat_n(s.dim, s.layers)).collect();
    let lang = Language::load(g, &layer_dims, language)?;
    let mut stacks = Vec::new();
    let mut global = 0;
    for (s, st) in cfg.stages.iter().enumerate() {
      let (e, f) = (st.dim, st.ff);
      let (hq, hv) = (st.heads * st.qdim, st.heads * st.vdim);
      let mut layers = Vec::new();
      for l in 0..st.layers {
        let p = format!("enc.stages.{s}.layers.{l}");
        let pl = |n: &str, k: usize, o: usize| lin(&format!("{p}.{n}"), &[k, o], true);
        let ff = |n: &str| -> Result<[gpu::Linear; 2]> {
          Ok([pl(&format!("{n}.in"), e, f)?, pl(&format!("{n}.out"), f, e)?])
        };
        let conv = if st.kernel > 0 {
          let k = st.kernel;
          let w = g.tensor(&format!("{p}.conv.dw.weight"), &[k, 1, e])?.to_f32()?;
          let taps: Vec<f32> =
            (0..k).flat_map(|i| (0..e).map(move |c| (i, c))).map(|(i, c)| w[c * k + i]).collect();
          let dw = gpu.channels(&taps, &vector(g, &format!("{p}.conv.dw.bias"), e)?)?;
          let mean = gpu
            .channels(&vector(g, &format!("{p}.conv.weighted_mean.weight"), e)?, &vec![0.0; e])?;
          Some((pl("conv_in", e, 2 * e)?, dw, mean, pl("conv_out", e, e)?))
        } else {
          None
        };
        let mut w = vector(g, &format!("{p}.out_norm.weight"), e)?;
        let mut b = vec![0.0; e];
        if let Some((_, gamma, beta)) =
          lang.as_ref().and_then(|l| l.film.iter().find(|f| f.0 == global))
        {
          w.iter_mut().zip(gamma).for_each(|(w, g)| *w *= g);
          b.copy_from_slice(beta);
        }
        layers.push(GpuLayer {
          ff1: ff("ff1")?,
          in_norm: gpu
            .channels(&vector(g, &format!("{p}.attn.in_norm.weight"), e)?, &vec![0.0; e])?,
          qk: pl("attn.qk_in", e, 2 * hq)?,
          vg: pl("attn.vg_in", e, 3 * hv)?,
          out: pl("attn.out", hv, e)?,
          ff2: if st.kernel > 0 { Some(ff("ff2")?) } else { None },
          conv,
          norm: gpu.channels(&w, &b)?,
        });
        global += 1;
      }
      let wide = st.ds * cfg.d;
      stacks.push(GpuStack {
        proj: lin(&format!("enc.stages.{s}.proj"), &[wide, e], false)?,
        proj_out: lin(&format!("enc.stages.{s}.proj_out"), &[e, wide], false)?,
        layers,
      });
    }
    let fusion = match lang {
      Some(l) => Some([
        gpu.linear(&[g.tensor("lang.fusion.0.weight", &[cfg.d, l.hidden])?], &l.bias)?,
        lin("lang.fusion.1", &[l.hidden, cfg.d], true)?,
      ]),
      None => None,
    };
    let out_norm = gpu.channels(&vec![cfg.out_scale; cfg.d], &vec![0.0; cfg.d])?;
    Ok(Self {
      front,
      stacks,
      out_norm,
      fusion,
      head: lin(head.0, head.1, true)?,
      outputs: head.1[head.1.len() - 1],
      arena: Mutex::new(None),
      cfg,
    })
  }

  /// Encodes `mel` `[mel frames][mels]` and returns the joint's encoder projection
  /// `[frames][joint]`.
  pub fn run(&self, gpu: &gpu::Gpu, mel: &[f32]) -> Result<Vec<f32>> {
    let mel_frames = mel.len() / self.cfg.mels;
    let (frames, width) = (half(half(mel_frames)), self.head.width());
    let mut arena = self.arena.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a) if a.frames >= frames => arena.insert(a),
      old => {
        drop(old);
        arena.insert(self.arena(gpu, frames.next_multiple_of(64))?)
      }
    };
    gpu.write(&a.mel, mel);
    let mut groups = std::mem::take(&mut a.groups);
    let ar = &*a;
    let res =
      gpu.run(&mut groups, &ar.out, &ar.read, frames * width, |p| self.record(p, ar, mel_frames));
    a.groups = groups;
    let out = res?;
    if width == self.outputs {
      return Ok(out);
    }
    Ok(out.chunks_exact(width).flat_map(|row| &row[..self.outputs]).copied().collect())
  }

  fn record(&self, p: &mut gpu::Pass, a: &Arena, mel_frames: usize) {
    let c = &self.cfg;
    let fr = &self.front;
    let [c1, c2, c3] = c.channels;
    let act = c.act.epilogue();
    let [t1, f1] = p.im2col2d(&a.mel, &a.big, [mel_frames, c.mels, 1, 1], 1, [2, 0, 1]);
    p.gemm(&a.big, &fr.conv[0], &a.fa, t1 * f1, act);
    // The first conv's rows are padded to the GEMM's 64 outputs.
    let [t2, f2] = p.im2col2d(&a.fa, &a.big, [t1, f1, c1, fr.conv[0].width()], 2, [1, 1, 0]);
    p.gemm(&a.big, &fr.conv[1], &a.fb, t2 * f2, act);
    let [t, f] = p.im2col2d(&a.fb, &a.big, [t2, f2, c2, fr.conv[1].width()], 2, [1, 1, 0]);
    p.gemm(&a.big, &fr.conv[2], &a.fa, t * f, act);
    p.dw2d(&a.fa, &fr.dw, &a.fb, [t, f, c3]);
    p.gemm(&a.fb, &fr.pw1, &a.big, t * f, c.act.convnext().epilogue());
    p.gemm(&a.big, &fr.pw2, &a.fa, t * f, Epilogue::Residual(1.0));
    p.flatten(&a.fa, &a.fb, t, f, c3);
    let d = c.d;
    p.gemm(&a.fb, &fr.out, &a.x, t, Epilogue::Bias);
    let tp = t.next_multiple_of(c.stages.iter().map(|s| s.ds).max().unwrap_or(1));

    let items: Vec<(usize, usize)> =
      c.stages.iter().enumerate().flat_map(|(s, st)| (0..st.layers).map(move |l| (s, l))).collect();
    p.layers(&items, |p, &(s, l)| {
      let (st, stack) = (&c.stages[s], &self.stacks[s]);
      let e = st.dim;
      let ts = t.div_ceil(st.ds);
      if l == 0 {
        if st.ds > 1 {
          p.zero(&a.x, t * d, (tp - t) * d);
        }
        p.gemm(&a.x, &stack.proj, &a.byp, ts, Epilogue::Bias);
        p.scale2(&a.byp, &a.l, ts * e, st.residual[0], st.input_scale);
      }
      self.layer(p, a, st, &stack.layers[l], &a.pos[s], ts, st.residual[l + 1]);
      if l + 1 == st.layers {
        p.gemm(&a.byp, &stack.proj_out, &a.x, ts, Epilogue::Residual(1.0));
        return &a.x;
      }
      &a.l
    });
    p.rms_norm(&a.x, &self.out_norm, &a.n, None, t, d, c.out_eps * c.out_eps);
    if let Some([f0, f1]) = &self.fusion {
      p.gemm(&a.n, f0, &a.big, t, Epilogue::Relu);
      p.gemm(&a.big, f1, &a.n, t, Epilogue::Residual(1.0));
    }
    p.gemm(&a.n, &self.head, &a.out, t, Epilogue::Bias);
  }

  /// One layer over `ts` frames of `a.l`, in place, adding `alpha` times its output to the bypass.
  #[allow(clippy::too_many_arguments)]
  fn layer(
    &self,
    p: &mut gpu::Pass,
    a: &Arena,
    st: &Stage,
    k: &GpuLayer,
    pos: &gpu::Buffer,
    ts: usize,
    alpha: f32,
  ) {
    let e = st.dim;
    let act = self.cfg.act.epilogue();
    let (hq, hv) = (st.heads * st.qdim, st.heads * st.vdim);
    p.rms_norm(&a.l, &k.in_norm, &a.n, Some(&a.y), ts, e, 1e-6);
    p.gemm(&a.y, &k.ff1[0], &a.big, ts, act);
    p.gemm(&a.big, &k.ff1[1], &a.y, ts, Epilogue::Residual(1.0));

    p.gemm(&a.n, &k.qk, &a.qk, ts, Epilogue::Bias);
    p.rope_pairs(pos, &a.qk, ts, 2 * hq, 2 * st.heads, st.qdim);
    p.gemm(&a.y, &k.vg, &a.vg, ts, Epilogue::Bias);
    p.gate((&a.vg, 0), (&a.vg, hv), &a.v, [3 * hv, 3 * hv, hv], ts, hv);
    p.attention(&a.qk, Some(&a.v), None, &a.s, &a.o, ts, st.heads, st.qdim);
    p.gate((&a.o, 0), (&a.vg, 2 * hv), &a.og, [hv, 3 * hv, hv], ts, hv);
    p.gemm(&a.og, &k.out, &a.y, ts, Epilogue::Residual(1.0));

    if let Some((inp, dw, mean, out)) = &k.conv {
      p.gemm(&a.y, inp, &a.ag, ts, Epilogue::Bias);
      p.col_mean(&a.ag, mean, &a.mean, ts, e, 2 * e);
      p.zap_conv(&a.ag, dw, &a.mean, &a.z, ts, e, st.kernel, self.cfg.act.code());
      p.gemm(&a.z, out, &a.y, ts, Epilogue::Residual(1.0));
    }
    if let Some(ff2) = &k.ff2 {
      p.gemm(&a.y, &ff2[0], &a.big, ts, act);
      p.gemm(&a.big, &ff2[1], &a.y, ts, Epilogue::Residual(1.0));
    }
    p.mix_norm(&a.l, &a.y, &k.norm, &a.byp, alpha, ts, e);
  }

  fn arena(&self, gpu: &gpu::Gpu, frames: usize) -> Result<Arena> {
    let c = &self.cfg;
    let [c1, c2, c3] = c.channels;
    let f = c.freq_out();
    let pad = |n: usize| n.next_multiple_of(32);
    let (t0, t2) = (4 * frames, 2 * frames);
    let (f1, f2) = (c.mels, (c.mels - 3) / 2 + 1);
    let st = &c.stages;
    let max = |g: &dyn Fn(&Stage) -> usize| st.iter().map(g).max().unwrap_or(0);
    let emax = max(&|s| s.dim).max(c.d);
    let (hq, hv) = (max(&|s| s.heads * s.qdim), max(&|s| s.heads * s.vdim));
    let hidden = self.fusion.as_ref().map_or(0, |f| f[0].width());
    let big = [
      t0 * f1 * pad(9),
      t2 * f2 * pad(c1 * 9),
      frames * f * pad(c2 * 9),
      frames * f * 3 * c3,
      frames * max(&|s| s.ff),
      frames * hidden,
    ]
    .into_iter()
    .max()
    .unwrap();
    let w = |l: &gpu::Linear| l.width();
    let front = [
      t0 * f1 * w(&self.front.conv[0]),
      t2 * f2 * w(&self.front.conv[1]),
      frames * f * w(&self.front.conv[2]),
    ]
    .into_iter()
    .max()
    .unwrap();
    let _ = (c1, c2, c3);
    let scores =
      st.iter().map(|s| gpu.scores_len(frames, s.heads, s.qdim, false)).max().unwrap_or(1);
    let width = self.head.width();
    Ok(Arena {
      frames,
      mel: gpu.buffer(t0 * c.mels),
      big: gpu.buffer(big),
      fa: gpu.buffer(front),
      fb: gpu.buffer(front),
      x: gpu.buffer(frames * c.d),
      byp: gpu.buffer(frames * emax),
      l: gpu.buffer(frames * emax),
      y: gpu.buffer(frames * emax),
      n: gpu.buffer(frames * emax),
      qk: gpu.buffer(frames * 2 * hq),
      vg: gpu.buffer(frames * 3 * hv),
      v: gpu.buffer(frames * hv + 4),
      o: gpu.buffer(frames * hv),
      og: gpu.buffer(frames * hv),
      ag: gpu.buffer(frames * 2 * emax),
      mean: gpu.buffer(emax),
      z: gpu.buffer(frames * emax),
      s: gpu.buffer(scores),
      pos: st
        .iter()
        .map(|s| gpu.upload(&rope(frames, s.qdim, c.rope_base)))
        .collect::<Result<_>>()?,
      out: gpu.buffer(frames * width),
      read: gpu.readback(frames * width),
      groups: Vec::new(),
    })
  }
}
