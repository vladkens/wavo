// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The Conformer blocks of `src/conformer.rs` as MIL ops over a fixed window of `t` frames, plus
//! the op helpers the families' subsampling uses. Activations are F16. Padded frames are zeroed
//! before the depthwise conv (`m`, `[t][1]`) and masked out of attention (`keys`, `[1][1][t]`).
//! RMS norms (Cohere) divide each row by its largest magnitude first: Cohere's encoder carries
//! channels of several thousands, whose squares overflow F16.

use super::mil::{Program, Var};
use crate::conformer::{Attention, Config};
use crate::cpu;
use crate::error::Result;
use crate::gguf::{Gguf, Type};
use crate::gpu::ConvNorm;

/// A program being written from a GGUF's tensors.
pub struct Graph<'a> {
  pub p: &'a mut Program,
  pub g: &'a Gguf,
  /// Q8_0 weights as int8 with one scale per output row, else F16.
  pub int8: bool,
  /// SiLU as `x·(½ + ½·tanh(x/2))`, else Core ML's `silu`: faster, off by up to ~0.01.
  pub tanh_silu: bool,
}

fn broadcast(a: &[usize], b: &[usize]) -> Vec<usize> {
  let n = a.len().max(b.len());
  let dim = |s: &[usize], i: usize| if i + s.len() >= n { s[i + s.len() - n] } else { 1 };
  (0..n).map(|i| dim(a, i).max(dim(b, i))).collect()
}

impl Graph<'_> {
  pub fn f32s(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    self.g.tensor(name, dims)?.to_f32()
  }

  /// An F16 constant from the tensor `name` with ggml `dims`, shaped `shape`.
  pub fn constant(&mut self, name: &str, dims: &[usize], shape: &[usize]) -> Result<Var> {
    let v = self.f32s(name, dims)?;
    Ok(self.p.tensor(shape, &v))
  }

  pub fn op(&mut self, ty: &str, inputs: &[(&str, &Var)], shape: Vec<usize>) -> Var {
    let inputs: Vec<(&str, [&Var; 1])> = inputs.iter().map(|&(k, v)| (k, [v])).collect();
    let inputs: Vec<(&str, &[&Var])> = inputs.iter().map(|(k, v)| (*k, &v[..])).collect();
    self.p.op(ty, &inputs, shape)
  }

  pub fn unary(&mut self, ty: &str, x: &Var) -> Var {
    self.op(ty, &[("x", x)], x.shape.clone())
  }

  pub fn binary(&mut self, ty: &str, x: &Var, y: &Var) -> Var {
    self.op(ty, &[("x", x), ("y", y)], broadcast(&x.shape, &y.shape))
  }

  pub fn scale(&mut self, x: &Var, s: f32) -> Var {
    let s = self.p.scalar(s);
    self.binary("mul", x, &s)
  }

  /// SiLU, as `x·(½ + ½·tanh(x/2))` with `tanh_silu`: the Neural Engine's own `silu` is off by up
  /// to ~0.01, which over GigaAM Multilingual-v2's 25 layers changed the text of a third of the
  /// pieces, and over v3's 16 more than a tenth.
  pub fn silu(&mut self, x: &Var) -> Var {
    if !self.tanh_silu {
      return self.unary("silu", x);
    }

    let h = self.scale(x, 0.5);
    let t = self.unary("tanh", &h);
    let t = self.scale(&t, 0.5);
    let half = self.p.scalar(0.5);
    let s = self.binary("add", &t, &half);
    self.binary("mul", x, &s)
  }

  pub fn reshape(&mut self, x: &Var, shape: &[usize]) -> Var {
    let s = self.p.list(&shape.iter().map(|&d| d as i64).collect::<Vec<_>>());
    self.op("reshape", &[("x", x), ("shape", &s)], shape.to_vec())
  }

  pub fn transpose(&mut self, x: &Var, perm: &[usize]) -> Var {
    let p = self.p.list(&perm.iter().map(|&d| d as i64).collect::<Vec<_>>());
    self.op("transpose", &[("x", x), ("perm", &p)], perm.iter().map(|&i| x.shape[i]).collect())
  }

  pub fn slice(&mut self, x: &Var, begin: &[usize], end: &[usize]) -> Var {
    let b = self.p.list(&begin.iter().map(|&d| d as i64).collect::<Vec<_>>());
    let e = self.p.list(&end.iter().map(|&d| d as i64).collect::<Vec<_>>());
    let shape = begin.iter().zip(end).map(|(b, e)| e - b).collect();
    self.op("slice_by_index", &[("x", x), ("begin", &b), ("end", &e)], shape)
  }

  /// `x @ y` (`yᵀ` with `transpose_y`) over the last two axes.
  pub fn matmul(&mut self, x: &Var, y: &Var, transpose_y: bool) -> Var {
    let (tx, ty) = (self.p.boolean(false), self.p.boolean(transpose_y));
    let mut shape = x.shape.clone();
    let n = y.shape.len();
    *shape.last_mut().unwrap() = y.shape[if transpose_y { n - 2 } else { n - 1 }];
    let inputs = [("x", x), ("y", y), ("transpose_x", &tx), ("transpose_y", &ty)];
    self.op("matmul", &inputs, shape)
  }

  /// A 1-D or 2-D conv over `x` `[1][c][..]` with weight `[out][c / groups][k..]`, `stride`
  /// and symmetric `pad` on every spatial axis.
  pub fn conv(
    &mut self,
    x: &Var,
    w: &Var,
    b: Option<&Var>,
    stride: usize,
    pad: usize,
    groups: usize,
  ) -> Var {
    let pads = vec![pad; 2 * (x.shape.len() - 2)];
    self.conv_padded(x, w, b, stride, &pads, groups)
  }

  /// [`conv`](Self::conv) with `pads` before and after each spatial axis in turn.
  pub fn conv_padded(
    &mut self,
    x: &Var,
    w: &Var,
    b: Option<&Var>,
    stride: usize,
    pads: &[usize],
    groups: usize,
  ) -> Var {
    let spatial = x.shape.len() - 2;
    let strides = self.p.list(&vec![stride as i64; spatial]);
    let pad = self.p.list(&pads.iter().map(|&p| p as i64).collect::<Vec<_>>());
    let dilations = self.p.list(&vec![1; spatial]);
    let (pad_type, groups_v) = (self.p.string("custom"), self.p.int(groups as i64));
    let mut shape = vec![1, w.shape[0]];
    for i in 0..spatial {
      shape.push((x.shape[2 + i] + pads[2 * i] + pads[2 * i + 1] - w.shape[2 + i]) / stride + 1);
    }

    let mut inputs = vec![
      ("x", x),
      ("weight", w),
      ("strides", &strides),
      ("pad_type", &pad_type),
      ("pad", &pad),
      ("dilations", &dilations),
      ("groups", &groups_v),
    ];
    inputs.extend(b.map(|b| ("bias", b)));
    self.op("conv", &inputs, shape)
  }

  /// The conv layer `{name}.weight` (ggml `dims`, laid out as `shape`, `[out][in / groups][k..]`)
  /// and `{name}.bias` over `x`, with `(stride, pad, groups)` as [`conv`](Self::conv) takes them.
  pub fn conv_layer(
    &mut self,
    x: &Var,
    name: &str,
    dims: &[usize],
    shape: &[usize],
    (stride, pad, groups): (usize, usize, usize),
  ) -> Result<Var> {
    let w = self.constant(&format!("{name}.weight"), dims, shape)?;
    let b = self.constant(&format!("{name}.bias"), &[shape[0]], &[shape[0]])?;
    Ok(self.conv(x, &w, Some(&b), stride, pad, groups))
  }

  /// The linear layer `{name}.weight` (ggml `dims`, `[.., in, out]`) over the last axis of `x`,
  /// with `{name}.bias` when `bias`. Q8_0 weights become int8 per output row when `int8`. Q4_0,
  /// Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K and the float types are dequantized and stored as F16.
  pub fn linear(&mut self, x: &Var, name: &str, dims: &[usize], bias: bool) -> Result<Var> {
    let n_out = dims[dims.len() - 1];
    let t = self.g.tensor(&format!("{name}.weight"), dims)?;
    let b = if bias { Some(self.f32s(&format!("{name}.bias"), &[n_out])?) } else { None };
    Ok(self.dense(x, &t.to_f32()?, self.int8 && t.ty == Type::Q8_0, n_out, b.as_deref()))
  }

  /// A linear layer of `w` `[n_out][in]` and `bias` over the last axis of `x`: int8 per output
  /// row when `int8`, else F16.
  pub fn dense(
    &mut self,
    x: &Var,
    w: &[f32],
    int8: bool,
    n_out: usize,
    bias: Option<&[f32]>,
  ) -> Var {
    let n_in = w.len() / n_out;
    let w = if int8 { self.p.int8(n_out, n_in, w) } else { self.p.tensor(&[n_out, n_in], w) };
    let b = bias.map(|b| self.p.tensor(&[n_out], b));
    let mut shape = x.shape.clone();
    *shape.last_mut().unwrap() = n_out;
    let mut inputs = vec![("x", x), ("weight", &w)];
    inputs.extend(b.as_ref().map(|b| ("bias", b)));
    self.op("linear", &inputs, shape)
  }

  /// RMS norm over the last axis with `{name}.weight`, as Core ML's `layer_norm` over `[x, −x]`
  /// (mean 0, variance `mean(x²)`), first half: on the Neural Engine `reduce_mean` and `rsqrt` are
  /// too coarse, Cohere nano's Greek in FLEURS then differed from the GPU on 103 of 586 clips
  /// instead of 16. The row is first scaled to a largest magnitude of 4, which keeps the squares
  /// within F16 next to Cohere's channels near 7000 and leaves the result as it is; `layer_norm`'s
  /// epsilon of 1e-5 on that scale stands in for the model's (Cohere's 2.4e-10 is no F16 value).
  pub fn rms_norm(&mut self, x: &Var, name: &str) -> Result<Var> {
    let (n, d) = (x.shape.len(), *x.shape.last().unwrap());
    let gamma = self.constant(&format!("{name}.weight"), &[d], &[d])?;
    let mut row = x.shape.clone();
    row[n - 1] = 1;
    let (axes, keep) = (self.p.list(&[-1]), self.p.boolean(true));
    let a = self.unary("abs", x);
    let s = self.op("reduce_max", &[("x", &a), ("axes", &axes), ("keep_dims", &keep)], row);
    let floor = self.p.scalar(0.01);
    let s = self.binary("add", &s, &floor);
    let four = self.p.scalar(4.0);
    let k = self.binary("real_div", &four, &s);
    let x = self.binary("mul", x, &k);
    let neg = self.scale(&x, -1.0);
    let (axis, interleave) = (self.p.int(n as i64 - 1), self.p.boolean(false));
    let mut both = x.shape.clone();
    both[n - 1] = 2 * d;
    let both = self.p.op(
      "concat",
      &[("values", &[&x, &neg]), ("axis", &[&axis]), ("interleave", &[&interleave])],
      both,
    );
    let eps = self.p.scalar(1e-5);
    let inputs = [("x", &both), ("axes", &axes), ("epsilon", &eps)];
    let y = self.op("layer_norm", &inputs, both.shape.clone());
    let y = self.slice(&y, &vec![0; n], &x.shape);
    Ok(self.binary("mul", &y, &gamma))
  }

  /// The block norm `name`: RMS with `c.rms`, else LayerNorm.
  fn norm(&mut self, c: &Config, x: &Var, name: &str) -> Result<Var> {
    match c.rms {
      Some(_) => self.rms_norm(x, name),
      None => self.layer_norm(x, name),
    }
  }

  /// LayerNorm (eps 1e-5) over the last axis with `{name}.weight` and `{name}.bias`.
  pub fn layer_norm(&mut self, x: &Var, name: &str) -> Result<Var> {
    let d = *x.shape.last().unwrap();
    let gamma = self.constant(&format!("{name}.weight"), &[d], &[d])?;
    let beta = self.constant(&format!("{name}.bias"), &[d], &[d])?;
    let (axes, eps) = (self.p.list(&[-1]), self.p.scalar(1e-5));
    let inputs = [("x", x), ("axes", &axes), ("gamma", &gamma), ("beta", &beta), ("epsilon", &eps)];
    Ok(self.op("layer_norm", &inputs, x.shape.clone()))
  }
}

/// The blocks over `x` `[t][d]`, with `m` `[t][1]` 1 on valid frames and `keys` `[1][1][t]` the
/// additive key mask. Rotary and normed attention take the rotary base `theta`.
pub fn blocks(
  gr: &mut Graph,
  c: &Config,
  theta: Option<f64>,
  x: Var,
  m: &Var,
  keys: &Var,
) -> Result<Var> {
  let (t, hd) = (x.shape[0], c.head_dim());
  let pos = theta.map(|theta| rotary(gr, t, hd, theta));
  let mut x = x;
  for i in 0..c.layers {
    let b = format!("enc.blocks.{i}.");
    x = feed_forward(gr, c, &b, "ff1", &x)?;
    x = attention(gr, c, &b, &x, keys, pos.as_ref())?;
    x = conv(gr, c, &b, &x, m)?;
    x = feed_forward(gr, c, &b, "ff2", &x)?;
    // The block output is norm_out(x), not the residual stream; Cohere has none.
    if c.rms.is_none() {
      x = gr.layer_norm(&x, &format!("{b}norm_out"))?;
    }
  }

  Ok(x)
}

fn feed_forward(gr: &mut Graph, c: &Config, b: &str, n: &str, x: &Var) -> Result<Var> {
  let y = gr.norm(c, x, &format!("{b}norm_{n}"))?;
  let y = if c.gated {
    // SwiGLU: down(SiLU(gate(y)) · up(y)).
    let up = gr.linear(&y, &format!("{b}{n}.up_proj"), &[c.d, c.d_ff], c.bias)?;
    let gate = gr.linear(&y, &format!("{b}{n}.gate_proj"), &[c.d, c.d_ff], c.bias)?;
    let gate = gr.silu(&gate);
    let y = gr.binary("mul", &gate, &up);
    gr.linear(&y, &format!("{b}{n}.down_proj"), &[c.d_ff, c.d], c.bias)?
  } else {
    let y = gr.linear(&y, &format!("{b}{n}.linear1"), &[c.d, c.d_ff], c.bias)?;
    let y = gr.silu(&y);
    gr.linear(&y, &format!("{b}{n}.linear2"), &[c.d_ff, c.d], c.bias)?
  };
  let y = gr.scale(&y, 0.5);
  Ok(gr.binary("add", x, &y))
}

/// Cosines and sines `[t][1][hd]` of the rotary embedding (NEOX split-half: frequency f for
/// dims f and f + hd / 2), computed in f64 as the GPU path does.
fn rotary(gr: &mut Graph, t: usize, hd: usize, theta: f64) -> [Var; 2] {
  let angle = |p: usize, d: usize| p as f64 * theta.powf(-2.0 * (d % (hd / 2)) as f64 / hd as f64);
  let table = |f: fn(f64) -> f64| -> Vec<f32> {
    (0..t * hd).map(|i| f(angle(i / hd, i % hd)) as f32).collect()
  };
  [gr.p.tensor(&[t, 1, hd], &table(f64::cos)), gr.p.tensor(&[t, 1, hd], &table(f64::sin))]
}

/// `x·cos + rotate_half(x)·sin` over `x` `[t][h][hd]` (NEOX: the second half negated in front).
fn rotate(gr: &mut Graph, x: &Var, [cos, sin]: &[Var; 2]) -> Var {
  let (t, h, hd) = (x.shape[0], x.shape[1], x.shape[2]);
  let lo = gr.slice(x, &[0, 0, 0], &[t, h, hd / 2]);
  let hi = gr.slice(x, &[0, 0, hd / 2], &[t, h, hd]);
  let hi = gr.scale(&hi, -1.0);
  let (axis, interleave) = (gr.p.int(2), gr.p.boolean(false));
  let rot = gr.p.op(
    "concat",
    &[("values", &[&hi, &lo]), ("axis", &[&axis]), ("interleave", &[&interleave])],
    vec![t, h, hd],
  );
  let (xc, rs) = (gr.binary("mul", x, cos), gr.binary("mul", &rot, sin));
  gr.binary("add", &xc, &rs)
}

/// `[heads][t][hd]` from `[t][d]`.
fn heads(gr: &mut Graph, c: &Config, x: &Var) -> Var {
  let x = gr.reshape(x, &[x.shape[0], c.heads, c.head_dim()]);
  gr.transpose(&x, &[1, 0, 2])
}

fn attention(
  gr: &mut Graph,
  c: &Config,
  b: &str,
  x: &Var,
  keys: &Var,
  rope: Option<&[Var; 2]>,
) -> Result<Var> {
  let (t, d, h, hd) = (x.shape[0], c.d, c.heads, c.head_dim());
  let a = |n: &str| format!("{b}attn.{n}");
  let y = gr.norm(c, x, &format!("{b}norm_attn"))?;
  // q, k and v have no biases in normed attention.
  let qkv_bias = c.bias && !matches!(c.attention, Attention::Normed);
  let scores = match (c.attention, rope) {
    (Attention::Rotary, Some(rope)) => {
      // Rotary on the normalized input of q and k: y·cos + rotate_half(y)·sin per head.
      let y3 = gr.reshape(&y, &[t, h, hd]);
      let yr = rotate(gr, &y3, rope);
      let yr = gr.reshape(&yr, &[t, d]);
      let q = gr.linear(&yr, &a("linear_q"), &[d, d], c.bias)?;
      let k = gr.linear(&yr, &a("linear_k"), &[d, d], c.bias)?;
      let (q, k) = (heads(gr, c, &q), heads(gr, c, &k));
      gr.matmul(&q, &k, true)
    }
    (Attention::Normed, Some(rope)) => {
      // Each head of q and k RMS-normed, then rotated.
      let mut qk = Vec::new();
      for n in ["q", "k"] {
        let y = gr.linear(&y, &a(&format!("linear_{n}")), &[d, d], false)?;
        let y = gr.reshape(&y, &[t, h, hd]);
        let y = gr.rms_norm(&y, &a(&format!("{n}_norm")))?;
        let y = rotate(gr, &y, rope);
        qk.push(gr.transpose(&y, &[1, 0, 2]));
      }
      gr.matmul(&qk[0], &qk[1], true)
    }
    // Relative.
    _ => {
      // Transformer-XL: (q + u)·kᵀ + rel_shift((q + v)·pᵀ), p the projected positions
      // t − 1 … 1 − t, constant for the window.
      let q = gr.linear(&y, &a("linear_q"), &[d, d], c.bias)?;
      let q = gr.reshape(&q, &[t, h, hd]);
      let k = gr.linear(&y, &a("linear_k"), &[d, d], c.bias)?;
      let k = heads(gr, c, &k);
      let u = gr.constant(&a("pos_bias_u"), &[hd, h], &[h, hd])?;
      let qu = gr.binary("add", &q, &u);
      let qu = gr.transpose(&qu, &[1, 0, 2]);
      let ac = gr.matmul(&qu, &k, true);
      let v = gr.constant(&a("pos_bias_v"), &[hd, h], &[h, hd])?;
      let qv = gr.binary("add", &q, &v);
      let qv = gr.transpose(&qv, &[1, 0, 2]);
      let p = positions(gr, &a("linear_pos.weight"), t, d, h)?;
      let bd = gr.matmul(&qv, &p, false); // [h][t][2t − 1]
      // NeMo's rel_shift: a zero column in front, viewed as [h][2t][t] without its first row,
      // viewed back; then the first t columns.
      let n = 2 * t - 1;
      let pad = gr.p.list(&[0, 0, 0, 0, 1, 0]);
      let (mode, zero) = (gr.p.string("constant"), gr.p.scalar(0.0));
      let bd = gr.op(
        "pad",
        &[("x", &bd), ("pad", &pad), ("mode", &mode), ("constant_val", &zero)],
        vec![h, t, n + 1],
      );
      let bd = gr.reshape(&bd, &[h, n + 1, t]);
      let bd = gr.slice(&bd, &[0, 1, 0], &[h, n + 1, t]);
      let bd = gr.reshape(&bd, &[h, t, n]);
      let bd = gr.slice(&bd, &[0, 0, 0], &[h, t, t]);
      gr.binary("add", &ac, &bd)
    }
  };
  let v = gr.linear(&y, &a("linear_v"), &[d, d], qkv_bias)?;
  let v = heads(gr, c, &v);
  let s = gr.scale(&scores, 1.0 / (hd as f32).sqrt());
  let s = gr.binary("add", &s, keys);
  let axis = gr.p.int(-1);
  let s = gr.op("softmax", &[("x", &s), ("axis", &axis)], s.shape.clone());
  let o = gr.matmul(&s, &v, false);
  let o = gr.transpose(&o, &[1, 0, 2]);
  let o = gr.reshape(&o, &[t, d]);
  let o = gr.linear(&o, &a("linear_out"), &[d, d], c.bias)?;
  Ok(gr.binary("add", x, &o))
}

/// `linear_pos` of the sinusoidal table for positions t − 1 down to 1 − t, as `[h][hd][2t − 1]`.
fn positions(gr: &mut Graph, name: &str, t: usize, d: usize, h: usize) -> Result<Var> {
  let n = 2 * t - 1;
  let table = crate::conformer::rel_positions(d, t as i64 - 1, n);
  let w = cpu::rows4(gr.f32s(name, &[d, d])?, d);
  let p = cpu::matmul(&w, &table, d); // [n][d], d a multiple of 4
  let hd = d / h;
  let p: Vec<f32> = (0..d * n).map(|i| p[(i % n) * d + i / n]).collect(); // [d = h·hd][n]
  Ok(gr.p.tensor(&[h, hd, n], &p))
}

fn conv(gr: &mut Graph, c: &Config, b: &str, x: &Var, m: &Var) -> Result<Var> {
  let (t, d, k) = (x.shape[0], c.d, c.kernel);
  // Cohere's pointwise convs are stored as linear layers.
  let pw = |out: usize| if c.rms.is_some() { vec![d, out] } else { vec![1, d, out] };
  let y = gr.norm(c, x, &format!("{b}norm_conv"))?;
  let y = gr.linear(&y, &format!("{b}conv.pointwise1"), &pw(2 * d), c.bias)?;
  let (value, gate) = (gr.slice(&y, &[0, 0], &[t, d]), gr.slice(&y, &[0, d], &[t, 2 * d]));
  let gate = gr.unary("sigmoid", &gate);
  let y = gr.binary("mul", &value, &gate);
  let y = gr.binary("mul", &y, m);
  let y = gr.transpose(&y, &[1, 0]);
  let y = gr.reshape(&y, &[1, d, t]);
  let w = gr.f32s(&format!("{b}conv.depthwise.weight"), &[k, 1, d])?; // [d][k]
  let (w, bias) = match c.conv_norm {
    // BatchNorm folded into the depthwise conv, and into its bias when it has one (Cohere).
    ConvNorm::Affine => {
      let (scale, mut shift) = crate::conformer::batch_norm(gr.g, &format!("{b}conv.bn"), d)?;
      if c.bias {
        let bias = gr.f32s(&format!("{b}conv.depthwise.bias"), &[d])?;
        shift.iter_mut().zip(scale.iter().zip(bias)).for_each(|(s, (a, b))| *s += a * b);
      }
      (w.iter().enumerate().map(|(i, w)| w * scale[i / k]).collect(), shift)
    }
    ConvNorm::LayerNorm => {
      (w, if c.bias { gr.f32s(&format!("{b}conv.depthwise.bias"), &[d])? } else { vec![0.0; d] })
    }
  };
  let (w, bias) = (gr.p.tensor(&[d, 1, k], &w), gr.p.tensor(&[d], &bias));
  let y = gr.conv(&y, &w, Some(&bias), 1, k / 2, d);
  let y = gr.reshape(&y, &[d, t]);
  let y = gr.transpose(&y, &[1, 0]);
  let y = match c.conv_norm {
    ConvNorm::LayerNorm => gr.layer_norm(&y, &format!("{b}conv.ln"))?,
    ConvNorm::Affine => y,
  };
  let y = gr.silu(&y);
  let y = gr.linear(&y, &format!("{b}conv.pointwise2"), &pw(d), c.bias)?;
  Ok(gr.binary("add", x, &y))
}
