// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder (subsampling, blocks, the head's linear layer) as a Core ML program over a 15 s
//! window, as `encoder.rs` runs it on the GPU: shorter mel is padded with zeros, and the first
//! conv's padded rows are zeroed, as the GPU path's second conv sees zero padding there.
//!
//! The Zapformer's (v4, Multilingual-v2) as `zap.rs` runs it on the GPU: the frontend's first two
//! convs zeroed past the audio as well, and at each stack's rate a frame mask (`f{rate}`), a key
//! mask (`k{rate}`) and a mean row (`a{rate}`, 1/n on the n frames of audio).

use super::frontend::{HOP, N_FFT};
use super::zap::{self, Act};
use crate::ane::{self, Graph, Program, Var};
use crate::cpu::ops::{SWISH_L, SWISH_R};
use crate::error::Result;
use crate::gguf::{Gguf, Type};
use crate::gpu::half;

/// Mel frames of the window (full frames only), and the rows of the two stride-2 convs' outputs.
const MEL_FRAMES: usize = (ane::WINDOW - N_FFT) / HOP + 1;
const T1: usize = half(MEL_FRAMES);
const T: usize = half(T1);

pub fn build(g: &Gguf, p: &mut Program) -> Result<Vec<Var>> {
  if super::zapformer(g) {
    return build_zap(g, p);
  }

  let cfg = super::config(g)?;
  let (d, mels) = (cfg.conformer.d, cfg.mels);
  let mel = p.input("mel", &[1, mels, MEL_FRAMES]);
  let m1 = p.input("m1", &[1, 1, T1]);
  let m = p.input("m", &[T, 1]);
  let keys = p.input("keys", &[1, 1, T]);
  let mut gr = Graph { p, g, int8: true, tanh_silu: true };
  // Conv1d weights `[kernel, in, out]` in ggml order, `[out][in][kernel]` in memory.
  let conv = |gr: &mut Graph, x: &Var, i: usize, ch: usize| -> Result<Var> {
    let name = format!("enc.pre_encode.conv.{i}");
    let y = gr.conv_layer(x, &name, &[5, ch, d], &[d, ch, 5], (2, 2, 1))?;
    Ok(gr.unary("relu", &y))
  };
  let x = conv(&mut gr, &mel, 0, mels)?;
  let x = gr.binary("mul", &x, &m1);
  let x = conv(&mut gr, &x, 2, d)?; // [1][d][T]
  let x = gr.reshape(&x, &[d, T]);
  let x = gr.transpose(&x, &[1, 0]);
  let x = ane::conformer::blocks(&mut gr, &cfg.conformer, Some(cfg.theta), x, &m, &keys)?;
  gr.p.name_next("enc");
  let (name, dims) = &cfg.head;
  Ok(vec![gr.linear(&x, name, dims, true)?])
}

/// Runs the program on `mel` `[frames][mels]` (at most the window's) and returns the head's
/// outputs `[frames / 4][outputs]`.
pub fn run(model: &ane::Model, mel: &[f32], mels: usize) -> Result<Vec<f32>> {
  let n = mel.len() / mels;
  let n2 = half(half(n));
  // Mel goes in channel-major, `[mels][frames]`, as the conv takes it.
  let mut transposed = vec![0.0; mels * MEL_FRAMES];
  for (f, row) in mel.chunks_exact(mels).enumerate() {
    row.iter().enumerate().for_each(|(c, &v)| transposed[c * MEL_FRAMES + f] = v);
  }

  let (m1, m) = (ane::mask(T1, half(n)), ane::mask(T, n2));
  let keys = ane::key_mask(T, n2);
  let out = model.predict(
    &[
      ("mel", &[1, mels, MEL_FRAMES], &transposed),
      ("m1", &[1, 1, T1], &m1),
      ("m", &[T, 1], &m),
      ("keys", &[1, 1, T], &keys),
    ],
    "enc",
  )?;
  let width = out.len() / T;
  Ok(out[..n2 * width].to_vec())
}

/// The Zapformer's frames over the window: the frontend's, padded to its widest stack's rate.
fn zap_frames(cfg: &zap::Config) -> usize {
  T.next_multiple_of(cfg.ds_max())
}

/// The stacks' rates, each with its own masks, and 1 for the frames between the stacks.
fn rates(cfg: &zap::Config) -> Vec<usize> {
  let mut rates: Vec<usize> = cfg.stages.iter().map(|s| s.ds).chain([1]).collect();
  rates.sort_unstable();
  rates.dedup();
  rates
}

/// A stack rate's inputs: the frame mask `[t][1]`, the key mask `[1][1][t]` and the mean row
/// `[1][t]`.
struct Masks {
  frames: Var,
  keys: Var,
  mean: Var,
}

fn build_zap(g: &Gguf, p: &mut Program) -> Result<Vec<Var>> {
  let cfg = zap::Config::load(g)?;
  let [c1, c2, c3] = cfg.channels;
  let (d, tp, act) = (cfg.d, zap_frames(&cfg), cfg.act);
  let joint = g.get::<u32>("stt.gigaam.joint.hidden")? as usize;
  let mel = p.input("mel", &[1, 1, MEL_FRAMES, cfg.mels]);
  let m0 = p.input("m0", &[1, 1, MEL_FRAMES, 1]);
  let m1 = p.input("m1", &[1, 1, T1, 1]);
  let mut masks = Vec::new();
  for r in rates(&cfg) {
    let t = tp / r;
    let frames = p.input(&format!("f{r}"), &[t, 1]);
    let keys = p.input(&format!("k{r}"), &[1, 1, t]);
    masks.push((r, Masks { frames, keys, mean: p.input(&format!("a{r}"), &[1, t]) }));
  }

  let mask = |r: usize| &masks.iter().find(|m| m.0 == r).unwrap().1;
  // F16 weights where they fit the ~1 GiB the M2's Neural Engine takes (v4's): on v4 int8 per
  // row changed the text of 7% of an hour's pieces against the GPU, F16 of 1.5%.
  let mut gr = Graph { p, g, int8: 2 * params(&cfg) > 1 << 30, tanh_silu: true };

  // The frontend over `[1][channels][time][bands]`: 3×3 convs (pads before and after in time,
  // then in bands), a causal ConvNeXt block, then each frame's channels and bands to the width.
  let conv = |gr: &mut Graph, x: &Var, i: usize, [ch, out]: [usize; 2], stride, pads: &[usize]| {
    let name = format!("enc.frontend.conv.{i}");
    let w = gr.constant(&format!("{name}.weight"), &[3, 3, ch, out], &[out, ch, 3, 3])?;
    let b = gr.constant(&format!("{name}.bias"), &[out], &[out])?;
    let y = gr.conv_padded(x, &w, Some(&b), stride, pads, 1);
    Result::Ok(activation(gr, act, &y))
  };
  let x = conv(&mut gr, &mel, 0, [1, c1], 1, &[2, 0, 1, 1])?;
  let x = gr.binary("mul", &x, &m0);
  let x = conv(&mut gr, &x, 1, [c1, c2], 2, &[1, 1, 0, 0])?;
  let x = gr.binary("mul", &x, &m1);
  let x = conv(&mut gr, &x, 2, [c2, c3], 2, &[1, 1, 0, 0])?;
  let n = "enc.frontend.convnext.conv";
  let w = gr.constant(&format!("{n}.dw.weight"), &[3, 3, 1, c3], &[c3, 1, 3, 3])?;
  let b = gr.constant(&format!("{n}.dw.bias"), &[c3], &[c3])?;
  let y = gr.conv_padded(&x, &w, Some(&b), 1, &[2, 0, 1, 1], c3);
  let pw1 = format!("{n}.pw1");
  let y = gr.conv_layer(&y, &pw1, &[1, 1, c3, 3 * c3], &[3 * c3, c3, 1, 1], (1, 0, 1))?;
  let y = activation(&mut gr, act.convnext(), &y);
  let pw2 = format!("{n}.pw2");
  let y = gr.conv_layer(&y, &pw2, &[1, 1, 3 * c3, c3], &[c3, 3 * c3, 1, 1], (1, 0, 1))?;
  let x = gr.binary("add", &x, &y);
  let f = x.shape[3];
  let x = gr.transpose(&x, &[0, 2, 1, 3]);
  let x = gr.reshape(&x, &[T, c3 * f]);
  let x = gr.linear(&x, "enc.frontend.out", &[c3 * f, d], true)?;
  let mut x = if tp > T {
    let pad = gr.p.list(&[0, (tp - T) as i64, 0, 0]);
    let (mode, zero) = (gr.p.string("constant"), gr.p.scalar(0.0));
    let inputs = [("x", &x), ("pad", &pad), ("mode", &mode), ("constant_val", &zero)];
    gr.op("pad", &inputs, vec![tp, d])
  } else {
    x
  };

  let table = zap::rope(tp, cfg.stages[0].qdim, cfg.rope_base);
  let lang = zap::Language::load(g, &cfg.layer_dims())?;
  let mut global = 0;
  for (s, st) in cfg.stages.iter().enumerate() {
    let (t, wide, m) = (tp / st.ds, st.ds * d, mask(st.ds));
    if st.ds > 1 {
      x = gr.binary("mul", &x, &mask(1).frames);
    }

    let (pre, r) = (format!("enc.stages.{s}"), &st.residual);
    let xs = gr.reshape(&x, &[t, wide]);
    let h = gr.linear(&xs, &format!("{pre}.proj"), &[wide, st.dim], false)?;
    let mut h = gr.scale(&h, st.input_scale);
    let pos = rotary(&mut gr, &table, t, st.qdim);
    let mut bypass: Option<Var> = None;
    for l in 0..st.layers {
      let film = lang.as_ref().and_then(|x| x.film.get(global)).and_then(Option::as_ref);
      h = layer(&mut gr, act, st, &format!("{pre}.layers.{l}"), &h, m, &pos, film)?;
      let y = gr.scale(&h, r[l + 1]);
      bypass = Some(match bypass {
        Some(b) => gr.binary("add", &b, &y),
        None => y,
      });
      global += 1;
    }

    // x + proj_out(r₀·proj(x) + …): r₀ near −1 cancels most of x, which two linear layers in
    // F16 can't do closely, so that part is one map built in f32, M = I + r₀·proj_out·proj.
    let proj = gr.f32s(&format!("{pre}.proj.weight"), &[wide, st.dim])?;
    let proj: Vec<f32> = (0..wide * st.dim).map(|i| proj[i % st.dim * wide + i / st.dim]).collect();
    let back = gr.f32s(&format!("{pre}.proj_out.weight"), &[st.dim, wide])?;
    let mt = crate::cpu::matmul(&back, &proj, st.dim); // [j][i]: (proj_out·proj)[i][j]
    let id = |i: usize| (i % wide == i / wide) as u32 as f32;
    let map: Vec<f32> =
      (0..wide * wide).map(|i| id(i) + r[0] * mt[i % wide * wide + i / wide]).collect();
    let y = gr.dense(&xs, &map, false, wide, None);
    let z = gr.linear(&bypass.unwrap(), &format!("{pre}.proj_out"), &[st.dim, wide], false)?;
    let y = gr.binary("add", &y, &z);
    x = gr.reshape(&y, &[tp, d]);
  }

  let x = rms(&mut gr, &x, cfg.out_eps * cfg.out_eps);
  let mut x = gr.scale(&x, cfg.out_scale);
  if let Some(l) = &lang {
    let w = g.tensor("lang.fusion.0.weight", &[d, l.hidden])?;
    let y = gr.dense(&x, &w.to_f32()?, gr.int8 && w.ty == Type::Q8_0, l.hidden, Some(&l.bias));
    let y = gr.unary("relu", &y);
    let y = gr.linear(&y, "lang.fusion.1", &[l.hidden, d], true)?;
    x = gr.binary("add", &x, &y);
  }

  gr.p.name_next("enc");
  Ok(vec![gr.linear(&x, "joint.enc", &[d, joint], true)?])
}

/// The encoder's linear weights, in parameters.
fn params(cfg: &zap::Config) -> usize {
  let stack = |s: &zap::Stage| {
    let (e, hq, hv) = (s.dim, s.heads * s.qdim, s.heads * s.vdim);
    let conv = if s.kernel > 0 { 3 * e * e + 2 * e * s.ff } else { 0 };
    s.layers * (2 * e * s.ff + 2 * e * hq + 3 * e * hv + hv * e + conv)
  };
  cfg.stages.iter().map(stack).sum()
}

/// The layer's activation: `silu(a·x + b) + c·x + d` for the Swishes.
fn activation(gr: &mut Graph, act: Act, x: &Var) -> Var {
  let [a, b, c, d] = match act {
    Act::Silu => return gr.silu(x),
    Act::SwishR => SWISH_R,
    Act::SwishL => SWISH_L,
  };
  let y = gr.scale(x, a);
  let b = gr.p.scalar(b);
  let y = gr.binary("add", &y, &b);
  let y = gr.silu(&y);
  let z = gr.scale(x, c);
  let y = gr.binary("add", &y, &z);
  let d = gr.p.scalar(d);
  gr.binary("add", &y, &d)
}

/// RMS norm over the last axis with `eps`: `layer_norm` of `[8x, −8x]`, whose mean is zero, with
/// 64·eps, so nothing is squared in F16 and a small eps stays a normal F16.
fn rms(gr: &mut Graph, x: &Var, eps: f32) -> Var {
  let (t, e) = (x.shape[0], x.shape[1]);
  let (pos, neg) = (gr.scale(x, 8.0), gr.scale(x, -8.0));
  let (axis, interleave) = (gr.p.int(1), gr.p.boolean(false));
  let both = gr.p.op(
    "concat",
    &[("values", &[&pos, &neg]), ("axis", &[&axis]), ("interleave", &[&interleave])],
    vec![t, 2 * e],
  );
  let (axes, eps) = (gr.p.list(&[-1]), gr.p.scalar(64.0 * eps));
  let y = gr.op("layer_norm", &[("x", &both), ("axes", &axes), ("epsilon", &eps)], vec![t, 2 * e]);
  gr.slice(&y, &[0, 0], &[t, e])
}

/// Cosines and sines `[t][1][qdim]` of `table`'s first `t` positions, each half repeated, for the
/// rotate-half of q and k with their pairs reordered to halves.
fn rotary(gr: &mut Graph, table: &[f32], t: usize, qdim: usize) -> [Var; 2] {
  let half = qdim / 2;
  let rows = |from: usize| -> Vec<f32> {
    let row = |i: usize| table[i * qdim + from..][..half].repeat(2);
    (0..t).flat_map(row).collect()
  };
  [gr.p.tensor(&[t, 1, qdim], &rows(0)), gr.p.tensor(&[t, 1, qdim], &rows(half))]
}

/// `[heads][t][hd]` from `[t][heads · hd]`.
fn heads(gr: &mut Graph, x: &Var, heads: usize) -> Var {
  let t = x.shape[0];
  let x = gr.reshape(x, &[t, heads, x.shape[1] / heads]);
  gr.transpose(&x, &[1, 0, 2])
}

/// One layer over `l` `[t][dim]`: `zap.rs`'s `Layer::run`, the FiLM folded into its output norm.
#[allow(clippy::too_many_arguments)]
fn layer(
  gr: &mut Graph,
  act: Act,
  st: &zap::Stage,
  pre: &str,
  l: &Var,
  m: &Masks,
  pos: &[Var; 2],
  film: Option<&zap::Film>,
) -> Result<Var> {
  let (t, e, h, qd) = (l.shape[0], st.dim, st.heads, st.qdim);
  let (hq, hv) = (h * qd, h * st.vdim);
  let ff = |gr: &mut Graph, x: &Var, n: &str| -> Result<Var> {
    let y = gr.linear(x, &format!("{pre}.{n}.in"), &[e, st.ff], true)?;
    let y = activation(gr, act, &y);
    let y = gr.linear(&y, &format!("{pre}.{n}.out"), &[st.ff, e], true)?;
    Ok(gr.binary("add", x, &y))
  };
  let vector = |gr: &mut Graph, name: &str| gr.constant(&format!("{pre}.{name}"), &[e], &[e]);
  let n = rms(gr, l, 1e-6);
  let w = vector(gr, "attn.in_norm.weight")?;
  let n = gr.binary("mul", &n, &w);
  let y = ff(gr, l, "ff1")?;

  // q and k with each head's pairs (2i, 2i + 1) reordered to halves (i, qd / 2 + i).
  let qk = gr.g.tensor(&format!("{pre}.attn.qk_in.weight"), &[e, 2 * hq])?;
  let (w, b) = (qk.to_f32()?, gr.f32s(&format!("{pre}.attn.qk_in.bias"), &[2 * hq])?);
  let order: Vec<usize> = (0..2 * hq)
    .map(|o| {
      let i = o % qd;
      o - i + if i < qd / 2 { 2 * i } else { 2 * (i - qd / 2) + 1 }
    })
    .collect();
  let w: Vec<f32> = order.iter().flat_map(|&r| w[r * e..][..e].to_vec()).collect();
  let b: Vec<f32> = order.iter().map(|&r| b[r]).collect();
  let qk = gr.dense(&n, &w, gr.int8 && qk.ty == Type::Q8_0, 2 * hq, Some(&b));
  let [q, k] = [(0, hq), (hq, 2 * hq)].map(|(a, z)| {
    let x = gr.slice(&qk, &[0, a], &[t, z]);
    let x = gr.reshape(&x, &[t, h, qd]);
    let lo = gr.slice(&x, &[0, 0, 0], &[t, h, qd / 2]);
    let hi = gr.slice(&x, &[0, 0, qd / 2], &[t, h, qd]);
    let hi = gr.scale(&hi, -1.0);
    let (axis, interleave) = (gr.p.int(2), gr.p.boolean(false));
    let rot = gr.p.op(
      "concat",
      &[("values", &[&hi, &lo]), ("axis", &[&axis]), ("interleave", &[&interleave])],
      vec![t, h, qd],
    );
    let (xc, rs) = (gr.binary("mul", &x, &pos[0]), gr.binary("mul", &rot, &pos[1]));
    let x = gr.binary("add", &xc, &rs);
    gr.transpose(&x, &[1, 0, 2])
  });

  let vg = gr.linear(&y, &format!("{pre}.attn.vg_in"), &[e, 3 * hv], true)?;
  let gated = |gr: &mut Graph, from: usize| {
    let g = gr.slice(&vg, &[0, from], &[t, from + hv]);
    gr.unary("sigmoid", &g)
  };
  let v = gr.slice(&vg, &[0, 0], &[t, hv]);
  let g1 = gated(gr, hv);
  let v = gr.binary("mul", &v, &g1);
  let v = heads(gr, &v, h);
  let s = gr.matmul(&q, &k, true);
  let s = gr.scale(&s, 1.0 / (qd as f32).sqrt());
  let s = gr.binary("add", &s, &m.keys);
  let axis = gr.p.int(-1);
  let s = gr.op("softmax", &[("x", &s), ("axis", &axis)], s.shape.clone());
  let o = gr.matmul(&s, &v, false);
  let o = gr.transpose(&o, &[1, 0, 2]);
  let o = gr.reshape(&o, &[t, hv]);
  let g2 = gated(gr, 2 * hv);
  let o = gr.binary("mul", &o, &g2);
  let o = gr.linear(&o, &format!("{pre}.attn.out"), &[hv, e], true)?;
  let mut y = gr.binary("add", &y, &o);

  if st.kernel > 0 {
    let ag = gr.linear(&y, &format!("{pre}.conv_in"), &[e, 2 * e], true)?;
    let a = gr.slice(&ag, &[0, 0], &[t, e]);
    let a = gr.binary("mul", &a, &m.frames);
    let gate = gr.slice(&ag, &[0, e], &[t, 2 * e]);
    let gate = gr.unary("sigmoid", &gate);
    // The global branch: the mean over the frames of audio, weighted per channel.
    let mean = gr.matmul(&m.mean, &a, false);
    let w = vector(gr, "conv.weighted_mean.weight")?;
    let mean = gr.binary("mul", &mean, &w);
    let k = st.kernel;
    let z = gr.transpose(&a, &[1, 0]);
    let z = gr.reshape(&z, &[1, e, t]);
    let w = gr.constant(&format!("{pre}.conv.dw.weight"), &[k, 1, e], &[e, 1, k])?;
    let b = vector(gr, "conv.dw.bias")?;
    let z = gr.conv(&z, &w, Some(&b), 1, k / 2, e);
    let z = gr.reshape(&z, &[e, t]);
    let z = gr.transpose(&z, &[1, 0]);
    let z = gr.binary("add", &z, &mean);
    let z = gr.binary("mul", &z, &gate);
    let z = activation(gr, act, &z);
    let z = gr.linear(&z, &format!("{pre}.conv_out"), &[e, e], true)?;
    y = gr.binary("add", &y, &z);
    y = ff(gr, &y, "ff2")?;
  }

  // l + 0.25 (y − l), then the output norm.
  let (l, y) = (gr.scale(l, 0.75), gr.scale(&y, 0.25));
  let y = gr.binary("add", &l, &y);
  let y = rms(gr, &y, 1e-6);
  let mut w = gr.f32s(&format!("{pre}.out_norm.weight"), &[e])?;
  let mut b = vec![0.0; e];
  if let Some(film) = film {
    w.iter_mut().zip(&film.scale).for_each(|(w, s)| *w *= s);
    b.copy_from_slice(&film.shift);
  }

  let (w, b) = (gr.p.tensor(&[e], &w), gr.p.tensor(&[e], &b));
  let y = gr.binary("mul", &y, &w);
  Ok(gr.binary("add", &y, &b))
}

/// Runs the Zapformer's program on `mel` `[frames][mels]` (at most the window's) and returns the
/// joint's encoder projection `[frames / 4][outputs]`.
pub fn run_zap(model: &ane::Model, mel: &[f32], cfg: &zap::Config) -> Result<Vec<f32>> {
  let n = mel.len() / cfg.mels;
  let (frames, tp) = (half(half(n)), zap_frames(cfg));
  let mut padded = vec![0.0; MEL_FRAMES * cfg.mels];
  padded[..mel.len()].copy_from_slice(mel);
  let (m0, m1) = (ane::mask(MEL_FRAMES, n), ane::mask(T1, half(n)));
  let mut masks: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
  for r in rates(cfg) {
    let (t, valid) = (tp / r, frames.div_ceil(r));
    let mask = ane::mask(t, valid);
    let mean = mask.iter().map(|m| m / valid as f32).collect();
    masks.push((format!("f{r}"), vec![t, 1], mask));
    masks.push((format!("k{r}"), vec![1, 1, t], ane::key_mask(t, valid)));
    masks.push((format!("a{r}"), vec![1, t], mean));
  }

  let mel_shape = [1, 1, MEL_FRAMES, cfg.mels];
  let mut inputs: Vec<(&str, &[usize], &[f32])> = vec![
    ("mel", &mel_shape, &padded),
    ("m0", &[1, 1, MEL_FRAMES, 1], &m0),
    ("m1", &[1, 1, T1, 1], &m1),
  ];
  inputs.extend(masks.iter().map(|(name, shape, v)| (name.as_str(), &shape[..], &v[..])));

  let out = model.predict(&inputs, "enc")?;
  let width = out.len() / tp;
  Ok(out[..frames * width].to_vec())
}
