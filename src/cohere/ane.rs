// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder (subsampling with SiLU, the blocks, the final RMS norm and `enc_dec_proj`) as a
//! Core ML program over a 15 s window, as `encoder.rs` runs it on the GPU: the mel past the valid
//! frames is zero, and the subsampling's rows past their valid length are zeroed after conv0,
//! conv2 and conv3, where the GPU path's convs see zeros.

use super::{ARCH, encoder_config};
use crate::ane::{self, Graph, Program, Var};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::half;
use crate::parakeet::frontend::{HOP, MELS};

/// Mel frames of the window, and the rows of the three stride-2 convs' outputs.
const MEL_FRAMES: usize = ane::WINDOW / HOP + 1;
const T1: usize = half(MEL_FRAMES);
const T2: usize = half(T1);
const T: usize = half(T2);

pub fn build(g: &Gguf, p: &mut Program) -> Result<Vec<Var>> {
  let cfg = encoder_config(g)?;
  let u = |name: &str| g.get::<u32>(&format!("stt.{ARCH}.{name}")).map(|v| v as usize);
  let (ch, out) = (u("encoder.subsampling_channels")?, u("decoder.d_model")?);
  let theta = g.get::<f32>(&format!("stt.{ARCH}.encoder.rope_theta"))?;
  let mel = p.input("mel", &[1, 1, MEL_FRAMES, MELS]);
  let m1 = p.input("m1", &[1, 1, T1, 1]);
  let m2 = p.input("m2", &[1, 1, T2, 1]);
  let m3 = p.input("m3", &[T, 1]);
  let keys = p.input("keys", &[1, 1, T]);
  let mut gr = Graph { p, g, int8: true, tanh_silu: true };
  // conv 0 (1 → ch channels), then twice depthwise and pointwise, as Parakeet's.
  let conv = |gr: &mut Graph, x: &Var, i: usize, pointwise: bool| {
    let name = format!("enc.pre_encode.conv.{i}");
    match (i, pointwise) {
      (0, _) => gr.conv_layer(x, &name, &[3, 3, 1, ch], &[ch, 1, 3, 3], (2, 1, 1)),
      (_, false) => gr.conv_layer(x, &name, &[3, 3, 1, ch], &[ch, 1, 3, 3], (2, 1, ch)),
      (_, true) => gr.conv_layer(x, &name, &[1, 1, ch, ch], &[ch, ch, 1, 1], (1, 0, 1)),
    }
  };
  let x = conv(&mut gr, &mel, 0, false)?;
  let x = gr.silu(&x);
  let x = gr.binary("mul", &x, &m1);
  let x = conv(&mut gr, &x, 2, false)?;
  let x = gr.binary("mul", &x, &m2);
  let x = conv(&mut gr, &x, 3, true)?;
  let x = gr.silu(&x);
  let x = gr.binary("mul", &x, &m2);
  let x = conv(&mut gr, &x, 5, false)?;
  let x = conv(&mut gr, &x, 6, true)?;
  let x = gr.silu(&x); // [1][ch][T][MELS / 8]
  let f = x.shape[3];
  let x = gr.transpose(&x, &[0, 2, 1, 3]);
  let x = gr.reshape(&x, &[T, ch * f]);
  let x = gr.linear(&x, "enc.pre_encode.out", &[ch * f, cfg.d], true)?;
  let x = ane::conformer::blocks(&mut gr, &cfg, Some(theta as f64), x, &m3, &keys)?;
  let x = gr.rms_norm(&x, "enc.final_norm")?;
  gr.p.name_next("enc");
  let out = gr.linear(&x, "enc_dec_proj", &[cfg.d, out], false)?;
  Ok(vec![out])
}

/// Runs the program on `mel` `[frames][MELS]` (at most the window's), of which the first `valid`
/// the subsampling keeps, and returns the encoder's output in the decoder's width for its first
/// `t` frames, `[t][width]`.
pub fn run(model: &ane::Model, mel: &[f32], valid: usize, t: usize) -> Result<Vec<f32>> {
  let mut padded = mel[..valid * MELS].to_vec();
  padded.resize(MEL_FRAMES * MELS, 0.0);
  let (m1, m2) = (ane::mask(T1, half(valid)), ane::mask(T2, half(half(valid))));
  let (m3, keys) = (ane::mask(T, t), ane::key_mask(T, t));
  let out = model.predict(
    &[
      ("mel", &[1, 1, MEL_FRAMES, MELS], &padded),
      ("m1", &[1, 1, T1, 1], &m1),
      ("m2", &[1, 1, T2, 1], &m2),
      ("m3", &[T, 1], &m3),
      ("keys", &[1, 1, T], &keys),
    ],
    "enc",
  )?;
  Ok(out[..t * (out.len() / T)].to_vec())
}
