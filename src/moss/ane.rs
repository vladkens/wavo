// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS-Transcribe-Diarize's Whisper-style audio encoder (`enc.*`) and `VQAdaptor` bridge
//! (`adaptor.*`) as a Core ML program over one fixed 30 s chunk (`nb_max_frames` mel frames,
//! `max_src_pos` encoder frames, `max_src_pos / merge_size` adaptor tokens). The Qwen3 LM stays on
//! the GPU.

use super::Config;
use crate::ane::{self, Graph, Program, Var};
use crate::error::{Result, bail};
use crate::gguf::{Gguf, Type};

/// Maximum encoder weight count compiled for the Neural Engine (~1 GiB int8/F16 headroom).
const MAX_ENC_PARAMS: u64 = 800_000_000;

/// Whether this MOSS GGUF fits the Neural Engine encoder program.
pub fn neural_engine(g: &Gguf) -> bool {
  let Ok(cfg) = Config::load(g) else { return false };
  let mel_ok = cfg.frontend.nb_max_frames == cfg.audio.max_src_pos.saturating_mul(2);
  let merge_ok = cfg.adaptor.merge_size > 0
    && cfg.audio.max_src_pos >= cfg.adaptor.merge_size
    && cfg.audio.max_src_pos.is_multiple_of(cfg.adaptor.merge_size);
  let d = cfg.audio.d_model as u64;
  let f = cfg.audio.ffn as u64;
  let h = cfg.text.hidden as u64;
  let inp = cfg.adaptor.input_dim as u64;
  let per_layer = d.checked_mul(d).and_then(|dd| dd.checked_mul(4)).and_then(|attn| {
    d.checked_mul(f).and_then(|df| df.checked_mul(2)).and_then(|ffn| attn.checked_add(ffn))
  });
  let enc = per_layer.and_then(|l| (cfg.audio.layers as u64).checked_mul(l));
  let adp = inp.checked_mul(h).and_then(|a| h.checked_mul(h).and_then(|b| a.checked_add(b)));
  let total = enc.and_then(|e| adp.and_then(|a| e.checked_add(a)));
  mel_ok && merge_ok && total.is_some_and(|n| n <= MAX_ENC_PARAMS)
}

/// Builds the MOSS encoder + 4× merge + VQAdaptor MIL program.
pub fn build(g: &Gguf, p: &mut Program) -> Result<Vec<Var>> {
  let cfg = Config::load(g)?;
  let (mels, d, f) = (cfg.audio.mel_bins, cfg.audio.d_model, cfg.audio.ffn);
  let (heads, layers, src) = (cfg.audio.heads, cfg.audio.layers, cfg.audio.max_src_pos);
  let hd = d / heads;
  let mel_frames = cfg.frontend.nb_max_frames;
  let merge = cfg.adaptor.merge_size;
  let h = cfg.text.hidden;
  if mel_frames != src * 2 || !src.is_multiple_of(merge) {
    bail!(
      "unsupported MOSS Neural Engine shape: mel_frames={mel_frames}, max_src_pos={src}, merge={merge}"
    );
  }
  let tokens = src / merge;

  let mel = p.input("mel", &[1, mels, mel_frames]);
  let mut gr = Graph { p, g, int8: true, tanh_silu: false };

  let gelu = |gr: &mut Graph, x: &Var| -> Var {
    let mode = gr.p.string("EXACT");
    gr.op("gelu", &[("x", x), ("mode", &mode)], x.shape.clone())
  };
  let ln = |gr: &mut Graph, x: &Var, name: &str, eps: f32| -> Result<Var> {
    let w = *x.shape.last().unwrap();
    let gamma = gr.constant(&format!("{name}.w"), &[w], &[w])?;
    let beta = gr.constant(&format!("{name}.b"), &[w], &[w])?;
    let (axes, eps) = (gr.p.list(&[-1]), gr.p.scalar(eps));
    let inputs = [("x", x), ("axes", &axes), ("gamma", &gamma), ("beta", &beta), ("epsilon", &eps)];
    Ok(gr.op("layer_norm", &inputs, x.shape.clone()))
  };
  let linear = |gr: &mut Graph, x: &Var, name: &str, dims: &[usize], bias: bool| -> Result<Var> {
    let n_out = dims[dims.len() - 1];
    let t = gr.g.tensor(&format!("{name}.w"), dims)?;
    let b = if bias { Some(gr.f32s(&format!("{name}.b"), &[n_out])?) } else { None };
    Ok(gr.dense(x, &t.to_f32()?, gr.int8 && t.ty == Type::Q8_0, n_out, b.as_deref()))
  };

  // Conv stem: conv1 (stride 1, pad 1, GELU) then conv2 (stride 2, pad 1, GELU).
  let w1 = gr.constant("enc.conv1.w", &[3, mels, d], &[d, mels, 3])?;
  let b1 = gr.constant("enc.conv1.b", &[d], &[d])?;
  let x = gr.conv(&mel, &w1, Some(&b1), 1, 1, 1);
  let x = gelu(&mut gr, &x);

  let w2 = gr.constant("enc.conv2.w", &[3, d, d], &[d, d, 3])?;
  let b2 = gr.constant("enc.conv2.b", &[d], &[d])?;
  let x = gr.conv(&x, &w2, Some(&b2), 2, 1, 1);
  let x = gelu(&mut gr, &x);

  let x = gr.reshape(&x, &[d, src]);
  let x = gr.transpose(&x, &[1, 0]);
  let pos = gr.constant("enc.pos_embd", &[d, src], &[src, d])?;
  let mut x = gr.binary("add", &x, &pos);

  let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
  let softmax_axis = gr.p.int(-1);
  // Group attention heads so each [gh, src, src] score matrix fits Apple M1 ANE SRAM
  // (2 heads at 1500 frames is ~9 MiB FP16 vs ~72 MiB unsplit).
  let gh = if heads >= 4 && heads.is_multiple_of(2) { 2 } else { heads };
  let groups = heads / gh;
  for i in 0..layers {
    let pfx = |n: &str| format!("enc.blk.{i}.{n}");
    let y = ln(&mut gr, &x, &pfx("attn_ln"), 1e-5)?;
    let q = linear(&mut gr, &y, &pfx("attn_q"), &[d, d], true)?;
    let k = linear(&mut gr, &y, &pfx("attn_k"), &[d, d], false)?;
    let v = linear(&mut gr, &y, &pfx("attn_v"), &[d, d], true)?;
    let q = gr.scale(&q, inv_sqrt_hd);
    let q = gr.reshape(&q, &[src, heads, hd]);
    let q = gr.transpose(&q, &[1, 0, 2]);
    let k = gr.reshape(&k, &[src, heads, hd]);
    let k = gr.transpose(&k, &[1, 0, 2]);
    let v = gr.reshape(&v, &[src, heads, hd]);
    let v = gr.transpose(&v, &[1, 0, 2]);
    let ctx = if groups == 1 {
      let scores = gr.matmul(&q, &k, true);
      let probs =
        gr.op("softmax", &[("x", &scores), ("axis", &softmax_axis)], scores.shape.clone());
      gr.matmul(&probs, &v, false)
    } else {
      let mut parts = Vec::with_capacity(groups);
      for gi in 0..groups {
        let h0 = gi * gh;
        let h1 = h0 + gh;
        let qi = gr.slice(&q, &[h0, 0, 0], &[h1, src, hd]);
        let ki = gr.slice(&k, &[h0, 0, 0], &[h1, src, hd]);
        let vi = gr.slice(&v, &[h0, 0, 0], &[h1, src, hd]);
        let scores = gr.matmul(&qi, &ki, true);
        let probs =
          gr.op("softmax", &[("x", &scores), ("axis", &softmax_axis)], scores.shape.clone());
        parts.push(gr.matmul(&probs, &vi, false));
      }
      let axis = gr.p.int(0);
      let interleave = gr.p.boolean(false);
      let refs: Vec<&Var> = parts.iter().collect();
      gr.p.op(
        "concat",
        &[("values", &refs), ("axis", &[&axis]), ("interleave", &[&interleave])],
        vec![heads, src, hd],
      )
    };
    let ctx = gr.transpose(&ctx, &[1, 0, 2]);
    let ctx = gr.reshape(&ctx, &[src, d]);
    let o = linear(&mut gr, &ctx, &pfx("attn_out"), &[d, d], true)?;
    x = gr.binary("add", &x, &o);

    let y = ln(&mut gr, &x, &pfx("ffn_ln"), 1e-5)?;
    let y = linear(&mut gr, &y, &pfx("ffn_1"), &[d, f], true)?;
    let y = gelu(&mut gr, &y);
    let y = linear(&mut gr, &y, &pfx("ffn_2"), &[f, d], true)?;
    x = gr.binary("add", &x, &y);
  }

  let x = ln(&mut gr, &x, "enc.ln_post", 1e-5)?;

  // 4× temporal merge + VQAdaptor: Linear(4*d -> h, SiLU) -> Linear(h -> h) -> LayerNorm(eps).
  let x = gr.reshape(&x, &[tokens, cfg.adaptor.input_dim]);
  let x = linear(&mut gr, &x, "adaptor.fc1", &[cfg.adaptor.input_dim, h], true)?;
  let x = gr.silu(&x);
  let x = linear(&mut gr, &x, "adaptor.fc2", &[h, h], true)?;
  let w = *x.shape.last().unwrap();
  let gamma = gr.constant("adaptor.ln.w", &[w], &[w])?;
  let beta = gr.constant("adaptor.ln.b", &[w], &[w])?;
  let (axes, eps) = (gr.p.list(&[-1]), gr.p.scalar(cfg.adaptor.norm_eps));
  gr.p.name_next("audio");
  let out = gr.op(
    "layer_norm",
    &[("x", &x), ("axes", &axes), ("gamma", &gamma), ("beta", &beta), ("epsilon", &eps)],
    x.shape.clone(),
  );
  Ok(vec![out])
}

/// Runs the Neural Engine program on one chunk of mel frames `[mel_frames][mels]` and returns the
/// first `toks` adaptor tokens `[toks][h]`.
pub(super) fn run(model: &ane::Model, mel: &[f32], cfg: &Config, toks: usize) -> Result<Vec<f32>> {
  let (mels, mel_frames) = (cfg.audio.mel_bins, cfg.frontend.nb_max_frames);
  let tokens = cfg.audio.max_src_pos / cfg.adaptor.merge_size;
  let h = cfg.text.hidden;
  let mut transposed = vec![0.0; mels * mel_frames];
  for (t, row) in mel.chunks_exact(mels).enumerate() {
    for (c, &v) in row.iter().enumerate() {
      transposed[c * mel_frames + t] = v;
    }
  }
  let out = model.predict(&[("mel", &[1, mels, mel_frames], &transposed)], "audio")?;
  debug_assert_eq!(out.len(), tokens * h);
  Ok(out[..toks * h].to_vec())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::tests::{Builder, parse};

  fn valid_moss_builder(nb_max_frames: u32, max_src_pos: u32, n_layers: u32) -> Builder {
    Builder::default()
      .str("general.architecture", super::super::ARCH)
      .u32("mtd.text.vocab_size", 151_936)
      .u32("mtd.text.hidden", 1024)
      .u32("mtd.text.ffn", 3072)
      .u32("mtd.text.n_layers", 28)
      .u32("mtd.text.n_heads", 16)
      .u32("mtd.text.n_kv_heads", 8)
      .u32("mtd.text.head_dim", 128)
      .f32("mtd.text.rms_eps", 1e-6)
      .f32("mtd.text.rope_theta", 1_000_000.0)
      .u32("mtd.text.max_pos", 131_072)
      .bool("mtd.text.tied", true)
      .u32("mtd.audio.mel_bins", 80)
      .u32("mtd.audio.d_model", 1024)
      .u32("mtd.audio.n_layers", n_layers)
      .u32("mtd.audio.n_heads", 16)
      .u32("mtd.audio.ffn", 4096)
      .u32("mtd.audio.max_src_pos", max_src_pos)
      .str("mtd.audio.act", "gelu")
      .bool("mtd.audio.scale_embed", false)
      .u32("mtd.audio_token_id", 151_671)
      .u32("mtd.audio_merge_size", 4)
      .u32("mtd.adaptor_input_dim", 4096)
      .f32("mtd.adaptor_norm_eps", 1e-6)
      .u32("mtd.feat.sr", 16_000)
      .u32("mtd.feat.n_fft", 400)
      .u32("mtd.feat.hop", 160)
      .u32("mtd.feat.feature_size", 80)
      .u32("mtd.feat.n_samples", 480_000)
      .u32("mtd.feat.nb_max_frames", nb_max_frames)
      .f32("mtd.feat.dither", 0.0)
      .f32("mtd.audio_tokens_per_second", 12.5)
      .u32("mtd.time_marker_every_seconds", 5)
      .bool("mtd.enable_time_marker", true)
      .i32s("mtd.digit_token_ids", &[15, 16, 17, 18, 19, 20, 21, 22, 23, 24])
      .u32("mtd.eos_token_id", 151_645)
      .u32("mtd.pad_token_id", 151_643)
      .u32("mtd.default_max_new_tokens", 5120)
      .str("mtd.default_prompt", "Transcribe")
  }

  #[test]
  fn neural_engine_accepts_moss_and_rejects_oversized_or_mismatched_shapes() {
    let ok = parse(valid_moss_builder(3000, 1500, 24).build()).unwrap();
    assert!(neural_engine(&ok));

    let bad_mel = parse(valid_moss_builder(2999, 1500, 24).build()).unwrap();
    assert!(!neural_engine(&bad_mel));

    let bad_merge = parse(valid_moss_builder(3004, 1502, 24).build()).unwrap();
    assert!(!neural_engine(&bad_merge));

    let huge = parse(valid_moss_builder(3000, 1500, 80).build()).unwrap();
    assert!(!neural_engine(&huge));
  }
}
