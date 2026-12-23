// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;
use crate::gpu::Groups;
use crate::transformer::rope_table;

fn det(n: usize, seed: u32) -> Vec<f32> {
  let mut x = seed.wrapping_add(0x9e37_79b9);
  (0..n)
    .map(|_| {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      ((x & 0x00ff_ffff) as f32 / 8_388_608.0) - 1.0
    })
    .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
  assert_eq!(a.len(), b.len());
  a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn qwen35_pretokenizer_keeps_combining_marks() {
  // Combining acute accent (U+0301) stays attached to its base letter in qwen35.
  assert_eq!(qwen35_pieces("e\u{0301}cole"), vec!["e\u{0301}cole"]);
  // Devanagari vowel signs (Mn/Mc) stay with letters rather than splitting like qwen2.
  assert_eq!(qwen35_pieces("हिन्दी"), vec!["हिन्दी"]);
  // English contractions, numbers, spaces, punctuation, newlines.
  assert_eq!(qwen35_pieces("IT'S 42"), vec!["IT", "'S", " ", "4", "2"]);
  assert_eq!(qwen35_pieces("Hi!\n\n  Yo"), vec!["Hi", "!\n\n", " ", " Yo"]);
  assert_eq!(qwen35_pieces("Привет, мир!"), vec!["Привет", ",", " мир", "!"]);
}

#[test]
fn qwen35_config_validation() {
  let base = Config {
    layers: 24,
    recurrent: (0..24usize).map(|i| !(i + 1).is_multiple_of(4)).collect(),
    d: 2048,
    d_ff: 6144,
    heads: 8,
    kv_heads: 2,
    hd: 256,
    rope_dim: 64,
    rope_theta: 10_000_000.0,
    rms_eps: 1e-6,
    max_pos: 262_144,
    vocab_size: 248_320,
    conv_k: 4,
    head_k_dim: 128,
    num_k_heads: 16,
    num_v_heads: 16,
    eos: 248_044,
    im_start: 248_045,
    im_end: 248_046,
    think_start: 248_068,
    think_end: 248_069,
    special_from: 248_044,
  };
  assert!(base.validate(256, 2048).is_ok());
  assert!(base.validate(128, 2048).is_err());
  assert!(base.validate(256, 1024).is_err());

  let mut bad = base.clone();
  bad.hd = 384;
  assert!(bad.validate(384, 2048).is_err());

  let mut bad_rope = base.clone();
  bad_rope.rope_dim = 65;
  assert!(bad_rope.validate(256, 2048).is_err());

  let mut bad_conv = base;
  bad_conv.conv_k = 0;
  assert!(bad_conv.validate(256, 2048).is_err());
}

#[test]
fn gdn_prefill_matches_step_by_step_cpu() {
  let (rows, hk, hd, hv) = (7, 4, 16, 4);
  let conv_dim = 2 * hk * hd + hv * hd;
  let ba_stride = 2 * hv;
  let qkv_raw = det(rows * conv_dim, 1);
  let ba_raw = det(rows * ba_stride, 2);
  let dt_bias = det(hv, 3);
  let ssm_a: Vec<f32> = det(hv, 4).into_iter().map(|v| -(v.abs() + 0.05)).collect();
  let eps = 1e-6;

  // Multi-row prefill.
  let mut qkv_p = qkv_raw.clone();
  let mut ba_p = ba_raw.clone();
  cpu_gdn_prep(
    &mut qkv_p,
    &mut ba_p,
    &dt_bias,
    &ssm_a,
    rows,
    [conv_dim, hk, hd, hv, ba_stride],
    eps,
  );
  let mut state_p = vec![0.0f32; hv * hd * hd];
  let mut out_p = vec![0.0f32; rows * hv * hd];
  cpu_gdn_recur(&qkv_p, &ba_p, &mut state_p, &mut out_p, rows, [conv_dim, hk, hd, hv, ba_stride]);

  // Step-by-step single token.
  let mut state_s = vec![0.0f32; hv * hd * hd];
  let mut out_s = vec![0.0f32; rows * hv * hd];
  for r in 0..rows {
    let mut q_row = qkv_raw[r * conv_dim..(r + 1) * conv_dim].to_vec();
    let mut b_row = ba_raw[r * ba_stride..(r + 1) * ba_stride].to_vec();
    cpu_gdn_prep(
      &mut q_row,
      &mut b_row,
      &dt_bias,
      &ssm_a,
      1,
      [conv_dim, hk, hd, hv, ba_stride],
      eps,
    );
    cpu_gdn_recur(
      &q_row,
      &b_row,
      &mut state_s,
      &mut out_s[r * hv * hd..(r + 1) * hv * hd],
      1,
      [conv_dim, hk, hd, hv, ba_stride],
    );
  }

  assert!(max_diff(&out_p, &out_s) < 1e-6);
  assert!(max_diff(&state_p, &state_s) < 1e-6);
}

#[test]
fn conv1d_k4_state_update_cpu_matches_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  let (rows, conv_dim, conv_k, stride) = (5, 320, 4, 448);
  let input = det(rows * stride, 11);
  let weight = det(conv_dim * conv_k, 12);
  let init_state = det(conv_dim * (conv_k - 1), 13);

  let mut cpu_st = init_state.clone();
  let mut cpu_out = vec![0.0f32; rows * conv_dim];
  cpu_conv_silu(&input, &weight, &mut cpu_st, &mut cpu_out, rows, [conv_dim, conv_k, stride]);

  let b_in = gpu.upload(&input).unwrap();
  let b_w = gpu.upload(&weight).unwrap();
  let b_st = gpu.buffer(init_state.len());
  gpu.write(&b_st, &init_state);
  let b_out = gpu.buffer(rows * conv_dim);
  let r_out = gpu.readback(rows * conv_dim);
  let r_st = gpu.readback(init_state.len());
  let mut g = Groups::new();
  let gpu_out = gpu
    .run(&mut g, &b_out, &r_out, rows * conv_dim, |p| {
      p.q35_conv_silu(&b_in, &b_w, &b_st, &b_out, rows, conv_dim, conv_k, stride);
    })
    .unwrap();
  let gpu_st = gpu.run(&mut g, &b_st, &r_st, init_state.len(), |_| {}).unwrap();

  assert!(max_diff(&cpu_out, &gpu_out) < 1e-5, "conv out diff {}", max_diff(&cpu_out, &gpu_out));
  assert!(max_diff(&cpu_st, &gpu_st) < 1e-6, "conv state diff {}", max_diff(&cpu_st, &gpu_st));
}

#[test]
fn gdn_recur_and_norm_gated_cpu_matches_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  let (rows, hk, hd, hv) = (4, 4, 128, 4);
  let conv_dim = 2 * hk * hd + hv * hd;
  let val_dim = hv * hd;
  let qkvz_stride = conv_dim + val_dim;
  let ba_stride = 32;
  let eps = 1e-6;

  let qkvz = det(rows * qkvz_stride, 21);
  let qkv_init = det(rows * conv_dim, 22);
  let mut ba_init = vec![0.0f32; rows * ba_stride];
  for r in 0..rows {
    let raw = det(2 * hv, 23 + r as u32);
    ba_init[r * ba_stride..r * ba_stride + 2 * hv].copy_from_slice(&raw);
  }
  let dt_bias = det(hv, 24);
  let ssm_a: Vec<f32> = det(hv, 25).into_iter().map(|v| -(v.abs() + 0.05)).collect();
  let ssm_norm: Vec<f32> = det(hd, 26).into_iter().map(|v| 1.0 + 0.2 * v).collect();

  let mut cpu_qkv = qkv_init.clone();
  let mut cpu_ba = ba_init.clone();
  cpu_gdn_prep(
    &mut cpu_qkv,
    &mut cpu_ba,
    &dt_bias,
    &ssm_a,
    rows,
    [conv_dim, hk, hd, hv, ba_stride],
    eps,
  );
  let mut cpu_st = vec![0.0f32; hv * hd * hd];
  let mut cpu_out = vec![0.0f32; rows * val_dim];
  cpu_gdn_recur(
    &cpu_qkv,
    &cpu_ba,
    &mut cpu_st,
    &mut cpu_out,
    rows,
    [conv_dim, hk, hd, hv, ba_stride],
  );
  cpu_norm_gated(&mut cpu_out, &qkvz, &ssm_norm, rows, [hv, hd, qkvz_stride, conv_dim], eps);

  let b_qkvz = gpu.upload(&qkvz).unwrap();
  let b_qkv = gpu.upload(&qkv_init).unwrap();
  let b_ba = gpu.upload(&ba_init).unwrap();
  let dt_a = [dt_bias, ssm_a].concat();
  let b_dt_a = gpu.upload(&dt_a).unwrap();
  let b_st = gpu.buffer(hv * hd * hd);
  let b_out = gpu.buffer(rows * val_dim);
  let b_norm = gpu.upload(&ssm_norm).unwrap();
  let r_out = gpu.readback(rows * val_dim);
  let r_st = gpu.readback(hv * hd * hd);
  let mut g = Groups::new();
  let gpu_out = gpu
    .run(&mut g, &b_out, &r_out, rows * val_dim, |p| {
      p.q35_gdn_prep(&b_qkv, &b_ba, &b_dt_a, rows, [conv_dim, hk, hd, hv, ba_stride], eps);
      p.q35_gdn_recur(&b_qkv, &b_ba, &b_st, &b_out, rows, [conv_dim, hk, hd, hv, ba_stride]);
      p.q35_norm_gated(&b_out, &b_qkvz, &b_norm, rows, [hv, hd, qkvz_stride, conv_dim], eps);
    })
    .unwrap();
  let gpu_st = gpu.run(&mut g, &b_st, &r_st, hv * hd * hd, |_| {}).unwrap();

  assert!(max_diff(&cpu_out, &gpu_out) < 1e-4, "gdn out diff {}", max_diff(&cpu_out, &gpu_out));
  assert!(max_diff(&cpu_st, &gpu_st) < 1e-4, "gdn state diff {}", max_diff(&cpu_st, &gpu_st));
}

#[test]
fn partial_rope_hd256_and_gated_attend_cpu_matches_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  let (rows, heads, kv_heads, hd, rope_dim, cols, pos) = (6, 4, 2, 256, 64, 32, 3);
  let q_total = heads * 2 * hd;
  let kv_dim = kv_heads * hd;
  let stride = q_total + 2 * kv_dim;
  let eps = 1e-6;

  let qkv_init = det(rows * stride, 31);
  let q_norm: Vec<f32> = det(hd, 32).into_iter().map(|v| 1.0 + 0.3 * v).collect();
  let k_norm: Vec<f32> = det(hd, 33).into_iter().map(|v| 1.0 + 0.3 * v).collect();
  let rope = rope_table(10_000_000.0, rope_dim, cols);

  // Pre-seed positions 0..pos with deterministic KV data by running a prefix first.
  let prefix = det(pos * stride, 34);
  let mut cpu_k = (0..kv_heads).map(|_| vec![f16::ZERO; cols * hd]).collect::<Vec<_>>();
  let mut cpu_v = (0..kv_heads).map(|_| vec![f16::ZERO; cols * hd]).collect::<Vec<_>>();
  let mut run_cpu_prep = |data: &mut [f32], n_rows: usize, p0: usize| {
    for r in 0..n_rows {
      let row = &mut data[r * stride..(r + 1) * stride];
      let rr = &rope[(p0 + r) * rope_dim..(p0 + r + 1) * rope_dim];
      for h in 0..heads {
        cpu_head_norm_partial_rope(&mut row[h * 2 * hd..][..hd], &q_norm, rr, rope_dim, eps);
      }
      for kh in 0..kv_heads {
        let k_h = &mut row[q_total + kh * hd..][..hd];
        cpu_head_norm_partial_rope(k_h, &k_norm, rr, rope_dim, eps);
        let off = (p0 + r) * hd;
        f32_to_f16(k_h, &mut cpu_k[kh][off..off + hd]);
        f32_to_f16(&row[q_total + kv_dim + kh * hd..][..hd], &mut cpu_v[kh][off..off + hd]);
      }
    }
  };
  let mut cpu_pre = prefix.clone();
  run_cpu_prep(&mut cpu_pre, pos, 0);
  let mut cpu_qkv = qkv_init.clone();
  run_cpu_prep(&mut cpu_qkv, rows, pos);

  // CPU causal gated attention over 0..pos + r + 1.
  let group = heads / kv_heads;
  let scale = 1.0 / (hd as f32).sqrt();
  let mut cpu_att = vec![0.0f32; rows * heads * hd];
  let mut tmp = vec![0.0f32; hd];
  for r in 0..rows {
    let keys = pos + r + 1;
    for h in 0..heads {
      let kh = h / group;
      let q_h = &cpu_qkv[r * stride + h * 2 * hd..][..hd];
      let g_h = &cpu_qkv[r * stride + h * 2 * hd + hd..][..hd];
      let mut scores = vec![0.0f32; keys];
      for t in 0..keys {
        f16_to_f32(&cpu_k[kh][t * hd..(t + 1) * hd], &mut tmp);
        scores[t] = q_h.iter().zip(&tmp).map(|(a, b)| a * b).sum();
      }
      softmax_row(&mut scores, scale);
      let out = &mut cpu_att[(r * heads + h) * hd..][..hd];
      for (t, &s) in scores.iter().enumerate() {
        f16_to_f32(&cpu_v[kh][t * hd..(t + 1) * hd], &mut tmp);
        for i in 0..hd {
          out[i] += s * tmp[i];
        }
      }
      for i in 0..hd {
        out[i] *= sigmoid(g_h[i]);
      }
    }
  }

  // GPU path.
  let b_pre = gpu.upload(&prefix).unwrap();
  let b_qkv = gpu.upload(&qkv_init).unwrap();
  let b_w = gpu.upload(&[q_norm, k_norm].concat()).unwrap();
  let b_rope = gpu.upload(&rope).unwrap();
  let b_kv = gpu.buffer(cols * kv_dim);
  let part_len = rows * attend_len(cols, heads, hd);
  let b_part = gpu.buffer(part_len);
  let b_att = gpu.buffer(rows * heads * hd);
  let r_att = gpu.readback(rows * heads * hd);
  let mut g = Groups::new();
  let gpu_att = gpu
    .run(&mut g, &b_att, &r_att, rows * heads * hd, |p| {
      p.q35_attn_prep(
        &b_pre,
        &b_w,
        &b_rope,
        &b_kv,
        pos,
        [heads, kv_heads, hd, rope_dim, cols, 0, stride],
        eps,
      );
      p.q35_attn_prep(
        &b_qkv,
        &b_w,
        &b_rope,
        &b_kv,
        rows,
        [heads, kv_heads, hd, rope_dim, cols, pos, stride],
        eps,
      );
      p.q35_attend_gated(
        &b_qkv,
        &b_kv,
        (&b_part, part_len),
        &b_att,
        [pos + rows, cols],
        [rows, stride],
        [heads, hd, group],
      );
    })
    .unwrap();

  assert!(max_diff(&cpu_att, &gpu_att) < 1e-3, "attn diff {}", max_diff(&cpu_att, &gpu_att));
}

#[test]
fn gated_attend_multi_part_combine_cpu_matches_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  // pos = 260 forces n = 264 > KEYS (256), exercising `combine_gated`.
  let (rows, heads, kv_heads, hd, rope_dim, cols, pos) = (4, 4, 2, 256, 64, 280, 260);
  let q_total = heads * 2 * hd;
  let kv_dim = kv_heads * hd;
  let stride = q_total + 2 * kv_dim;
  let eps = 1e-6;

  let prefix = det(pos * stride, 41);
  let qkv_init = det(rows * stride, 42);
  let q_norm: Vec<f32> = det(hd, 43).into_iter().map(|v| 1.0 + 0.2 * v).collect();
  let k_norm: Vec<f32> = det(hd, 44).into_iter().map(|v| 1.0 + 0.2 * v).collect();
  let rope = rope_table(10_000_000.0, rope_dim, cols);

  let mut cpu_k = (0..kv_heads).map(|_| vec![f16::ZERO; cols * hd]).collect::<Vec<_>>();
  let mut cpu_v = (0..kv_heads).map(|_| vec![f16::ZERO; cols * hd]).collect::<Vec<_>>();
  let mut run_cpu_prep = |data: &mut [f32], n_rows: usize, p0: usize| {
    for r in 0..n_rows {
      let row = &mut data[r * stride..(r + 1) * stride];
      let rr = &rope[(p0 + r) * rope_dim..(p0 + r + 1) * rope_dim];
      for h in 0..heads {
        cpu_head_norm_partial_rope(&mut row[h * 2 * hd..][..hd], &q_norm, rr, rope_dim, eps);
      }
      for kh in 0..kv_heads {
        let k_h = &mut row[q_total + kh * hd..][..hd];
        cpu_head_norm_partial_rope(k_h, &k_norm, rr, rope_dim, eps);
        let off = (p0 + r) * hd;
        f32_to_f16(k_h, &mut cpu_k[kh][off..off + hd]);
        f32_to_f16(&row[q_total + kv_dim + kh * hd..][..hd], &mut cpu_v[kh][off..off + hd]);
      }
    }
  };
  let mut cpu_pre = prefix.clone();
  run_cpu_prep(&mut cpu_pre, pos, 0);
  let mut cpu_qkv = qkv_init.clone();
  run_cpu_prep(&mut cpu_qkv, rows, pos);

  let group = heads / kv_heads;
  let scale = 1.0 / (hd as f32).sqrt();
  let mut cpu_att = vec![0.0f32; rows * heads * hd];
  let mut tmp = vec![0.0f32; hd];
  for r in 0..rows {
    let keys = pos + r + 1;
    for h in 0..heads {
      let kh = h / group;
      let q_h = &cpu_qkv[r * stride + h * 2 * hd..][..hd];
      let g_h = &cpu_qkv[r * stride + h * 2 * hd + hd..][..hd];
      let mut scores = vec![0.0f32; keys];
      for t in 0..keys {
        f16_to_f32(&cpu_k[kh][t * hd..(t + 1) * hd], &mut tmp);
        scores[t] = q_h.iter().zip(&tmp).map(|(a, b)| a * b).sum();
      }
      softmax_row(&mut scores, scale);
      let out = &mut cpu_att[(r * heads + h) * hd..][..hd];
      for (t, &s) in scores.iter().enumerate() {
        f16_to_f32(&cpu_v[kh][t * hd..(t + 1) * hd], &mut tmp);
        for i in 0..hd {
          out[i] += s * tmp[i];
        }
      }
      for i in 0..hd {
        out[i] *= sigmoid(g_h[i]);
      }
    }
  }

  let b_pre = gpu.upload(&prefix).unwrap();
  let b_qkv = gpu.upload(&qkv_init).unwrap();
  let b_w = gpu.upload(&[q_norm, k_norm].concat()).unwrap();
  let b_rope = gpu.upload(&rope).unwrap();
  let b_kv = gpu.buffer(cols * kv_dim);
  let part_len = rows * attend_len(cols, heads, hd);
  let b_part = gpu.buffer(part_len);
  let b_att = gpu.buffer(rows * heads * hd);
  let r_att = gpu.readback(rows * heads * hd);
  let mut g = Groups::new();
  let gpu_att = gpu
    .run(&mut g, &b_att, &r_att, rows * heads * hd, |p| {
      p.q35_attn_prep(
        &b_pre,
        &b_w,
        &b_rope,
        &b_kv,
        pos,
        [heads, kv_heads, hd, rope_dim, cols, 0, stride],
        eps,
      );
      p.q35_attn_prep(
        &b_qkv,
        &b_w,
        &b_rope,
        &b_kv,
        rows,
        [heads, kv_heads, hd, rope_dim, cols, pos, stride],
        eps,
      );
      p.q35_attend_gated(
        &b_qkv,
        &b_kv,
        (&b_part, part_len),
        &b_att,
        [pos + rows, cols],
        [rows, stride],
        [heads, hd, group],
      );
    })
    .unwrap();

  assert!(max_diff(&cpu_att, &gpu_att) < 1e-3, "combine diff {}", max_diff(&cpu_att, &gpu_att));
}

#[test]
fn batched_kernels_match_single_lane_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  let rw = |data: &[f32]| -> Buffer {
    let b = gpu.buffer(data.len());
    gpu.write(&b, data);
    b
  };
  let batch = 3usize;
  let active_mask: u32 = 0b101; // lane 1 inactive: state and outputs must stay untouched
  let no_map = LaneMask::identity(batch).physical_mask();

  // 1. conv_silu_b (k = 4)
  let (conv_dim, conv_k, in_stride) = (32usize, 4usize, 48usize);
  let st_len = conv_dim * (conv_k - 1);
  let conv_in = det(batch * in_stride, 101);
  let conv_w = det(conv_dim * conv_k, 102);
  let conv_st0 = det(batch * st_len, 103);
  let mut ref_out = vec![0.0f32; batch * conv_dim];
  let mut ref_st = conv_st0.clone();
  let b_in = gpu.upload(&conv_in).unwrap();
  let b_w = gpu.upload(&conv_w).unwrap();
  let b_st_bat = rw(&conv_st0);
  let b_out_bat = rw(&vec![-7.0f32; batch * conv_dim]);
  let r_out_bat = gpu.readback(batch * conv_dim);
  let r_st_bat = gpu.readback(batch * st_len);
  let mut g = Groups::new();
  let got_out = gpu
    .run(&mut g, &b_out_bat, &r_out_bat, batch * conv_dim, |p| {
      p.q35_conv_silu_b(
        &b_in,
        &b_w,
        &b_st_bat,
        &b_out_bat,
        batch,
        conv_dim,
        conv_k,
        in_stride,
        active_mask,
        no_map,
      );
    })
    .unwrap();
  let got_st = gpu.run(&mut g, &b_st_bat, &r_st_bat, batch * st_len, |_| {}).unwrap();
  for lane in [0usize, 2] {
    let li = gpu.upload(&conv_in[lane * in_stride..(lane + 1) * in_stride]).unwrap();
    let ls = rw(&conv_st0[lane * st_len..(lane + 1) * st_len]);
    let lo = gpu.buffer(conv_dim);
    let ro = gpu.readback(conv_dim);
    let rs = gpu.readback(st_len);
    let o = gpu
      .run(&mut g, &lo, &ro, conv_dim, |p| {
        p.q35_conv_silu(&li, &b_w, &ls, &lo, 1, conv_dim, conv_k, in_stride);
      })
      .unwrap();
    let s = gpu.run(&mut g, &ls, &rs, st_len, |_| {}).unwrap();
    ref_out[lane * conv_dim..(lane + 1) * conv_dim].copy_from_slice(&o);
    ref_st[lane * st_len..(lane + 1) * st_len].copy_from_slice(&s);
    assert!(max_diff(&got_out[lane * conv_dim..(lane + 1) * conv_dim], &o) < 1e-6);
    assert!(max_diff(&got_st[lane * st_len..(lane + 1) * st_len], &s) < 1e-6);
  }
  assert_eq!(&got_out[conv_dim..2 * conv_dim], vec![-7.0f32; conv_dim].as_slice());
  assert_eq!(&got_st[st_len..2 * st_len], &conv_st0[st_len..2 * st_len]);
  let _ = (ref_out, ref_st);

  // 2. gdn_recur_b (hd = 128)
  let (kh, hd, vh, ba_stride) = (2usize, 128usize, 4usize, 8usize);
  let cdim = (2 * kh + vh) * hd;
  let ssm_len = vh * hd * hd;
  let qkv = det(batch * cdim, 201);
  let mut ba = det(batch * ba_stride, 202);
  for lane in 0..batch {
    for h in 0..vh {
      ba[lane * ba_stride + h] = -0.1 * (h as f32 + 1.0);
      ba[lane * ba_stride + vh + h] = 0.25;
    }
  }
  let ssm0 = det(batch * ssm_len, 203);
  let b_qkv = gpu.upload(&qkv).unwrap();
  let b_ba = gpu.upload(&ba).unwrap();
  let b_ssm = rw(&ssm0);
  let b_o = rw(&vec![-9.0f32; batch * vh * hd]);
  let r_o = gpu.readback(batch * vh * hd);
  let r_s = gpu.readback(batch * ssm_len);
  let got_o = gpu
    .run(&mut g, &b_o, &r_o, batch * vh * hd, |p| {
      p.q35_gdn_recur_b(
        &b_qkv,
        &b_ba,
        &b_ssm,
        &b_o,
        batch,
        [cdim, kh, hd, vh, ba_stride, 0],
        active_mask,
        no_map,
      );
    })
    .unwrap();
  let got_s = gpu.run(&mut g, &b_ssm, &r_s, batch * ssm_len, |_| {}).unwrap();
  for lane in [0usize, 2] {
    let lq = gpu.upload(&qkv[lane * cdim..(lane + 1) * cdim]).unwrap();
    let lb = gpu.upload(&ba[lane * ba_stride..(lane + 1) * ba_stride]).unwrap();
    let ls = rw(&ssm0[lane * ssm_len..(lane + 1) * ssm_len]);
    let lo = gpu.buffer(vh * hd);
    let ro = gpu.readback(vh * hd);
    let rs = gpu.readback(ssm_len);
    let o = gpu
      .run(&mut g, &lo, &ro, vh * hd, |p| {
        p.q35_gdn_recur(&lq, &lb, &ls, &lo, 1, [cdim, kh, hd, vh, ba_stride]);
      })
      .unwrap();
    let s = gpu.run(&mut g, &ls, &rs, ssm_len, |_| {}).unwrap();
    assert!(max_diff(&got_o[lane * vh * hd..(lane + 1) * vh * hd], &o) < 1e-6);
    assert!(max_diff(&got_s[lane * ssm_len..(lane + 1) * ssm_len], &s) < 1e-6);
  }
  assert_eq!(&got_o[vh * hd..2 * vh * hd], vec![-9.0f32; vh * hd].as_slice());
  assert_eq!(&got_s[ssm_len..2 * ssm_len], &ssm0[ssm_len..2 * ssm_len]);

  // 3. attn_prep_b + attend_gated_b + combine_gated_b (lane 0 <= 256 keys, lane 2 > 256 keys)
  let (heads, kv_heads, ahd, rope_dim, cols, eps) =
    (4usize, 2usize, 64usize, 16usize, 320usize, 1e-6f32);
  let group = heads / kv_heads;
  let astride = heads * 2 * ahd + 2 * kv_heads * ahd;
  let kv_len = kv_heads * ahd * cols;
  let positions = [30usize, 12, 310];
  let max_n = positions[2] + 1;
  let rope = rope_table(10_000.0, rope_dim, cols);
  let w_heads = det(2 * ahd, 301);
  let qkv_step = det(batch * astride, 302);
  let mut pre_rows: Vec<Vec<f32>> = Vec::new();
  for (lane, &pos) in positions.iter().enumerate() {
    pre_rows.push(det(pos * astride, 310 + lane as u32));
  }
  let b_rope = gpu.upload(&rope).unwrap();
  let b_wh = gpu.upload(&w_heads).unwrap();
  let b_kv_bat = gpu.buffer(batch * kv_len);
  let b_qkv_bat = gpu.upload(&qkv_step).unwrap();
  let b_pos = gpu.upload(&positions.map(|x| f32::from_bits(x as u32))).unwrap();
  let b_part_bat = gpu.buffer(batch * attend_len(cols, heads, ahd));
  let b_ao_bat = rw(&vec![-5.0f32; batch * heads * ahd]);
  let r_ao_bat = gpu.readback(batch * heads * ahd);

  // Prefill each lane's single KV cache and copy into the flat batch KV buffer.
  let mut single_out: Vec<Vec<f32>> = vec![Vec::new(); batch];
  for (lane, &pos) in positions.iter().enumerate() {
    let b_pre = gpu.upload(&pre_rows[lane]).unwrap();
    let b_kv_s = gpu.buffer(kv_len);
    let b_q_s = gpu.upload(&qkv_step[lane * astride..(lane + 1) * astride]).unwrap();
    let b_p_s = gpu.buffer(attend_len(cols, heads, ahd));
    let b_o_s = gpu.buffer(heads * ahd);
    let r_o_s = gpu.readback(heads * ahd);
    let _ = gpu
      .run(&mut g, &b_kv_s, &r_o_s, 1, |p| {
        p.q35_attn_prep(
          &b_pre,
          &b_wh,
          &b_rope,
          &b_kv_s,
          pos,
          [heads, kv_heads, ahd, rope_dim, cols, 0, astride],
          eps,
        );
        p.q35_copy_u32(&b_kv_s, 0, &b_kv_bat, lane * kv_len, kv_len);
      })
      .unwrap();
    single_out[lane] = gpu
      .run(&mut g, &b_o_s, &r_o_s, heads * ahd, |p| {
        p.q35_attn_prep(
          &b_q_s,
          &b_wh,
          &b_rope,
          &b_kv_s,
          1,
          [heads, kv_heads, ahd, rope_dim, cols, pos, astride],
          eps,
        );
        p.q35_attend_gated(
          &b_q_s,
          &b_kv_s,
          (&b_p_s, attend_len(cols, heads, ahd)),
          &b_o_s,
          [pos + 1, cols],
          [1, astride],
          [heads, ahd, group],
        );
      })
      .unwrap();
  }
  let got_ao = gpu
    .run(&mut g, &b_ao_bat, &r_ao_bat, batch * heads * ahd, |p| {
      p.q35_attn_prep_b(
        &b_qkv_bat,
        &b_wh,
        &b_rope,
        &b_kv_bat,
        &b_pos,
        batch,
        [heads, kv_heads, ahd, rope_dim, cols, astride],
        eps,
        active_mask,
        no_map,
      );
      p.q35_attend_gated_b(
        &b_qkv_bat,
        &b_kv_bat,
        &b_part_bat,
        &b_ao_bat,
        &b_pos,
        batch,
        [max_n, cols, astride],
        [heads, ahd, group],
        active_mask,
        no_map,
      );
    })
    .unwrap();
  for lane in [0usize, 2] {
    let diff = max_diff(&got_ao[lane * heads * ahd..(lane + 1) * heads * ahd], &single_out[lane]);
    assert!(diff < 1e-5, "attn lane {lane} diff {diff}");
  }
  assert_eq!(&got_ao[heads * ahd..2 * heads * ahd], vec![-5.0f32; heads * ahd].as_slice());

  // 4. argmax_b (2-stage, padding stride > n, lowest-ID tie break, n > 4096 and non-multiple-of-4)
  let (n, stride) = (5003usize, 5056usize);
  let mut logits = vec![-1.0f32; batch * stride];
  logits[42] = 5.0;
  logits[43] = 5.0; // tie -> must pick 42
  logits[5002] = -0.5;
  logits[stride + 10] = 9.0; // inactive lane
  logits[2 * stride + 4999] = 3.25;
  let b_logits = gpu.upload(&logits).unwrap();
  let b_ids = rw(&[99u32, 88u32, 77u32].map(f32::from_bits));
  let b_scratch = gpu.buffer(batch * crate::gpu::Q35_ARGMAX_PARTS * 2);
  let r_ids = gpu.readback(batch);
  let got_ids = gpu
    .run(&mut g, &b_ids, &r_ids, batch, |p| {
      p.q35_argmax_b(&b_logits, &b_scratch, &b_ids, batch, n, stride, 0, active_mask);
    })
    .unwrap();
  assert_eq!(got_ids.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vec![42, 88, 4999]);

  // 5. inc_pos respects active_mask.
  let b_pos2 = rw(&[10u32, 20u32, 30u32].map(f32::from_bits));
  let r_pos2 = gpu.readback(batch);
  let got_pos2 = gpu
    .run(&mut g, &b_pos2, &r_pos2, batch, |p| {
      p.q35_inc_pos(&b_pos2, batch, active_mask);
    })
    .unwrap();
  assert_eq!(got_pos2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vec![11, 20, 31]);
}

#[test]
fn repeat_loop_detector_trims_and_ignores_normal_text() {
  // 4-token span repeated 4 times -> trim 3 trailing duplicates.
  let mut t: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
  assert_eq!(lanes::repeat_loop_trim(&t, 4, 12, 4), Some(4));
  // 8-token span repeated 4 times.
  let span: Vec<u32> = (10..18).collect();
  t = span.iter().copied().cycle().take(32).collect();
  assert_eq!(lanes::repeat_loop_trim(&t, 4, 12, 4), Some(8));
  // 3 repeats is not enough.
  let three: Vec<u32> = vec![5, 6, 7, 8].into_iter().cycle().take(12).collect();
  assert_eq!(lanes::repeat_loop_trim(&three, 4, 12, 4), None);
  // Short / normal text should not be trimmed.
  assert_eq!(lanes::repeat_loop_trim(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 4, 12, 4), None);
  let normal: Vec<u32> = (0u32..40).collect();
  assert_eq!(lanes::repeat_loop_trim(&normal, 4, 12, 4), None);
}

#[test]
fn lane_map_packs_up_to_32_lanes() {
  let full = LaneMask::identity(32);
  assert_eq!(full.len(), 32);
  assert_eq!(full.compact_mask(), u32::MAX);
  assert_eq!(full.physical_mask(), u32::MAX);

  let sparse = LaneMask::from_lanes(&[5, 12, 20, 31]);
  assert_eq!(sparse.len(), 4);
  assert_eq!(sparse.compact_mask(), 0b1111);
  assert_eq!(sparse.physical_mask(), (1 << 5) | (1 << 12) | (1 << 20) | (1 << 31));
  let mut got = Vec::new();
  sparse.for_each_lane(|row, lane| got.push((row, lane)));
  assert_eq!(got, vec![(0, 5), (1, 12), (2, 20), (3, 31)]);

  let lane = |item| Some(lanes::ActiveLane { item, cur_tok: 0, pos: 0, limit: 4 });
  let slots: Vec<_> = (0..32).map(|i| if i % 3 == 1 { lane(i) } else { None }).collect();
  let from_slots = LaneMask::from_slots(&slots);
  let expected: Vec<(usize, usize)> = (0..32).filter(|i| i % 3 == 1).enumerate().collect();
  let mut actual = Vec::new();
  from_slots.for_each_lane(|row, lane| actual.push((row, lane)));
  assert_eq!(actual, expected);
  assert_eq!(from_slots.physical_mask(), lanes::active_mask(&slots));
}

#[test]
fn batch_lanes_scale_with_vram_and_keep_8_gib_safe() {
  use crate::gpu::Vram;

  let gib = |n: u64| Vram::Known(n << 30);
  assert_eq!(batch_lanes(Vram::Unknown, 32), 8);
  assert_eq!(batch_lanes(Vram::AtMost(16 << 30), 32), 8);
  assert_eq!(batch_lanes(gib(4), 32), 8);
  assert_eq!(batch_lanes(gib(8), 32), 8);
  assert_eq!(batch_lanes(gib(11), 32), 8);
  assert_eq!(batch_lanes(gib(12), 32), 12);
  assert_eq!(batch_lanes(gib(16), 32), 16);
  assert_eq!(batch_lanes(gib(24), 32), 24);
  assert_eq!(batch_lanes(gib(32), 32), 32);
  assert_eq!(batch_lanes(gib(64), 32), 32);
  // Explicit caps are honored, and huge requests never pass 32.
  assert_eq!(batch_lanes(gib(24), 1), 1);
  assert_eq!(batch_lanes(gib(24), 4), 4);
  assert_eq!(batch_lanes(gib(12), 8), 8);
  assert_eq!(batch_lanes(gib(32), 12), 12);
  assert_eq!(batch_lanes(gib(64), 100), 32);
}

#[test]
fn cap_lanes_for_binding_shrinks_wide_prefill_below_limit() {
  // Qwen3.5-4B: d_ff = 9216, so h is 2 * 9216 = 18432 f32/row (72 KiB/row).
  // 32 prompts of 1024 tokens need 32768 * 18432 * 4 = 2.25 GiB, past Vulkan's <2 GiB binding cap.
  let lens = vec![1024usize; 32];
  let row_elems = 2 * 9216;
  let max_binding = (2u64 << 30) - 4;
  let capped = cap_lanes_for_binding(&lens, 32, row_elems, 1024, max_binding);
  assert!(capped < 32 && capped >= 16, "got {capped}");
  let r = (capped * 1024).next_multiple_of(64);
  assert!((r * row_elems * 4) as u64 <= max_binding);

  // Per-lane cap shrinks lanes too (e.g., large KV slice per lane).
  assert_eq!(cap_lanes_for_binding(&[64; 16], 16, 1024, 1 << 26, 1u64 << 30), 4);
  // Single lane stops at 1 even when one row alone exceeds the cap.
  assert_eq!(cap_lanes_for_binding(&[1024], 4, row_elems, 1024, 4096), 1);
}

#[test]
fn ahead_shrinks_with_lanes_and_watchdog_risk() {
  assert_eq!(decode_ahead(1, false), 4);
  assert_eq!(decode_ahead(8, false), 4);
  assert_eq!(decode_ahead(8, true), 4);
  assert_eq!(decode_ahead(12, false), 2);
  assert_eq!(decode_ahead(16, false), 2);
  assert_eq!(decode_ahead(24, false), 1);
  assert_eq!(decode_ahead(32, false), 1);
  assert_eq!(decode_ahead(12, true), 1);
}

#[test]
fn batched_lane_map_past_8_matches_single_lanes_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  let batch = 12usize;
  let (conv_dim, conv_k, in_stride) = (32usize, 4usize, 48usize);
  let st_len = conv_dim * (conv_k - 1);
  let conv_in = det(batch * in_stride, 401);
  let conv_w = det(conv_dim * conv_k, 402);
  let conv_st0 = det(batch * st_len, 403);
  let phys = [1usize, 5, 11];
  let map = LaneMask::from_lanes(&phys);
  let rows = map.len();
  // Batched rows are compact: row i holds physical lane phys[i]'s input.
  let mut compact_in = vec![0.0f32; rows * in_stride];
  for (i, &lane) in phys.iter().enumerate() {
    compact_in[i * in_stride..(i + 1) * in_stride]
      .copy_from_slice(&conv_in[lane * in_stride..(lane + 1) * in_stride]);
  }
  let b_in = gpu.upload(&compact_in).unwrap();
  let b_w = gpu.upload(&conv_w).unwrap();
  let b_st = gpu.buffer(batch * st_len);
  gpu.write(&b_st, &conv_st0);
  let b_out = gpu.buffer(batch * conv_dim);
  gpu.write(&b_out, &vec![-7.0f32; batch * conv_dim]);
  let r_out = gpu.readback(batch * conv_dim);
  let r_st = gpu.readback(batch * st_len);
  let mut g = Groups::new();
  let got_out = gpu
    .run(&mut g, &b_out, &r_out, batch * conv_dim, |p| {
      p.q35_conv_silu_b(
        &b_in,
        &b_w,
        &b_st,
        &b_out,
        batch,
        conv_dim,
        conv_k,
        in_stride,
        map.compact_mask(),
        map.physical_mask(),
      );
    })
    .unwrap();
  let got_st = gpu.run(&mut g, &b_st, &r_st, batch * st_len, |_| {}).unwrap();
  for (i, &lane) in phys.iter().enumerate() {
    let li = gpu.upload(&conv_in[lane * in_stride..(lane + 1) * in_stride]).unwrap();
    let ls = gpu.buffer(st_len);
    gpu.write(&ls, &conv_st0[lane * st_len..(lane + 1) * st_len]);
    let lo = gpu.buffer(conv_dim);
    let ro = gpu.readback(conv_dim);
    let rs = gpu.readback(st_len);
    let o = gpu
      .run(&mut g, &lo, &ro, conv_dim, |p| {
        p.q35_conv_silu(&li, &b_w, &ls, &lo, 1, conv_dim, conv_k, in_stride);
      })
      .unwrap();
    let s = gpu.run(&mut g, &ls, &rs, st_len, |_| {}).unwrap();
    // Output is written at compact row i; state at physical lane.
    assert!(max_diff(&got_out[i * conv_dim..(i + 1) * conv_dim], &o) < 1e-6);
    assert!(max_diff(&got_st[lane * st_len..(lane + 1) * st_len], &s) < 1e-6);
  }
  for i in rows..batch {
    assert_eq!(&got_out[i * conv_dim..(i + 1) * conv_dim], vec![-7.0f32; conv_dim].as_slice());
  }
  for lane in 0..batch {
    if !phys.contains(&lane) {
      assert_eq!(
        &got_st[lane * st_len..(lane + 1) * st_len],
        &conv_st0[lane * st_len..(lane + 1) * st_len]
      );
    }
  }
}

#[test]
fn generate_batch_stream_refills_and_matches_single_lane() {
  let Ok(gpu) = Gpu::new(false, None) else { return };
  let Some(path) = std::env::var_os("WAVO_QWEN35_TEST_GGUF") else { return };
  let g = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
  let cfg = Config::load(&g).unwrap();
  let model = GpuModel::load(&gpu, &g, cfg.clone()).unwrap();
  let max_seq = 64usize;
  let table = rope_table(cfg.rope_theta, cfg.rope_dim, max_seq);

  // 10 prompts with varying lengths/caps to force continuous refill across 4 lanes.
  let prompts: Vec<Vec<u32>> = vec![
    vec![1, 2, 3, 4, 5],
    vec![1, 2],
    vec![1, 2, 3, 4, 5, 6, 7, 8],
    vec![1, 2, 3],
    vec![1, 2, 3, 4, 5, 6],
    vec![1, 2, 3, 4],
    vec![1, 2, 3, 4, 5, 6, 7],
    vec![1, 2],
    vec![1, 2, 3, 4, 5],
    vec![1, 2, 3],
  ];
  let caps: Vec<usize> = vec![5, 2, 7, 1, 4, 3, 6, 2, 5, 3];
  let refs: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();
  let stream = model.generate_batch_stream(&gpu, &refs, &caps, 4, |_| false, &table).unwrap();
  assert_eq!(stream.len(), prompts.len());
  for (i, prompt) in prompts.iter().enumerate() {
    let single =
      model.generate_batch(&gpu, &[prompt.as_slice()], caps[i], |_| false, &table).unwrap();
    assert_eq!(stream[i], single[0], "mismatch at prompt {i}");
  }
}
