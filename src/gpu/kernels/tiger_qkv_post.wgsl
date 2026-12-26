// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Generic fallback for Q/K/V PReLU + LayerNorm4D(eps=1e-5) when 2*hc + vh > 48.

fn qkv_ln_stats(base: u32, len: u32, inv_len: f32, alpha: f32) -> vec2<f32> {
  var sum = 0.0;
  for (var ch = 0u; ch < len; ch++) {
    sum += prelu_val(qp_in[base + ch], alpha);
  }
  let mean = sum * inv_len;
  var sq = 0.0;
  for (var ch = 0u; ch < len; ch++) {
    let d = prelu_val(qp_in[base + ch], alpha) - mean;
    sq += d * d;
  }
  return vec2(mean, inverseSqrt(sq * inv_len + 1e-5));
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let seq_len = p.seq_len;
  let other_len = p.other_len;
  let hc = p.hc;
  let vh = p.vh;
  let qkv_all_n = p.qkv_all_n;
  let qk_dim_p = p.qk_dim_p;
  let seq_len_k = p.seq_len_k;
  let head_idx = p.head_idx;
  let total = other_len * seq_len;
  let qk_dim = other_len * hc;
  let v_dim = other_len * vh;
  let seq_len_n = ((seq_len + 63u) / 64u) * 64u;
  let v_dim_n = ((v_dim + 63u) / 64u) * 64u;

  let idx = (wg.y * 65535u + wg.x) * WG + lid;
  let thread_stride = nwg.x * nwg.y * WG;

  let head_stride = 2u * hc + vh;
  let h_off = head_idx * head_stride;
  let hp_base = head_idx * (2u * head_stride + 3u);
  let qw_off = hp_base;
  let qb_off = qw_off + hc;
  let kw_off = qb_off + hc;
  let kb_off = kw_off + hc;
  let vw_off = kb_off + hc;
  let vb_off = vw_off + vh;
  let qp_alpha = qp_hp[vb_off + vh];
  let kp_alpha = qp_hp[vb_off + vh + 1u];
  let vp_alpha = qp_hp[vb_off + vh + 2u];

  if (idx < total) {
    let o = idx / seq_len;
    let s = idx - o * seq_len;
    let row_base = idx * qkv_all_n + h_off;
    let inv_hc = 1.0 / f32(hc);
    let inv_vh = 1.0 / f32(vh);

    let q_mv = qkv_ln_stats(row_base, hc, inv_hc, qp_alpha);
    let q_dst = s * qk_dim_p + o * hc;
    for (var ch = 0u; ch < hc; ch++) {
      let v = prelu_val(qp_in[row_base + ch], qp_alpha);
      qp_q[q_dst + ch] = (v - q_mv.x) * q_mv.y * qp_hp[qw_off + ch] + qp_hp[qb_off + ch];
    }

    let k_mv = qkv_ln_stats(row_base + hc, hc, inv_hc, kp_alpha);
    for (var ch = 0u; ch < hc; ch++) {
      let v = prelu_val(qp_in[row_base + hc + ch], kp_alpha);
      qp_k[q_dst + ch] = (v - k_mv.x) * k_mv.y * qp_hp[kw_off + ch] + qp_hp[kb_off + ch];
    }

    if (o == 0u) {
      for (var ch = qk_dim; ch < qk_dim_p; ch++) {
        qp_q[s * qk_dim_p + ch] = 0.0;
        qp_k[s * qk_dim_p + ch] = 0.0;
      }
    }

    let v_base = row_base + 2u * hc;
    let v_mv = qkv_ln_stats(v_base, vh, inv_vh, vp_alpha);
    let vt_col_base = o * vh * seq_len_k + s;
    for (var ch = 0u; ch < vh; ch++) {
      let v = prelu_val(qp_in[v_base + ch], vp_alpha);
      qp_vt[vt_col_base + ch * seq_len_k] =
        (v - v_mv.x) * v_mv.y * qp_hp[vw_off + ch] + qp_hp[vb_off + ch];
    }

    if (s == 0u && seq_len_k > seq_len) {
      for (var ch = 0u; ch < vh; ch++) {
        let row = (o * vh + ch) * seq_len_k;
        for (var sp = seq_len; sp < seq_len_k; sp++) {
          qp_vt[row + sp] = 0.0;
        }
      }
    }
  }

  zero_qkv_pad(idx, thread_stride, seq_len, seq_len_n, qk_dim_p, v_dim, v_dim_n, seq_len_k);
}
