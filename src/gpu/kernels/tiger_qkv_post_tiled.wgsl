// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Coalesced shared-memory tiled Q/K/V PReLU + LayerNorm4D(eps=1e-5) for head_stride <= 48.

// Padded stride 49 eliminates bank conflicts on 32x48 Q/K/V tile transposes (gcd(49, 32) == 1).
var<workgroup> qkv_tile: array<f32, 1568>; // 32 * 49
var<workgroup> hp_lds: array<f32, 99>;     // 2 * 48 + 3

fn ln_in_lds(row_l: u32, n: u32, inv_n: f32, w_off: u32, b_off: u32, alpha: f32) {
  var sum = 0.0;
  for (var ch = 0u; ch < n; ch++) {
    let v = prelu_val(qkv_tile[row_l + ch], alpha);
    qkv_tile[row_l + ch] = v;
    sum += v;
  }
  let mean = sum * inv_n;
  var sq = 0.0;
  for (var ch = 0u; ch < n; ch++) {
    let diff = qkv_tile[row_l + ch] - mean;
    sq += diff * diff;
  }
  let rstd = inverseSqrt(sq * inv_n + 1e-5);
  for (var ch = 0u; ch < n; ch++) {
    qkv_tile[row_l + ch] = (qkv_tile[row_l + ch] - mean) * rstd * hp_lds[w_off + ch] + hp_lds[b_off + ch];
  }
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
  let head_stride = 2u * hc + vh;
  let h_off = head_idx * head_stride;
  let hp_len = 2u * head_stride + 3u;
  let hp_base = head_idx * hp_len;

  let s0 = wg.x * 32u;
  let o = wg.y;
  let qk_dim = other_len * hc;
  let v_dim = other_len * vh;
  let seq_len_n = ((seq_len + 63u) / 64u) * 64u;
  let v_dim_n = ((v_dim + 63u) / 64u) * 64u;

  if (lid < hp_len) {
    hp_lds[lid] = qp_hp[hp_base + lid];
  }
  let r_grp = lid / 64u;
  let c_lane = lid % 64u;
  let o_row_base = o * seq_len * qkv_all_n + h_off;
  for (var rb = 0u; rb < 32u; rb += 4u) {
    let r = rb + r_grp;
    let s = s0 + r;
    if (s < seq_len && c_lane < head_stride) {
      qkv_tile[r * 49u + c_lane] = qp_in[o_row_base + s * qkv_all_n + c_lane];
    }
  }
  workgroupBarrier();

  let qw_off = 0u;
  let qb_off = hc;
  let kw_off = 2u * hc;
  let kb_off = 3u * hc;
  let vw_off = 4u * hc;
  let vb_off = vw_off + vh;
  let qp_alpha = hp_lds[vb_off + vh];
  let kp_alpha = hp_lds[vb_off + vh + 1u];
  let vp_alpha = hp_lds[vb_off + vh + 2u];
  let inv_hc = 1.0 / f32(hc);
  let inv_vh = 1.0 / f32(vh);

  if (lid < 32u) {
    if (s0 + lid < seq_len) {
      ln_in_lds(lid * 49u, hc, inv_hc, qw_off, qb_off, qp_alpha);
    }
  } else if (lid < 64u) {
    let r = lid - 32u;
    if (s0 + r < seq_len) {
      ln_in_lds(r * 49u + hc, hc, inv_hc, kw_off, kb_off, kp_alpha);
    }
  } else if (lid < 96u) {
    let r = lid - 64u;
    if (s0 + r < seq_len) {
      ln_in_lds(r * 49u + 2u * hc, vh, inv_vh, vw_off, vb_off, vp_alpha);
    }
  }
  workgroupBarrier();

  let r_qk = lid / 32u;
  let c_qk = lid % 32u;
  if (c_qk < hc) {
    for (var rb = 0u; rb < 32u; rb += 8u) {
      let r = rb + r_qk;
      let s = s0 + r;
      if (s < seq_len) {
        let dst = s * qk_dim_p + o * hc + c_qk;
        qp_q[dst] = qkv_tile[r * 49u + c_qk];
        qp_k[dst] = qkv_tile[r * 49u + hc + c_qk];
      }
    }
  }

  let r_v = lid % 32u;
  let c_v0 = lid / 32u;
  let s_v = s0 + r_v;
  if (s_v < seq_len) {
    let lds_v_base = r_v * 49u + 2u * hc;
    let vt_o_base = o * vh * seq_len_k + s_v;
    for (var ch = c_v0; ch < vh; ch += 8u) {
      qp_vt[vt_o_base + ch * seq_len_k] = qkv_tile[lds_v_base + ch];
    }
  }

  if (o == 0u && qk_dim_p > qk_dim) {
    for (var rb = 0u; rb < 32u; rb += 8u) {
      let s = s0 + rb + r_qk;
      if (s < seq_len) {
        for (var ch = qk_dim + c_qk; ch < qk_dim_p; ch += 32u) {
          let dst = s * qk_dim_p + ch;
          qp_q[dst] = 0.0;
          qp_k[dst] = 0.0;
        }
      }
    }
  }

  if (s0 + 32u >= seq_len && seq_len_k > seq_len) {
    for (var ch = c_v0; ch < vh; ch += 8u) {
      let row = (o * vh + ch) * seq_len_k;
      for (var sp = seq_len + r_v; sp < seq_len_k; sp += 32u) {
        qp_vt[row + sp] = 0.0;
      }
    }
  }

  zero_qkv_pad(
    (wg.y * nwg.x + wg.x) * WG + lid,
    nwg.x * nwg.y * WG,
    seq_len,
    seq_len_n,
    qk_dim_p,
    v_dim,
    v_dim_n,
    seq_len_k,
  );
}
