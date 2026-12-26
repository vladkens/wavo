// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Q/K RMSNorm + partial NeoX RoPE + F16 KV pack helper (expects `ap_*` bindings, `sum64`, `rope_rot`, `pack_half2`).

var<workgroup> ap_tmp: array<f32, 256>;

fn attn_prep_impl(
  h: u32,
  row_base: u32,
  p_pos: u32,
  kv_lane_idx: u32,
  heads: u32,
  kvh: u32,
  hd: u32,
  rope_dim: u32,
  cols: u32,
  eps: f32,
  lid: u32,
) {
  let half_rot = rope_dim / 2u;
  let q_total = heads * 2u * hd;
  let kv_len = kvh * hd;
  let pairs = hd / 2u;
  let kv_pairs = kvh * pairs;
  let kv_lane = kv_lane_idx * kvh * hd * cols;

  if (h >= heads + kvh) {
    let vh = h - heads - kvh;
    let src = row_base + q_total + kv_len + vh * hd;
    let dst = kv_lane + kv_pairs * cols + p_pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      ap_kv[dst + i] = pack_half2(ap_qkv[src + 2u * i], ap_qkv[src + 2u * i + 1u]);
    }
    return;
  }

  let is_k = h >= heads;
  let idx = select(h, h - heads, is_k);
  let at = row_base + select(idx * 2u * hd, q_total + idx * hd, is_k);
  let w_off = select(0u, hd, is_k);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = ap_qkv[at + i];
    s += v * v;
  }
  let inv = inverseSqrt(sum64(s, lid) / f32(hd) + eps);
  let t = p_pos * rope_dim;
  for (var i = lid; i < half_rot; i += 64u) {
    let rot = rope_rot(
      ap_qkv[at + i] * inv * ap_w[w_off + i],
      ap_qkv[at + half_rot + i] * inv * ap_w[w_off + half_rot + i],
      ap_rope[t + i],
      ap_rope[t + half_rot + i],
    );
    if (is_k) {
      ap_tmp[i] = rot.x;
      ap_tmp[half_rot + i] = rot.y;
    } else {
      ap_qkv[at + i] = rot.x;
      ap_qkv[at + half_rot + i] = rot.y;
    }
  }
  for (var i = rope_dim + lid; i < hd; i += 64u) {
    let val = ap_qkv[at + i] * inv * ap_w[w_off + i];
    if (is_k) {
      ap_tmp[i] = val;
    } else {
      ap_qkv[at + i] = val;
    }
  }
  if (is_k) {
    workgroupBarrier();
    let dst_base = kv_lane + idx * pairs * cols + p_pos;
    for (var i = lid; i < pairs; i += 64u) {
      ap_kv[dst_base + i * cols] = pack_half2(ap_tmp[2u * i], ap_tmp[2u * i + 1u]);
    }
  }
}
