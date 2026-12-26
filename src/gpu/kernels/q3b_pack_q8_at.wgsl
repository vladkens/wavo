// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Quantizes `p.rows` of F32 K/V rows into per-32-element Q8_0 KV cache for `p.lane`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kv_heads = p.kv_heads;
  let hd = p.hd;
  let cols = p.cols;
  let pos = p.pos + wg.x;
  let src_off = p.src_off;
  let stride = p.stride;
  let lane = p.lane;
  let quads = hd / 4u;
  let kv_quads = kv_heads * quads;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let total_k = kv_heads * sc_pairs;
  let is_v = wg.y >= total_k;
  let y = select(wg.y, wg.y - total_k, is_v);
  let kh = y / sc_pairs;
  let sp = y % sc_pairs;
  let dim0 = sp * 64u;
  let row_base = wg.x * stride + src_off + select(0u, kv_heads * hd, is_v) + kh * hd;
  var val = 0.0;
  if ((dim0 + lid) < hd) {
    val = pq8_x[row_base + dim0 + lid];
  }
  q8_quantize_pair(val, lid);

  let kv_lane = lane * 2u * kv_quads * cols;
  let sc_lane = lane * 2u * kv_heads * sc_pairs * cols;
  let q_base = sp * 16u;
  if (lid < 16u && q_base + lid < quads) {
    let word = q8_pack_quad(lid);
    if (!is_v) {
      pq8_kv[kv_lane + kh * quads * cols + (q_base + lid) * cols + pos] = word;
    } else {
      pq8_kv[kv_lane + kv_quads * cols + pos * kv_quads + kh * quads + q_base + lid] = word;
    }
  }
  if (lid == 0u) {
    let packed = q8_pack_scales(dim0, hd);
    if (!is_v) {
      pq8_sc[sc_lane + kh * sc_pairs * cols + sp * cols + pos] = packed;
    } else {
      pq8_sc[sc_lane + kv_heads * sc_pairs * cols + (pos * kv_heads + kh) * sc_pairs + sp] =
        packed;
    }
  }
}
