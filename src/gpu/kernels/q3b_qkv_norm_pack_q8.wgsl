// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched Q/K RMSNorm + RoPE (in place on compact `qnp_x`) and per-32-element Q8_0 KV pack.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.heads;
  let kv_heads = p.kv_heads;
  let hd = p.hd;
  let cols = p.cols;
  let stride = p.stride;
  let rope_first = q3b_rs_rope_first(p.rope) != 0u;
  let no_norm = q3b_rs_no_norm(p.rope) != 0u;
  let rope_dim = q3b_rs_rope_dim(p.rope);
  let compact = wg.y;
  let phys = lane_phys(p.lane_map, compact, 16u);
  let head = wg.x;
  let pos = qnp_pos[phys];
  let quads = hd / 4u;
  let kv_quads = kv_heads * quads;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let kv_lane = phys * 2u * kv_quads * cols;
  let sc_lane = phys * 2u * kv_heads * sc_pairs * cols;

  let is_v = head >= heads + kv_heads;
  if (!is_v) {
    if (!qnp_norm_rope(
      head,
      head >= heads,
      compact,
      pos,
      heads,
      hd,
      rope_dim,
      stride,
      p.eps,
      rope_first,
      no_norm,
      lid,
    )) {
      return;
    }
  }
  let idx = select(head - heads, head - (heads + kv_heads), is_v);
  let v_src = compact * stride + (heads + kv_heads + idx) * hd;
  let dst = select(
    kv_lane + idx * quads * cols + pos,
    kv_lane + kv_quads * cols + pos * kv_quads + idx * quads,
    is_v,
  );
  let d_stride = select(cols, 1u, is_v);
  let s_dst = select(
    sc_lane + idx * sc_pairs * cols + pos,
    sc_lane + kv_heads * sc_pairs * cols + (pos * kv_heads + idx) * sc_pairs,
    is_v,
  );
  let s_stride = select(cols, 1u, is_v);
  for (var sp = 0u; sp < sc_pairs; sp++) {
    let dim0 = sp * 64u;
    var val = 0.0;
    if ((dim0 + lid) < hd) {
      val = select(qnp_tmp[dim0 + lid], qnp_x[v_src + dim0 + lid], is_v);
    }
    q8_quantize_pair(val, lid);
    let q_base = sp * 16u;
    if (lid < 16u && q_base + lid < quads) {
      qnp_kv[dst + (q_base + lid) * d_stride] = q8_pack_quad(lid);
    }
    if (lid == 0u) {
      qnp_sc[s_dst + sp * s_stride] = q8_pack_scales(dim0, hd);
    }
    if (sp + 1u < sc_pairs) {
      workgroupBarrier();
    }
  }
}
