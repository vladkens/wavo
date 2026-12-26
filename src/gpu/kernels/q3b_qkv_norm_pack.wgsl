// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched Q/K RMSNorm + RoPE (in place on compact `qnp_x`) and F16 KV pack.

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
  let pairs = hd / 2u;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = phys * 2u * kv_pairs * cols;

  if (head >= heads + kv_heads) {
    let vh = head - (heads + kv_heads);
    let src = compact * stride + (heads + kv_heads + vh) * hd;
    let dst = kv_lane + kv_pairs * cols + pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      qnp_kv[dst + i] = pack_half2(qnp_x[src + 2u * i], qnp_x[src + 2u * i + 1u]);
    }
    return;
  }

  let is_k = head >= heads;
  if (!qnp_norm_rope(
    head,
    is_k,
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
  let kh = head - heads;
  let dst_base = kv_lane + kh * pairs * cols + pos;
  for (var i = lid; i < pairs; i += 64u) {
    qnp_kv[dst_base + i * cols] = pack_half2(qnp_tmp[2u * i], qnp_tmp[2u * i + 1u]);
  }
}
