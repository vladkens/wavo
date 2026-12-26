// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Q/K RMSNorm + RoPE helper for `q3b_qkv_norm_pack*` (expects `qnp_*`, `sum64`, `rope_rot`).

var<workgroup> qnp_tmp: array<f32, 256>;

fn qnp_norm_rope(
  head: u32,
  is_k: bool,
  compact: u32,
  pos: u32,
  heads: u32,
  hd: u32,
  rope_dim: u32,
  stride: u32,
  eps: f32,
  rope_first: bool,
  no_norm: bool,
  lid: u32,
) -> bool {
  let base = compact * stride + head * hd;
  let w_off = select(0u, hd, is_k);

  if (hd == 128u && rope_dim == 128u) {
    let i0 = select(lid, 2u * lid, no_norm);
    let i1 = select(lid + 64u, 2u * lid + 1u, no_norm);
    let x0 = qnp_x[base + i0];
    let x1 = qnp_x[base + i1];
    let inv = select(inverseSqrt(sum64(x0 * x0 + x1 * x1, lid) / 128.0 + eps), 1.0, no_norm);
    let tbl = pos * 128u;
    let co = qnp_rope[tbl + lid];
    let si = qnp_rope[tbl + 64u + lid];
    let w0 = select(qnp_w[w_off + lid], 1.0, no_norm);
    let w1 = select(qnp_w[w_off + 64u + lid], 1.0, no_norm);
    var r0: f32;
    var r1: f32;
    if (rope_first) {
      let rot = rope_rot(x0 * inv, x1 * inv, co, si);
      r0 = rot.x * w0;
      r1 = rot.y * w1;
    } else {
      let rot = rope_rot(x0 * inv * w0, x1 * inv * w1, co, si);
      r0 = rot.x;
      r1 = rot.y;
    }
    if (!is_k) {
      qnp_x[base + i0] = r0;
      qnp_x[base + i1] = r1;
      return false;
    }
    qnp_tmp[i0] = r0;
    qnp_tmp[i1] = r1;
    workgroupBarrier();
    return true;
  }

  var ss = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = qnp_x[base + i];
    qnp_tmp[i] = v;
    ss += v * v;
  }
  let inv = select(inverseSqrt(sum64(ss, lid) / f32(hd) + eps), 1.0, no_norm);
  workgroupBarrier();

  let half = rope_dim / 2u;
  let tbl = pos * rope_dim;
  if (rope_first) {
    for (var i = lid; i < hd; i += 64u) {
      qnp_tmp[i] *= inv;
    }
  } else {
    for (var i = lid; i < hd; i += 64u) {
      qnp_tmp[i] = qnp_tmp[i] * inv * select(qnp_w[w_off + i], 1.0, no_norm);
    }
  }
  workgroupBarrier();
  for (var i = lid; i < half; i += 64u) {
    let i0 = select(i, 2u * i, no_norm);
    let i1 = select(i + half, 2u * i + 1u, no_norm);
    let rot = rope_rot(qnp_tmp[i0], qnp_tmp[i1], qnp_rope[tbl + i], qnp_rope[tbl + half + i]);
    qnp_tmp[i0] = rot.x;
    qnp_tmp[i1] = rot.y;
  }
  workgroupBarrier();
  if (rope_first) {
    for (var i = lid; i < hd; i += 64u) {
      let v = qnp_tmp[i] * select(qnp_w[w_off + i], 1.0, no_norm);
      qnp_tmp[i] = v;
      if (!is_k) {
        qnp_x[base + i] = v;
      }
    }
  } else if (!is_k) {
    for (var i = lid; i < hd; i += 64u) {
      qnp_x[base + i] = qnp_tmp[i];
    }
  }
  if (is_k) {
    workgroupBarrier();
    return true;
  }
  return false;
}
