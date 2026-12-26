// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared per-32-element Q8_0 KV quantization helper (expects `to_half`, `max32`).

// Clamps to finite binary16 max so extreme outliers never pack `inf` scales and poison softmax.
fn half_scale(amax: f32) -> f32 {
  return to_half(min(amax / 127.0, 65504.0));
}

fn pack_i8x4(a: i32, b: i32, c: i32, d: i32) -> u32 {
  return (u32(a) & 0xffu)
    | ((u32(b) & 0xffu) << 8u)
    | ((u32(c) & 0xffu) << 16u)
    | ((u32(d) & 0xffu) << 24u);
}

var<workgroup> q8_abs: array<f32, 64>;
var<workgroup> q8_q: array<i32, 64>;

fn q8_quantize_pair(val: f32, lid: u32) {
  let sc = half_scale(max32(abs(val), lid));
  let inv = select(0.0, 1.0 / sc, sc > 0.0);
  q8_q[lid] = clamp(i32(round(val * inv)), -127, 127);
  if ((lid & 31u) == 0u) {
    q8_abs[lid & 32u] = sc;
  }
  workgroupBarrier();
}

fn q8_pack_quad(lid: u32) -> u32 {
  return pack_i8x4(q8_q[4u * lid], q8_q[4u * lid + 1u], q8_q[4u * lid + 2u], q8_q[4u * lid + 3u]);
}

fn q8_pack_scales(dim0: u32, hd: u32) -> u32 {
  return pack2x16float(vec2(q8_abs[0], select(0.0, q8_abs[32], dim0 + 32u < hd)));
}
