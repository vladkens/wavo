// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared portable helpers for DBS-TIGER-DnR separator kernels (FXC-safe, no f16/subgroups).

fn chan_merge(acc: vec3<f32>, n2: f32, m2: f32, v2: f32) -> vec3<f32> {
  if (n2 <= 0.0) {
    return acc;
  }
  if (acc.x == 0.0) {
    return vec3(n2, m2, v2);
  }
  let tot = acc.x + n2;
  let delta = m2 - acc.y;
  return vec3(tot, acc.y + delta * (n2 / tot), acc.z + v2 + delta * delta * (acc.x * n2 / tot));
}

fn chan_push_shifted(t: vec3<f32>, s: vec3<f32>, len: u32, inv_l: f32) -> vec3<f32> {
  return chan_merge(t, f32(len), s.x + s.y * inv_l, max(s.z - s.y * s.y * inv_l, 0.0));
}

fn pack_f16x2(v: vec2<f32>) -> u32 {
  return pack2x16float(clamp(v, vec2(-65504.0), vec2(65504.0)));
}

// Collapse 2 equal-length shifted channel accumulators (len, inv_l) -> vec2(mean, m2).
fn collapse_vec2_moments(anchor: vec2<f32>, s1: vec2<f32>, s2: vec2<f32>, len: u32, inv_l: f32) -> vec2<f32> {
  let m = anchor + s1 * inv_l;
  let v = max(s2 - s1 * s1 * inv_l, vec2(0.0));
  let d = m.y - m.x;
  return vec2(0.5 * (m.x + m.y), v.x + v.y + (0.5 * f32(len)) * (d * d));
}

fn sigmoid_safe(x: f32) -> f32 {
  return sigmoid(clamp(x, -88.0, 88.0));
}

fn sigmoid_vec2(x: vec2<f32>) -> vec2<f32> {
  return vec2(1.0) / (vec2(1.0) + exp(-clamp(x, vec2(-88.0), vec2(88.0))));
}

fn prelu_val(x: f32, alpha: f32) -> f32 {
  return select(x * alpha, x, x >= 0.0);
}

fn prelu_vec2(x: vec2<f32>, alpha: f32) -> vec2<f32> {
  return select(x * alpha, x, x >= vec2(0.0));
}
