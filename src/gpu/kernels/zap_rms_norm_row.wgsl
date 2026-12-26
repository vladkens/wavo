// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer single-wave (64-thread) vec4 RMS norm for cols % 4 == 0 without copy.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n4 = p.cols / 4u;
  let base4 = wg.x * n4;
  var s = 0.0;
  for (var i = lid; i < n4; i += 64u) {
    let v = rn_x4[base4 + i];
    s += dot(v, v);
  }
  let r = inverseSqrt(sum64(s, lid) / f32(p.cols) + p.eps);
  for (var i = lid; i < n4; i += 64u) {
    rn_y4[base4 + i] = rn_x4[base4 + i] * r * rn_w4[i];
  }
}
