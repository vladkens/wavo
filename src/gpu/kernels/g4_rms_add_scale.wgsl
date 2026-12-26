// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 post-norm residual add with optional output scale: dst = (x + rms_norm(out, w)) * scale.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.cols;
  let base = wg.x * cols;
  var sq = 0.0;
  for (var i = lid; i < cols; i += 64u) {
    let v = g4_out[base + i];
    sq += v * v;
  }
  let inv = inverseSqrt(sum64(sq, lid) / f32(cols) + p.eps);
  let s = p.scale;
  for (var i = lid; i < cols; i += 64u) {
    g4_dst[base + i] = (g4_x[base + i] + g4_out[base + i] * inv * g4_w[i]) * s;
  }
}
