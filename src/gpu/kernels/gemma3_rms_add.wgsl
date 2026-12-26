// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 in-place residual add of RMSNorm(t, w).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.cols;
  let base = p.offset + wg.x * cols;
  var s = 0.0;
  for (var i = lid; i < cols; i += 256u) {
    let v = ra_t[base + i];
    s += v * v;
  }
  let r = inverseSqrt(reduce(s, lid, false) / f32(cols) + p.eps);
  for (var i = lid; i < cols; i += 256u) {
    ra_x[base + i] += ra_t[base + i] * r * ra_w[i];
  }
}
