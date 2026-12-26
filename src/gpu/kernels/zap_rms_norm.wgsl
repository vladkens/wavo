// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer RMS norm of row wg.x with optional copy to rn_c.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.cols;
  var s = 0.0;
  for (var i = lid; i < p.cols; i += 256u) {
    let v = rn_x[base + i];
    s += v * v;
  }
  let r = inverseSqrt(reduce(s, lid, false) / f32(p.cols) + p.eps);
  for (var i = lid; i < p.cols; i += 256u) {
    let v = rn_x[base + i];
    rn_y[base + i] = v * r * rn_w[i];
    if (p.copy == 1u) {
      rn_c[base + i] = v;
    }
  }
}
