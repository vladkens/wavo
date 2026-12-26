// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer layer end: in-place RMS norm of (x + 0.25 * (y - x)) * w + b and bypass += alpha * x.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.cols;
  var s = 0.0;
  for (var i = lid; i < p.cols; i += 256u) {
    let x = mx_x[base + i];
    let v = x + 0.25 * (mx_y[base + i] - x);
    s += v * v;
  }
  let r = inverseSqrt(reduce(s, lid, false) / f32(p.cols) + 1e-6);
  let alpha = p.alpha;
  for (var i = lid; i < p.cols; i += 256u) {
    let x = mx_x[base + i];
    let o = (x + 0.25 * (mx_y[base + i] - x)) * r * mx_w[i] + mx_b[i];
    mx_x[base + i] = o;
    mx_byp[base + i] += alpha * o;
  }
}
