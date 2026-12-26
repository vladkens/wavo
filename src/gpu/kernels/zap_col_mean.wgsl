// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer conv module weighted column mean: m[c] = w[c] * mean_r(a[r * stride + c]).

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 64u + lid % 64u;
  var s = 0.0;
  if (c < p.cols) {
    for (var r = lid / 64u; r < p.rows; r += 4u) {
      s += cm_a[r * p.stride + c];
    }
  }
  red[lid] = s;
  workgroupBarrier();
  if (lid < 64u && c < p.cols) {
    let sum = red[lid] + red[lid + 64u] + red[lid + 128u] + red[lid + 192u];
    cm_m[c] = sum / f32(p.rows) * cm_w[c];
  }
}
