// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable 256-thread workgroup reduction matching `shader::emit_reduce(Reduction::Portable)`.

var<workgroup> red: array<f32, 256>;
fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      if (is_max) { red[lid] = max(red[lid], red[lid + s]); } else { red[lid] += red[lid + s]; }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
