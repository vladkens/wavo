// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable reductions for gemma4.wgsl.

fn g4_max(v: f32, lid: u32) -> f32 {
  g4_red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      g4_red[lid] = max(g4_red[lid], g4_red[lid + s]);
    }
    workgroupBarrier();
  }
  let r = g4_red[0];
  workgroupBarrier();
  return r;
}

fn g4_sum(v: f32, lid: u32) -> f32 {
  g4_red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      g4_red[lid] += g4_red[lid + s];
    }
    workgroupBarrier();
  }
  let r = g4_red[0];
  workgroupBarrier();
  return r;
}
