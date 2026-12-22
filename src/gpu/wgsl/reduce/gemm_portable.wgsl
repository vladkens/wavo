// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable reductions for gemm.wgsl.

fn group_sum(s: f32, lid: u32) -> f32 {
  let lane = lid % 32u;
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lane < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  return red[lid - lane];
}

fn sum64(s: f32, lid: u32) -> f32 {
  red[lid] = s;
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    if (lid < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
