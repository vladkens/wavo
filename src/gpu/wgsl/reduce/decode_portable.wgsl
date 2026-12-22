// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable reductions for decode.wgsl.

fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
      } else {
        red[lid] += red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn reduce128(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 64u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
      } else {
        red[lid] += red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
