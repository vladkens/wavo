// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable reductions for qwen35.wgsl.

fn total(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] += red[lid + s];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn group_sum(s: f32, lid: u32) -> f32 {
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lid < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn reduce256(v: f32, lid: u32, is_max: bool) -> f32 {
  att_red[lid] = v;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        att_red[lid] = max(att_red[lid], att_red[lid + h]);
      } else {
        att_red[lid] += att_red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = att_red[0];
  workgroupBarrier();
  return r;
}
