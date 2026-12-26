// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable per-32-lane-group sum reduction (matches emit_group_sum(PerGroup, Portable)).

fn group_sum(s: f32, lid: u32) -> f32 {
  let lane = lid % 32u;
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lane < h) { red[lid] += red[lid + h]; }
    workgroupBarrier();
  }
  let r = red[lid - lane];
  workgroupBarrier();
  return r;
}
