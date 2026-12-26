// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup per-32-lane-group sum reduction (matches emit_group_sum(PerGroup, Subgroup)).

fn group_sum(s: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  if (width == 32u) { return subgroupAdd(s); }
  if (width >= 64u) {
    var t = s + subgroupShuffleXor(s, 16u);
    t += subgroupShuffleXor(t, 8u);
    t += subgroupShuffleXor(t, 4u);
    t += subgroupShuffleXor(t, 2u);
    return t + subgroupShuffleXor(t, 1u);
  }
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
