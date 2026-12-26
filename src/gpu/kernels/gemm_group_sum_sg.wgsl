// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zero-LDS subgroup per-32-lane-group sum reduction (callers require min_subgroup >= 32).

fn group_sum(s: f32, lid: u32) -> f32 {
  var t = s + subgroupShuffleXor(s, 16u);
  t += subgroupShuffleXor(t, 8u);
  t += subgroupShuffleXor(t, 4u);
  t += subgroupShuffleXor(t, 2u);
  return t + subgroupShuffleXor(t, 1u);
}
