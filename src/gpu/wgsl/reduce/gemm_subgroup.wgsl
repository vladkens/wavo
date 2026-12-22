// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup reductions for gemm.wgsl (Wave32/Wave64).

fn group_sum(s: f32, lid: u32) -> f32 {
  if (subgroupAdd(1u) == 32u) {
    return subgroupAdd(s);
  }
  var t = s + subgroupShuffleXor(s, 16u);
  t += subgroupShuffleXor(t, 8u);
  t += subgroupShuffleXor(t, 4u);
  t += subgroupShuffleXor(t, 2u);
  return t + subgroupShuffleXor(t, 1u);
}

fn sum64(s: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(s);
  if (width >= 64u) {
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) {
    red[lid / width] = r;
  }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < count; i++) {
    t += red[i];
  }
  workgroupBarrier();
  return t;
}
