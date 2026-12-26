// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup max over each 32-thread half of a 64-thread workgroup (expects `red`).

fn max32(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  if (width == 32u) { return subgroupMax(v); }
  if (width >= 64u) {
    var t = max(v, subgroupShuffleXor(v, 16u));
    t = max(t, subgroupShuffleXor(t, 8u));
    t = max(t, subgroupShuffleXor(t, 4u));
    t = max(t, subgroupShuffleXor(t, 2u));
    return max(t, subgroupShuffleXor(t, 1u));
  }
  red[lid] = v;
  workgroupBarrier();
  let half_off = lid & 32u;
  let sub = lid & 31u;
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (sub < s) {
      red[half_off + sub] = max(red[half_off + sub], red[half_off + sub + s]);
    }
    workgroupBarrier();
  }
  let r = red[half_off];
  workgroupBarrier();
  return r;
}
