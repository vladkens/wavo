// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup reductions for qwen35.wgsl (Wave32/Wave64).

fn group_sum(s: f32, lid: u32) -> f32 {
  if (subgroupAdd(1u) == 32u) { return subgroupAdd(s); }
  var t = s + subgroupShuffleXor(s, 16u);
  t += subgroupShuffleXor(t, 8u);
  t += subgroupShuffleXor(t, 4u);
  t += subgroupShuffleXor(t, 2u);
  return t + subgroupShuffleXor(t, 1u);
}

fn total(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(v);
  if (width >= 64u) { return r; }
  let count = 64u / width;
  if (lid % width == 0u) { red[lid / width] = r; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < count; i++) { t += red[i]; }
  workgroupBarrier();
  return t;
}

fn reduce256(v: f32, lid: u32, is_max: bool) -> f32 {
  let width = subgroupAdd(1u);
  let r = select(subgroupAdd(v), subgroupMax(v), is_max);
  if (width >= 256u) { return r; }
  let count = 256u / width;
  let sl = lid % width;
  if (sl == 0u) { att_red[lid / width] = r; }
  workgroupBarrier();
  var t: f32;
  if (count <= width) {
    let p = att_red[select(0u, sl, sl < count)];
    let pad = select(0.0, -3.0e38, is_max);
    let masked = select(pad, p, sl < count);
    t = select(subgroupAdd(masked), subgroupMax(masked), is_max);
  } else {
    t = att_red[0];
    for (var i = 1u; i < count; i++) {
      if (is_max) { t = max(t, att_red[i]); } else { t += att_red[i]; }
    }
  }
  workgroupBarrier();
  return t;
}
