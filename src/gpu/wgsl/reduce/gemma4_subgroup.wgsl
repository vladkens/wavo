// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup reductions for gemma4.wgsl (Wave32/Wave64).

fn g4_max(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupMax(v);
  if (width >= 64u) { return r; }
  let count = 64u / width;
  if (lid % width == 0u) { g4_red[lid / width] = r; }
  workgroupBarrier();
  var t = g4_red[0];
  for (var i = 1u; i < count; i++) { t = max(t, g4_red[i]); }
  workgroupBarrier();
  return t;
}

fn g4_sum(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(v);
  if (width >= 64u) { return r; }
  let count = 64u / width;
  if (lid % width == 0u) { g4_red[lid / width] = r; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < count; i++) { t += g4_red[i]; }
  workgroupBarrier();
  return t;
}
