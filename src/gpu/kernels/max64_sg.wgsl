// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup 64-thread max reduction (matches emit_reduce("max64", 64, "red", Max, Subgroup)).

fn max64(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupMax(v);
  if (width >= 64u) {
    workgroupBarrier();
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) { red[lid / width] = r; }
  workgroupBarrier();
  var t = red[0];
  for (var i = 1u; i < count; i++) { t = max(t, red[i]); }
  workgroupBarrier();
  return t;
}
