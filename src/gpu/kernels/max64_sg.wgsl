// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup 64-thread max reduction with a 32 B LDS fallback for subgroups < 64 lanes.

fn max64(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupMax(v);
  if (width >= 64u) {
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) { red8[lid / width] = r; }
  workgroupBarrier();
  var t = red8[0];
  for (var i = 1u; i < count; i++) { t = max(t, red8[i]); }
  workgroupBarrier();
  return t;
}
