// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup 64-thread sum reduction with a 32 B LDS fallback for subgroups < 64 lanes.

fn sum64(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(v);
  if (width >= 64u) {
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) { red8[lid / width] = r; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < count; i++) { t += red8[i]; }
  workgroupBarrier();
  return t;
}
