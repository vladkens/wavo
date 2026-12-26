// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup 64-thread sum reduction (matches emit_reduce("sum64", 64, "red", Sum, Subgroup)).

fn sum64(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(v);
  if (width >= 64u) {
    workgroupBarrier();
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) { red[lid / width] = r; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < count; i++) { t += red[i]; }
  workgroupBarrier();
  return t;
}
