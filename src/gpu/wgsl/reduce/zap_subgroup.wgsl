// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup reductions for zap.wgsl (Wave32/Wave64).

fn total(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(v);
  if (width >= 256u) { return r; }
  let count = 256u / width;
  let sl = lid % width;
  if (sl == 0u) { red[lid / width] = r; }
  workgroupBarrier();
  var t = 0.0;
  if (count <= width) {
    t = subgroupAdd(select(0.0, red[select(0u, sl, sl < count)], sl < count));
  } else {
    for (var i = 0u; i < count; i++) { t += red[i]; }
  }
  workgroupBarrier();
  return t;
}

fn total64(v: f32, lid: u32) -> f32 {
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
