// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup 128-thread dynamic reduction (matches emit_reduce("reduce128", 128, "red", Dynamic, Subgroup)).

fn reduce128(v: f32, lid: u32, is_max: bool) -> f32 {
  let width = subgroupAdd(1u);
  let r = select(subgroupAdd(v), subgroupMax(v), is_max);
  if (width >= 128u) {
    workgroupBarrier();
    return r;
  }
  let count = 128u / width;
  let sl = lid % width;
  if (sl == 0u) { red[lid / width] = r; }
  workgroupBarrier();
  var t: f32;
  if (count <= width) {
    let p = red[select(0u, sl, sl < count)];
    let pad = select(0.0, -3.0e38, is_max);
    let masked = select(pad, p, sl < count);
    t = select(subgroupAdd(masked), subgroupMax(masked), is_max);
  } else {
    t = red[0];
    for (var i = 1u; i < count; i++) {
      if (is_max) { t = max(t, red[i]); } else { t += red[i]; }
    }
  }
  workgroupBarrier();
  return t;
}
