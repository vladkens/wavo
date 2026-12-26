// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup paired 256-thread dynamic reduction (expects `red` and `red2`).

fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  let width = subgroupAdd(1u);
  let r0 = select(subgroupAdd(v0), subgroupMax(v0), is_max);
  let r1 = select(subgroupAdd(v1), subgroupMax(v1), is_max);
  if (width >= 256u) {
    workgroupBarrier();
    return vec2(r0, r1);
  }
  let count = 256u / width;
  let sl = lid % width;
  if (sl == 0u) { red[lid / width] = r0; red2[lid / width] = r1; }
  workgroupBarrier();
  var t0: f32;
  var t1: f32;
  if (count <= width) {
    let p0 = red[select(0u, sl, sl < count)];
    let p1 = red2[select(0u, sl, sl < count)];
    let pad = select(0.0, -3.0e38, is_max);
    let m0 = select(pad, p0, sl < count);
    let m1 = select(pad, p1, sl < count);
    t0 = select(subgroupAdd(m0), subgroupMax(m0), is_max);
    t1 = select(subgroupAdd(m1), subgroupMax(m1), is_max);
  } else {
    t0 = red[0];
    t1 = red2[0];
    for (var i = 1u; i < count; i++) {
      if (is_max) { t0 = max(t0, red[i]); t1 = max(t1, red2[i]); } else { t0 += red[i]; t1 += red2[i]; }
    }
  }
  workgroupBarrier();
  return vec2(t0, t1);
}
