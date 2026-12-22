// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup reductions for qwen3_batch.wgsl (Wave32/Wave64).

fn sum64(v: f32, lid: u32) -> f32 {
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

fn reduce256(v: f32, lid: u32, is_max: bool) -> f32 {
  let width = subgroupAdd(1u);
  let r = select(subgroupAdd(v), subgroupMax(v), is_max);
  if (width >= 256u) { return r; }
  let count = 256u / width;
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

fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  let width = subgroupAdd(1u);
  let r0 = select(subgroupAdd(v0), subgroupMax(v0), is_max);
  let r1 = select(subgroupAdd(v1), subgroupMax(v1), is_max);
  if (width >= 256u) { return vec2(r0, r1); }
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

fn reduce128(v: f32, lid: u32, is_max: bool) -> f32 {
  let width = subgroupAdd(1u);
  let r = select(subgroupAdd(v), subgroupMax(v), is_max);
  if (width >= 128u) { return r; }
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
