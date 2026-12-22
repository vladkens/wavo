// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable reductions for qwen3_batch.wgsl.

fn sum64(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    if (lid < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn reduce256(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
      } else {
        red[lid] += red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  red[lid] = v0;
  red2[lid] = v1;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
        red2[lid] = max(red2[lid], red2[lid + h]);
      } else {
        red[lid] += red[lid + h];
        red2[lid] += red2[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = vec2(red[0], red2[0]);
  workgroupBarrier();
  return r;
}

fn reduce128(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 64u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
      } else {
        red[lid] += red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn max32(v: f32, lid: u32) -> f32 {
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
