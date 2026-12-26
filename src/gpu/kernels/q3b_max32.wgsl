// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable max over each 32-thread half of a 64-thread workgroup (expects `red`).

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
