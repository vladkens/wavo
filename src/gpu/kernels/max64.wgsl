// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable 64-thread max reduction (matches emit_reduce("max64", 64, "red", Max, Portable)).

fn max64(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] = max(red[lid], red[lid + s]);
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
