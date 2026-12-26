// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable 128-thread dynamic reduction (matches emit_reduce("reduce128", 128, "red", Dynamic, Portable)).

fn reduce128(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (lid < s) {
      if (is_max) { red[lid] = max(red[lid], red[lid + s]); } else { red[lid] += red[lid + s]; }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
