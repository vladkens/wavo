// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// c[offset + n] = epilogue(a·W[n] + bias[n]) for one row of a: 8 groups of 32 threads, 1 row of W
// per group, each thread over 8 weights at a time (8 contiguous words per 4 threads and row).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let row = wg.x * 8u + lid / 32u;
  var s = 0.0;
  let nj = p.k / 8u;
  var j = lane;
  for (; j + 96u < nj; j += 128u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
    let j1 = j + 32u;
    s += dot8(row, j1, a4[2u * j1], a4[2u * j1 + 1u]);
    let j2 = j + 64u;
    s += dot8(row, j2, a4[2u * j2], a4[2u * j2 + 1u]);
    let j3 = j + 96u;
    s += dot8(row, j3, a4[2u * j3], a4[2u * j3 + 1u]);
  }
  for (; j < nj; j += 32u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
  }
  let t = group_sum(s, lid);
  if (lane == 0u) {
    store_one(p.offset + row, t + bias[row]);
  }
}
