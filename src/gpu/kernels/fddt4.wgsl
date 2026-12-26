// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Vectorized FDDT for `ch % 4 == 0`: each thread holds w[0..4][c4] and b[0..4][c4] in registers
// across 2 consecutive frames, issuing vec4 loads/stores while keeping VGPR pressure low.
// Grid: (ceil((ch / 4) / 64), ceil(t / 2), 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let ch4 = p.ch >> 2u;
  let c4 = wg.x * 64u + lid;
  if (c4 >= ch4) {
    return;
  }
  let w0 = fddt_w4[c4];
  let w1 = fddt_w4[ch4 + c4];
  let w2 = fddt_w4[2u * ch4 + c4];
  let w3 = fddt_w4[3u * ch4 + c4];
  let b0 = fddt_b4[c4];
  let b1 = fddt_b4[ch4 + c4];
  let b2 = fddt_b4[2u * ch4 + c4];
  let b3 = fddt_b4[3u * ch4 + c4];
  let t0 = wg.y * 2u;
  let t_end = min(t0 + 2u, p.t);
  for (var t = t0; t < t_end; t++) {
    let m0 = fddt_m[t];
    let m1 = fddt_m[p.t + t];
    let m2 = fddt_m[2u * p.t + t];
    let m3 = fddt_m[3u * p.t + t];
    let ws = m0 * w0 + m1 * w1 + m2 * w2 + m3 * w3;
    let bs = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
    let idx = t * ch4 + c4;
    fddt_x4[idx] = fddt_x4[idx] * ws + bs;
  }
}
