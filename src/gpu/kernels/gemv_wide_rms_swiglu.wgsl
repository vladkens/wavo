// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Fused RMS norm + interleaved [up, gate] SwiGLU: one 64-thread workgroup per output element.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r0 = wg.x * 2u;
  let r1 = r0 + 1u;
  let nj = p.k / 8u;
  var s0 = 0.0;
  var s1 = 0.0;
  if (nj == 128u) {
    let j0 = lid;
    let j1 = lid + 64u;
    let x0 = a4[2u * j0];
    let x1 = a4[2u * j0 + 1u];
    var sq = dot(x0, x0) + dot(x1, x1);
    {
      let x2 = a4[2u * j1];
      let x3 = a4[2u * j1 + 1u];
      sq += dot(x2, x2) + dot(x3, x3);
    }
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    let a0 = x0 * r * norm_w4[2u * j0];
    let a1 = x1 * r * norm_w4[2u * j0 + 1u];
    s0 = dot8(r0, j0, a0, a1);
    s1 = dot8(r1, j0, a0, a1);
    let a2 = a4[2u * j1] * r * norm_w4[2u * j1];
    let a3 = a4[2u * j1 + 1u] * r * norm_w4[2u * j1 + 1u];
    s0 += dot8(r0, j1, a2, a3);
    s1 += dot8(r1, j1, a2, a3);
  } else {
    var sq = 0.0;
    for (var j = lid; j < nj; j += 64u) {
      let x0 = a4[2u * j];
      let x1 = a4[2u * j + 1u];
      sq += dot(x0, x0) + dot(x1, x1);
    }
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    for (var j = lid; j < nj; j += 64u) {
      let a0 = a4[2u * j] * r * norm_w4[2u * j];
      let a1 = a4[2u * j + 1u] * r * norm_w4[2u * j + 1u];
      s0 += dot8(r0, j, a0, a1);
      s1 += dot8(r1, j, a0, a1);
    }
  }
  let t0 = sum64(s0, lid);
  let t1 = sum64(s1, lid);
  if (lid == 0u) {
    c[p.offset + wg.x] = t1 / (1.0 + exp(-t1)) * t0;
  }
}
