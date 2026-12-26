// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Compact portable GEMM tile helpers on GPUs with shader-f16 and small workgroup memory
// (< 24 KiB, e.g. PowerVR BXM-8-256: 16 KiB shared, 128-lane wavefronts). Single-buffered K=8
// tiles in 2 KiB `vec4<f16>` LDS (+ 4 B overflow flag) with 128 threads.

var<workgroup> at: array<vec4<f16>, 128>;
var<workgroup> wt: array<vec4<f16>, 128>;
var<workgroup> a_ovf: atomic<u32>;

struct Acc {
  c0: vec4<f32>,
  c1: vec4<f32>,
  c2: vec4<f32>,
  c3: vec4<f32>,
  c4: vec4<f32>,
  c5: vec4<f32>,
  c6: vec4<f32>,
  c7: vec4<f32>,
}

fn mac_k8(tx: u32, ty: u32, init: Acc) -> Acc {
  var c0 = init.c0;
  var c1 = init.c1;
  var c2 = init.c2;
  var c3 = init.c3;
  var c4 = init.c4;
  var c5 = init.c5;
  var c6 = init.c6;
  var c7 = init.c7;
  for (var q = 0u; q < 2u; q++) {
    let wb_i = q * 64u + tx * 4u;
    let r0 = vec4<f32>(wt[wb_i]);
    let r1 = vec4<f32>(wt[wb_i + 1u]);
    let r2 = vec4<f32>(wt[wb_i + 2u]);
    let r3 = vec4<f32>(wt[wb_i + 3u]);
    let b0 = vec4(r0.x, r1.x, r2.x, r3.x);
    let b1 = vec4(r0.y, r1.y, r2.y, r3.y);
    let b2 = vec4(r0.z, r1.z, r2.z, r3.z);
    let b3 = vec4(r0.w, r1.w, r2.w, r3.w);
    let ao = ty * 2u + q;
    let a0 = vec4<f32>(at[ao]);
    c0 = fma(vec4(a0.x), b0, c0); c0 = fma(vec4(a0.y), b1, c0); c0 = fma(vec4(a0.z), b2, c0); c0 = fma(vec4(a0.w), b3, c0);
    let a1 = vec4<f32>(at[ao + 16u]);
    c1 = fma(vec4(a1.x), b0, c1); c1 = fma(vec4(a1.y), b1, c1); c1 = fma(vec4(a1.z), b2, c1); c1 = fma(vec4(a1.w), b3, c1);
    let a2 = vec4<f32>(at[ao + 32u]);
    c2 = fma(vec4(a2.x), b0, c2); c2 = fma(vec4(a2.y), b1, c2); c2 = fma(vec4(a2.z), b2, c2); c2 = fma(vec4(a2.w), b3, c2);
    let a3 = vec4<f32>(at[ao + 48u]);
    c3 = fma(vec4(a3.x), b0, c3); c3 = fma(vec4(a3.y), b1, c3); c3 = fma(vec4(a3.z), b2, c3); c3 = fma(vec4(a3.w), b3, c3);
    let a4v = vec4<f32>(at[ao + 64u]);
    c4 = fma(vec4(a4v.x), b0, c4); c4 = fma(vec4(a4v.y), b1, c4); c4 = fma(vec4(a4v.z), b2, c4); c4 = fma(vec4(a4v.w), b3, c4);
    let a5 = vec4<f32>(at[ao + 80u]);
    c5 = fma(vec4(a5.x), b0, c5); c5 = fma(vec4(a5.y), b1, c5); c5 = fma(vec4(a5.z), b2, c5); c5 = fma(vec4(a5.w), b3, c5);
    let a6 = vec4<f32>(at[ao + 96u]);
    c6 = fma(vec4(a6.x), b0, c6); c6 = fma(vec4(a6.y), b1, c6); c6 = fma(vec4(a6.z), b2, c6); c6 = fma(vec4(a6.w), b3, c6);
    let a7 = vec4<f32>(at[ao + 112u]);
    c7 = fma(vec4(a7.x), b0, c7); c7 = fma(vec4(a7.y), b1, c7); c7 = fma(vec4(a7.z), b2, c7); c7 = fma(vec4(a7.w), b3, c7);
  }
  return Acc(c0, c1, c2, c3, c4, c5, c6, c7);
}

fn store_tile(m0: u32, col0: u32, ty: u32, acc: Acc) {
  let r = m0 + ty;
  store_row_strided(r, col0, 1u, acc.c0);
  store_row_strided(r + 8u, col0, 1u, acc.c1);
  store_row_strided(r + 16u, col0, 1u, acc.c2);
  store_row_strided(r + 24u, col0, 1u, acc.c3);
  store_row_strided(r + 32u, col0, 1u, acc.c4);
  store_row_strided(r + 40u, col0, 1u, acc.c5);
  store_row_strided(r + 48u, col0, 1u, acc.c6);
  store_row_strided(r + 56u, col0, 1u, acc.c7);
}

fn max_abs_bits(v: vec4<f32>, cur: u32) -> u32 {
  let b = bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu);
  return max(cur, max(max(b.x, b.y), max(b.z, b.w)));
}

fn mark_ovf(wg: vec3<u32>, nwg: vec3<u32>, lid: u32, max_bits: u32) -> bool {
  if (max_bits >= 0x477ff000u) {
    atomicStore(&a_ovf, 1u);
  }
  workgroupBarrier();
  if (atomicLoad(&a_ovf) != 0u) {
    if (lid == 0u) {
      let idx = wg.y * nwg.x + wg.x;
      atomicOr(&ovf_bits[idx >> 5u], 1u << (idx & 31u));
      atomicStore(&ovf_ind[0], nwg.x);
      atomicStore(&ovf_ind[1], nwg.y);
      atomicStore(&ovf_ind[2], 1u);
    }
    return true;
  }
  return false;
}
