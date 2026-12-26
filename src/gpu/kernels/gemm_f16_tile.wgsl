// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared tile staging, FMA, and overflow check for gemm_f16_{q8,f16,f32}.wgsl.

override ROWS: u32 = 64u;

var<workgroup> at: array<vec4<f16>, 1024>;
var<workgroup> wt: array<vec4<f16>, 1024>;

// Any activation outside binary16's finite range (>= 65520) converts to ±inf in f16, making any
// dot product on that row ±inf or NaN (including inf * 0 = NaN). Summing all accumulator lanes
// preserves non-finiteness in the exponent bits with zero work inside the K loop.
fn acc_non_finite(acc: Acc) -> bool {
  var s = acc.c0 + acc.c1;
  if (ROWS == 64u) {
    s += acc.c2 + acc.c3;
  }
  let t = (s.x + s.y) + (s.z + s.w);
  return (bitcast<u32>(t) & 0x7f800000u) == 0x7f800000u;
}

fn tile_origin(wg: vec3<u32>) -> vec2<u32> {
  var column = wg.x;
  var row = wg.y;
  if (ROWS == 64u && p.n >= 1024u && p.k >= 1024u) {
    let columns = (p.n + 63u) >> 6u;
    let rows = (p.m + ROWS - 1u) / ROWS;
    let first = wg.y & ~1u;
    if (first + 1u < rows) {
      let i = (wg.y & 1u) * columns + wg.x;
      column = i >> 1u;
      row = first + (i & 1u);
    }
  }
  return vec2(column * 64u, row * ROWS);
}

struct Acc {
  c0: vec4<f32>,
  c1: vec4<f32>,
  c2: vec4<f32>,
  c3: vec4<f32>,
}

struct ActPair {
  a0: vec4<f32>,
  a1: vec4<f32>,
}

fn load_a(r: u32, a_row0: u32, a_row1: u32, off: u32) -> ActPair {
  var a0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  if (r < p.m) {
    a0 = a4[a_row0 + off];
  }
  if (ROWS == 64u && r + 32u < p.m) {
    a1 = a4[a_row1 + off];
  }
  return ActPair(a0, a1);
}

fn stage_a(buf: u32, ar: u32, ak: u32, v: ActPair) {
  at[buf + (ar << 3u) + ak] = vec4<f16>(v.a0);
  if (ROWS == 64u) {
    at[buf + ((ar + 32u) << 3u) + ak] = vec4<f16>(v.a1);
  }
}

fn stage_w(buf: u32, kw: u32, col: u32, w0: vec4<f16>, w1: vec4<f16>) {
  wt[buf + (2u * kw) * 64u + col] = w0;
  wt[buf + (2u * kw + 1u) * 64u + col] = w1;
}

fn fma_tile(cur: u32, at_row: u32, tx: u32, init: Acc) -> Acc {
  var c0 = init.c0;
  var c1 = init.c1;
  var c2 = init.c2;
  var c3 = init.c3;
  for (var kq = 0u; kq < 8u; kq++) {
    let a_k = cur + at_row + kq;
    let a0 = vec4<f32>(at[a_k]);
    let a1 = vec4<f32>(at[a_k + 128u]);
    var a2: vec4<f32>;
    var a3: vec4<f32>;
    if (ROWS == 64u) {
      a2 = vec4<f32>(at[a_k + 256u]);
      a3 = vec4<f32>(at[a_k + 384u]);
    }
    let w_k = cur + kq * 64u + tx;
    let b0 = vec4<f32>(wt[w_k]);
    c0.x += dot(a0, b0);
    c1.x += dot(a1, b0);
    if (ROWS == 64u) { c2.x += dot(a2, b0); c3.x += dot(a3, b0); }
    let b1 = vec4<f32>(wt[w_k + 16u]);
    c0.y += dot(a0, b1);
    c1.y += dot(a1, b1);
    if (ROWS == 64u) { c2.y += dot(a2, b1); c3.y += dot(a3, b1); }
    let b2 = vec4<f32>(wt[w_k + 32u]);
    c0.z += dot(a0, b2);
    c1.z += dot(a1, b2);
    if (ROWS == 64u) { c2.z += dot(a2, b2); c3.z += dot(a3, b2); }
    let b3 = vec4<f32>(wt[w_k + 48u]);
    c0.w += dot(a0, b3);
    c1.w += dot(a1, b3);
    if (ROWS == 64u) { c2.w += dot(a2, b3); c3.w += dot(a3, b3); }
  }
  return Acc(c0, c1, c2, c3);
}

fn store_tile(m0: u32, n0: u32, tx: u32, ty: u32, acc: Acc) {
  store_row_strided(m0 + ty, n0 + tx, 16u, acc.c0);
  store_row_strided(m0 + ty + 16u, n0 + tx, 16u, acc.c1);
  if (ROWS == 64u) {
    store_row_strided(m0 + ty + 32u, n0 + tx, 16u, acc.c2);
    store_row_strided(m0 + ty + 48u, n0 + tx, 16u, acc.c3);
  }
}
