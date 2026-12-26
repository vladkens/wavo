// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Cooperative-matrix GEMM with f16 operands and F32 accumulators (F = 8 on Apple, F = 16 on
// NVIDIA/RADV): WG threads (four subgroups: 128 at Wave32, 256 at Wave64) compute a ROWS×8F tile
// of c, each subgroup a (ROWS / 2)×4F quadrant. A dispatch with m == 0 is a probe: it writes the
// subgroup size and count to c[0..2].

override PAIR_ROWS: bool = false;
// 4F or 8F, and the K step.
override ROWS: u32;
override KS: u32 = 8u * F * F / ROWS;
// W has rows up to n rounded up to 64, so a tile 128 wide may pass them: its loads past them are
// skipped. Checking at F = 8 too cost GigaAM on 34 s 8% on an M2. Stores past n (c's row width,
// which may be a multiple of 32 only) are skipped at any F.
const WIDE: bool = F > 8u;
const TF: u32 = select(F, F + 4u, WIDE);
// Halves of the a tile, where the Wᵀ tile starts, and total tile length (named so naga 30.0.2
// keeps every override before `PAIR_ROWS` named during `process_overrides`).
override AT: u32 = (KS / F) * ROWS * TF;
override TILE: u32 = AT + (KS / F) * 8u * F * TF;

// a as F×F row-major fragments [k / F][row / F] at 0, Wᵀ as fragments [k / F][col / F] (k as rows)
// at AT.
var<workgroup> tile: array<f16, TILE>;
// F rows of two horizontal quadrants at a time, flushed in pairs to keep LDS <= 32 KiB when F = 16.
var<workgroup> ct: array<f32, 8u * F * F>;

fn put_a4(r: u32, kk: u32, v: vec4<f32>) {
  let o = (kk / F * ROWS + r) * TF + kk % F;
  tile[o] = f16(v.x);
  tile[o + 1u] = f16(v.y);
  tile[o + 2u] = f16(v.z);
  tile[o + 3u] = f16(v.w);
}

// Stages a[m0 + i / (KS / 4)][k0 + i % (KS / 4) · 4 ..+4].
fn stage_a(m0: u32, k0: u32, i: u32) {
  let r = i / (KS / 4u);
  let kk = i % (KS / 4u) * 4u;
  var v = vec4<f32>(0.0);
  if (m0 + r < p.m) {
    v = a4[((m0 + r) * p.k + k0 + kk) / 4u];
  }
  put_a4(r, kk, v);
}

fn stage_a8(m0: u32, k0: u32, i: u32) {
  let r = i / (KS / 8u);
  let kk = i % (KS / 8u) * 8u;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  if (m0 + r < p.m) {
    let q = ((m0 + r) * p.k + k0 + kk) / 4u;
    v0 = a4[q];
    v1 = a4[q + 1u];
  }
  put_a4(r, kk, v0);
  put_a4(r, kk + 4u, v1);
}

fn put_wf16_4(r: u32, kk: u32, v: vec4<f16>) {
  let t = AT + (kk / F * 8u + r / F) * F * TF + kk % F * TF + r % F;
  tile[t] = v.x;
  tile[t + TF] = v.y;
  tile[t + 2u * TF] = v.z;
  tile[t + 3u * TF] = v.w;
}

fn put_w4(r: u32, kk: u32, v: vec4<f32>) {
  put_wf16_4(r, kk, vec4<f16>(v));
}

fn stage_a_tile(m0: u32, k0: u32, lane: u32) {
  if (KS >= 32u) {
    stage_a8(m0, k0, lane);
    for (var j = 1u; j < ROWS * KS / (8u * WG); j++) {
      stage_a8(m0, k0, lane + j * WG);
    }
  } else {
    stage_a(m0, k0, lane);
    for (var j = 1u; j < ROWS * KS / (4u * WG); j++) {
      stage_a(m0, k0, lane + j * WG);
    }
  }
}

// Writes `ct`, rows q·F.. of two quadrants (columns half·F..), through the epilogue.
fn flush2(m0: u32, n0: u32, q: u32, half: u32, lane: u32) {
  workgroupBarrier();
  for (var i = lane; i < 8u * F * F; i += WG) {
    let m = m0 + i / (4u * F * F) * (ROWS / 2u) + q * F + i / (4u * F) % F;
    let lc = i % (4u * F);
    let n = n0 + (lc / (2u * F)) * 4u * F + half * F + lc % (2u * F);
    if (m < p.m && n < p.n) {
      epilogue(m * (p.n + p.dual), n, ct[i]);
    }
  }
  workgroupBarrier();
}

// Stores two F×F output blocks into `ct` and flushes that row pair through the epilogue.
fn flush_pair(c0: CM, c1: CM, o: u32, m0: u32, n0: u32, q: u32, half: u32, lane: u32) {
  coopStoreT(c0, &ct[o], 4u * F);
  coopStoreT(c1, &ct[o + F], 4u * F);
  flush2(m0, n0, q, half, lane);
}

// Schedule two row tiles that read the same weight tile next to each other. Keep the usual order
// for narrow GEMMs and leave a final unpaired row of tiles in place.
fn tile_origin(wg: vec3<u32>) -> vec2<u32> {
  var column = wg.x;
  var row = wg.y;
  if (PAIR_ROWS && p.n >= 1024u && p.k >= 1024u) {
    let columns = (p.n + 8u * F - 1u) / (8u * F);
    let rows = (p.m + ROWS - 1u) / ROWS;
    let first = wg.y & ~1u;
    if (first + 1u < rows) {
      let i = (wg.y & 1u) * columns + wg.x;
      column = i / 2u;
      row = first + i % 2u;
    }
  }
  return vec2(column * 8u * F, row * ROWS);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.m == 0u) {
    if (lane == 0u) {
      c[0] = f32(width);
      c[1] = f32(count + (scales[0] & 0u));
    }
    return;
  }
  let origin = tile_origin(wg);
  let n0 = origin.x;
  let m0 = origin.y;
  // This subgroup's quadrant: rows sr..sr + ROWS / 2, columns sc..sc + 4F of the tile.
  let sr = sg / 2u * ROWS / 2u;
  let sc = sg % 2u * 4u * F;
  let ff = F * F;
  var c00: CM;
  var c01: CM;
  var c02: CM;
  var c03: CM;
  var c10: CM;
  var c11: CM;
  var c12: CM;
  var c13: CM;
  var c20: CM;
  var c21: CM;
  var c22: CM;
  var c23: CM;
  var c30: CM;
  var c31: CM;
  var c32: CM;
  var c33: CM;
  for (var k0 = 0u; k0 < p.k; k0 += KS) {
    // Each thread stages a vec4 per WG of a and of W. The first ones stay out of the loops: with
    // them inside, GigaAM on 4.5 s took 3% longer on an M2.
    stage_a_tile(m0, k0, lane);
    stage_w_entry(n0, k0, lane);
    workgroupBarrier();
    let ftf = F * TF;
    for (var f = 0u; f < KS / F; f++) {
      let ta = (f * ROWS + sr) * TF;
      let tb = AT + (f * 8u + sc / F) * ftf;
      let a0 = coopLoadT<AM>(&tile[ta], TF);
      let a1 = coopLoadT<AM>(&tile[ta + ftf], TF);
      let b0 = coopLoadT<BM>(&tile[tb], TF);
      let b1 = coopLoadT<BM>(&tile[tb + ftf], TF);
      let b2 = coopLoadT<BM>(&tile[tb + 2u * ftf], TF);
      let b3 = coopLoadT<BM>(&tile[tb + 3u * ftf], TF);
      c00 = coopMultiplyAdd(a0, b0, c00);
      c01 = coopMultiplyAdd(a0, b1, c01);
      c02 = coopMultiplyAdd(a0, b2, c02);
      c03 = coopMultiplyAdd(a0, b3, c03);
      c10 = coopMultiplyAdd(a1, b0, c10);
      c11 = coopMultiplyAdd(a1, b1, c11);
      c12 = coopMultiplyAdd(a1, b2, c12);
      c13 = coopMultiplyAdd(a1, b3, c13);
      if (ROWS > 4u * F) {
        let a2 = coopLoadT<AM>(&tile[ta + 2u * ftf], TF);
        let a3 = coopLoadT<AM>(&tile[ta + 3u * ftf], TF);
        c20 = coopMultiplyAdd(a2, b0, c20);
        c21 = coopMultiplyAdd(a2, b1, c21);
        c22 = coopMultiplyAdd(a2, b2, c22);
        c23 = coopMultiplyAdd(a2, b3, c23);
        c30 = coopMultiplyAdd(a3, b0, c30);
        c31 = coopMultiplyAdd(a3, b1, c31);
        c32 = coopMultiplyAdd(a3, b2, c32);
        c33 = coopMultiplyAdd(a3, b3, c33);
      }
    }
    if (k0 + KS < p.k) {
      workgroupBarrier();
    }
  }
  let o = (sg / 2u) * 4u * ff + (sg % 2u) * 2u * F;
  flush_pair(c00, c01, o, m0, n0, 0u, 0u, lane);
  flush_pair(c02, c03, o, m0, n0, 0u, 2u, lane);
  flush_pair(c10, c11, o, m0, n0, 1u, 0u, lane);
  flush_pair(c12, c13, o, m0, n0, 1u, 2u, lane);
  if (ROWS == 4u * F) {
    return;
  }
  flush_pair(c20, c21, o, m0, n0, 2u, 0u, lane);
  flush_pair(c22, c23, o, m0, n0, 2u, 2u, lane);
  flush_pair(c30, c31, o, m0, n0, 3u, 0u, lane);
  flush_pair(c32, c33, o, m0, n0, 3u, 2u, lane);
}
