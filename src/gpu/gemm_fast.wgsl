// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// gemm.wgsl on F×F cooperative matrices with f16 operands and F32 accumulators, as ggml-metal's
// `kernel_mul_mm` (`ggml/src/ggml-metal/kernels/mul_mm.metal`) multiplies (a and W both rounded to
// f16): WG threads (four subgroups, WG = 4 * wave: 128 at Wave32, 256 at Wave64) compute a
// ROWS×8F tile of c, each subgroup a (ROWS / 2)×4F quadrant. `compile_fast` prepends `enable`
// directives, `const F` (8 on Apple, 16 on NVIDIA/RADV) and the `AM`/`BM`/`CM` cooperative-matrix
// aliases; `WG`, `ROWS`, `KS` and `PAIR_ROWS` are pipeline overrides. ROWS is 4F or 8F, and K
// advances KS per step (default 8F² / ROWS, overridden to 32 on F = 16 Wave64), so staging takes
// 2–3 KB of shared memory at F = 8, and the c tile goes out in rounds of 2F rows: shared memory
// sets occupancy.
// 4F-row tiles serve short inputs, where 8F-row ones leave too few workgroups or too much padding.
// A dispatch with m == 0 is a probe: it writes the subgroup size and count to c[0..2].

// 0: F32, 1: F16, 2: Q8_0, 3: Q5_0, 4: Q4_0, 5: Q4_1, 6: Q5_1, 7: Q4_K, 8: Q6_K, 9: Q5_K.
override WTYPE: u32;
// Four subgroups per workgroup: 128 threads at Wave32, 256 at Wave64.
override WG: u32 = 128u;
override PAIR_ROWS: bool = false;
// 4F or 8F, and the K step.
override ROWS: u32;
override KS: u32 = 8u * F * F / ROWS;
// W has rows up to n rounded up to 64, so a tile 128 wide may pass them: its loads past them are
// skipped. Checking at F = 8 too cost GigaAM on 34 s 8% on an M2. Stores past n (c's row width,
// which may be a multiple of 32 only) are skipped at any F.
const WIDE: bool = F > 8u;
const TF: u32 = select(F, F + 4u, WIDE);
// Halves of the a tile, where the Wᵀ tile starts.
override AT: u32 = (KS / F) * ROWS * TF;

struct Params {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
  alpha: f32,
  dual: u32,
  offset: u32,
  // Q4 and Q5 conv rows shorter than `k`: the file's blocks use this stride, and columns from
  // here to `k` are zero. 0 means the stored row is already `k` wide.
  src_k: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<u32>;
// Second view of @binding(3) for native vec4<f16> loads: Naga 30 does not support width-changing
// `bitcast<vec2<f16>>(u32)`, and `unpack2x16float` would round-trip through f32.
@group(0) @binding(3) var<storage, read> wf16: array<vec4<f16>>;
// Q8_0, Q5_0 and Q4_0: one f16 scale per block, two per word. Q4_1 and Q5_1: scale and minimum.
@group(0) @binding(4) var<storage, read> scales: array<u32>;

// a as F×F row-major fragments [k / F][row / F] at 0, Wᵀ as fragments [k / F][col / F] (k as rows)
// at AT.
var<workgroup> tile: array<f16, AT + (KS / F) * 8u * F * TF>;
// F rows of two horizontal quadrants at a time, flushed in pairs to keep LDS <= 32 KiB when F = 16.
var<workgroup> ct: array<f32, 8u * F * F>;

// GELU as gemm.wgsl's.
fn gelu(x: f32) -> f32 {
  let z = abs(0.70710678118654752440 * x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * e);
}

fn scale(block: u32) -> f32 {
  let s = unpack2x16float(scales[block / 2u]);
  return select(s.x, s.y, (block & 1u) == 1u);
}

fn put_a4(r: u32, kk: u32, v: vec4<f32>) {
  let o = (kk / F * ROWS + r) * TF + kk % F;
  tile[o] = f16(v.x);
  tile[o + 1u] = f16(v.y);
  tile[o + 2u] = f16(v.z);
  tile[o + 3u] = f16(v.w);
}

// Same load as gemm.wgsl's q5_word and q5_4. This module is not concatenated with that one.
fn q5_word(x: u32) -> u32 {
  let block = x / 32u;
  let group = (x % 32u) / 4u;
  let bit = group * 20u;
  let byte = block * 24u + (bit >> 3u);
  let i = byte >> 2u;
  let s = (byte & 3u) * 8u;
  var word = w[i];
  if (s != 0u) {
    word = (word >> s) | (w[i + 1u] << (32u - s));
  }
  return word >> (bit & 7u);
}

fn q5_codes4(x: u32) -> vec4<f32> {
  let packed = q5_word(x);
  return vec4(f32(packed & 31u), f32((packed >> 5u) & 31u), f32((packed >> 10u) & 31u), f32((packed >> 15u) & 31u));
}

fn q5_4(x: u32) -> vec4<f32> {
  return (q5_codes4(x) - 16.0) * scale(x / 32u);
}

// Same Q4 load as gemm.wgsl. This module is not concatenated with that one.
fn q4_codes4(x: u32) -> vec4<f32> {
  let block = x / 32u;
  let local = x % 32u;
  let word = w[block * 4u + local / 8u];
  let bits = (word >> ((local % 8u) * 4u)) & 0xFFFFu;
  return vec4(f32(bits & 15u), f32((bits >> 4u) & 15u), f32((bits >> 8u) & 15u), f32((bits >> 12u) & 15u));
}

fn q4_4(x: u32) -> vec4<f32> {
  return (q4_codes4(x) - 8.0) * scale(x / 32u);
}

fn dm(block: u32) -> vec2<f32> {
  return unpack2x16float(scales[block]);
}

fn q41_4(x: u32) -> vec4<f32> {
  let s = dm(x / 32u);
  return q4_codes4(x) * s.x + s.y;
}

fn q51_4(x: u32) -> vec4<f32> {
  let s = dm(x / 32u);
  return q5_codes4(x) * s.x + s.y;
}

fn src_stride() -> u32 {
  return select(p.k, p.src_k, p.src_k != 0u);
}

fn lane(v: vec4<f32>, x: u32) -> f32 {
  switch x & 3u {
    case 0u: { return v.x; }
    case 1u: { return v.y; }
    case 2u: { return v.z; }
    default: { return v.w; }
  }
}

fn q4_one(e: u32) -> f32 { return lane(q4_4(e & ~3u), e); }
fn q5_one(e: u32) -> f32 { return lane(q5_4(e & ~3u), e); }
fn q41_one(e: u32) -> f32 { return lane(q41_4(e & ~3u), e); }
fn q51_one(e: u32) -> f32 { return lane(q51_4(e & ~3u), e); }

fn q4_at(row: u32, col: u32) -> vec4<f32> {
  if (p.src_k == 0u) { return q4_4(row * p.k + col); }
  let src = src_stride();
  let e = row * src + col;
  return vec4<f32>(
    select(0.0, q4_one(e), col < src),
    select(0.0, q4_one(e + 1u), col + 1u < src),
    select(0.0, q4_one(e + 2u), col + 2u < src),
    select(0.0, q4_one(e + 3u), col + 3u < src),
  );
}

fn q5_at(row: u32, col: u32) -> vec4<f32> {
  if (p.src_k == 0u) { return q5_4(row * p.k + col); }
  let src = src_stride();
  let e = row * src + col;
  return vec4<f32>(
    select(0.0, q5_one(e), col < src),
    select(0.0, q5_one(e + 1u), col + 1u < src),
    select(0.0, q5_one(e + 2u), col + 2u < src),
    select(0.0, q5_one(e + 3u), col + 3u < src),
  );
}

fn q41_at(row: u32, col: u32) -> vec4<f32> {
  if (p.src_k == 0u) { return q41_4(row * p.k + col); }
  let src = src_stride();
  let e = row * src + col;
  return vec4<f32>(
    select(0.0, q41_one(e), col < src),
    select(0.0, q41_one(e + 1u), col + 1u < src),
    select(0.0, q41_one(e + 2u), col + 2u < src),
    select(0.0, q41_one(e + 3u), col + 3u < src),
  );
}

fn q51_at(row: u32, col: u32) -> vec4<f32> {
  if (p.src_k == 0u) { return q51_4(row * p.k + col); }
  let src = src_stride();
  let e = row * src + col;
  return vec4<f32>(
    select(0.0, q51_one(e), col < src),
    select(0.0, q51_one(e + 1u), col + 1u < src),
    select(0.0, q51_one(e + 2u), col + 2u < src),
    select(0.0, q51_one(e + 3u), col + 3u < src),
  );
}

// Same Q4_K load as gemm.wgsl. This module is not concatenated with that one.
fn q4k_codes4(x: u32) -> vec4<f32> {
  let bits = (w[x >> 3u] >> ((x & 4u) << 2u)) & 0xFFFFu;
  return vec4(f32(bits & 15u), f32((bits >> 4u) & 15u), f32((bits >> 8u) & 15u), f32((bits >> 12u) & 15u));
}

fn q4k_dm(x: u32) -> vec2<f32> {
  let i = (x >> 5u) << 1u;
  return vec2(bitcast<f32>(scales[i]), bitcast<f32>(scales[i + 1u]));
}

fn q4k_4(x: u32) -> vec4<f32> {
  let s = q4k_dm(x);
  return q4k_codes4(x) * s.x - s.y;
}

// Same Q6_K load as gemm.wgsl. This module is not concatenated with that one.
fn q6k_4(x: u32) -> vec4<f32> {
  let block = x / 256u;
  let local = x % 256u;
  let codes = vec4<f32>(unpack4xI8(w[block * 64u + local / 4u]));
  let base = block * 5u;
  let byte = 2u + local / 16u;
  let shift = (byte % 4u) * 8u;
  let raw = (scales[base + byte / 4u] >> shift) & 255u;
  let sc = select(f32(raw), f32(raw) - 256.0, raw >= 128u);
  let d = unpack2x16float(scales[base]).x;
  return codes * (d * sc);
}

// Packed 20-byte Q5_K scale record (matches gemm.wgsl's q5k_dm).
fn q5k_dm(x: u32) -> vec2<f32> {
  let block = x / 256u;
  let sub = (x % 256u) / 32u;
  let base = block * 5u;
  let hd = unpack2x16float(scales[base]);
  let shift = (sub % 4u) * 8u;
  let scale = (scales[base + 1u + sub / 4u] >> shift) & 255u;
  let min = (scales[base + 3u + sub / 4u] >> shift) & 255u;
  return vec2(hd.x * f32(scale), hd.y * f32(min));
}

// Same Q5_K load as gemm.wgsl. This module is not concatenated with that one.
fn q5k_4(x: u32) -> vec4<f32> {
  let block = x / 256u;
  let local = x % 256u;
  let codes = vec4<f32>(unpack4xI8(w[block * 64u + local / 4u]));
  let s = q5k_dm(x);
  return codes * s.x - s.y;
}

// Stages a[m0 + i / (KS / 4)][k0 + i % (KS / 4) · 4 ..+4].
fn stage_a(m0: u32, k0: u32, i: u32) {
  let r = i / (KS / 4u);
  let kk = i % (KS / 4u) * 4u;
  var v = vec4<f32>(0.0);
  if (m0 + r < p.m) {
    v = a[((m0 + r) * p.k + k0 + kk) / 4u];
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
    v0 = a[q];
    v1 = a[q + 1u];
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

fn stage_q8_16(n0: u32, k0: u32, i: u32) {
  let ks16 = max(KS / 16u, 1u);
  let r = i / ks16;
  let kk = i % ks16 * 16u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  var v2 = vec4<f32>(0.0);
  var v3 = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    let s = scale(x / 32u);
    let q = x / 4u;
    v0 = vec4<f32>(unpack4xI8(w[q])) * s;
    v1 = vec4<f32>(unpack4xI8(w[q + 1u])) * s;
    v2 = vec4<f32>(unpack4xI8(w[q + 2u])) * s;
    v3 = vec4<f32>(unpack4xI8(w[q + 3u])) * s;
  }
  put_w4(r, kk, v0);
  put_w4(r, kk + 4u, v1);
  put_w4(r, kk + 8u, v2);
  put_w4(r, kk + 12u, v3);
}

fn stage_f32_8(n0: u32, k0: u32, i: u32) {
  let r = i / (KS / 8u);
  let kk = i % (KS / 8u) * 8u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    v0 = bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]));
    v1 = bitcast<vec4<f32>>(vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]));
  }
  put_w4(r, kk, v0);
  put_w4(r, kk + 4u, v1);
}

// Stages F32 / Q8_0 W[n0 + i / (KS / 4)][k0 + i % (KS / 4) · 4 ..+4], dequantized.
fn stage_w(n0: u32, k0: u32, i: u32) {
  let r = i / (KS / 4u);
  let kk = i % (KS / 4u) * 4u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    switch WTYPE {
      case 0u: { v = bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u])); }
      case 3u: { v = q5_at(n0 + r, k0 + kk); }
      case 4u: { v = q4_at(n0 + r, k0 + kk); }
      case 5u: { v = q41_at(n0 + r, k0 + kk); }
      case 6u: { v = q51_at(n0 + r, k0 + kk); }
      case 7u: { v = q4k_4(x); }
      case 8u: { v = q6k_4(x); }
      case 9u: { v = q5k_4(x); }
      default: { v = vec4<f32>(unpack4xI8(w[x / 4u])) * scale(x / 32u); }
    }
  }
  put_w4(r, kk, v);
}

fn swish_r(v: f32) -> f32 {
  let u = 0.683202862739563 * v - 0.31602001190185547;
  return u / (1.0 + exp(-u)) - 0.012898006476461887 * v + 0.133248575988922;
}

fn swish_l(v: f32) -> f32 {
  let u = 0.639521598815918 * v - 2.087040662765503;
  return u / (1.0 + exp(-u)) - 0.021007252857089043 * v + 0.2303316444158554;
}

// Stages F16 W[n0 + i / (KS / 4)][k0 + i % (KS / 4) · 4 ..+4] directly as f16.
fn stage_w_f16(n0: u32, k0: u32, i: u32) {
  let r = i / (KS / 4u);
  let kk = i % (KS / 4u) * 4u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v = vec4<f16>(0.0);
  if (!WIDE || n0 + r < p.n) {
    v = wf16[x / 4u];
  }
  put_wf16_4(r, kk, v);
}

fn stage_w16_f16(n0: u32, k0: u32, i: u32) {
  let ks16 = max(KS / 16u, 1u);
  let r = i / ks16;
  let kk = i % ks16 * 16u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f16>(0.0);
  var v1 = vec4<f16>(0.0);
  var v2 = vec4<f16>(0.0);
  var v3 = vec4<f16>(0.0);
  if (!WIDE || n0 + r < p.n) {
    let q = x / 4u;
    v0 = wf16[q];
    v1 = wf16[q + 1u];
    v2 = wf16[q + 2u];
    v3 = wf16[q + 3u];
  }
  put_wf16_4(r, kk, v0);
  put_wf16_4(r, kk + 4u, v1);
  put_wf16_4(r, kk + 8u, v2);
  put_wf16_4(r, kk + 12u, v3);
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

fn stage_w_tile(n0: u32, k0: u32, lane: u32) {
  if (WTYPE == 2u && KS >= 32u) {
    stage_q8_16(n0, k0, lane);
    for (var j = 1u; j < F * KS / (2u * WG); j++) {
      stage_q8_16(n0, k0, lane + j * WG);
    }
  } else if (WTYPE == 0u && KS >= 32u) {
    stage_f32_8(n0, k0, lane);
    for (var j = 1u; j < F * KS / WG; j++) {
      stage_f32_8(n0, k0, lane + j * WG);
    }
  } else {
    stage_w(n0, k0, lane);
    for (var j = 1u; j < 2u * F * KS / WG; j++) {
      stage_w(n0, k0, lane + j * WG);
    }
  }
}

fn stage_wf16_tile(n0: u32, k0: u32, lane: u32) {
  if (KS >= 32u) {
    stage_w16_f16(n0, k0, lane);
    for (var j = 1u; j < F * KS / (2u * WG); j++) {
      stage_w16_f16(n0, k0, lane + j * WG);
    }
  } else {
    stage_w_f16(n0, k0, lane);
    for (var j = 1u; j < 2u * F * KS / WG; j++) {
      stage_w_f16(n0, k0, lane + j * WG);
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
      let v = ct[i] + bias[n];
      let o = m * (p.n + p.dual) + n;
      switch p.mode {
        case 1u: { c[o] = v / (1.0 + exp(-v)); }
        case 2u: { c[o] = max(v, 0.0); }
        case 3u: { c[o] += p.alpha * v; }
        case 4u: { c[o] = gelu(v); }
        case 5u: { c[o] += gelu(v); }
        case 6u: { c[o] = tanh(clamp(v, -10.0, 10.0)); }
        case 7u: { c[o] = swish_r(v); }
        case 8u: { c[o] = swish_l(v); }
        default: { c[o] = v; }
      }
      if (n < p.dual) {
        c[o + p.n] = ct[i] + bias[p.n + n];
      }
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
fn gemm(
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
    stage_w_tile(n0, k0, lane);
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
