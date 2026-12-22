// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Linear layer c = epilogue(a·Wᵀ + bias): `a` is row-major [m][k] F32, W is [n][k] in its GGUF
// type. A workgroup computes a ROWS×128 tile of c. K advances 32 per step (one Q8_0 block). W
// has a multiple of 64 rows and k % 32 == 0; c's rows are n + dual
// wide, and outputs from n on (W's zero rows) are not written. W and `a` are rounded to f16, as
// ggml-metal's `kernel_mul_mm` (`ggml/src/ggml-metal/kernels/mul_mm.metal`) does. Without the
// rounding of W, near-ties (one CTC frame of e2e-ctc on ru-short) fall on the other side; without
// the rounding of `a`, the ivrit he-long near-tie does. The module also holds `gemv`, for one row
// of `a` (not rounded, as `mul_mv`), and `embed`.

// Weight type, one pipeline each: 0: F32, 1: F16, 2: Q8_0.
override WTYPE: u32;
// Rows of the GEMM's tile: 64, or 32 (more workgroups).
override ROWS: u32 = 64u;

struct Params {
  m: u32,
  // Output columns per row of c (before the dual ones); embed: c's first output.
  n: u32,
  k: u32,
  // With v = a·Wᵀ + bias, c = v, 1: SiLU(v), 2: ReLU(v), 3: c + alpha·v, 4: GELU(v), 5: c + GELU(v),
  // 6: tanh(v), 7: SwishR(v), 8: SwishL(v) (GigaAM Zapformer).
  mode: u32,
  alpha: f32,
  // Rows of c are n + dual wide: outputs j < dual are written again at n + j with bias[n + j].
  dual: u32,
  // gemv: c's first output; embed: the first float of the position's row in `a`.
  offset: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
// F32 as bits, F16 as pairs, Q8_0 as 4 int8 per word.
@group(0) @binding(3) var<storage, read> w: array<u32>;
// Q8_0 block scales as f16 pairs (any buffer for other types).
@group(0) @binding(4) var<storage, read> scales: array<u32>;
// `a` for the GEMM's 16-byte loads.
@group(0) @binding(0) var<storage, read> a4: array<vec4<f32>>;
// RMS norm weights for gemv_wide_rms (reuses binding 1, bias is zero).
@group(0) @binding(1) var<storage, read> norm_w4: array<vec4<f32>>;

// Rounds to the nearest f16, ties to even, by hand: NVIDIA's Vulkan driver folds
// unpack2x16float(pack2x16float(x)) into x and AMD's truncates. Normal halves keep 10 mantissa
// bits, subnormal ones are multiples of 2^-24. Values past the f16 range keep their exponent
// rather than become inf.
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

fn scale(block: u32) -> f32 {
  let s = unpack2x16float(scales[block / 2u]);
  return select(s.x, s.y, (block & 1u) == 1u);
}

// The [ROWS][32] tile of a as [row][k quad], rows padded to 9 quads against bank conflicts; the
// [32][128] tile of W as [k][column quad], packed as f16 pairs when weights fit binary16 (the
// exponent-preserving fallback replaces these with `array<vec4<f32>, 1024>`).
var<workgroup> at: array<vec4<f32>, 576>;
var<workgroup> wt16: array<vec2<u32>, 1024>;

fn store_wt(i: u32, v: vec4<f32>) {
  wt16[i] = vec2(pack2x16float(vec2(v.x, v.y)), pack2x16float(vec2(v.z, v.w)));
}

fn load_wt(i: u32) -> vec4<f32> {
  let p = wt16[i];
  return vec4(unpack2x16float(p.x), unpack2x16float(p.y));
}

// GELU with erf as ggml-metal computes it: `erf_approx` (Abramowitz–Stegun 7.1.26) in
// ggml/src/ggml-metal/kernels/common.h, `0.5·x·(1 + erf(x/√2))` in unary.metal.
fn gelu(x: f32) -> f32 {
  let z = abs(0.70710678118654752440 * x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * e);
}

fn swish_r(v: f32) -> f32 {
  let u = 0.683202862739563 * v - 0.31602001190185547;
  return u / (1.0 + exp(-u)) - 0.012898006476461887 * v + 0.133248575988922;
}

fn swish_l(v: f32) -> f32 {
  let u = 0.639521598815918 * v - 2.087040662765503;
  return u / (1.0 + exp(-u)) - 0.021007252857089043 * v + 0.2303316444158554;
}

fn store_one(i: u32, v: f32) {
  switch p.mode {
    case 1u: { c[i] = v / (1.0 + exp(-v)); }
    case 2u: { c[i] = max(v, 0.0); }
    case 3u: { c[i] += p.alpha * v; }
    case 4u: { c[i] = gelu(v); }
    case 5u: { c[i] += gelu(v); }
    // tanh(±10) is ±1 in f32; some drivers' tanh overflows to NaN on large inputs.
    case 6u: { c[i] = tanh(clamp(v, -10.0, 10.0)); }
    case 7u: { c[i] = swish_r(v); }
    case 8u: { c[i] = swish_l(v); }
    default: { c[i] = v; }
  }
}

fn epilogue(m: u32, n: u32, acc: f32) {
  if (n >= p.n) {
    return;
  }
  let i = m * (p.n + p.dual) + n;
  store_one(i, acc + bias[n]);
  if (n < p.dual) {
    c[i + p.n] = acc + bias[p.n + n];
  }
}

fn store(m: u32, n0: u32, acc: vec4<f32>) {
  if (m < p.m) {
    epilogue(m, n0, acc.x);
    epilogue(m, n0 + 1u, acc.y);
    epilogue(m, n0 + 2u, acc.z);
    epilogue(m, n0 + 3u, acc.w);
  }
}

// The words of W[n][k..k + 4]; for Q8_0 one, the word of its block's scale and the block's
// parity. Zeros from row p.n on.
fn w_words(n: u32, k: u32) -> vec4<u32> {
  if (n >= p.n) {
    return vec4(0u);
  }
  let x = n * p.k + k;
  switch WTYPE {
    case 0u: { return vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]); }
    case 1u: { return vec4(w[x / 2u], w[x / 2u + 1u], 0u, 0u); }
    default: { return vec4(w[x / 4u], scales[x / 64u], (x / 32u) & 1u, 0u); }
  }
}

// The 4 weights of `w_words`, rounded.
fn w_floats(v: vec4<u32>) -> vec4<f32> {
  var x: vec4<f32>;
  switch WTYPE {
    case 0u: { x = bitcast<vec4<f32>>(v); }
    case 1u: { x = vec4(unpack2x16float(v.x), unpack2x16float(v.y)); }
    default: {
      let s = unpack2x16float(v.y);
      x = vec4<f32>(unpack4xI8(v.x)) * select(s.x, s.y, v.z == 1u);
    }
  }
  return vec4(to_half(x.x), to_half(x.y), to_half(x.z), to_half(x.w));
}

fn half4(v: vec4<f32>) -> vec4<f32> {
  return vec4(to_half(v.x), to_half(v.y), to_half(v.z), to_half(v.w));
}

// What a thread stages per K step: a quads of rows r and r + 32, and W words of 4 rows.
struct Fetch {
  a0: vec4<f32>,
  a1: vec4<f32>,
  w0: vec4<u32>,
  w1: vec4<u32>,
  w2: vec4<u32>,
  w3: vec4<u32>,
}

// Thread lid's share of the K step from k0: a rows m0 + lid / 8 (and + 32) at quad lid % 8, W rows
// from n0 + 4·(lid / 8) at the quad lid % 8.
fn fetch(m0: u32, n0: u32, k0: u32, lid: u32) -> Fetch {
  var f: Fetch;
  let r = m0 + lid / 8u;
  let k = k0 + 4u * (lid % 8u);
  if (r < p.m) {
    f.a0 = half4(a4[(r * p.k + k) / 4u]);
  }
  if (ROWS == 64u && r + 32u < p.m) {
    f.a1 = half4(a4[((r + 32u) * p.k + k) / 4u]);
  }
  let n = n0 + 4u * (lid / 8u);
  f.w0 = w_words(n, k);
  f.w1 = w_words(n + 1u, k);
  f.w2 = w_words(n + 2u, k);
  f.w3 = w_words(n + 3u, k);
  return f;
}

// A workgroup computes a ROWS×128 tile of c: thread (tx, ty) = (lid % 16, lid / 16) rows ty + 16i
// and columns 4tx.. and 64 + 4tx.., four each, summed over k in order. The next K step's loads
// are issued before this one's products, which hides their latency on GPUs with few workgroups.
@compute @workgroup_size(256)
fn gemm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * 128u;
  let m0 = wg.y * ROWS;
  let tx = lid % 16u;
  let ty = lid / 16u;
  var c00: vec4<f32>;
  var c01: vec4<f32>;
  var c10: vec4<f32>;
  var c11: vec4<f32>;
  var c20: vec4<f32>;
  var c21: vec4<f32>;
  var c30: vec4<f32>;
  var c31: vec4<f32>;
  let r = lid / 8u;
  let kq = 4u * (lid % 8u);
  var f = fetch(m0, n0, 0u, lid);
  for (var k0 = 0u; k0 < p.k; k0 += 32u) {
    at[r * 9u + kq / 4u] = f.a0;
    if (ROWS == 64u) {
      at[(r + 32u) * 9u + kq / 4u] = f.a1;
    }
    // W transposed to [k][column quad], packed as two f16 pairs per quad.
    let x0 = w_floats(f.w0);
    let x1 = w_floats(f.w1);
    let x2 = w_floats(f.w2);
    let x3 = w_floats(f.w3);
    store_wt(kq * 32u + r, vec4(x0.x, x1.x, x2.x, x3.x));
    store_wt((kq + 1u) * 32u + r, vec4(x0.y, x1.y, x2.y, x3.y));
    store_wt((kq + 2u) * 32u + r, vec4(x0.z, x1.z, x2.z, x3.z));
    store_wt((kq + 3u) * 32u + r, vec4(x0.w, x1.w, x2.w, x3.w));
    if (k0 + 32u < p.k) {
      f = fetch(m0, n0, k0 + 32u, lid);
    }
    workgroupBarrier();
    for (var kq = 0u; kq < 8u; kq++) {
      let a0 = at[ty * 9u + kq];
      let a1 = at[(ty + 16u) * 9u + kq];
      var a2: vec4<f32>;
      var a3: vec4<f32>;
      if (ROWS == 64u) {
        a2 = at[(ty + 32u) * 9u + kq];
        a3 = at[(ty + 48u) * 9u + kq];
      }
      for (var j = 0u; j < 4u; j++) {
        let b0 = load_wt((4u * kq + j) * 32u + tx);
        let b1 = load_wt((4u * kq + j) * 32u + 16u + tx);
        c00 += a0[j] * b0;
        c01 += a0[j] * b1;
        c10 += a1[j] * b0;
        c11 += a1[j] * b1;
        if (ROWS == 64u) {
          c20 += a2[j] * b0;
          c21 += a2[j] * b1;
          c30 += a3[j] * b0;
          c31 += a3[j] * b1;
        }
      }
    }
    workgroupBarrier();
  }
  let n = n0 + 4u * tx;
  store(m0 + ty, n, c00);
  store(m0 + ty, n + 64u, c01);
  store(m0 + ty + 16u, n, c10);
  store(m0 + ty + 16u, n + 64u, c11);
  if (ROWS == 64u) {
    store(m0 + ty + 32u, n, c20);
    store(m0 + ty + 32u, n + 64u, c21);
    store(m0 + ty + 48u, n, c30);
    store(m0 + ty + 48u, n + 64u, c31);
  }
}

// a[8j..8j + 8]·W[row][8j..8j + 8]. Q8_0 scales the int8 sum once per 8 weights, as ggml's
// `mul_mv` does; W is not rounded.
fn dot8(row: u32, j: u32, a0: vec4<f32>, a1: vec4<f32>) -> f32 {
  let x = row * p.k + 8u * j;
  switch WTYPE {
    case 0u: {
      let w0 = vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]);
      let w1 = vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]);
      return dot(bitcast<vec4<f32>>(w0), a0) + dot(bitcast<vec4<f32>>(w1), a1);
    }
    case 1u: {
      let h = x / 2u;
      let w0 = vec4(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));
      return dot(w0, a0) + dot(vec4(unpack2x16float(w[h + 2u]), unpack2x16float(w[h + 3u])), a1);
    }
    default: {
      let q = x / 4u;
      let d = dot(vec4<f32>(unpack4xI8(w[q])), a0) + dot(vec4<f32>(unpack4xI8(w[q + 1u])), a1);
      return d * scale(x / 32u);
    }
  }
}

var<workgroup> red: array<f32, 256>;

// The sum of s over each group of 32 threads (lid / 32), for its lane 0. subgroup.wgsl has the
// fast version.
fn group_sum(s: f32, lid: u32) -> f32 {
  let lane = lid % 32u;
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lane < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  return red[lid - lane];
}

// The sum of s over a 64-thread workgroup, for lane 0. subgroup.wgsl has the fast version.
fn sum64(s: f32, lid: u32) -> f32 {
  red[lid] = s;
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    if (lid < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// c[offset + n] = epilogue(a·W[n] + bias[n]) for one row of a: 8 groups of 32 threads, 1 row of W
// per group, each thread over 8 weights at a time (8 contiguous words per 4 threads and row).
@compute @workgroup_size(256)
fn gemv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// One row per 64-thread workgroup for small-N matrices (more workgroups across CUs, single
// Wave64 subgroup reduction).
@compute @workgroup_size(64)
fn gemv_wide(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.x;
  var s = 0.0;
  let nj = p.k / 8u;
  var j = lid;
  for (; j + 64u < nj; j += 128u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
    let j1 = j + 64u;
    s += dot8(row, j1, a4[2u * j1], a4[2u * j1 + 1u]);
  }
  for (; j < nj; j += 64u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
  }
  let t = sum64(s, lid);
  if (lid == 0u) {
    store_one(p.offset + row, t + bias[row]);
  }
}

// Fused RMS norm (eps in p.alpha, no bias) + gemv_wide: one row per 64-thread workgroup.
@compute @workgroup_size(64)
fn gemv_wide_rms(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.x;
  let nj = p.k / 8u;
  if (nj == 128u) {
    let j0 = lid;
    let j1 = lid + 64u;
    let x0 = a4[2u * j0];
    let x1 = a4[2u * j0 + 1u];
    let x2 = a4[2u * j1];
    let x3 = a4[2u * j1 + 1u];
    let sq = (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3));
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    let a0 = x0 * r * norm_w4[2u * j0];
    let a1 = x1 * r * norm_w4[2u * j0 + 1u];
    let a2 = x2 * r * norm_w4[2u * j1];
    let a3 = x3 * r * norm_w4[2u * j1 + 1u];
    let s = dot8(row, j0, a0, a1) + dot8(row, j1, a2, a3);
    let t = sum64(s, lid);
    if (lid == 0u) {
      c[p.offset + row] = t;
    }
    return;
  }
  var sq = 0.0;
  for (var j = lid; j < nj; j += 64u) {
    let x0 = a4[2u * j];
    let x1 = a4[2u * j + 1u];
    sq += dot(x0, x0) + dot(x1, x1);
  }
  let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
  var s = 0.0;
  for (var j = lid; j < nj; j += 64u) {
    let a0 = a4[2u * j] * r * norm_w4[2u * j];
    let a1 = a4[2u * j + 1u] * r * norm_w4[2u * j + 1u];
    s += dot8(row, j, a0, a1);
  }
  let t = sum64(s, lid);
  if (lid == 0u) {
    c[p.offset + row] = t;
  }
}

// Fused RMS norm + interleaved [up, gate] SwiGLU: one 64-thread workgroup per output element.
@compute @workgroup_size(64)
fn gemv_wide_rms_swiglu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

@group(0) @binding(5) var<storage, read> ids: array<u32>;

// Row r of c from float n on = W[ids[m + r]] + a[offset..] + bias for k values: a row of an
// embedding table in its GGUF type, plus a position's row. Grid: (k / 256, rows).
@compute @workgroup_size(256)
fn embed(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.k) {
    return;
  }
  let x = ids[p.m + id.y] * p.k + i;
  var v: f32;
  switch WTYPE {
    case 0u: { v = bitcast<f32>(w[x]); }
    case 1u: { v = unpack2x16float(w[x / 2u])[x % 2u]; }
    default: { v = f32(unpack4xI8(w[x / 4u])[x % 4u]) * scale(x / 32u); }
  }
  c[p.n + id.y * p.k + i] = v + a[p.offset + i] + bias[i];
}

// Dots 8 packed Q8_0 words (32 int8 weights) against a4[base..base+8].
fn dot_q8_b32(
  q0: u32, q1: u32, q2: u32, q3: u32,
  q4: u32, q5: u32, q6: u32, q7: u32,
  base: u32,
) -> f32 {
  return dot(vec4<f32>(unpack4xI8(q0)), a4[base])
    + dot(vec4<f32>(unpack4xI8(q1)), a4[base + 1u])
    + dot(vec4<f32>(unpack4xI8(q2)), a4[base + 2u])
    + dot(vec4<f32>(unpack4xI8(q3)), a4[base + 3u])
    + dot(vec4<f32>(unpack4xI8(q4)), a4[base + 4u])
    + dot(vec4<f32>(unpack4xI8(q5)), a4[base + 5u])
    + dot(vec4<f32>(unpack4xI8(q6)), a4[base + 6u])
    + dot(vec4<f32>(unpack4xI8(q7)), a4[base + 7u]);
}

// Loads 4 weights of row `row` at vec4 index `j` (element offset `4*j`) for F32/F16.
fn load_w4(row: u32, j: u32) -> vec4<f32> {
  let x = row * p.k + 4u * j;
  switch WTYPE {
    case 0u: {
      return bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]));
    }
    default: {
      let h = x / 2u;
      return vec4(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));
    }
  }
}

// Batched GEMV for up to 8 rows of `a` (`p.m` in 1..=8, starting at `p.offset`):
// 4 independent 32-lane groups per 128-thread workgroup, 2 weight rows per group (8 rows/WG).
// Uses `group_sum`, which runs barrier-free on both Wave32 (`subgroupAdd`) and Wave64
// (`subgroupShuffleXor`), and loads one Q8_0 block (32 weights, 1 scale) per lane per K-step.
// Grid: (min(ceil(n / 8), 65535), ceil(ceil(n / 8) / 65535), 1).
@compute @workgroup_size(128)
fn gemv_b8(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;
  let row1 = row0 + 1u;
  let valid0 = row0 < p.n;
  let valid1 = row1 < p.n;
  let r0w = min(row0, p.n - 1u);
  let r1w = min(row1, p.n - 1u);
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  let c_stride = p.n + p.dual;

  var s0_0 = 0.0; var s0_1 = 0.0; var s0_2 = 0.0; var s0_3 = 0.0;
  var s0_4 = 0.0; var s0_5 = 0.0; var s0_6 = 0.0; var s0_7 = 0.0;
  var s1_0 = 0.0; var s1_1 = 0.0; var s1_2 = 0.0; var s1_3 = 0.0;
  var s1_4 = 0.0; var s1_5 = 0.0; var s1_6 = 0.0; var s1_7 = 0.0;

  if (WTYPE == 2u) {
    let nb = p.k / 32u;
    for (var b = lane; b < nb; b += 32u) {
      let sb0 = r0w * nb + b;
      let sb1 = r1w * nb + b;
      let sc0 = scale(sb0);
      let sc1 = scale(sb1);
      let q0 = sb0 * 8u;
      let q1 = sb1 * 8u;
      let u0 = w[q0]; let u1 = w[q0 + 1u]; let u2 = w[q0 + 2u]; let u3 = w[q0 + 3u];
      let u4 = w[q0 + 4u]; let u5 = w[q0 + 5u]; let u6 = w[q0 + 6u]; let u7 = w[q0 + 7u];
      let v0 = w[q1]; let v1 = w[q1 + 1u]; let v2 = w[q1 + 2u]; let v3 = w[q1 + 3u];
      let v4 = w[q1 + 4u]; let v5 = w[q1 + 5u]; let v6 = w[q1 + 6u]; let v7 = w[q1 + 7u];
      let aj = 8u * b;
      let ab0 = r0 * a_stride + aj;
      s0_0 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab0);
      s1_0 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab0);
      if (m > 1u) {
        let ab = (r0 + 1u) * a_stride + aj;
        s0_1 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_1 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
      if (m > 2u) {
        let ab = (r0 + 2u) * a_stride + aj;
        s0_2 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_2 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
      if (m > 3u) {
        let ab = (r0 + 3u) * a_stride + aj;
        s0_3 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_3 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
      if (m > 4u) {
        let ab = (r0 + 4u) * a_stride + aj;
        s0_4 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_4 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
      if (m > 5u) {
        let ab = (r0 + 5u) * a_stride + aj;
        s0_5 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_5 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
      if (m > 6u) {
        let ab = (r0 + 6u) * a_stride + aj;
        s0_6 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_6 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
      if (m > 7u) {
        let ab = (r0 + 7u) * a_stride + aj;
        s0_7 += sc0 * dot_q8_b32(u0, u1, u2, u3, u4, u5, u6, u7, ab);
        s1_7 += sc1 * dot_q8_b32(v0, v1, v2, v3, v4, v5, v6, v7, ab);
      }
    }
  } else {
    let nq = p.k / 4u;
    for (var j = lane; j < nq; j += 32u) {
      let w0 = load_w4(r0w, j);
      let w1 = load_w4(r1w, j);
      let a0 = a4[r0 * a_stride + j];
      s0_0 += dot(w0, a0); s1_0 += dot(w1, a0);
      if (m > 1u) { let av = a4[(r0 + 1u) * a_stride + j]; s0_1 += dot(w0, av); s1_1 += dot(w1, av); }
      if (m > 2u) { let av = a4[(r0 + 2u) * a_stride + j]; s0_2 += dot(w0, av); s1_2 += dot(w1, av); }
      if (m > 3u) { let av = a4[(r0 + 3u) * a_stride + j]; s0_3 += dot(w0, av); s1_3 += dot(w1, av); }
      if (m > 4u) { let av = a4[(r0 + 4u) * a_stride + j]; s0_4 += dot(w0, av); s1_4 += dot(w1, av); }
      if (m > 5u) { let av = a4[(r0 + 5u) * a_stride + j]; s0_5 += dot(w0, av); s1_5 += dot(w1, av); }
      if (m > 6u) { let av = a4[(r0 + 6u) * a_stride + j]; s0_6 += dot(w0, av); s1_6 += dot(w1, av); }
      if (m > 7u) { let av = a4[(r0 + 7u) * a_stride + j]; s0_7 += dot(w0, av); s1_7 += dot(w1, av); }
    }
  }

  let bv0 = bias[r0w];
  let bv1 = bias[r1w];
  let t0_0 = group_sum(s0_0, lid); let t1_0 = group_sum(s1_0, lid);
  if (lane == 0u) {
    if (valid0) { store_one(r0 * c_stride + row0, t0_0 + bv0); }
    if (valid1) { store_one(r0 * c_stride + row1, t1_0 + bv1); }
  }
  if (m > 1u) {
    let t0 = group_sum(s0_1, lid); let t1 = group_sum(s1_1, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 1u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 1u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (m > 2u) {
    let t0 = group_sum(s0_2, lid); let t1 = group_sum(s1_2, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 2u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 2u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (m > 3u) {
    let t0 = group_sum(s0_3, lid); let t1 = group_sum(s1_3, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 3u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 3u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (m > 4u) {
    let t0 = group_sum(s0_4, lid); let t1 = group_sum(s1_4, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 4u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 4u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (m > 5u) {
    let t0 = group_sum(s0_5, lid); let t1 = group_sum(s1_5, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 5u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 5u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (m > 6u) {
    let t0 = group_sum(s0_6, lid); let t1 = group_sum(s1_6, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 6u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 6u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (m > 7u) {
    let t0 = group_sum(s0_7, lid); let t1 = group_sum(s1_7, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 7u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 7u) * c_stride + row1, t1 + bv1); }
    }
  }
}

// Like `gemv_b8` for row-interleaved `[up_0, gate_0, ...]` weights (`p.n` output pairs):
// 4 independent 32-lane groups per 128-thread workgroup, 1 (up, gate) pair per group (4 pairs/WG).
// Grid: (min(ceil(n / 4), 65535), ceil(ceil(n / 4) / 65535), 1).
@compute @workgroup_size(128)
fn gemv_b8_swiglu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let pair = (wg.y * 65535u + wg.x) * 4u + grp;
  let valid = pair < p.n;
  let pw = min(pair, p.n - 1u);
  let up_row = 2u * pw;
  let gate_row = up_row + 1u;
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;

  var u0 = 0.0; var u1 = 0.0; var u2 = 0.0; var u3 = 0.0;
  var u4 = 0.0; var u5 = 0.0; var u6 = 0.0; var u7 = 0.0;
  var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0;
  var g4 = 0.0; var g5 = 0.0; var g6 = 0.0; var g7 = 0.0;

  if (WTYPE == 2u) {
    let nb = p.k / 32u;
    for (var b = lane; b < nb; b += 32u) {
      let sbu = up_row * nb + b;
      let sbg = gate_row * nb + b;
      let scu = scale(sbu);
      let scg = scale(sbg);
      let qu = sbu * 8u;
      let qg = sbg * 8u;
      let wu0 = w[qu]; let wu1 = w[qu + 1u]; let wu2 = w[qu + 2u]; let wu3 = w[qu + 3u];
      let wu4 = w[qu + 4u]; let wu5 = w[qu + 5u]; let wu6 = w[qu + 6u]; let wu7 = w[qu + 7u];
      let wg0 = w[qg]; let wg1 = w[qg + 1u]; let wg2 = w[qg + 2u]; let wg3 = w[qg + 3u];
      let wg4 = w[qg + 4u]; let wg5 = w[qg + 5u]; let wg6 = w[qg + 6u]; let wg7 = w[qg + 7u];
      let aj = 8u * b;
      let ab0 = r0 * a_stride + aj;
      u0 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab0);
      g0 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab0);
      if (m > 1u) {
        let ab = (r0 + 1u) * a_stride + aj;
        u1 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g1 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
      if (m > 2u) {
        let ab = (r0 + 2u) * a_stride + aj;
        u2 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g2 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
      if (m > 3u) {
        let ab = (r0 + 3u) * a_stride + aj;
        u3 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g3 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
      if (m > 4u) {
        let ab = (r0 + 4u) * a_stride + aj;
        u4 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g4 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
      if (m > 5u) {
        let ab = (r0 + 5u) * a_stride + aj;
        u5 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g5 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
      if (m > 6u) {
        let ab = (r0 + 6u) * a_stride + aj;
        u6 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g6 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
      if (m > 7u) {
        let ab = (r0 + 7u) * a_stride + aj;
        u7 += scu * dot_q8_b32(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, ab);
        g7 += scg * dot_q8_b32(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, ab);
      }
    }
  } else {
    let nq = p.k / 4u;
    for (var j = lane; j < nq; j += 32u) {
      let wu = load_w4(up_row, j);
      let wg_v = load_w4(gate_row, j);
      let a0 = a4[r0 * a_stride + j];
      u0 += dot(wu, a0); g0 += dot(wg_v, a0);
      if (m > 1u) { let av = a4[(r0 + 1u) * a_stride + j]; u1 += dot(wu, av); g1 += dot(wg_v, av); }
      if (m > 2u) { let av = a4[(r0 + 2u) * a_stride + j]; u2 += dot(wu, av); g2 += dot(wg_v, av); }
      if (m > 3u) { let av = a4[(r0 + 3u) * a_stride + j]; u3 += dot(wu, av); g3 += dot(wg_v, av); }
      if (m > 4u) { let av = a4[(r0 + 4u) * a_stride + j]; u4 += dot(wu, av); g4 += dot(wg_v, av); }
      if (m > 5u) { let av = a4[(r0 + 5u) * a_stride + j]; u5 += dot(wu, av); g5 += dot(wg_v, av); }
      if (m > 6u) { let av = a4[(r0 + 6u) * a_stride + j]; u6 += dot(wu, av); g6 += dot(wg_v, av); }
      if (m > 7u) { let av = a4[(r0 + 7u) * a_stride + j]; u7 += dot(wu, av); g7 += dot(wg_v, av); }
    }
  }

  let bu = bias[up_row];
  let bg = bias[gate_row];
  let t0 = group_sum(u0, lid) + bu; let v0 = group_sum(g0, lid) + bg;
  if (lane == 0u && valid) { c[r0 * p.n + pair] = (v0 / (1.0 + exp(-v0))) * t0; }
  if (m > 1u) {
    let t = group_sum(u1, lid) + bu; let v = group_sum(g1, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 1u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (m > 2u) {
    let t = group_sum(u2, lid) + bu; let v = group_sum(g2, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 2u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (m > 3u) {
    let t = group_sum(u3, lid) + bu; let v = group_sum(g3, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 3u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (m > 4u) {
    let t = group_sum(u4, lid) + bu; let v = group_sum(g4, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 4u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (m > 5u) {
    let t = group_sum(u5, lid) + bu; let v = group_sum(g5, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 5u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (m > 6u) {
    let t = group_sum(u6, lid) + bu; let v = group_sum(g6, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 6u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (m > 7u) {
    let t = group_sum(u7, lid) + bu; let v = group_sum(g7, lid) + bg;
    if (lane == 0u && valid) { c[(r0 + 7u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
}
