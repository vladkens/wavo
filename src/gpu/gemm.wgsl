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

// Batched gemv_wide: reads each weight row W[row] once and multiplies by up to 8 rows of `a`
// (`p.m` in 1..=8, starting at row `p.offset`). Supports any `p.n` via 2D grid.
// Grid: (min(n, 65535), ceil(n / 65535), 1).
@compute @workgroup_size(64)
fn gemv_b8(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.y * 65535u + wg.x;
  if (row >= p.n) {
    return;
  }
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let nj = p.k / 8u;
  let a_stride = p.k / 4u;
  let c_stride = p.n + p.dual;
  var s0 = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  var s3 = 0.0;
  var s4 = 0.0;
  var s5 = 0.0;
  var s6 = 0.0;
  var s7 = 0.0;

  if (m == 8u) {
    let b0_row = r0 * a_stride;
    let b1_row = (r0 + 1u) * a_stride;
    let b2_row = (r0 + 2u) * a_stride;
    let b3_row = (r0 + 3u) * a_stride;
    let b4_row = (r0 + 4u) * a_stride;
    let b5_row = (r0 + 5u) * a_stride;
    let b6_row = (r0 + 6u) * a_stride;
    let b7_row = (r0 + 7u) * a_stride;
    for (var j = lid; j < nj; j += 64u) {
      let x = row * p.k + 8u * j;
      var w0: vec4<f32>;
      var w1: vec4<f32>;
      switch WTYPE {
        case 0u: {
          w0 = bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]));
          w1 = bitcast<vec4<f32>>(vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]));
        }
        case 1u: {
          let h = x / 2u;
          w0 = vec4(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));
          w1 = vec4(unpack2x16float(w[h + 2u]), unpack2x16float(w[h + 3u]));
        }
        default: {
          let q = x / 4u;
          let sc = scale(x / 32u);
          w0 = vec4<f32>(unpack4xI8(w[q])) * sc;
          w1 = vec4<f32>(unpack4xI8(w[q + 1u])) * sc;
        }
      }
      let aj = 2u * j;
      s0 += dot(w0, a4[b0_row + aj]) + dot(w1, a4[b0_row + aj + 1u]);
      s1 += dot(w0, a4[b1_row + aj]) + dot(w1, a4[b1_row + aj + 1u]);
      s2 += dot(w0, a4[b2_row + aj]) + dot(w1, a4[b2_row + aj + 1u]);
      s3 += dot(w0, a4[b3_row + aj]) + dot(w1, a4[b3_row + aj + 1u]);
      s4 += dot(w0, a4[b4_row + aj]) + dot(w1, a4[b4_row + aj + 1u]);
      s5 += dot(w0, a4[b5_row + aj]) + dot(w1, a4[b5_row + aj + 1u]);
      s6 += dot(w0, a4[b6_row + aj]) + dot(w1, a4[b6_row + aj + 1u]);
      s7 += dot(w0, a4[b7_row + aj]) + dot(w1, a4[b7_row + aj + 1u]);
    }
  } else {
    for (var j = lid; j < nj; j += 64u) {
      let x = row * p.k + 8u * j;
      var w0: vec4<f32>;
      var w1: vec4<f32>;
      switch WTYPE {
        case 0u: {
          w0 = bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]));
          w1 = bitcast<vec4<f32>>(vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]));
        }
        case 1u: {
          let h = x / 2u;
          w0 = vec4(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));
          w1 = vec4(unpack2x16float(w[h + 2u]), unpack2x16float(w[h + 3u]));
        }
        default: {
          let q = x / 4u;
          let sc = scale(x / 32u);
          w0 = vec4<f32>(unpack4xI8(w[q])) * sc;
          w1 = vec4<f32>(unpack4xI8(w[q + 1u])) * sc;
        }
      }
      let aj = 2u * j;
      let b0 = r0 * a_stride + aj;
      s0 += dot(w0, a4[b0]) + dot(w1, a4[b0 + 1u]);
      if (m > 1u) {
        let b1 = (r0 + 1u) * a_stride + aj;
        s1 += dot(w0, a4[b1]) + dot(w1, a4[b1 + 1u]);
      }
      if (m > 2u) {
        let b2 = (r0 + 2u) * a_stride + aj;
        s2 += dot(w0, a4[b2]) + dot(w1, a4[b2 + 1u]);
      }
      if (m > 3u) {
        let b3 = (r0 + 3u) * a_stride + aj;
        s3 += dot(w0, a4[b3]) + dot(w1, a4[b3 + 1u]);
      }
      if (m > 4u) {
        let b4 = (r0 + 4u) * a_stride + aj;
        s4 += dot(w0, a4[b4]) + dot(w1, a4[b4 + 1u]);
      }
      if (m > 5u) {
        let b5 = (r0 + 5u) * a_stride + aj;
        s5 += dot(w0, a4[b5]) + dot(w1, a4[b5 + 1u]);
      }
      if (m > 6u) {
        let b6 = (r0 + 6u) * a_stride + aj;
        s6 += dot(w0, a4[b6]) + dot(w1, a4[b6 + 1u]);
      }
      if (m > 7u) {
        let b7 = (r0 + 7u) * a_stride + aj;
        s7 += dot(w0, a4[b7]) + dot(w1, a4[b7 + 1u]);
      }
    }
  }

  let bv = bias[row];
  let t0 = sum64(s0, lid);
  if (lid == 0u) { store_one(r0 * c_stride + row, t0 + bv); }
  if (m > 1u) {
    let t1 = sum64(s1, lid);
    if (lid == 0u) { store_one((r0 + 1u) * c_stride + row, t1 + bv); }
  }
  if (m > 2u) {
    let t2 = sum64(s2, lid);
    if (lid == 0u) { store_one((r0 + 2u) * c_stride + row, t2 + bv); }
  }
  if (m > 3u) {
    let t3 = sum64(s3, lid);
    if (lid == 0u) { store_one((r0 + 3u) * c_stride + row, t3 + bv); }
  }
  if (m > 4u) {
    let t4 = sum64(s4, lid);
    if (lid == 0u) { store_one((r0 + 4u) * c_stride + row, t4 + bv); }
  }
  if (m > 5u) {
    let t5 = sum64(s5, lid);
    if (lid == 0u) { store_one((r0 + 5u) * c_stride + row, t5 + bv); }
  }
  if (m > 6u) {
    let t6 = sum64(s6, lid);
    if (lid == 0u) { store_one((r0 + 6u) * c_stride + row, t6 + bv); }
  }
  if (m > 7u) {
    let t7 = sum64(s7, lid);
    if (lid == 0u) { store_one((r0 + 7u) * c_stride + row, t7 + bv); }
  }
}

// Like `gemv_b8` but `W` is row-interleaved `[up_0, gate_0, ...]` with `p.n` output pairs and no
// bias/epilogue: writes `silu(gate) * up` to `c[r][p.n]` for `p.m` rows starting at `p.offset`.
// Grid: (min(n, 65535), ceil(n / 65535), 1).
@compute @workgroup_size(64)
fn gemv_b8_swiglu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.y * 65535u + wg.x;
  if (row >= p.n) {
    return;
  }
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let nj = p.k / 8u;
  let a_stride = p.k / 4u;
  let up_row = 2u * row;
  let gate_row = up_row + 1u;
  var u0 = 0.0;
  var u1 = 0.0;
  var u2 = 0.0;
  var u3 = 0.0;
  var u4 = 0.0;
  var u5 = 0.0;
  var u6 = 0.0;
  var u7 = 0.0;
  var g0 = 0.0;
  var g1 = 0.0;
  var g2 = 0.0;
  var g3 = 0.0;
  var g4 = 0.0;
  var g5 = 0.0;
  var g6 = 0.0;
  var g7 = 0.0;

  for (var j = lid; j < nj; j += 64u) {
    let xu = up_row * p.k + 8u * j;
    let xg = gate_row * p.k + 8u * j;
    var wu0: vec4<f32>;
    var wu1: vec4<f32>;
    var wg0: vec4<f32>;
    var wg1: vec4<f32>;
    switch WTYPE {
      case 0u: {
        wu0 = bitcast<vec4<f32>>(vec4(w[xu], w[xu + 1u], w[xu + 2u], w[xu + 3u]));
        wu1 = bitcast<vec4<f32>>(vec4(w[xu + 4u], w[xu + 5u], w[xu + 6u], w[xu + 7u]));
        wg0 = bitcast<vec4<f32>>(vec4(w[xg], w[xg + 1u], w[xg + 2u], w[xg + 3u]));
        wg1 = bitcast<vec4<f32>>(vec4(w[xg + 4u], w[xg + 5u], w[xg + 6u], w[xg + 7u]));
      }
      case 1u: {
        let hu = xu / 2u;
        let hg = xg / 2u;
        wu0 = vec4(unpack2x16float(w[hu]), unpack2x16float(w[hu + 1u]));
        wu1 = vec4(unpack2x16float(w[hu + 2u]), unpack2x16float(w[hu + 3u]));
        wg0 = vec4(unpack2x16float(w[hg]), unpack2x16float(w[hg + 1u]));
        wg1 = vec4(unpack2x16float(w[hg + 2u]), unpack2x16float(w[hg + 3u]));
      }
      default: {
        let qu = xu / 4u;
        let qg = xg / 4u;
        let su = scale(xu / 32u);
        let sg = scale(xg / 32u);
        wu0 = vec4<f32>(unpack4xI8(w[qu])) * su;
        wu1 = vec4<f32>(unpack4xI8(w[qu + 1u])) * su;
        wg0 = vec4<f32>(unpack4xI8(w[qg])) * sg;
        wg1 = vec4<f32>(unpack4xI8(w[qg + 1u])) * sg;
      }
    }
    let aj = 2u * j;
    let b0 = r0 * a_stride + aj;
    let a00 = a4[b0];
    let a01 = a4[b0 + 1u];
    u0 += dot(wu0, a00) + dot(wu1, a01);
    g0 += dot(wg0, a00) + dot(wg1, a01);
    if (m > 1u) {
      let b1 = (r0 + 1u) * a_stride + aj;
      let a10 = a4[b1];
      let a11 = a4[b1 + 1u];
      u1 += dot(wu0, a10) + dot(wu1, a11);
      g1 += dot(wg0, a10) + dot(wg1, a11);
    }
    if (m > 2u) {
      let b2 = (r0 + 2u) * a_stride + aj;
      let a20 = a4[b2];
      let a21 = a4[b2 + 1u];
      u2 += dot(wu0, a20) + dot(wu1, a21);
      g2 += dot(wg0, a20) + dot(wg1, a21);
    }
    if (m > 3u) {
      let b3 = (r0 + 3u) * a_stride + aj;
      let a30 = a4[b3];
      let a31 = a4[b3 + 1u];
      u3 += dot(wu0, a30) + dot(wu1, a31);
      g3 += dot(wg0, a30) + dot(wg1, a31);
    }
    if (m > 4u) {
      let b4 = (r0 + 4u) * a_stride + aj;
      let a40 = a4[b4];
      let a41 = a4[b4 + 1u];
      u4 += dot(wu0, a40) + dot(wu1, a41);
      g4 += dot(wg0, a40) + dot(wg1, a41);
    }
    if (m > 5u) {
      let b5 = (r0 + 5u) * a_stride + aj;
      let a50 = a4[b5];
      let a51 = a4[b5 + 1u];
      u5 += dot(wu0, a50) + dot(wu1, a51);
      g5 += dot(wg0, a50) + dot(wg1, a51);
    }
    if (m > 6u) {
      let b6 = (r0 + 6u) * a_stride + aj;
      let a60 = a4[b6];
      let a61 = a4[b6 + 1u];
      u6 += dot(wu0, a60) + dot(wu1, a61);
      g6 += dot(wg0, a60) + dot(wg1, a61);
    }
    if (m > 7u) {
      let b7 = (r0 + 7u) * a_stride + aj;
      let a70 = a4[b7];
      let a71 = a4[b7 + 1u];
      u7 += dot(wu0, a70) + dot(wu1, a71);
      g7 += dot(wg0, a70) + dot(wg1, a71);
    }
  }

  let bu = bias[up_row];
  let bg = bias[gate_row];
  let t0 = sum64(u0, lid) + bu;
  let v0 = sum64(g0, lid) + bg;
  if (lid == 0u) { c[r0 * p.n + row] = (v0 / (1.0 + exp(-v0))) * t0; }
  if (m > 1u) {
    let t1 = sum64(u1, lid) + bu;
    let v1 = sum64(g1, lid) + bg;
    if (lid == 0u) { c[(r0 + 1u) * p.n + row] = (v1 / (1.0 + exp(-v1))) * t1; }
  }
  if (m > 2u) {
    let t2 = sum64(u2, lid) + bu;
    let v2 = sum64(g2, lid) + bg;
    if (lid == 0u) { c[(r0 + 2u) * p.n + row] = (v2 / (1.0 + exp(-v2))) * t2; }
  }
  if (m > 3u) {
    let t3 = sum64(u3, lid) + bu;
    let v3 = sum64(g3, lid) + bg;
    if (lid == 0u) { c[(r0 + 3u) * p.n + row] = (v3 / (1.0 + exp(-v3))) * t3; }
  }
  if (m > 4u) {
    let t4 = sum64(u4, lid) + bu;
    let v4 = sum64(g4, lid) + bg;
    if (lid == 0u) { c[(r0 + 4u) * p.n + row] = (v4 / (1.0 + exp(-v4))) * t4; }
  }
  if (m > 5u) {
    let t5 = sum64(u5, lid) + bu;
    let v5 = sum64(g5, lid) + bg;
    if (lid == 0u) { c[(r0 + 5u) * p.n + row] = (v5 / (1.0 + exp(-v5))) * t5; }
  }
  if (m > 6u) {
    let t6 = sum64(u6, lid) + bu;
    let v6 = sum64(g6, lid) + bg;
    if (lid == 0u) { c[(r0 + 6u) * p.n + row] = (v6 / (1.0 + exp(-v6))) * t6; }
  }
  if (m > 7u) {
    let t7 = sum64(u7, lid) + bu;
    let v7 = sum64(g7, lid) + bg;
    if (lid == 0u) { c[(r0 + 7u) * p.n + row] = (v7 / (1.0 + exp(-v7))) * t7; }
  }
}
