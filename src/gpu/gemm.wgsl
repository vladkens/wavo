// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Linear layer c = epilogue(a·Wᵀ + bias): `a` is row-major [m][k] F32, W is [n][k] in its GGUF
// type. A workgroup computes a ROWS×COLS tile of c. K advances 32 per step (one block of 32). W
// has a multiple of 64 rows and k is a multiple of 32. A Q4 or Q5 conv whose stored row is
// shorter sets `src_k`; columns from there to `k` are zero. c's rows are n + dual
// wide, and outputs from n on (W's zero rows) are not written. W and `a` are rounded to f16, as
// ggml-metal's `kernel_mul_mm` (`ggml/src/ggml-metal/kernels/mul_mm.metal`) does. Without the
// rounding of W, near-ties (one CTC frame of e2e-ctc on ru-short) fall on the other side; without
// the rounding of `a`, the ivrit he-long near-tie does. The module also holds `gemv`, for one row
// of `a` (not rounded, as `mul_mv`), and `embed`.

// Weight type, one pipeline each: 0: F32, 1: F16, 2: Q8_0, 3: Q5_0, 4: Q4_0, 5: Q4_1, 6: Q5_1,
// 7: Q4_K, 8: Q6_K, 9: Q5_K.
override WTYPE: u32;
// Rows of the GEMM's tile: 64, or 32 (more workgroups).
override ROWS: u32 = 64u;
// Maximum batch rows handled by a `gemv_b8` / `gemv_b8_swiglu` specialization (2, 4, or 8).
override M_MAX: u32 = 8u;
// Columns of the tile: 128, or 64. Q4_K uses 64 so one workgroup holds fewer weight quads.
override COLS: u32 = 128u;
// 32 k-steps by COLS/4 column quads.
override WT: u32 = 1024u;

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
  // Q4 and Q5 conv rows shorter than `k`: the file's blocks use this stride, and columns from
  // here to `k` are zero. 0 means the stored row is already `k` wide.
  src_k: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
// F32 as bits, F16 as pairs, Q8_0 as 4 int8 per word, Q4 as nibbles (16 bytes per 32), Q5 as
// 5-bit codes (24 bytes per 32), Q4_K as nibbles (128 bytes per 256), Q6_K as i8 codes already
// minus 32 (256 bytes per 256), Q5_K as bytes 0..31 (256 bytes per 256).
@group(0) @binding(3) var<storage, read> w: array<u32>;
// Q8_0 64-bit coalesced pair alias (8 int8 weights per lane per load).
@group(0) @binding(3) var<storage, read> w2: array<vec2<u32>>;
// Q8_0, Q5_0 and Q4_0: one f16 scale per block, two per word. Q4_1 and Q5_1: an f16 scale and an
// f16 minimum, one pair per word. Q4_K: eight f32 pairs per 256 weights, `d·scale` and `dmin·min`
// for each group of 32, formed at upload. Q6_K: 20 bytes per 256 (f16 scale, sixteen i8 scales,
// two pad bytes). Q5_K: 20 bytes per 256 (f16 scale, f16 minimum, eight scales, eight minimums).
// Any buffer for the other types.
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

// The u32 that holds four Q5 codes starting at weight x (a multiple of 4). Codes are packed
// little-endian, five bits each, 24 bytes per 32. gemm_fast.wgsl has the same load.

// Four Q4 codes at weight x (a multiple of 4). Nibbles are in weight order, 16 bytes per 32.

// f16 scale and f16 minimum of one Q4_1 or Q5_1 block.

// Stride of a stored Q4 or Q5 row. Padded conv columns are not stored.

// Four Q4 weights at `col` of a stored row. A row that already fills `k` is one aligned load.

// Four Q4_K codes at weight x (a multiple of 4). Nibbles are in weight order, eight per word.

// `d · scale` and `dmin · min` for the group of 32 that contains x. Upload stored the product.

// Four Q6_K weights at x (a multiple of 4). Codes are i8 in weight order, already −32. Sixteen
// weights share one i8 scale, so the four codes share it. The scale record is f16 d, then the
// scales, then two pad bytes.

// Packed 20-byte Q5_K scale record: f16 d, f16 dmin, eight u8 scales, eight u8 minimums.

// Four Q5_K codes at x (a multiple of 4). Bytes 0..31 in weight order, 256 per block.

// The [ROWS][32] tile of a as [row][k quad], rows padded to 9 quads against bank conflicts; the
// [32][COLS] tile of W as [k][column quad]. W is stored as the to_half values, two f16 pairs per
// column quad, and the inner loop unpacks them back to those f32 values (the exponent-preserving
// fallback replaces them with `array<vec4<f32>, WT>`).
var<workgroup> at: array<vec4<f32>, 576>;

// GELU with erf as ggml-metal computes it: `erf_approx` (Abramowitz–Stegun 7.1.26) in
// ggml/src/ggml-metal/kernels/common.h, `0.5·x·(1 + erf(x/√2))` in unary.metal.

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
// parity. Q4 and Q5 return the four dequantized weights as bits. Zeros from row p.n on.
fn w_words(n: u32, k: u32) -> vec4<u32> {
  if (n >= p.n) {
    return vec4(0u);
  }
  let x = n * p.k + k;
  switch WTYPE {
    case 0u: { return vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]); }
    case 1u: { return vec4(w[x / 2u], w[x / 2u + 1u], 0u, 0u); }
    case 3u: { return bitcast<vec4<u32>>(q5_at(n, k)); }
    case 4u: { return bitcast<vec4<u32>>(q4_at(n, k)); }
    case 5u: { return bitcast<vec4<u32>>(q41_at(n, k)); }
    case 6u: { return bitcast<vec4<u32>>(q51_at(n, k)); }
    case 7u: { return bitcast<vec4<u32>>(q4k_4(x)); }
    case 8u: { return bitcast<vec4<u32>>(q6k_4(x)); }
    case 9u: { return bitcast<vec4<u32>>(q5k_4(x)); }
    default: { return vec4(w[x / 4u], scales[x / 64u], (x / 32u) & 1u, 0u); }
  }
}

// The 4 weights of `w_words`, rounded.
fn w_floats(v: vec4<u32>) -> vec4<f32> {
  var x: vec4<f32>;
  switch WTYPE {
    case 0u: { x = bitcast<vec4<f32>>(v); }
    case 1u: { x = vec4(unpack2x16float(v.x), unpack2x16float(v.y)); }
    case 3u, 4u, 5u, 6u, 7u, 8u, 9u: { x = bitcast<vec4<f32>>(v); }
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
  // Column quad lid/8. A 64-column tile has 16 quads; the other threads only load a.
  if (lid / 8u < COLS / 4u) {
    let n = n0 + 4u * (lid / 8u);
    f.w0 = w_words(n, k);
    f.w1 = w_words(n + 1u, k);
    f.w2 = w_words(n + 2u, k);
    f.w3 = w_words(n + 3u, k);
  }
  return f;
}

// A workgroup computes a ROWS×COLS tile of c: thread (tx, ty) = (lid % 16, lid / 16) rows ty + 16i
// and columns 4tx.., four of them, and for COLS == 128 also 64 + 4tx.., summed over k in order.
// The next K step's loads are issued before this one's products, which hides their latency on GPUs
// with few workgroups.
@compute @workgroup_size(256)
fn gemm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * COLS;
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
    let stride = COLS / 4u;
    if (r < stride) {
      let x0 = w_floats(f.w0);
      let x1 = w_floats(f.w1);
      let x2 = w_floats(f.w2);
      let x3 = w_floats(f.w3);
      store_wt(kq * stride + r, vec4(x0.x, x1.x, x2.x, x3.x));
      store_wt((kq + 1u) * stride + r, vec4(x0.y, x1.y, x2.y, x3.y));
      store_wt((kq + 2u) * stride + r, vec4(x0.z, x1.z, x2.z, x3.z));
      store_wt((kq + 3u) * stride + r, vec4(x0.w, x1.w, x2.w, x3.w));
    }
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
      let stride = COLS / 4u;
      for (var j = 0u; j < 4u; j++) {
        let b0 = load_wt((4u * kq + j) * stride + tx);
        c00 += a0[j] * b0;
        c10 += a1[j] * b0;
        if (ROWS == 64u) {
          c20 += a2[j] * b0;
          c30 += a3[j] * b0;
        }
        if (COLS == 128u) {
          let b1 = load_wt((4u * kq + j) * stride + 16u + tx);
          c01 += a0[j] * b1;
          c11 += a1[j] * b1;
          if (ROWS == 64u) {
            c21 += a2[j] * b1;
            c31 += a3[j] * b1;
          }
        }
      }
    }
    workgroupBarrier();
  }
  let n = n0 + 4u * tx;
  store(m0 + ty, n, c00);
  store(m0 + ty + 16u, n, c10);
  if (COLS == 128u) {
    store(m0 + ty, n + 64u, c01);
    store(m0 + ty + 16u, n + 64u, c11);
  }
  if (ROWS == 64u) {
    store(m0 + ty + 32u, n, c20);
    store(m0 + ty + 48u, n, c30);
    if (COLS == 128u) {
      store(m0 + ty + 32u, n + 64u, c21);
      store(m0 + ty + 48u, n + 64u, c31);
    }
  }
}

// a[8j..8j + 8]·W[row][8j..8j + 8]. Q8_0 scales the int8 sum once per 8 weights, as ggml's
// `mul_mv` does; Q4 and Q5 dequantize each code. W is not rounded.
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
    case 3u: { return dot(q5_at(row, 8u * j), a0) + dot(q5_at(row, 8u * j + 4u), a1); }
    case 4u: { return dot(q4_at(row, 8u * j), a0) + dot(q4_at(row, 8u * j + 4u), a1); }
    case 5u: { return dot(q41_at(row, 8u * j), a0) + dot(q41_at(row, 8u * j + 4u), a1); }
    case 6u: { return dot(q51_at(row, 8u * j), a0) + dot(q51_at(row, 8u * j + 4u), a1); }
    case 7u: { return dot(q4k_4(x), a0) + dot(q4k_4(x + 4u), a1); }
    case 8u: { return dot(q6k_4(x), a0) + dot(q6k_4(x + 4u), a1); }
    case 9u: {
      // x is a multiple of 8, so two words hold the eight codes and one group of 32 holds the scale.
      let block = x / 256u;
      let local = x % 256u;
      let c0 = vec4<f32>(unpack4xI8(w[block * 64u + local / 4u]));
      let c1 = vec4<f32>(unpack4xI8(w[block * 64u + local / 4u + 1u]));
      let s = q5k_dm(x);
      return dot(c0, a0) * s.x - (a0.x + a0.y + a0.z + a0.w) * s.y
        + dot(c1, a1) * s.x - (a1.x + a1.y + a1.z + a1.w) * s.y;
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

// The sum of s over a 64-thread workgroup, for lane 0. subgroup.wgsl has the fast version.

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
  let src = src_stride();
  let x = ids[p.m + id.y] * src + i;
  var v: f32;
  if (p.src_k != 0u && i >= p.src_k) {
    v = 0.0;
  } else {
    switch WTYPE {
      case 0u: { v = bitcast<f32>(w[x]); }
      case 1u: { v = unpack2x16float(w[x / 2u])[x % 2u]; }
      case 3u: { v = q5_one(x); }
      case 4u: { v = q4_one(x); }
      case 5u: { v = q41_one(x); }
      case 6u: { v = q51_one(x); }
      case 7u: { v = lane(q4k_4(x & ~3u), x); }
      case 8u: { v = lane(q6k_4(x & ~3u), x); }
      case 9u: { v = lane(q5k_4(x & ~3u), x); }
      default: { v = f32(unpack4xI8(w[x / 4u])[x % 4u]) * scale(x / 32u); }
    }
  }
  c[p.n + id.y * p.k + i] = v + a[p.offset + i] + bias[i];
}

// Loads 4 weights of row `row` at vec4 index `j` (element offset `4*j`) for F32/F16 via `w2`.
fn load_w4(row: u32, j: u32) -> vec4<f32> {
  let nq = p.k / 4u;
  let idx = row * nq + j;
  switch WTYPE {
    case 0u: {
      let a = w2[2u * idx];
      let b = w2[2u * idx + 1u];
      return bitcast<vec4<f32>>(vec4(a.x, a.y, b.x, b.y));
    }
    default: {
      let h = w2[idx];
      return vec4(unpack2x16float(h.x), unpack2x16float(h.y));
    }
  }
}

struct W8 {
  a: vec4<f32>,
  b: vec4<f32>,
}

fn w2_word(i: u32) -> u32 {
  let v = w2[i >> 1u];
  return select(v.x, v.y, (i & 1u) != 0u);
}

// The eight nibbles of one word in weight order: the low four weights, then the high four.
fn nibbles8(raw: u32) -> W8 {
  let v = vec4<u32>(raw);
  return W8(
    vec4<f32>((v >> vec4(0u, 4u, 8u, 12u)) & vec4(15u)),
    vec4<f32>((v >> vec4(16u, 20u, 24u, 28u)) & vec4(15u)),
  );
}

// The two 20-bit groups that hold the eight 5-bit codes at x (a multiple of 8). They start at bit
// (x % 32) / 4 · 20, at most 8 bits into a word, so one pair of words spans all 40 bits.
fn q5_groups8(x: u32) -> vec2<u32> {
  let q = (x >> 3u) & 3u;
  let i = (x >> 5u) * 6u + q;
  let s = q * 8u;
  let w0 = w2_word(i);
  let w1 = w2_word(i + 1u);
  let lo = (w0 >> s) | (select(0u, w1, s != 0u) << ((32u - s) & 31u));
  let hi = w1 >> s;
  return vec2(lo & 0xFFFFFu, ((lo >> 20u) | (hi << 12u)) & 0xFFFFFu);
}

// The four 5-bit codes of one 20-bit group.
fn codes4(g: u32) -> vec4<f32> {
  return vec4(f32(g & 31u), f32((g >> 5u) & 31u), f32((g >> 10u) & 31u), f32((g >> 15u) & 31u));
}

// Loads 8 contiguous weights of `row` at 8-weight index `j` through `w2` (no `w` alias).
fn load_w8(row: u32, j: u32) -> W8 {
  let x = row * p.k + 8u * j;
  switch WTYPE {
    case 0u, 1u: {
      let aj = 2u * j;
      return W8(load_w4(row, aj), load_w4(row, aj + 1u));
    }
    case 3u: {
      let g = q5_groups8(x);
      let s = scale(x >> 5u);
      return W8((codes4(g.x) - 16.0) * s, (codes4(g.y) - 16.0) * s);
    }
    case 4u: {
      let c = nibbles8(w2_word(x >> 3u));
      let s = scale(x >> 5u);
      return W8((c.a - 8.0) * s, (c.b - 8.0) * s);
    }
    case 5u: {
      let c = nibbles8(w2_word(x >> 3u));
      let s = dm(x >> 5u);
      return W8(c.a * s.x + s.y, c.b * s.x + s.y);
    }
    case 6u: {
      let g = q5_groups8(x);
      let s = dm(x >> 5u);
      return W8(codes4(g.x) * s.x + s.y, codes4(g.y) * s.x + s.y);
    }
    case 7u: {
      let c = nibbles8(w2_word(x >> 3u));
      let i = (x >> 5u) << 1u;
      let ds = bitcast<f32>(scales[i]);
      let mn = bitcast<f32>(scales[i + 1u]);
      return W8(c.a * ds - mn, c.b * ds - mn);
    }
    case 8u: {
      // The 16-weight scale group: an i8 in the record's bytes 2.., sign-extended by unpack4xI8.
      let wp = w2[x >> 3u];
      let base = (x >> 8u) * 5u;
      let g = ((x >> 4u) & 15u) + 2u;
      let d = unpack2x16float(scales[base]).x;
      let sc = f32(unpack4xI8(scales[base + (g >> 2u)] >> ((g & 3u) * 8u)).x);
      let s = d * sc;
      return W8(vec4<f32>(unpack4xI8(wp.x)) * s, vec4<f32>(unpack4xI8(wp.y)) * s);
    }
    case 9u: {
      let wp = w2[x >> 3u];
      let base = (x >> 8u) * 5u;
      let sub = (x >> 5u) & 7u;
      let hd = unpack2x16float(scales[base]);
      let sh = (sub & 3u) * 8u;
      let i = base + (sub >> 2u);
      let s = hd.x * f32((scales[i + 1u] >> sh) & 255u);
      let t = hd.y * f32((scales[i + 3u] >> sh) & 255u);
      return W8(vec4<f32>(unpack4xI8(wp.x)) * s - t, vec4<f32>(unpack4xI8(wp.y)) * s - t);
    }
    default: {
      let wp = w2[x >> 3u];
      let s = scale(x >> 5u);
      return W8(vec4<f32>(unpack4xI8(wp.x)) * s, vec4<f32>(unpack4xI8(wp.y)) * s);
    }
  }
}

// Batched GEMV for up to 8 rows of `a` (`p.m` in 1..=8, starting at `p.offset`):
// 4 independent 32-lane groups per 128-thread workgroup, 2 weight rows per group (8 rows/WG).
// Uses `group_sum` (barrier-free on both Wave32 and Wave64). For Q8_0 and packed quant types,
// adjacent lanes read contiguous blocks through `w2`, unpacking each weight once and reusing
// across `m` rows.
// Grid: (min(ceil(n / 8), 65535), ceil(ceil(n / 8) / 65535), 1).
// Split into even (`a_lds_lo`) and odd (`a_lds_hi`) vec4 planes (8,192 B total) so each
// subgroup's `lane`-indexed reads hit stride-1 vec4s with zero 2×/8-way bank conflicts.
var<workgroup> a_lds_lo: array<vec4<f32>, 256>;
var<workgroup> a_lds_hi: array<vec4<f32>, 256>;

