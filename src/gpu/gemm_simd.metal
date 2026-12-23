// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// gemm_fast.wgsl's GEMM at F = 8 in Metal, after ggml's `kernel_mul_mm`
// (ggml/src/ggml-metal/kernels/mul_mm.metal): simdgroup 8×8 matrices on f16 operands (a and W
// rounded to f16 in threadgroup memory, W dequantized first) with f32 accumulators. 128 threads
// compute 32 rows of c × 64 columns, K step 32 (one Q8_0 block); the epilogue reads the tile back
// from threadgroup memory. Buffers sit in wgpu-hal's Metal slots for a passthrough module: the
// immediates at buffer(0), then group 0's bindings in order.

#include <metal_stdlib>
using namespace metal;

struct Params {
  uint m;
  uint n;
  uint k;
  uint mode;
  float alpha;
  uint dual;
};

// Rows of W (columns of c) and of a per tile, and the K step.
constant constexpr int NR0 = 64;
constant constexpr int NR1 = 32;
constant constexpr int NK = 32;

// GELU as gemm.wgsl's.
static float gelu(float x) {
  float z = abs(0.70710678118654752440f * x);
  float t = 1.0f / (1.0f + 0.3275911f * z);
  float e = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-z * z);
  return 0.5f * x * (1.0f + sign(x) * e);
}

// GigaAM Zapformer's SwishR and SwishL as gemm.wgsl's.
static float swish_r(float v) {
  const float u = 0.683202862739563f * v - 0.31602001190185547f;
  return u / (1.0f + exp(-u)) - 0.012898006476461887f * v + 0.133248575988922f;
}

static float swish_l(float v) {
  const float u = 0.639521598815918f * v - 2.087040662765503f;
  return u / (1.0f + exp(-u)) - 0.021007252857089043f * v + 0.2303316444158554f;
}

// WTYPE 0: F32, 1: F16, 2: Q8_0 (int8 values and an f16 scale per 32). Grid: (m / 32, W's rows /
// 64): neighbouring workgroups share a tile of W.
template <int WTYPE>
kernel void gemm(constant Params &p [[buffer(0)]], device const float *a [[buffer(1)]],
                 device const float *bias [[buffer(2)]], device float *c [[buffer(3)]],
                 device const char *w [[buffer(4)]], device const half *scales [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]],
                 ushort t [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]]) {
  // W's tile [K/8][W rows/8] of 8×8 blocks [k][row] (4 KB), a's [K/8][a rows/8] of [row][k] (2
  // KB); at the end the c tile [a rows][W rows] as f32 (8 KB).
  threadgroup float shmem[NR1 * NR0];
  threadgroup half *sa = (threadgroup half *)shmem;
  threadgroup half *sb = sa + NR0 * NK;
  const int k = p.k, r1 = tg.x * NR1, r0 = tg.y * NR0;
  // This thread stages 16 values of W row r0 + t / 2 and 8 of a row r1 + t / 4 (the last row for
  // rows past m, whose products are not stored).
  const short wr = t / 2, wk = t % 2 * 16, ar = t / 4, ak = t % 4 * 8;
  const int arow = min(r1 + ar, int(p.m) - 1);
  device const float *ap = a + arow * k + ak;
  const int wx = (r0 + wr) * k + wk;

  simdgroup_half8x8 ma[4];
  simdgroup_half8x8 mb[2];
  simdgroup_float8x8 mc[8];
  for (short i = 0; i < 8; i++) {
    mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
  }

  for (int k0 = 0; k0 < k; k0 += NK) {
    half4 wv[4];
    const int x = wx + k0;
    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j++) {
      if (WTYPE == 0) {
        wv[j] = half4(((device const float4 *)w)[x / 4 + j]);
      } else if (WTYPE == 1) {
        wv[j] = ((device const half4 *)w)[x / 4 + j];
      } else {
        wv[j] = half4(float4(((device const char4 *)(w + x))[j]) * float(scales[x / 32]));
      }
    }
    const half4 av0 = half4(((device const float4 *)(ap + k0))[0]);
    const half4 av1 = half4(((device const float4 *)(ap + k0))[1]);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 16; i++) {
      // Block (k / 8, row / 8), element [k % 8][row % 8].
      const short ib = 8 * ((wk + i) / 8) + wr / 8;
      sa[64 * ib + 8 * (i % 8) + wr % 8] = wv[i / 4][i % 4];
    }
    // Block (k / 8, row / 8), element [row % 8][k % 8]: 8 contiguous halves.
    threadgroup half4 *bp = (threadgroup half4 *)(sb + 64 * (4 * (ak / 8) + ar / 8) + 8 * (ar % 8));
    bp[0] = av0;
    bp[1] = av1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // This simdgroup: a rows 16·(sg / 2).., W rows 32·(sg % 2)..
    threadgroup const half *lsma = sa + 4 * 64 * (sg % 2);
    threadgroup const half *lsmb = sb + 2 * 64 * (sg / 2);
    _Pragma("clang loop unroll(full)") for (short ik = 0; ik < NK / 8; ik++) {
      for (short i = 0; i < 4; i++) {
        simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
      }
      for (short i = 0; i < 2; i++) {
        simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
      }
      for (short i = 0; i < 8; i++) {
        simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
      }
      lsma += 8 * 64;
      lsmb += 4 * 64;
    }
  }

  // The c tile through threadgroup memory, then the epilogue; c's rows are n + dual wide.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *ts = shmem + 32 * (sg % 2) + 16 * (sg / 2) * NR0;
  for (short i = 0; i < 8; i++) {
    simdgroup_store(mc[i], ts + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = t; e < NR1 * NR0; e += 128) {
    const uint m = r1 + e / NR0, n = r0 + e % NR0;
    if (m >= p.m || n >= p.n) {
      continue;
    }
    const float acc = shmem[e];
    const float v = acc + bias[n];
    device float &o = c[m * (p.n + p.dual) + n];
    switch (p.mode) {
      case 1: o = v / (1.0f + exp(-v)); break;
      case 2: o = max(v, 0.0f); break;
      case 3: o += p.alpha * v; break;
      case 4: o = gelu(v); break;
      case 5: o += gelu(v); break;
      case 6: o = tanh(clamp(v, -10.0f, 10.0f)); break;
      case 7: o = swish_r(v); break;
      case 8: o = swish_l(v); break;
      default: o = v;
    }
    if (n < p.dual) {
      (&o)[p.n] = acc + bias[p.n + n];
    }
  }
}

// Only the three weight types this file implements (F32, F16, Q8_0) are exported: packed
// formats fall back to the portable GEMM (see `compile_simd`).
template [[host_name("gemm_f32")]] kernel void gemm<0>(constant Params &, device const float *,
  device const float *, device float *, device const char *, device const half *, uint3, ushort,
  ushort);
template [[host_name("gemm_f16")]] kernel void gemm<1>(constant Params &, device const float *,
  device const float *, device float *, device const char *, device const half *, uint3, ushort,
  ushort);
template [[host_name("gemm_q8")]] kernel void gemm<2>(constant Params &, device const float *,
  device const float *, device float *, device const char *, device const half *, uint3, ushort,
  ushort);
