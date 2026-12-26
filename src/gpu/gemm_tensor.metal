// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// gemm_fast.wgsl's GEMM on the Metal 4 tensor API (MetalPerformancePrimitives' matmul2d), which
// runs on the neural accelerators of Apple M5 and newer GPUs, after the tensor `kernel_mul_mm` in
// ggml's ggml-metal/kernels/mul_mm.metal. Operands round as in the 8×8 kernel: a as f16, which
// `cast` writes to device memory, W dequantized to half in threadgroup memory, f32 accumulators.
// 128 threads compute 128 rows × 64 columns of c. Buffers sit in wgpu-hal's Metal slots for a
// passthrough module: the immediates at buffer(0), then group 0's bindings in order.
// `struct Params` is prepended from `kernels::Gemm::PARAMS` by `kernel::msl_params`.

constant constexpr int ROWS = 128;
constant constexpr int COLS = 64;
// The K step: one Q8_0 block.
constant constexpr int KS = 32;

// `n4` vectors of 4 floats of a to f16.
kernel void cast(constant uint &n4 [[buffer(0)]], device const float4 *a [[buffer(1)]],
                 device half4 *h [[buffer(2)]], uint i [[thread_position_in_grid]],
                 uint grid [[threads_per_grid]]) {
  for (; i < n4; i += grid) {
    h[i] = half4(a[i]);
  }
}

// Four Q5 codes at index x (a multiple of 4). Same packing as gemm.wgsl's q5_word.
static float4 q5_codes4(device const uchar *bytes, int x) {
  const int block = x >> 5;
  const int group = (x & 31) >> 2;
  const int bit = group * 20;
  const int byte = block * 24 + (bit >> 3);
  const uint shift = uint(byte & 3) << 3;
  device const uint *words = (device const uint *)bytes;
  const int i = byte >> 2;
  uint word = words[i];
  if (shift != 0) {
    word = (word >> shift) | (words[i + 1] << (32 - shift));
  }
  word >>= (bit & 7);
  return float4(float(word & 31u), float((word >> 5) & 31u), float((word >> 10) & 31u),
                float((word >> 15) & 31u));
}

static float4 q5_4(device const uchar *bytes, device const half *scales, int x) {
  return (q5_codes4(bytes, x) - 16.0f) * float(scales[x >> 5]);
}

// Four Q4 codes at index x (a multiple of 4). Nibbles are in weight order, 16 bytes per 32.
static float4 q4_codes4(device const uchar *bytes, int x) {
  const int block = x >> 5;
  const int local = x & 31;
  device const uint *words = (device const uint *)bytes;
  const uint word = words[block * 4 + local / 8];
  const uint bits = (word >> ((local % 8) * 4)) & 0xFFFFu;
  return float4(float(bits & 15u), float((bits >> 4) & 15u), float((bits >> 8) & 15u),
                float((bits >> 12) & 15u));
}

static float4 q4_4(device const uchar *bytes, device const half *scales, int x) {
  return (q4_codes4(bytes, x) - 8.0f) * float(scales[x >> 5]);
}

// Q4_1 and Q5_1 store an f16 scale and an f16 minimum per block.
static float4 q41_4(device const uchar *bytes, device const half *scales, int x) {
  const int block = x >> 5;
  return q4_codes4(bytes, x) * float(scales[block * 2]) + float(scales[block * 2 + 1]);
}

static float4 q51_4(device const uchar *bytes, device const half *scales, int x) {
  const int block = x >> 5;
  return q5_codes4(bytes, x) * float(scales[block * 2]) + float(scales[block * 2 + 1]);
}

// Q4_K and Q5_K share the packed 20-byte scale record: f16 d, f16 dmin, 8 scales, 8 minimums.
static inline float2 q4k_q5k_dm(device const half *scales, int x) {
  const int block = x >> 8;
  const int sub = (x >> 5) & 7;
  device const uint *sc = (device const uint *)(scales + block * 10);
  const float d = float(scales[block * 10]);
  const float dmin = float(scales[block * 10 + 1]);
  const uint scale = (sc[1 + sub / 4] >> ((sub % 4) * 8)) & 255u;
  const uint mn = (sc[3 + sub / 4] >> ((sub % 4) * 8)) & 255u;
  return float2(d * float(scale), dmin * float(mn));
}

static inline float4 unpack_u8x4(uint word) {
  return float4(float(word & 255u), float((word >> 8) & 255u),
                float((word >> 16) & 255u), float((word >> 24) & 255u));
}

static float4 q4k_4(device const uchar *bytes, device const half *scales, int x) {
  device const uint *words = (device const uint *)bytes;
  const uint lo = (words[x >> 3] >> (x & 4)) & 0x0f0f0f0fu;
  const float2 dm = q4k_q5k_dm(scales, x);
  return unpack_u8x4(lo) * dm.x - dm.y;
}

// Q5_K is planar with interleaved 8-weight nibble words: 128 bytes of low nibbles, then 32 bytes
// of high bits (160 bytes per 256).
static float4 q5k_4(device const uchar *bytes, device const half *scales, int x) {
  const int block = x >> 8;
  const int local = x & 255;
  device const uint *words = (device const uint *)bytes;
  const int base_w = block * 40;
  const uint lo = (words[base_w + (local >> 3)] >> (local & 4)) & 0x0f0f0f0fu;
  const uint hi = ((words[base_w + 32 + (local >> 5)] >> ((local >> 2) & 7)) & 0x01010101u) << 4;
  const float2 dm = q4k_q5k_dm(scales, x);
  return unpack_u8x4(lo | hi) * dm.x - dm.y;
}

// Q6_K is planar with interleaved 8-weight nibble words: 128 bytes of low nibbles, then 64 bytes
// of high 2-bit crumbs (192 bytes per 256). The scale record is an f16 superblock scale, sixteen
// i8 scales, and two pad bytes.
static float4 q6k_4(device const uchar *bytes, device const half *scales, int x) {
  const int block = x >> 8;
  const int local = x & 255;
  device const uint *words = (device const uint *)bytes;
  const int base_w = block * 48;
  const uint lo = (words[base_w + (local >> 3)] >> (local & 4)) & 0x0f0f0f0fu;
  const uint hi = ((words[base_w + 32 + (local >> 4)] >> ((local & 12) >> 1)) & 0x03030303u) << 4;
  device const uchar *rec = (device const uchar *)(scales + block * 10);
  int sc = rec[2 + local / 16];
  sc = sc >= 128 ? sc - 256 : sc;
  return (unpack_u8x4(lo | hi) - 32.0f) * (float(scales[block * 10]) * float(sc));
}

// Four values at index x of the packed types (constants generated from GemmWeight::ALL).
template <int WTYPE>
static inline float4 packed4(device const uchar *w, device const half *scales, int x) {
  if (WTYPE == WTYPE_Q5_0) return q5_4(w, scales, x);
  if (WTYPE == WTYPE_Q4_0) return q4_4(w, scales, x);
  if (WTYPE == WTYPE_Q4_1) return q41_4(w, scales, x);
  if (WTYPE == WTYPE_Q5_1) return q51_4(w, scales, x);
  if (WTYPE == WTYPE_Q4_K) return q4k_4(w, scales, x);
  if (WTYPE == WTYPE_Q6_K) return q6k_4(w, scales, x);
  return q5k_4(w, scales, x);
}

// WTYPE 0: F32, 1: F16, 2: Q8_0 (int8 and an f16 scale per 32); 3..9 are packed4's types.
template <int WTYPE>
kernel void gemm(constant Params &p [[buffer(0)]], device half *a [[buffer(1)]],
                 device const float *bias [[buffer(2)]], device float *c [[buffer(3)]],
                 device const char *w [[buffer(4)]], device const half *scales [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]],
                 ushort lane [[thread_index_in_threadgroup]]) {
  threadgroup half sw[COLS * KS];
  const int k = p.k, m0 = tg.y * ROWS, n0 = tg.x * COLS;
  matmul2d<matmul2d_descriptor(ROWS, COLS, static_cast<int>(dynamic_extent), false, true, false,
                               matmul2d_descriptor::mode::multiply_accumulate),
           execution_simdgroups<4>>
      mm;
  // A K step of a's rows m0.., and the staged W.
  const int rows = p.m - m0;
  auto ta = tensor(a + m0 * k, dextents<int32_t, 2>(KS, rows), array<int, 2>({1, k}));
  auto tw = tensor(sw, dextents<int32_t, 2>(KS, COLS), array<int, 2>({1, KS}));
  auto ct = mm.get_destination_cooperative_tensor<decltype(ta), decltype(tw), float>();
  for (uint16_t i = 0; i < ct.get_capacity(); i++) {
    if (ct.is_valid_element(i)) {
      ct[i] = 0.0f;
    }
  }
  // Each thread stages 16 values of a W row.
  const int r = lane / 2, kc = lane % 2 * 16;
  threadgroup half4 *dst = (threadgroup half4 *)(sw + r * KS + kc);
  for (int k0 = 0; k0 < k; k0 += KS) {
    const int x = (n0 + r) * k + k0 + kc;
    for (short j = 0; j < 4; j++) {
      const int col = k0 + kc + 4 * j;
      if (p.src_k != 0 && WTYPE >= WTYPE_Q5_0) {
        float4 v = 0;
        const int base = (n0 + r) * (int)p.src_k + col;
        for (int i = 0; i < 4; i++) {
          if (col + i < (int)p.src_k) {
            const int e = base + i;
            v[i] = packed4<WTYPE>((device const uchar *)w, scales, e & ~3)[e & 3];
          }
        }
        dst[j] = half4(v);
      } else if (WTYPE < WTYPE_Q5_0) {
        dst[j] = load_dense_w4<WTYPE>(w, scales, x, j);
      } else {
        dst[j] = half4(packed4<WTYPE>((device const uchar *)w, scales, x + 4 * j));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ta = tensor(a + m0 * k + k0, dextents<int32_t, 2>(KS, rows), array<int, 2>({1, k}));
    mm.run(ta, tw, ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // The epilogue in registers; c's rows are n + dual wide.
  for (uint16_t i = 0; i < ct.get_capacity(); i++) {
    auto at = ct.get_multidimensional_index(i);
    const uint n = n0 + at[0], m = m0 + at[1];
    if (!ct.is_valid_element(i) || m >= p.m || n >= p.n) {
      continue;
    }
    epilogue(bias, c, m, n, p.n, p.dual, p.mode, p.alpha, ct[i]);
  }
}

// compile_tensor appends the gemm<WTYPE> instantiations from GemmWeight::ALL before compiling.
