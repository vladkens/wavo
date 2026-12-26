// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared activations, dense weight load, and epilogue for gemm_tensor.metal and gemm_simd.metal.
// `struct Params`, `WTYPE_*`, and `EPI_*` are prepended from Rust by `src/gpu/kernels/gemm.rs`.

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

// Reads 4 consecutive F32, F16, or Q8_0 weights as half4 (x is a multiple of 4).
template <int WTYPE>
static inline half4 load_dense_w4(device const char *w, device const half *scales, int x,
                                  short j) {
  if (WTYPE == WTYPE_F32) {
    return half4(((device const float4 *)w)[x / 4 + j]);
  } else if (WTYPE == WTYPE_F16) {
    return ((device const half4 *)w)[x / 4 + j];
  } else {
    return half4(float4(((device const char4 *)(w + x))[j]) * float(scales[x / 32]));
  }
}

static inline void epilogue(device const float *bias, device float *c, uint m, uint n,
                            uint width, uint dual, uint mode, float alpha, float acc) {
  const float v = acc + bias[n];
  device float &o = c[m * (width + dual) + n];
  switch (mode) {
    case EPI_SILU: o = v / (1.0f + exp(-v)); break;
    case EPI_RELU: o = max(v, 0.0f); break;
    case EPI_RESIDUAL: o += alpha * v; break;
    case EPI_GELU: o = gelu(v); break;
    case EPI_GELU_RESIDUAL: o += gelu(v); break;
    case EPI_TANH: o = tanh(clamp(v, -10.0f, 10.0f)); break;
    case EPI_SWISH_R: o = swish_r(v); break;
    case EPI_SWISH_L: o = swish_l(v); break;
    default: o = v;
  }
  if (n < dual) {
    (&o)[width] = acc + bias[width + n];
  }
}
