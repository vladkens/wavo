// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared activation helpers for gemm.wgsl and gemm_fast.wgsl.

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
