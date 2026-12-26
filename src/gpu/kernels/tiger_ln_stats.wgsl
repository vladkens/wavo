// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared 64-thread LayerNorm4D(eps=1e-5) moments helper for Tiger residual kernels.

fn ln_stats64(
  s_base: u32,
  d: u32,
  inv_d: f32,
  alpha: f32,
  do_prelu: bool,
  valid: bool,
  lid: u32,
) -> vec2<f32> {
  var s = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let x = ln_src[s_base + ch];
      s += select(x, prelu_val(x, alpha), do_prelu);
    }
  }
  let mean = sum64(s, lid) * inv_d;
  var sq = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let x = ln_src[s_base + ch];
      let diff = select(x, prelu_val(x, alpha), do_prelu) - mean;
      sq += diff * diff;
    }
  }
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);
  return vec2(mean, rstd);
}
