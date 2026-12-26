// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Workgroup Chan/Welford moment reductions parameterized by `WG` (128 or 256).

var<workgroup> red_n: array<f32, WG>;
var<workgroup> red_m: array<f32, WG>;
var<workgroup> red_v: array<f32, WG>;

fn moments_eq(len: u32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  var half_n = f32(256u / WG) * 0.5 * f32(len);
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let ma = red_m[lid];
      let mb = red_m[lid + s];
      let d = mb - ma;
      red_m[lid] = 0.5 * (ma + mb);
      red_v[lid] = red_v[lid] + red_v[lid + s] + half_n * (d * d);
    }
    half_n *= 2.0;
    workgroupBarrier();
  }
  let g_mean = red_m[0];
  let g_var = max(red_v[0] / f32(256u * max(len, 1u)), 0.0);
  let rstd = inverseSqrt(g_var + eps);
  workgroupBarrier();
  return vec2(g_mean, rstd);
}

fn moments(n: f32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {
  red_n[lid] = n;
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let merged = chan_merge(
        vec3(red_n[lid], red_m[lid], red_v[lid]),
        red_n[lid + s],
        red_m[lid + s],
        red_v[lid + s],
      );
      red_n[lid] = merged.x;
      red_m[lid] = merged.y;
      red_v[lid] = merged.z;
    }
    workgroupBarrier();
  }
  let g_mean = red_m[0];
  let g_var = max(red_v[0] / max(red_n[0], 1.0), 0.0);
  let rstd = inverseSqrt(g_var + eps);
  workgroupBarrier();
  return vec2(g_mean, rstd);
}
