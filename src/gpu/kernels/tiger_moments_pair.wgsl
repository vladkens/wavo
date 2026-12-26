// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Paired equal-length Chan/Welford moment reduction parameterized by `WG` (128 or 256).

var<workgroup> red_m2: array<f32, WG>;
var<workgroup> red_v2: array<f32, WG>;

fn moments_pair_eq(len: u32, mg: f32, vg: f32, mv: f32, vv: f32, eps: f32, lid: u32) -> vec4<f32> {
  red_m[lid] = mg;
  red_v[lid] = vg;
  red_m2[lid] = mv;
  red_v2[lid] = vv;
  workgroupBarrier();
  var half_n = f32(256u / WG) * 0.5 * f32(len);
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let mga = red_m[lid];
      let mgb = red_m[lid + s];
      let dg = mgb - mga;
      red_m[lid] = 0.5 * (mga + mgb);
      red_v[lid] = red_v[lid] + red_v[lid + s] + half_n * (dg * dg);
      let mva = red_m2[lid];
      let mvb = red_m2[lid + s];
      let dv = mvb - mva;
      red_m2[lid] = 0.5 * (mva + mvb);
      red_v2[lid] = red_v2[lid] + red_v2[lid + s] + half_n * (dv * dv);
    }
    half_n *= 2.0;
    workgroupBarrier();
  }
  let inv_tot = 1.0 / f32(256u * max(len, 1u));
  let gm = red_m[0];
  let gr = inverseSqrt(max(red_v[0] * inv_tot, 0.0) + eps);
  let vm = red_m2[0];
  let vr = inverseSqrt(max(red_v2[0] * inv_tot, 0.0) + eps);
  workgroupBarrier();
  return vec4(gm, gr, vm, vr);
}
