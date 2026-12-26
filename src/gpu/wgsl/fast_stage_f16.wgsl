// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Native F16 weight staging entry for gemm_fast.wgsl (references @binding(3) `wf16`).

// Second view of @binding(3) for native vec4<f16> loads: Naga 30 does not support width-changing
// `bitcast<vec2<f16>>(u32)`, and `unpack2x16float` would round-trip through f32.
@group(0) @binding(3) var<storage, read> wf16: array<vec4<f16>>;

// Stages F16 W[n0 + i / (KS / 4)][k0 + i % (KS / 4) · 4 ..+4] directly as f16.
fn stage_w_f16(n0: u32, k0: u32, i: u32) {
  let r = i / (KS / 4u);
  let kk = i % (KS / 4u) * 4u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v = vec4<f16>(0.0);
  if (!WIDE || n0 + r < p.n) {
    v = wf16[x / 4u];
  }
  put_wf16_4(r, kk, v);
}

fn stage_w16_f16(n0: u32, k0: u32, i: u32) {
  let ks16 = max(KS / 16u, 1u);
  let r = i / ks16;
  let kk = i % ks16 * 16u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f16>(0.0);
  var v1 = vec4<f16>(0.0);
  var v2 = vec4<f16>(0.0);
  var v3 = vec4<f16>(0.0);
  if (!WIDE || n0 + r < p.n) {
    let q = x / 4u;
    v0 = wf16[q];
    v1 = wf16[q + 1u];
    v2 = wf16[q + 2u];
    v3 = wf16[q + 3u];
  }
  put_wf16_4(r, kk, v0);
  put_wf16_4(r, kk + 4u, v1);
  put_wf16_4(r, kk + 8u, v2);
  put_wf16_4(r, kk + 12u, v3);
}

fn stage_wf16_tile(n0: u32, k0: u32, lane: u32) {
  if (KS >= 32u) {
    stage_w16_f16(n0, k0, lane);
    for (var j = 1u; j < F * KS / (2u * WG); j++) {
      stage_w16_f16(n0, k0, lane + j * WG);
    }
  } else {
    stage_w_f16(n0, k0, lane);
    for (var j = 1u; j < 2u * F * KS / WG; j++) {
      stage_w_f16(n0, k0, lane + j * WG);
    }
  }
}

fn stage_w_entry(n0: u32, k0: u32, lane: u32) {
  stage_wf16_tile(n0, k0, lane);
}
