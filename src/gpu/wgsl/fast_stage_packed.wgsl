// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Packed weight staging entry for gemm_fast.wgsl (references @binding(3) `w`).

fn stage_q8_16(n0: u32, k0: u32, i: u32) {
  let ks16 = max(KS / 16u, 1u);
  let r = i / ks16;
  let kk = i % ks16 * 16u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  var v2 = vec4<f32>(0.0);
  var v3 = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    let s = scale(x / 32u);
    let q = x / 4u;
    v0 = vec4<f32>(unpack4xI8(w[q])) * s;
    v1 = vec4<f32>(unpack4xI8(w[q + 1u])) * s;
    v2 = vec4<f32>(unpack4xI8(w[q + 2u])) * s;
    v3 = vec4<f32>(unpack4xI8(w[q + 3u])) * s;
  }
  put_w4(r, kk, v0);
  put_w4(r, kk + 4u, v1);
  put_w4(r, kk + 8u, v2);
  put_w4(r, kk + 12u, v3);
}

fn stage_f32_8(n0: u32, k0: u32, i: u32) {
  let r = i / (KS / 8u);
  let kk = i % (KS / 8u) * 8u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    v0 = bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]));
    v1 = bitcast<vec4<f32>>(vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]));
  }
  put_w4(r, kk, v0);
  put_w4(r, kk + 4u, v1);
}

// Stages F32 / Q8_0 / block32 / k-quant W[n0 + i / (KS / 4)][k0 + i % (KS / 4) · 4 ..+4],
// dequantized.
fn stage_w(n0: u32, k0: u32, i: u32) {
  let r = i / (KS / 4u);
  let kk = i % (KS / 4u) * 4u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    switch WTYPE {
      case 0u: { v = bitcast<vec4<f32>>(vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u])); }
      case 2u: { v = vec4<f32>(unpack4xI8(w[x / 4u])) * scale(x / 32u); }
      default: { v = packed_at(n0 + r, k0 + kk, p.src_k); }
    }
  }
  put_w4(r, kk, v);
}

fn stage_k16(n0: u32, k0: u32, i: u32) {
  let ks16 = max(KS / 16u, 1u);
  let r = i / ks16;
  let kk = i % ks16 * 16u;
  let x = (n0 + r) * p.k + k0 + kk;
  var v0 = vec4<f32>(0.0);
  var v1 = vec4<f32>(0.0);
  var v2 = vec4<f32>(0.0);
  var v3 = vec4<f32>(0.0);
  if (!WIDE || n0 + r < p.n) {
    let block = x >> 8u;
    let local = x & 255u;
    var c: vec4<u32>;
    var s: vec2<f32>;
    switch WTYPE {
      case 7u: {
        let q = x >> 3u;
        c = q4k_u8x16(w[q], w[q + 1u]);
        s = q4k_q5k_dm(x);
      }
      case 8u: {
        let bw = block * 48u;
        let q = bw + (local >> 3u);
        c = q6k_u8x16(w[q], w[q + 1u], w[bw + 32u + (local >> 4u)]);
        let d = q6k_scale(x);
        s = vec2(d, 32.0 * d);
      }
      default: {
        let bw = block * 40u;
        let q = bw + (local >> 3u);
        let qh = w[bw + 32u + (local >> 5u)] >> ((local >> 2u) & 4u);
        c = q5k_u8x16(w[q], w[q + 1u], qh);
        s = q4k_q5k_dm(x);
      }
    }
    v0 = vec4<f32>(unpack4xU8(c.x)) * s.x - s.y;
    v1 = vec4<f32>(unpack4xU8(c.y)) * s.x - s.y;
    v2 = vec4<f32>(unpack4xU8(c.z)) * s.x - s.y;
    v3 = vec4<f32>(unpack4xU8(c.w)) * s.x - s.y;
  }
  put_w4(r, kk, v0);
  put_w4(r, kk + 4u, v1);
  put_w4(r, kk + 8u, v2);
  put_w4(r, kk + 12u, v3);
}

fn stage_w_tile(n0: u32, k0: u32, lane: u32) {
  if (WTYPE == 2u && KS >= 32u) {
    stage_q8_16(n0, k0, lane);
    for (var j = 1u; j < F * KS / (2u * WG); j++) {
      stage_q8_16(n0, k0, lane + j * WG);
    }
  } else if ((WTYPE == 7u || WTYPE == 8u || WTYPE == 9u) && KS >= 16u && F * KS >= 2u * WG) {
    stage_k16(n0, k0, lane);
    for (var j = 1u; j < F * KS / (2u * WG); j++) {
      stage_k16(n0, k0, lane + j * WG);
    }
  } else if (WTYPE == 0u && KS >= 32u) {
    stage_f32_8(n0, k0, lane);
    for (var j = 1u; j < F * KS / WG; j++) {
      stage_f32_8(n0, k0, lane + j * WG);
    }
  } else {
    stage_w(n0, k0, lane);
    for (var j = 1u; j < 2u * F * KS / WG; j++) {
      stage_w(n0, k0, lane + j * WG);
    }
  }
}

fn stage_w_entry(n0: u32, k0: u32, lane: u32) {
  stage_w_tile(n0, k0, lane);
}
