// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Appended to gemm.wgsl on GPUs whose workgroup memory can't hold its tiles (25 KiB; PowerVR has
// 16): the same GEMM with the tiles as f16 pairs, 12.5 KiB. Its operands are rounded to f16
// already, so packing loses nothing, except past f16's range: a workgroup that meets such a value
// computes its outputs again in f32.

// `at` and `wt` of gemm.wgsl, packed.
var<workgroup> at16: array<vec2<u32>, 576>;
var<workgroup> wt16: array<vec2<u32>, 1024>;
// 1 when a value of the workgroup's tiles is past f16's range.
var<workgroup> any_past: atomic<u32>;

fn pack4(v: vec4<f32>) -> vec2<u32> {
  return vec2(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn unpack4(v: vec2<u32>) -> vec4<f32> {
  return vec4(unpack2x16float(v.x), unpack2x16float(v.y));
}

// Whether a value rounded by `to_half` is 65536 or more, inf or NaN. By its bits: drivers disagree
// on what pack2x16float makes of it (RADV 65504, others inf).
fn past_half(v: vec4<f32>) -> bool {
  return any((bitcast<vec4<u32>>(v) & vec4(0x7fffffffu)) >= vec4(0x47800000u));
}

// a[m]·W[n], as the tiles sum it.
fn exact_dot(m: u32, n: u32) -> f32 {
  var acc = 0.0;
  for (var k = 0u; k < p.k; k += 4u) {
    acc += dot(half4(a4[(m * p.k + k) / 4u]), w_floats(w_words(n, k)));
  }
  return acc;
}

fn store_compact(m: u32, n0: u32, acc: vec4<f32>, exact: bool) {
  var v = acc;
  if (exact && m < p.m) {
    v = vec4(exact_dot(m, n0), exact_dot(m, n0 + 1u), exact_dot(m, n0 + 2u), exact_dot(m, n0 + 3u));
  }
  store(m, n0, v);
}

@compute @workgroup_size(256)
fn gemm_compact(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * 128u;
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
  if (lid == 0u) {
    atomicStore(&any_past, 0u);
  }
  workgroupBarrier();
  var past = false;
  var f = fetch(m0, n0, 0u, lid);
  for (var k0 = 0u; k0 < p.k; k0 += 32u) {
    past = past || past_half(f.a0);
    at16[r * 9u + kq / 4u] = pack4(f.a0);
    if (ROWS == 64u) {
      past = past || past_half(f.a1);
      at16[(r + 32u) * 9u + kq / 4u] = pack4(f.a1);
    }
    // W transposed to [k][column quad].
    let x0 = w_floats(f.w0);
    let x1 = w_floats(f.w1);
    let x2 = w_floats(f.w2);
    let x3 = w_floats(f.w3);
    past = past || past_half(x0) || past_half(x1) || past_half(x2) || past_half(x3);
    wt16[kq * 32u + r] = pack4(vec4(x0.x, x1.x, x2.x, x3.x));
    wt16[(kq + 1u) * 32u + r] = pack4(vec4(x0.y, x1.y, x2.y, x3.y));
    wt16[(kq + 2u) * 32u + r] = pack4(vec4(x0.z, x1.z, x2.z, x3.z));
    wt16[(kq + 3u) * 32u + r] = pack4(vec4(x0.w, x1.w, x2.w, x3.w));
    if (k0 + 32u < p.k) {
      f = fetch(m0, n0, k0 + 32u, lid);
    }
    workgroupBarrier();
    for (var kq = 0u; kq < 8u; kq++) {
      let a0 = unpack4(at16[ty * 9u + kq]);
      let a1 = unpack4(at16[(ty + 16u) * 9u + kq]);
      var a2: vec4<f32>;
      var a3: vec4<f32>;
      if (ROWS == 64u) {
        a2 = unpack4(at16[(ty + 32u) * 9u + kq]);
        a3 = unpack4(at16[(ty + 48u) * 9u + kq]);
      }
      for (var j = 0u; j < 4u; j++) {
        let b0 = unpack4(wt16[(4u * kq + j) * 32u + tx]);
        let b1 = unpack4(wt16[(4u * kq + j) * 32u + 16u + tx]);
        c00 += a0[j] * b0;
        c01 += a0[j] * b1;
        c10 += a1[j] * b0;
        c11 += a1[j] * b1;
        if (ROWS == 64u) {
          c20 += a2[j] * b0;
          c21 += a2[j] * b1;
          c30 += a3[j] * b0;
          c31 += a3[j] * b1;
        }
      }
    }
    workgroupBarrier();
  }
  if (past) {
    atomicStore(&any_past, 1u);
  }
  workgroupBarrier();
  let exact = atomicLoad(&any_past) == 1u;
  let n = n0 + 4u * tx;
  store_compact(m0 + ty, n, c00, exact);
  store_compact(m0 + ty, n + 64u, c01, exact);
  store_compact(m0 + ty + 16u, n, c10, exact);
  store_compact(m0 + ty + 16u, n + 64u, c11, exact);
  if (ROWS == 64u) {
    store_compact(m0 + ty + 32u, n, c20, exact);
    store_compact(m0 + ty + 32u, n + 64u, c21, exact);
    store_compact(m0 + ty + 48u, n, c30, exact);
    store_compact(m0 + ty + 48u, n + 64u, c31, exact);
  }
}
