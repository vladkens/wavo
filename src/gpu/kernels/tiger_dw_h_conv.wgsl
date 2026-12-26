// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared packed F16x2 depthwise Conv1d passes (k=1, branchless k=5/s=1, k=5/s=2, generic).
// Callers supply `dw_h_store(lo, v, ctx)` in their kernel body.

struct DwHOut {
  out_base: u32,
  out_len: u32,
  cp: u32,
  ch: u32,
  scale: vec2<f32>,
  bias: vec2<f32>,
  do_sig: u32,
  glo_len: u32,
  g_base_h: u32,
}

fn dw_h_stats(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  cp: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: vec2<f32>,
  inv_l: f32,
) -> vec2<f32> {
  var anchor = vec2(0.0);
  var s1 = vec2(0.0);
  var s2 = vec2(0.0);
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let v = w0 * unpack2x16float(dw_x[in_base + lo * cp + ch]) + bv;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    if (in_len >= 5u) {
      var x3 = unpack2x16float(dw_x[in_base + cp + ch]);
      var x4 = unpack2x16float(dw_x[in_base + 2u * cp + ch]);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        anchor = v;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = unpack2x16float(dw_x[in_base + 3u * cp + ch]);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = vec2(0.0);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = vec2(0.0);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
    } else {
      var x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + cp + ch]), in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]), lo + 2u < in_len);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i3 * cp + ch]), i3 < in_len);
      let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i4 * cp + ch]), i4 < in_len);
      let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * cp + ch] * unpack2x16float(dw_x[in_base + u32(li) * cp + ch]);
        }
      }
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  }
  return collapse_vec2_moments(anchor, s1, s2, out_len, inv_l);
}

fn dw_h_apply(
  in_base: u32,
  in_len: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: vec2<f32>,
  ctx: DwHOut,
) {
  let cp = ctx.cp;
  let ch = ctx.ch;
  let out_len = ctx.out_len;
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      dw_h_store(lo, w0 * unpack2x16float(dw_x[in_base + lo * cp + ch]) + bv, ctx);
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    if (in_len >= 5u) {
      var x3 = unpack2x16float(dw_x[in_base + cp + ch]);
      var x4 = unpack2x16float(dw_x[in_base + 2u * cp + ch]);
      dw_h_store(0u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = unpack2x16float(dw_x[in_base + 3u * cp + ch]);
      dw_h_store(1u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]);
        dw_h_store(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = vec2(0.0);
      dw_h_store(mid_end, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = vec2(0.0);
      dw_h_store(mid_end + 1u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
    } else {
      var x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + cp + ch]), in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]), lo + 2u < in_len);
        dw_h_store(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i3 * cp + ch]), i3 < in_len);
      let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i4 * cp + ch]), i4 < in_len);
      dw_h_store(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * cp + ch] * unpack2x16float(dw_x[in_base + u32(li) * cp + ch]);
        }
      }
      dw_h_store(lo, v, ctx);
    }
  }
}
