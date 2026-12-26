// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// F32 depthwise Conv1d + optional GlobLN (skip_norm F32 path used by globalatt.dw).

fn dw_f32_pass1(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: f32,
) -> vec3<f32> {
  var anchor = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let v = w0 * dw_x[in_base + lo * c + ch] + bv;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    if (in_len >= 5u) {
      var x3 = dw_x[in_base + c + ch];
      var x4 = dw_x[in_base + 2u * c + ch];
      anchor = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = dw_x[in_base + 3u * c + ch];
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = dw_x[in_base + (lo + 2u) * c + ch];
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = 0.0;
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = 0.0;
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
    } else {
      var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(0.0, dw_x[in_base + i3 * c + ch], i3 < in_len);
      let x4 = select(0.0, dw_x[in_base + i4 * c + ch], i4 < in_len);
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
          v += dw_w[kk * c + ch] * dw_x[in_base + u32(li) * c + ch];
        }
      }
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  }
  return vec3(anchor, s1, s2);
}

fn dw_f32_store(
  idx: u32,
  v: f32,
  scale: f32,
  bias: f32,
  skip_norm: bool,
  do_relu: bool,
  do_sig: bool,
) {
  if (skip_norm) {
    dw_out[idx] = select(v, max(v, 0.0), do_relu);
  } else {
    let y = v * scale + bias;
    dw_out[idx] = select(y, sigmoid_safe(y), do_sig);
  }
}

fn dw_f32_apply(
  in_base: u32,
  out_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: f32,
  scale: f32,
  bias: f32,
  skip_norm: bool,
  do_relu: bool,
  do_sig: bool,
) {
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let v = w0 * dw_x[in_base + lo * c + ch] + bv;
      dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    if (in_len >= 5u) {
      var x3 = dw_x[in_base + c + ch];
      var x4 = dw_x[in_base + 2u * c + ch];
      dw_f32_store(out_base + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = dw_x[in_base + 3u * c + ch];
      dw_f32_store(out_base + c + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = dw_x[in_base + (lo + 2u) * c + ch];
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = 0.0;
      dw_f32_store(out_base + mid_end * c + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x1; x1 = x2; x2 = x3; x3 = 0.0;
      dw_f32_store(out_base + (mid_end + 1u) * c + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
    } else {
      var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(0.0, dw_x[in_base + i3 * c + ch], i3 < in_len);
      let x4 = select(0.0, dw_x[in_base + i4 * c + ch], i4 < in_len);
      let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * c + ch] * dw_x[in_base + u32(li) * c + ch];
        }
      }
      dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
    }
  }
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let in_len = p.in_len;
  let c = p.c;
  let stride = tdw_stride(p.flags);
  let kernel = tdw_kernel(p.flags);
  let has_bias = tdw_has_bias(p.flags) != 0u;
  let do_sig = tdw_do_sig(p.flags) != 0u;
  let do_relu = tdw_do_relu(p.flags) != 0u;
  let skip_norm = tdw_skip_norm(p.flags) != 0u;
  let pad = kernel / 2u;
  let out_len = (in_len + 2u * pad - kernel) / stride + 1u;
  let in_base = o * in_len * c;
  let out_base = o * out_len * c;

  if (skip_norm) {
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let bv = select(0.0, dw_b[ch], has_bias);
        dw_f32_apply(in_base, out_base, in_len, out_len, c, ch, kernel, stride, pad, bv, 1.0, 0.0, true, do_relu, false);
      }
    }
    return;
  }

  let inv_l = 1.0 / f32(max(out_len, 1u));
  var mv: vec2<f32>;
  if (c == 256u) {
    var m_ch = 0.0;
    var v_ch = 0.0;
    if (valid) {
      let bv = select(0.0, dw_b[lid], has_bias);
      let s = dw_f32_pass1(in_base, in_len, out_len, c, lid, kernel, stride, pad, bv);
      m_ch = s.x + s.y * inv_l;
      v_ch = max(s.z - s.y * s.y * inv_l, 0.0);
    }
    mv = moments_eq(out_len, m_ch, v_ch, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let bv = select(0.0, dw_b[ch], has_bias);
        let s = dw_f32_pass1(in_base, in_len, out_len, c, ch, kernel, stride, pad, bv);
        t_acc = chan_push_shifted(t_acc, s, out_len, inv_l);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < c; ch += WG) {
      let bv = select(0.0, dw_b[ch], has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
      dw_f32_apply(in_base, out_base, in_len, out_len, c, ch, kernel, stride, pad, bv, scale, bias, false, false, do_sig);
    }
  }
}
