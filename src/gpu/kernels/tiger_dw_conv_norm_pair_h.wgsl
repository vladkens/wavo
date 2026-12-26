// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Fused IMS gate + val depthwise conv reading packed F16x2 input and writing vec2<u32> pairs.

fn dw_pair_h_stats(
  base: u32,
  in_len: u32,
  cp: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  inv_l: f32,
) -> vec4<f32> {
  var ag = vec2(0.0); var sg1 = vec2(0.0); var sg2 = vec2(0.0);
  var av = vec2(0.0); var sv1 = vec2(0.0); var sv2 = vec2(0.0);
  if (kernel == 1u) {
    let gw0 = gph_p[gw_off + ch];
    let vw0 = gph_p[vw_off + ch];
    for (var lo = 0u; lo < in_len; lo++) {
      let x = unpack2x16float(gph_x[base + lo * cp + ch]);
      let vg = gw0 * x;
      let vv = vw0 * x;
      if (lo == 0u) {
        ag = vg; av = vv;
      } else {
        let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
        let dv = vv - av; sv1 += dv; sv2 += dv * dv;
      }
    }
  } else if (kernel == 5u) {
    let gw0 = gph_p[gw_off + ch];
    let gw1 = gph_p[gw_off + cp + ch];
    let gw2 = gph_p[gw_off + 2u * cp + ch];
    let gw3 = gph_p[gw_off + 3u * cp + ch];
    let gw4 = gph_p[gw_off + 4u * cp + ch];
    let vw0 = gph_p[vw_off + ch];
    let vw1 = gph_p[vw_off + cp + ch];
    let vw2 = gph_p[vw_off + 2u * cp + ch];
    let vw3 = gph_p[vw_off + 3u * cp + ch];
    let vw4 = gph_p[vw_off + 4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(gph_x[base + ch]);
    if (in_len >= 5u) {
      var x3 = unpack2x16float(gph_x[base + cp + ch]);
      var x4 = unpack2x16float(gph_x[base + 2u * cp + ch]);
      ag = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
      av = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = unpack2x16float(gph_x[base + 3u * cp + ch]);
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = unpack2x16float(gph_x[base + (lo + 2u) * cp + ch]);
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = vec2(0.0);
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = vec2(0.0);
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
    } else {
      var x3 = select(vec2(0.0), unpack2x16float(gph_x[base + cp + ch]), in_len > 1u);
      for (var lo = 0u; lo < in_len; lo++) {
        let x4 = select(vec2(0.0), unpack2x16float(gph_x[base + (lo + 2u) * cp + ch]), lo + 2u < in_len);
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        if (lo == 0u) {
          ag = vg; av = vv;
        } else {
          let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
          let dv = vv - av; sv1 += dv; sv2 += dv * dv;
        }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else {
    for (var lo = 0u; lo < in_len; lo++) {
      var vg = vec2(0.0);
      var vv = vec2(0.0);
      let base_i = i32(lo) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          let x = unpack2x16float(gph_x[base + u32(li) * cp + ch]);
          vg += gph_p[gw_off + kk * cp + ch] * x;
          vv += gph_p[vw_off + kk * cp + ch] * x;
        }
      }
      if (lo == 0u) {
        ag = vg; av = vv;
      } else {
        let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
        let dv = vv - av; sv1 += dv; sv2 += dv * dv;
      }
    }
  }
  return vec4(
    collapse_vec2_moments(ag, sg1, sg2, in_len, inv_l),
    collapse_vec2_moments(av, sv1, sv2, in_len, inv_l),
  );
}

fn dw_pair_h_store(
  idx: u32,
  vg: vec2<f32>,
  vv: vec2<f32>,
  scale_g: vec2<f32>,
  bias_g: vec2<f32>,
  scale_v: vec2<f32>,
  bias_v: vec2<f32>,
) {
  let g = sigmoid_vec2(vg * scale_g + bias_g);
  let v = vv * scale_v + bias_v;
  gph_gv[idx] = vec2(pack_f16x2(vec2(g.x, v.x)), pack_f16x2(vec2(g.y, v.y)));
}

fn dw_pair_h_apply(
  base: u32,
  in_len: u32,
  cp: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  scale_g: vec2<f32>,
  bias_g: vec2<f32>,
  scale_v: vec2<f32>,
  bias_v: vec2<f32>,
) {
  if (kernel == 1u) {
    let gw0 = gph_p[gw_off + ch];
    let vw0 = gph_p[vw_off + ch];
    for (var lo = 0u; lo < in_len; lo++) {
      let x = unpack2x16float(gph_x[base + lo * cp + ch]);
      dw_pair_h_store(base + lo * cp + ch, gw0 * x, vw0 * x, scale_g, bias_g, scale_v, bias_v);
    }
  } else if (kernel == 5u) {
    let gw0 = gph_p[gw_off + ch];
    let gw1 = gph_p[gw_off + cp + ch];
    let gw2 = gph_p[gw_off + 2u * cp + ch];
    let gw3 = gph_p[gw_off + 3u * cp + ch];
    let gw4 = gph_p[gw_off + 4u * cp + ch];
    let vw0 = gph_p[vw_off + ch];
    let vw1 = gph_p[vw_off + cp + ch];
    let vw2 = gph_p[vw_off + 2u * cp + ch];
    let vw3 = gph_p[vw_off + 3u * cp + ch];
    let vw4 = gph_p[vw_off + 4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(gph_x[base + ch]);
    if (in_len >= 5u) {
      var x3 = unpack2x16float(gph_x[base + cp + ch]);
      var x4 = unpack2x16float(gph_x[base + 2u * cp + ch]);
      dw_pair_h_store(base + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = unpack2x16float(gph_x[base + 3u * cp + ch]);
      dw_pair_h_store(base + cp + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = unpack2x16float(gph_x[base + (lo + 2u) * cp + ch]);
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        dw_pair_h_store(base + lo * cp + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = vec2(0.0);
      dw_pair_h_store(base + mid_end * cp + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = vec2(0.0);
      dw_pair_h_store(base + (mid_end + 1u) * cp + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
    } else {
      var x3 = select(vec2(0.0), unpack2x16float(gph_x[base + cp + ch]), in_len > 1u);
      for (var lo = 0u; lo < in_len; lo++) {
        let x4 = select(vec2(0.0), unpack2x16float(gph_x[base + (lo + 2u) * cp + ch]), lo + 2u < in_len);
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        dw_pair_h_store(base + lo * cp + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else {
    for (var lo = 0u; lo < in_len; lo++) {
      var vg = vec2(0.0);
      var vv = vec2(0.0);
      let base_i = i32(lo) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          let x = unpack2x16float(gph_x[base + u32(li) * cp + ch]);
          vg += gph_p[gw_off + kk * cp + ch] * x;
          vv += gph_p[vw_off + kk * cp + ch] * x;
        }
      }
      dw_pair_h_store(base + lo * cp + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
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
  let cp = p.c / 2u;
  let kernel = p.kernel;
  let pad = kernel / 2u;
  let base = o * in_len * cp;
  let inv_l = 1.0 / f32(max(in_len, 1u));
  let gw_off = 0u;
  let gnw_off = kernel * cp;
  let gnb_off = gnw_off + cp;
  let vw_off = gnb_off + cp;
  let vnw_off = vw_off + kernel * cp;
  let vnb_off = vnw_off + cp;

  var mg: vec2<f32>;
  var mv: vec2<f32>;
  if (cp == 128u) {
    var m4 = vec4(0.0);
    if (valid) {
      m4 = dw_pair_h_stats(base, in_len, cp, lid, kernel, pad, gw_off, vw_off, inv_l);
    }
    let res = moments_pair_eq(in_len, m4.x, m4.y, m4.z, m4.w, p.eps, lid);
    mg = res.xy;
    mv = res.zw;
  } else {
    var tg = vec3(0.0);
    var tv = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < cp; ch += WG) {
        let m4 = dw_pair_h_stats(base, in_len, cp, ch, kernel, pad, gw_off, vw_off, inv_l);
        tg = chan_merge(tg, f32(2u * in_len), m4.x, m4.y);
        tv = chan_merge(tv, f32(2u * in_len), m4.z, m4.w);
      }
    }
    mg = moments(tg.x, tg.y, tg.z, p.eps, lid);
    mv = moments(tv.x, tv.y, tv.z, p.eps, lid);
  }
  if (valid) {
    for (var ch = lid; ch < cp; ch += WG) {
      let scale_g = mg.y * gph_p[gnw_off + ch];
      let bias_g = gph_p[gnb_off + ch] - mg.x * scale_g;
      let scale_v = mv.y * gph_p[vnw_off + ch];
      let bias_v = gph_p[vnb_off + ch] - mv.x * scale_v;
      dw_pair_h_apply(base, in_len, cp, ch, kernel, pad, gw_off, vw_off, scale_g, bias_g, scale_v, bias_v);
    }
  }
}
