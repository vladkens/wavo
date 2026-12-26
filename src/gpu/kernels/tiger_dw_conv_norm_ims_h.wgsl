// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Fused InjectionMultiSum reading packed F16x2 local/global and storing via `ims_store`.

fn dw_h_store(lo: u32, v: vec2<f32>, ctx: DwHOut) {
  let src_i = min((lo * ctx.glo_len) / ctx.out_len, ctx.glo_len - 1u);
  let gv = imh_gv[ctx.g_base_h + src_i * ctx.cp + ctx.ch];
  let g0 = unpack2x16float(gv.x);
  let g1 = unpack2x16float(gv.y);
  let out_v = (v * ctx.scale + ctx.bias) * vec2(g0.x, g1.x) + vec2(g0.y, g1.y);
  ims_store(ctx.out_base + lo * ctx.cp + ctx.ch, out_v);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let loc_len = p.loc_len;
  let glo_len = p.glo_len;
  let cp = p.c / 2u;
  let kernel = p.kernel;
  let pad = kernel / 2u;
  let l_base = o * loc_len * cp;
  let g_base_h = o * glo_len * cp;
  let inv_l = 1.0 / f32(max(loc_len, 1u));

  var mv: vec2<f32>;
  if (cp == 128u) {
    var mc = vec2(0.0);
    if (valid) {
      mc = dw_h_stats(l_base, loc_len, loc_len, cp, lid, kernel, 1u, pad, vec2(0.0), inv_l);
    }
    mv = moments_eq(loc_len, mc.x, mc.y, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < cp; ch += WG) {
        let mc = dw_h_stats(l_base, loc_len, loc_len, cp, ch, kernel, 1u, pad, vec2(0.0), inv_l);
        t_acc = chan_merge(t_acc, f32(2u * loc_len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += WG) {
      let scale = rstd * imh_nw[ch];
      let bias = imh_nb[ch] - mean * scale;
      let ctx = DwHOut(l_base, loc_len, cp, ch, scale, bias, 0u, glo_len, g_base_h);
      dw_h_apply(l_base, loc_len, kernel, 1u, pad, vec2(0.0), ctx);
    }
  }
}
