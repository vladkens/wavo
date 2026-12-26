// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Packed F16x2 depthwise Conv1d + GlobLN for UConvBlock pyramid (2x less DRAM traffic).

fn dw_h_store(lo: u32, v: vec2<f32>, ctx: DwHOut) {
  let y = v * ctx.scale + ctx.bias;
  dw_out[ctx.out_base + lo * ctx.cp + ctx.ch] = pack_f16x2(select(y, sigmoid_vec2(y), ctx.do_sig != 0u));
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
  let stride = tdw_stride(p.flags);
  let kernel = tdw_kernel(p.flags);
  let has_bias = tdw_has_bias(p.flags) != 0u;
  let do_sig = tdw_do_sig(p.flags);
  let pad = kernel / 2u;
  let out_len = (in_len + 2u * pad - kernel) / stride + 1u;
  let in_base = o * in_len * cp;
  let out_base = o * out_len * cp;
  let inv_l = 1.0 / f32(max(out_len, 1u));

  var mv: vec2<f32>;
  if (cp == 128u) {
    var mc = vec2(0.0);
    if (valid) {
      let bv = select(vec2(0.0), vec2(dw_b[lid * 2u], dw_b[lid * 2u + 1u]), has_bias);
      mc = dw_h_stats(in_base, in_len, out_len, cp, lid, kernel, stride, pad, bv, inv_l);
    }
    mv = moments_eq(out_len, mc.x, mc.y, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < cp; ch += WG) {
        let bv = select(vec2(0.0), vec2(dw_b[ch * 2u], dw_b[ch * 2u + 1u]), has_bias);
        let mc = dw_h_stats(in_base, in_len, out_len, cp, ch, kernel, stride, pad, bv, inv_l);
        t_acc = chan_merge(t_acc, f32(2u * out_len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += WG) {
      let bv = select(vec2(0.0), vec2(dw_b[ch * 2u], dw_b[ch * 2u + 1u]), has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
      let ctx = DwHOut(out_base, out_len, cp, ch, scale, bias, do_sig, 0u, 0u);
      dw_h_apply(in_base, in_len, kernel, stride, pad, bv, ctx);
    }
  }
}
