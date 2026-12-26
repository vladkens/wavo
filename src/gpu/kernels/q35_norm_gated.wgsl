// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Per-head gated RMSNorm in place on `ng_x` using `z` from `ng_z` and `ng_w`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let h = wg.x;
  let r = wg.y;
  let hv = p.num_v_heads;
  let hd = p.hd;
  let x_base = (r * hv + h) * hd;
  let z_base = r * p.qkvz_stride + p.conv_dim + h * hd;
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = ng_x[x_base + i];
    s += v * v;
  }
  let inv = inverseSqrt(sum64(s, lid) / f32(hd) + p.eps);
  for (var i = lid; i < hd; i += 64u) {
    let z = ng_z[z_base + i];
    ng_x[x_base + i] = ng_x[x_base + i] * inv * ng_w[i] * silu(z);
  }
}
