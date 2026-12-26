// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Fused L2 norm of Q/K heads in `gp_qkv` plus decay `g` and `beta` in `gp_ba`.

fn softplus(x: f32) -> f32 {
  if (x > 0.0) {
    return x + log(1.0 + exp(-x));
  }
  return log(1.0 + exp(x));
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r = wg.y;
  let hk_total = 2u * p.num_k_heads;
  if (wg.x < hk_total) {
    let hd = p.head_k_dim;
    let base = r * p.conv_dim + wg.x * hd;
    var s = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = gp_qkv[base + i];
      s += v * v;
    }
    let inv = inverseSqrt(sum64(s, lid) + p.eps);
    for (var i = lid; i < hd; i += 64u) {
      gp_qkv[base + i] *= inv;
    }
    return;
  }
  let hv = p.num_v_heads;
  let ba_base = r * p.ba_stride + p.ba_off;
  for (var h = lid; h < hv; h += 64u) {
    let alpha = gp_ba[ba_base + h];
    let beta_raw = gp_ba[ba_base + hv + h];
    let dt_bias = gp_dt_a[h];
    let ssm_a = gp_dt_a[hv + h];
    gp_ba[ba_base + h] = ssm_a * softplus(alpha + dt_bias);
    gp_ba[ba_base + hv + h] = sigmoid(beta_raw);
  }
}
