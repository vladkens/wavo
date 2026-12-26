// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Conformer conv module between the pointwise convs, one workgroup per frame: GLU (first half ·
// sigmoid(second half)) of h [t][2·ch], depthwise conv (odd kernel, centred, weight [ch][kernel])
// plus bias, LayerNorm over channels or a per-channel affine, SiLU.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  let pad = p.kernel / 2u;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let acc = conv_glu_acc(t, i, pad);
    // Without a LayerNorm the row needs no statistics, so it may be past 1024 channels.
    if (p.layer_norm == 0u) {
      conv_y[t * p.ch + i] = silu(acc * conv_g[i] + conv_beta[i]);
    } else {
      row[i] = acc;
      s += acc;
    }
  }
  if (p.layer_norm == 0u) {
    return;
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = row[i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(reduce(q, lid, false) / f32(p.ch) + 1e-5);
  for (var i = lid; i < p.ch; i += 256u) {
    conv_y[t * p.ch + i] = silu((row[i] - mean) * rstd * conv_g[i] + conv_beta[i]);
  }
}
