// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Causal 3x3 stride-2 Conv2D (left pad 2, right pad 1, out = floor(in / 2) + 1) for Parakeet
// streaming subsampling. `p.kernel == 1` selects single-channel input (`conv0`); otherwise
// depthwise over `p.ch` channels. `p.layer_norm == 1` applies ReLU.
// Params: t=in_t, ch=ch, head_dim=in_f, kernel=is_conv0, layer_norm=relu, stride=out_t, pad=out_f.
// Grid: (out_f, out_t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let fo = wg.x;
  let to = wg.y;
  if (fo >= p.pad || to >= p.stride) {
    return;
  }
  let in_t = i32(p.t);
  let in_f = i32(p.head_dim);
  for (var c = lid; c < p.ch; c += 256u) {
    var acc = cc2_b[c];
    for (var i = 0u; i < 3u; i++) {
      let ti = i32(2u * to + i) - 2;
      if (ti >= 0 && ti < in_t) {
        for (var j = 0u; j < 3u; j++) {
          let fi = i32(2u * fo + j) - 2;
          if (fi >= 0 && fi < in_f) {
            let tap = i * 3u + j;
            var xv = 0.0;
            if (p.kernel != 0u) {
              xv = cc2_x[u32(ti) * p.head_dim + u32(fi)];
            } else {
              xv = cc2_x[(u32(ti) * p.head_dim + u32(fi)) * p.ch + c];
            }
            acc += cc2_w[tap * p.ch + c] * xv;
          }
        }
      }
    }
    if (p.layer_norm != 0u) {
      acc = max(acc, 0.0);
    }
    cc2_y[(to * p.pad + fo) * p.ch + c] = acc;
  }
}
