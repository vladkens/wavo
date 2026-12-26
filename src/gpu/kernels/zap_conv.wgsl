// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer depthwise conv module: act((dw(x) + b + m) * sigmoid(gate)), act 0: SiLU, 1: SwishR, 2: SwishL.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c >= p.ch) {
    return;
  }
  let i = wg.y;
  let ctx = (p.kernel - 1u) / 2u;
  var v = zc_b[c] + zc_m[c];
  for (var tap = 0u; tap < p.kernel; tap++) {
    let j = i + tap;
    if (j < ctx || j - ctx >= p.t) {
      continue;
    }
    v += zc_w[tap * p.ch + c] * zc_a[(j - ctx) * 2u * p.ch + c];
  }
  let gated = v * sigmoid(zc_a[i * 2u * p.ch + p.ch + c]);
  var out = silu(gated);
  if (p.act == 1u) {
    out = swish_r(gated);
  } else if (p.act == 2u) {
    out = swish_l(gated);
  }
  zc_z[i * p.ch + c] = out;
}
