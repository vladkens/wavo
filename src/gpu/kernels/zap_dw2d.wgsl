// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer ConvNeXt causal depthwise 3×3 conv + bias over [t][f][ch].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let e = wg.x * 256u + lid;
  if (e >= p.f * p.ch) {
    return;
  }
  let i = wg.y;
  let j = e / p.ch;
  let ch = e % p.ch;
  var v = dw_b[ch];
  for (var a = 0u; a < 3u; a++) {
    if (i + a < 2u) {
      continue;
    }
    let ti = i + a - 2u;
    for (var b = 0u; b < 3u; b++) {
      if (j + b < 1u || j + b - 1u >= p.f) {
        continue;
      }
      v += dw_w[ch * 9u + 3u * a + b] * dw_x[(ti * p.f + j + b - 1u) * p.ch + ch];
    }
  }
  dw_y[(i * p.f + j) * p.ch + ch] = v;
}
