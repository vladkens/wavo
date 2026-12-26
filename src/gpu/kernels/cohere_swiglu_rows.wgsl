// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// SwiGLU over rows: y[r][c] = SiLU(gate) * x for split ([x | gate]) or interleaved rows.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c < p.ch) {
    if (p.interleaved == 1u) {
      let base = wg.y * 2u * p.ch + 2u * c;
      sw_y[wg.y * p.ch + c] = silu(sw_h[base + 1u]) * sw_h[base];
    } else {
      sw_y[wg.y * p.ch + c] = silu(sw_h[wg.y * 2u * p.ch + p.ch + c]) * sw_h[wg.y * 2u * p.ch + c];
    }
  }
}
