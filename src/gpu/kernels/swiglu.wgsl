// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// SwiGLU in place over one row h [x | gate] of 2·ch: h[c] = SiLU(gate[c]) · x[c].

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  if (c < p.ch) {
    sw_h[c] = silu(sw_h[p.ch + c]) * sw_h[c];
  }
}
