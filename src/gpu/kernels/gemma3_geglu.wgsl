// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 GeGLU: out = gelu_tanh(gate) * up, row-major [rows][ch].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let ch = p.ch;
  let i = wg.x * 256u + lid;
  if (i >= ch) {
    return;
  }
  let at = wg.y * ch + i;
  gl_out[at] = gelu_tanh(gl_gate[at]) * gl_up[at];
}
