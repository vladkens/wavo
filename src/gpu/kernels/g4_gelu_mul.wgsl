// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 GeGLU / PLE gate: o[row][i] = gelu_tanh(a[row][i]) * b[row * b_stride + b_off + i].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.cols) {
    let row = wg.y;
    g4_o[row * p.cols + i] = gelu_tanh(g4_a[row * p.cols + i]) * g4_b[row * p.b_stride + p.b_off + i];
  }
}
