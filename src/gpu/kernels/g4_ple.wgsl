// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 per-layer input mix: o = (ctx + tok * tok_scale) * scale.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.n) {
    g4_o[i] = (g4_ctx[i] + g4_tok[i] * p.tok_scale) * p.scale;
  }
}
