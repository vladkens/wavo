// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 in-place scale: x[offset + i] *= factor.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i >= p.n) {
    return;
  }
  sc_x[p.offset + i] *= p.factor;
}
