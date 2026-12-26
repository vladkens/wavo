// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer stack input split scaling: x = s1 * h, then h = s0 * h.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i >= p.n) {
    return;
  }
  let h = sc_h[i];
  sc_x[i] = p.s1 * h;
  sc_h[i] = p.s0 * h;
}
