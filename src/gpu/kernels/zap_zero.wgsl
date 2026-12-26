// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zeros zr_x[start..start + n].

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.n) {
    zr_x[p.start + id.x] = 0.0;
  }
}
