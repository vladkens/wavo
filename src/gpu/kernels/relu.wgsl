// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// ReLU in place over x[0..p.n].

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.n) {
    rl_x[id.x] = max(rl_x[id.x], 0.0);
  }
}
