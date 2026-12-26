// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Resets the indirect dispatch args after a compact overflow exact pass.

@compute @workgroup_size(WG)
fn main() {
  if (ind[2] != 0u) { ind[0] = 0u; ind[1] = 0u; ind[2] = 0u; }
}
