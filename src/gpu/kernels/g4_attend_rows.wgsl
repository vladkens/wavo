// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 causal attention: row r at position p.pos + r, cache starting at p.base.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  g4_attend_row(wg.y, wg.x, p.pos + wg.y, p.base, lid);
}
