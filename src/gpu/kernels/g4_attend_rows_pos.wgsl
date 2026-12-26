// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 batched causal attention: row r at g4_pos[r], lane cache stride p.base.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  g4_attend_row(wg.y, wg.x, g4_pos[wg.y], wg.y * p.base, lid);
}
