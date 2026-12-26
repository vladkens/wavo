// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Increments `ip_pos[lane]` by 1 for each active lane in `p.active_mask`.

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid < p.batch && ((p.active_mask >> lid) & 1u) != 0u) {
    ip_pos[lid] += 1u;
  }
}
