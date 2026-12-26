// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched split-attention gated combine for `q35_attend_gated_b`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (((p.active_mask >> wg.y) & 1u) == 0u) {
    return;
  }
  let hd = p.hd;
  let parts = (p.max_n + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let base = head * parts * (hd + 2u);
  let out_base = head * hd;
  let gate_base = wg.y * p.stride + wg.x * 2u * hd + hd;
  combine_gated_row(hd, parts, base, out_base, gate_base, lid);
}
