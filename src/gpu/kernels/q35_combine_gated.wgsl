// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Split-attention gated combine for `q35_attend_gated`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let parts = (p.keys + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let base = head * parts * (hd + 2u);
  let out_base = ((p.start_row + wg.y) * num_workgroups.x + wg.x) * hd;
  let gate_base = (p.start_row + wg.y) * p.stride + wg.x * 2u * hd + hd;
  combine_gated_row(hd, parts, base, out_base, gate_base, lid);
}
