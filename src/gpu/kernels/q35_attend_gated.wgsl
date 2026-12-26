// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Causal gated GQA attention for `head_dim <= 256` over the F16 KV cache.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let r = wg.z;
  let h = wg.y;
  attend_gated_impl(
    p.keys,
    r,
    p.lane,
    p.keys + r + 1u - num_workgroups.z,
    (p.start_row + r) * p.stride + h * 2u * hd,
    (p.start_row + r) * num_workgroups.y + h,
    h,
    hd,
    p.scale,
    p.cols,
    max(p.group, 1u),
    num_workgroups.y,
    wg.x,
    lid,
  );
}
