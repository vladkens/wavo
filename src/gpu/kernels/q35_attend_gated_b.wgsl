// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched causal gated GQA attention over per-lane F16 KV caches.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    return;
  }
  let phys = lane_phys(p.lane_map, lane, 32u);
  let hd = p.hd;
  let h = wg.y;
  attend_gated_impl(
    p.max_n,
    lane,
    phys,
    ab_pos[phys] + 1u,
    lane * p.stride + h * 2u * hd,
    lane * num_workgroups.y + h,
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
