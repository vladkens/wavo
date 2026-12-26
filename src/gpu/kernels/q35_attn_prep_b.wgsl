// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched single-row full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.y;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    return;
  }
  let phys = lane_phys(p.lane_map, lane, 32u);
  attn_prep_impl(
    wg.x,
    lane * p.stride,
    ab_pos[phys],
    phys,
    q35_hc_heads(p.counts),
    q35_hc_kv_heads(p.counts),
    q35_hr_hd(p.dims),
    q35_hr_rope_dim(p.dims),
    p.cols,
    p.eps,
    lid,
  );
}
