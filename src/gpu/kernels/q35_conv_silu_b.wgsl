// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched single-row causal depthwise conv1d + SiLU over active lanes.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.y;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    return;
  }
  let c = wg.x * 256u + lid;
  let conv_dim = p.conv_dim;
  if (c >= conv_dim) {
    return;
  }
  let phys = lane_phys(p.lane_map, lane, 32u);
  let k = p.conv_k;
  let st_len = k - 1u;
  let in_base = lane * p.in_stride + c;
  let out_base = lane * conv_dim + c;
  let state_lane = phys * conv_dim * st_len;
  let wb = c * k;
  let x = cs_in[in_base];
  if (k == 4u) {
    let sb = state_lane + c * 3u;
    let s0 = cs_state[sb];
    let s1 = cs_state[sb + 1u];
    let s2 = cs_state[sb + 2u];
    let y = s0 * cs_w[wb] + s1 * cs_w[wb + 1u] + s2 * cs_w[wb + 2u] + x * cs_w[wb + 3u];
    cs_out[out_base] = silu(y);
    cs_state[sb] = s1;
    cs_state[sb + 1u] = s2;
    cs_state[sb + 2u] = x;
    return;
  }
  let sb = state_lane + c * st_len;
  var y = x * cs_w[wb + st_len];
  for (var i = 0u; i < st_len; i++) {
    y += cs_state[sb + i] * cs_w[wb + i];
  }
  cs_out[out_base] = silu(y);
  for (var i = 0u; i + 1u < st_len; i++) {
    cs_state[sb + i] = cs_state[sb + i + 1u];
  }
  if (st_len > 0u) {
    cs_state[sb + st_len - 1u] = x;
  }
}
