// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched single-row Gated DeltaNet recurrence over active lanes.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.z;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    return;
  }
  let conv_dim = p.conv_dim;
  let phys = lane_phys(p.lane_map, lane, 32u);
  let num_k_heads = p.num_k_heads;
  let hd = p.hd;
  let num_v_heads = p.num_v_heads;
  let ba_stride = q35_ba_stride(p.ba);
  let ba_off = q35_ba_off(p.ba);
  let scale = p.scale;
  let j = wg.x;
  let hv = wg.y;
  let hk = hv % num_k_heads;
  let key_dim = num_k_heads * hd;
  let state_base = ((phys * num_v_heads + hv) * hd + j) * hd;
  let row_qkv = lane * conv_dim;
  let q_base = row_qkv + hk * hd;
  let k_base = row_qkv + key_dim + hk * hd;
  let v_val = gr_qkv[row_qkv + 2u * key_dim + hv * hd + j];
  let dec = exp(gr_ba[lane * ba_stride + ba_off + hv]);
  let beta = gr_ba[lane * ba_stride + ba_off + num_v_heads + hv];

  if (hd == 128u) {
    let m = gdn_step_128(
      vec4(
        gr_state[state_base + lid],
        gr_state[state_base + lid + 32u],
        gr_state[state_base + lid + 64u],
        gr_state[state_base + lid + 96u],
      ),
      q_base,
      k_base,
      v_val,
      dec,
      beta,
      (lane * num_v_heads + hv) * 128u + j,
      scale,
      lid,
    );
    gr_state[state_base + lid] = m.x;
    gr_state[state_base + lid + 32u] = m.y;
    gr_state[state_base + lid + 64u] = m.z;
    gr_state[state_base + lid + 96u] = m.w;
    return;
  }

  gdn_step_generic(
    state_base,
    q_base,
    k_base,
    v_val,
    hd,
    dec,
    beta,
    (lane * num_v_heads + hv) * hd + j,
    scale,
    false,
    lid,
  );
}
