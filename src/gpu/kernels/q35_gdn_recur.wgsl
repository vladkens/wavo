// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gated DeltaNet recurrence over `rows` tokens starting at `p.start_row` for one batch lane.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let rows = q35_rr_rows(p.rows_reset);
  let reset = q35_rr_reset(p.rows_reset) != 0u;
  let conv_dim = p.conv_dim;
  let num_k_heads = p.num_k_heads;
  let hd = p.hd;
  let num_v_heads = q35_hl_num_v_heads(p.head_lane);
  let lane = q35_hl_lane(p.head_lane);
  let ba_stride = q35_ba_stride(p.ba);
  let ba_off = q35_ba_off(p.ba);
  let scale = p.scale;
  let start_row = p.start_row;
  let j = wg.x;
  let hv = wg.y;
  let hk = hv % num_k_heads;
  let key_dim = num_k_heads * hd;
  let state_base = ((lane * num_v_heads + hv) * hd + j) * hd;

  if (hd == 128u) {
    var m = vec4(
      select(gr_state[state_base + lid], 0.0, reset),
      select(gr_state[state_base + lid + 32u], 0.0, reset),
      select(gr_state[state_base + lid + 64u], 0.0, reset),
      select(gr_state[state_base + lid + 96u], 0.0, reset),
    );
    for (var ri = 0u; ri < rows; ri++) {
      let r = start_row + ri;
      let row_qkv = r * conv_dim;
      let ba_row = r * ba_stride + ba_off;
      m = gdn_step_128(
        m,
        row_qkv + hk * 128u,
        row_qkv + key_dim + hk * 128u,
        gr_qkv[row_qkv + 2u * key_dim + hv * 128u + j],
        exp(gr_ba[ba_row + hv]),
        gr_ba[ba_row + num_v_heads + hv],
        (r * num_v_heads + hv) * 128u + j,
        scale,
        lid,
      );
    }
    gr_state[state_base + lid] = m.x;
    gr_state[state_base + lid + 32u] = m.y;
    gr_state[state_base + lid + 64u] = m.z;
    gr_state[state_base + lid + 96u] = m.w;
    return;
  }

  for (var ri = 0u; ri < rows; ri++) {
    let r = start_row + ri;
    let row_qkv = r * conv_dim;
    let ba_row = r * ba_stride + ba_off;
    gdn_step_generic(
      state_base,
      row_qkv + hk * hd,
      row_qkv + key_dim + hk * hd,
      gr_qkv[row_qkv + 2u * key_dim + hv * hd + j],
      hd,
      exp(gr_ba[ba_row + hv]),
      gr_ba[ba_row + num_v_heads + hv],
      (r * num_v_heads + hv) * hd + j,
      scale,
      reset && ri == 0u,
      lid,
    );
  }
}
