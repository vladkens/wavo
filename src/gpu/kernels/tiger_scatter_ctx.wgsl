// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Scatters head context ctx [seq_len, v_dim_n] into concat [other_len, seq_len, d_k] at h * vh.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let s = wg.x * 4u + row_in_wg;
  let o = wg.y;
  let seq_len = p.seq_len;
  if (s >= seq_len) {
    return;
  }
  let vh = p.vh;
  let v_dim_n = p.v_dim_n;
  let d_k = p.d_k;
  let h_off = tsc_h_off(p.head_flag);
  let is_last = tsc_is_last(p.head_flag) != 0u;
  let d = p.d;
  let src_base = s * v_dim_n + o * vh;
  let dst_base = (o * seq_len + s) * d_k;

  for (var ch = lane; ch < vh; ch += 64u) {
    sc_out[dst_base + h_off + ch] = sc_ctx[src_base + ch];
  }
  if (is_last) {
    for (var ch = d + lane; ch < d_k; ch += 64u) {
      sc_out[dst_base + ch] = 0.0;
    }
  }
}
