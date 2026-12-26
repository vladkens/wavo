// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Residual add and stride pack: dst[r, c] = src[r, c] + res[r, c] (zero-padding [d..d_k)).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let row = (wg.y * 65535u + wg.x) * 4u + row_in_wg;
  if (row >= p.rows) {
    return;
  }
  let d = p.d;
  let d_n = p.d_n;
  let d_k = p.d_k;
  let s_base = row * d_n;
  let r_base = row * d_k;
  for (var ch = lane; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      v = ap_src[s_base + ch] + ap_res[r_base + ch];
    }
    ap_dst[r_base + ch] = v;
  }
}
