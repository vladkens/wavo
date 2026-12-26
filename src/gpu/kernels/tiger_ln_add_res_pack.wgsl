// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Final-iteration ln_dst = ln_res + LayerNorm4D(ln_src, eps=1e-5) written unpadded [rows, d].

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.rows;
  let d = p.d;
  let d_k = p.d_k;
  let inv_d = 1.0 / f32(d);
  let s_base = row * d_k;
  let d_base = row * d;
  let mv = ln_stats64(s_base, d, inv_d, 0.0, false, valid, lid);
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      ln_dst[d_base + ch] =
        ln_res[s_base + ch] + (ln_src[s_base + ch] - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
    }
  }
}
