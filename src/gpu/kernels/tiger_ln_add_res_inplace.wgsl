// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// In-place ln_dst += LayerNorm4D(ln_src, eps=1e-5) (intermediate separator iterations).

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
  let base = row * d_k;
  let mv = ln_stats64(base, d, inv_d, 0.0, false, valid, lid);
  if (valid) {
    for (var ch = lid; ch < d_k; ch += 64u) {
      if (ch < d) {
        let v = ln_src[base + ch];
        ln_dst[base + ch] += (v - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
      } else {
        ln_dst[base + ch] = 0.0;
      }
    }
  }
}
