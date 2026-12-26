// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Fused out_proj PReLU + LayerNorm4D(eps=1e-5) + residual add into ln_dst.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.rows;
  let d = p.d;
  let d_n = p.d_n;
  let d_k = p.d_k;
  let alpha = p.prelu_alpha;
  let inv_d = 1.0 / f32(d);
  let s_base = row * d_n;
  let r_base = row * d_k;
  let mv = ln_stats64(s_base, d, inv_d, alpha, true, valid, lid);
  if (valid) {
    for (var ch = lid; ch < d_k; ch += 64u) {
      if (ch < d) {
        let v = prelu_val(ln_src[s_base + ch], alpha);
        ln_dst[r_base + ch] += (v - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
      } else {
        ln_dst[r_base + ch] = 0.0;
      }
    }
  }
}
