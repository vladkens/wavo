// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// LayerNorm4D(ln_src, eps=1e-5) + ln_res written transposed [d0, d1, d_k] -> [d1, d0, d_k].

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let j = wg.x;
  let i = wg.y;
  let d0 = p.d0;
  let d1 = p.d1;
  let d = p.d;
  let d_k = p.d_k;
  let inv_d = 1.0 / f32(d);
  let s_base = (i * d1 + j) * d_k;
  let d_base = (j * d0 + i) * d_k;
  let mv = ln_stats64(s_base, d, inv_d, 0.0, false, true, lid);
  for (var ch = lid; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      v = ln_res[s_base + ch] + (ln_src[s_base + ch] - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
    }
    ln_dst[d_base + ch] = v;
  }
}
