// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Optional concat_block (PReLU(w * (mix + x) + b)) fused with [d0, d1, d_k] -> [d1, d0, d_k].

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let j = wg.x * 4u + row_in_wg;
  let i = wg.y;
  let d0 = p.d0;
  let d1 = p.d1;
  if (j >= d1) {
    return;
  }
  let d = p.d;
  let d_k = p.d_k;
  let prelu = p.prelu_alpha;
  let do_concat = p.do_concat != 0u;
  let row_idx = i * d1 + j;
  let mix_base = row_idx * p.mix_stride;
  let x_base = row_idx * d_k;
  let dst_base = (j * d0 + i) * d_k;

  for (var ch = lane; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      if (do_concat) {
        let sum = ct_mix[mix_base + ch] + ct_x[x_base + ch];
        v = prelu_val(ct_w[ch] * sum + ct_b[ch], prelu);
      } else {
        v = ct_mix[mix_base + ch];
      }
    }
    ct_dst[dst_base + ch] = v;
  }
}
