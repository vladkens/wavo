// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Compact 16 KiB LDS F16-staged Q8_0 GEMM with indirect exact overflow recording.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let ks = p.k >> 5u;
  if (ks == 0u) {
    return;
  }
  if (lid == 0u) {
    atomicStore(&a_ovf, 0u);
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let n0 = wg.x * 64u;
  let k4 = p.k >> 2u;
  let k8 = p.k >> 3u;
  let ar = lid >> 1u;
  let ak = lid & 1u;
  let r = m0 + ar;
  let a_off = r * k4 + ak;
  let w_off = (n0 + ar) * k8;
  let s_off = (n0 + ar) * ks;
  var acc: Acc;
  var sp_raw = 0u;
  var max_bits = 0u;
  for (var blk = 0u; blk < ks; blk++) {
    let s_idx = s_off + blk;
    if ((s_idx & 1u) == 0u || blk == 0u) {
      sp_raw = scales_u32[s_idx >> 1u];
    }
    let sv = scale_from_pair(sp_raw, s_idx);
    for (var sub = 0u; sub < 4u; sub++) {
      let nk = blk * 8u + sub * 2u;
      var av = vec4<f32>(0.0);
      if (r < p.m) {
        av = a4[a_off + nk];
      }
      max_bits = max_abs_bits(av, max_bits);
      at[ar * 2u + ak] = vec4<f16>(av);
      let wb = w2[w_off + blk * 4u + sub];
      let word = select(wb.x, wb.y, ak != 0u);
      wt[ak * 64u + ar] = vec4<f16>(dequant_i8x4(word, sv));
      workgroupBarrier();
      acc = mac_k8(tx, ty, acc);
      workgroupBarrier();
    }
  }
  if (mark_ovf(wg, nwg, lid, max_bits)) {
    return;
  }
  store_tile(m0, n0 + tx * 4u, ty, acc);
}
