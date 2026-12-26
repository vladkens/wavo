// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Compact 16 KiB LDS F16-staged F32 GEMM with indirect exact overflow recording.

@group(0) @binding(3) var<storage, read> wf32: array<vec4<f32>>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let steps = p.k >> 3u;
  if (steps == 0u) {
    let _unused = scales_u32[0];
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
  let ar = lid >> 1u;
  let ak = lid & 1u;
  let r = m0 + ar;
  let a_off = r * k4 + ak;
  let w_off = (n0 + ar) * k4 + ak;
  var acc: Acc;
  var max_bits = 0u;
  for (var st = 0u; st < steps; st++) {
    let nk = st * 2u;
    var av = vec4<f32>(0.0);
    if (r < p.m) {
      av = a4[a_off + nk];
    }
    max_bits = max_abs_bits(av, max_bits);
    at[ar * 2u + ak] = vec4<f16>(av);
    wt[ak * 64u + ar] = vec4<f16>(wf32[w_off + nk]);
    workgroupBarrier();
    acc = mac_k8(tx, ty, acc);
    workgroupBarrier();
  }
  if (mark_ovf(wg, nwg, lid, max_bits)) {
    return;
  }
  store_tile(m0, n0 + tx * 4u, ty, acc);
}
