// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared workgroup claim helper for compact indirect exact F32 fallback kernels.

var<workgroup> hit: u32;

fn claim_wg(wg: vec3<u32>, nwg: vec3<u32>, lid: u32) -> bool {
  if (lid == 0u) {
    let idx = wg.y * nwg.x + wg.x;
    let mask = 1u << (idx & 31u);
    let prev = atomicAnd(&ovf_bits[idx >> 5u], ~mask);
    hit = select(0u, 1u, (prev & mask) != 0u);
  }
  workgroupBarrier();
  return hit != 0u;
}
