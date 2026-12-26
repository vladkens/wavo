// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Copies `p.count` 32-bit elements from `cp_src[p.src_off..]` to `cp_dst[p.dst_off..]`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.count) {
    cp_dst[p.dst_off + i] = cp_src[p.src_off + i];
  }
}
