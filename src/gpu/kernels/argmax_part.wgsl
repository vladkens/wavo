// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Stage 1 of two-stage parallel argmax for large vocabularies (n > 4096): 64 workgroups read x
// once in parallel and emit (max_value_bits, lowest_index) pairs for argmax_merge.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(p.offset, wg.x * 256u + lid, 64u * 256u, lid);
  if (lid == 0u) {
    am_out[2u * wg.x] = bitcast<u32>(am_v[0]);
    am_out[2u * wg.x + 1u] = am_i[0];
  }
}
