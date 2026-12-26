// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Stage 2 of two-stage parallel argmax: reduces the 64 (max_value_bits, lowest_index) pairs into
// am_out[p.out_idx].

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  am_v[lid] = bitcast<f32>(amm_part[2u * lid]);
  am_i[lid] = amm_part[2u * lid + 1u];
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    argmax_step(lid, h);
    workgroupBarrier();
  }
  if (lid == 0u) {
    am_out[p.out_idx] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}
