// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// One workgroup per row: argmax over am_x[row * p.stride .. + p.t] into am_out[row] as u32 bits,
// with lowest-index tie-breaking. Grid: (rows, 1, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(wg.x * p.stride, lid, 256u, lid);
  if (lid == 0u) {
    am_out[wg.x] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}
