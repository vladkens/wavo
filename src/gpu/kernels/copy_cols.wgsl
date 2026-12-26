// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Copies `p.cols` floats per row from `cc_src` (stride `p.src_stride`) into `cc_dst`
// (stride `p.dst_stride`, column offset `p.dst_off`) for `p.rows` rows.

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x;
  let row = id.y;
  if (col >= p.cols || row >= p.rows) {
    return;
  }
  cc_dst[row * p.dst_stride + p.dst_off + col] = cc_src[row * p.src_stride + col];
}
