// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 batched F16 KV row packer: one row per lane at pos[row], lane caches dst_row rows apart.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.pairs) {
    let row = wg.y;
    let s = row * p.src_stride + i * 2u;
    let at = (row * p.dst_row + g4_pos[row]) * p.pairs + i;
    g4_dst[at] = pack2x16float(vec2<f32>(g4_src[s], g4_src[s + 1u]));
  }
}
