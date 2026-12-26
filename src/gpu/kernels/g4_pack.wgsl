// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 F16 KV row packer: packs F32 rows as F16 pairs into dst starting at row dst_row.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.pairs) {
    let row = wg.y;
    let s = row * p.src_stride + i * 2u;
    g4_dst[(p.dst_row + row) * p.pairs + i] = pack2x16float(vec2<f32>(g4_src[s], g4_src[s + 1u]));
  }
}
