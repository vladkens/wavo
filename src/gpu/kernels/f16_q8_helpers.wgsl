// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Q8_0 dequantization helper for gemm_f16*.wgsl (expects `w2` and `scales_u32`).

fn q8_scale(s_idx: u32) -> f32 {
  return scale_from_pair(scales_u32[s_idx >> 1u], s_idx);
}

fn q8_dequant_at(col: u32, q: u32) -> vec4<f32> {
  let wb = w2[col * (p.k >> 3u) + (q >> 1u)];
  let word = select(wb.x, wb.y, (q & 1u) != 0u);
  let s_idx = col * (p.k >> 5u) + (q >> 3u);
  return dequant_i8x4(word, q8_scale(s_idx));
}
