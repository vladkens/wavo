// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared dense/scalar weight helpers (`scale`, `src_stride`, `lane`) for F32/F16/Q8_0 and block32.

fn scale(block: u32) -> f32 {
  let s = unpack2x16float(scales[block / 2u]);
  return select(s.x, s.y, (block & 1u) == 1u);
}

fn src_stride() -> u32 {
  return select(p.k, p.src_k, p.src_k != 0u);
}

fn lane(v: vec4<f32>, x: u32) -> f32 {
  switch x & 3u {
    case 0u: { return v.x; }
    case 1u: { return v.y; }
    case 2u: { return v.z; }
    default: { return v.w; }
  }
}
