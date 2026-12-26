// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// 32-weight block quantized decoders: Q5_0, Q4_0, Q4_1, and Q5_1.

fn q5_word(x: u32) -> u32 {
  let block = x / 32u;
  let group = (x % 32u) / 4u;
  let bit = group * 20u;
  let byte = block * 24u + (bit >> 3u);
  let i = byte >> 2u;
  let s = (byte & 3u) * 8u;
  var word = w[i];
  if (s != 0u) {
    word = (word >> s) | (w[i + 1u] << (32u - s));
  }
  return word >> (bit & 7u);
}

fn codes4(g: u32) -> vec4<f32> {
  return vec4(f32(g & 31u), f32((g >> 5u) & 31u), f32((g >> 10u) & 31u), f32((g >> 15u) & 31u));
}

fn q5_codes4(x: u32) -> vec4<f32> {
  return codes4(q5_word(x));
}

fn q5_4(x: u32) -> vec4<f32> {
  return (q5_codes4(x) - 16.0) * scale(x / 32u);
}

fn nibbles4(bits: u32) -> vec4<f32> {
  return vec4(f32(bits & 15u), f32((bits >> 4u) & 15u), f32((bits >> 8u) & 15u), f32((bits >> 12u) & 15u));
}

fn q4_codes4(x: u32) -> vec4<f32> {
  let block = x / 32u;
  let local = x % 32u;
  let word = w[block * 4u + local / 8u];
  return nibbles4((word >> ((local % 8u) * 4u)) & 0xFFFFu);
}

fn q4_4(x: u32) -> vec4<f32> {
  return (q4_codes4(x) - 8.0) * scale(x / 32u);
}

fn dm(block: u32) -> vec2<f32> {
  return unpack2x16float(scales[block]);
}

fn q41_4(x: u32) -> vec4<f32> {
  let s = dm(x / 32u);
  return q4_codes4(x) * s.x + s.y;
}

fn q51_4(x: u32) -> vec4<f32> {
  let s = dm(x / 32u);
  return q5_codes4(x) * s.x + s.y;
}

// Four weights of a 32-wide block of Q5_0, Q4_0, Q4_1 or Q5_1.
fn block32_4(x: u32) -> vec4<f32> {
  switch WTYPE {
    case 3u: { return q5_4(x); }
    case 4u: { return q4_4(x); }
    case 5u: { return q41_4(x); }
    default: { return q51_4(x); }
  }
}

// Four weights at `row`, `col` of a Q4 or Q5 matrix. A stored row shorter than `k` passes its
// width as `src_k`: the row's blocks use it as their stride, and columns from there on are zero.
// `src_k` is explicit because a caller that already applied the stride (embed) passes 0.
fn block32_at(row: u32, col: u32, src_k: u32) -> vec4<f32> {
  if (src_k == 0u) {
    return block32_4(row * p.k + col);
  }
  let e = row * src_k + col;
  return vec4<f32>(
    select(0.0, lane(block32_4(e & ~3u), e), col < src_k),
    select(0.0, lane(block32_4((e + 1u) & ~3u), e + 1u), col + 1u < src_k),
    select(0.0, lane(block32_4((e + 2u) & ~3u), e + 2u), col + 2u < src_k),
    select(0.0, lane(block32_4((e + 3u) & ~3u), e + 3u), col + 3u < src_k),
  );
}
