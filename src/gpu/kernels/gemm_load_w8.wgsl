// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared 4- and 8-weight loaders through `w2` (vec2<u32>) for batched `gemv_b8*` kernels.

// Loads 4 weights of row `row` at vec4 index `j` (element offset `4*j`) for F32/F16 via `w2`.
fn load_w4(row: u32, j: u32) -> vec4<f32> {
  let nq = p.k / 4u;
  let idx = row * nq + j;
  switch WTYPE {
    case 0u: {
      let a = w2[2u * idx];
      let b = w2[2u * idx + 1u];
      return bitcast<vec4<f32>>(vec4(a.x, a.y, b.x, b.y));
    }
    default: {
      let h = w2[idx];
      return vec4(unpack2x16float(h.x), unpack2x16float(h.y));
    }
  }
}

struct W8 {
  a: vec4<f32>,
  b: vec4<f32>,
}

fn w2_word(i: u32) -> u32 {
  let v = w2[i >> 1u];
  return select(v.x, v.y, (i & 1u) != 0u);
}

// The eight nibbles of one word in weight order: the low four weights, then the high four.
fn nibbles8(raw: u32) -> W8 {
  let v = vec4<u32>(raw);
  return W8(
    vec4<f32>((v >> vec4(0u, 4u, 8u, 12u)) & vec4(15u)),
    vec4<f32>((v >> vec4(16u, 20u, 24u, 28u)) & vec4(15u)),
  );
}

// The two 20-bit groups that hold the eight 5-bit codes at x (a multiple of 8). They start at bit
// (x % 32) / 4 · 20, at most 8 bits into a word, so one pair of words spans all 40 bits.
fn q5_groups8(x: u32) -> vec2<u32> {
  let q = (x >> 3u) & 3u;
  let i = (x >> 5u) * 6u + q;
  let s = q * 8u;
  let w0 = w2_word(i);
  let w1 = w2_word(i + 1u);
  let lo = (w0 >> s) | (select(0u, w1, s != 0u) << ((32u - s) & 31u));
  let hi = w1 >> s;
  return vec2(lo & 0xFFFFFu, ((lo >> 20u) | (hi << 12u)) & 0xFFFFFu);
}

// Loads 8 contiguous weights of `row` at 8-weight index `j` through `w2` (no `w` alias).
fn load_w8(row: u32, j: u32) -> W8 {
  let x = row * p.k + 8u * j;
  switch WTYPE {
    case 0u, 1u: {
      let aj = 2u * j;
      return W8(load_w4(row, aj), load_w4(row, aj + 1u));
    }
    case 3u: {
      let g = q5_groups8(x);
      let s = scale(x >> 5u);
      return W8((codes4(g.x) - 16.0) * s, (codes4(g.y) - 16.0) * s);
    }
    case 4u: {
      let c = nibbles8(w2_word(x >> 3u));
      let s = scale(x >> 5u);
      return W8((c.a - 8.0) * s, (c.b - 8.0) * s);
    }
    case 5u: {
      let c = nibbles8(w2_word(x >> 3u));
      let s = dm(x >> 5u);
      return W8(c.a * s.x + s.y, c.b * s.x + s.y);
    }
    case 6u: {
      let g = q5_groups8(x);
      let s = dm(x >> 5u);
      return W8(codes4(g.x) * s.x + s.y, codes4(g.y) * s.x + s.y);
    }
    case 7u: {
      let c = q4k_u8x8(w2_word(x >> 3u));
      let s = q4k_q5k_dm(x);
      return W8(vec4<f32>(unpack4xU8(c.x)) * s.x - s.y, vec4<f32>(unpack4xU8(c.y)) * s.x - s.y);
    }
    case 8u: {
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 48u;
      let qh = w2_word(base_w + 32u + (local >> 4u)) >> ((local & 8u) >> 1u);
      let c = q6k_u8x8(w2_word(base_w + (local >> 3u)), qh);
      let s = q6k_scale(x);
      return W8((vec4<f32>(unpack4xU8(c.x)) - 32.0) * s, (vec4<f32>(unpack4xU8(c.y)) - 32.0) * s);
    }
    case 9u: {
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 40u;
      let qh = w2_word(base_w + 32u + (local >> 5u)) >> ((local >> 2u) & 6u);
      let c = q5k_u8x8(w2_word(base_w + (local >> 3u)), qh);
      let s = q4k_q5k_dm(x);
      return W8(vec4<f32>(unpack4xU8(c.x)) * s.x - s.y, vec4<f32>(unpack4xU8(c.y)) * s.x - s.y);
    }
    default: {
      let wp = w2[x >> 3u];
      let s = scale(x >> 5u);
      return W8(vec4<f32>(unpack4xI8(wp.x)) * s, vec4<f32>(unpack4xI8(wp.y)) * s);
    }
  }
}
