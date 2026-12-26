// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared F16 GEMM helpers (bindings are emitted by `interface!`).

fn scale_from_pair(sp_raw: u32, s_idx: u32) -> f32 {
  let sp = unpack2x16float(sp_raw);
  return select(sp.x, sp.y, (s_idx & 1u) != 0u);
}

fn dequant_i8x4(word: u32, s: f32) -> vec4<f32> {
  return vec4<f32>(unpack4xI8(word)) * s;
}

fn store_row_strided(m: u32, col0: u32, step: u32, acc: vec4<f32>) {
  if (m < p.m) {
    let row_offset = m * (p.n + p.dual);
    epilogue(row_offset, col0, acc.x);
    epilogue(row_offset, col0 + step, acc.y);
    epilogue(row_offset, col0 + 2u * step, acc.z);
    epilogue(row_offset, col0 + 3u * step, acc.w);
  }
}
