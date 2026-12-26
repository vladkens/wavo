// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Unified packed weight dispatcher over `weights_block32.wgsl` and `weights_kquant.wgsl`.

// Four weights at `row`, `col` of a packed matrix: Q4 and Q5 through block32_at, the k-quants
// whole, since a k-quant block spans 256 weights and a row is never padded.
fn packed_at(row: u32, col: u32, src_k: u32) -> vec4<f32> {
  let x = row * p.k + col;
  switch WTYPE {
    case 7u: { return q4k_4(x); }
    case 8u: { return q6k_4(x); }
    case 9u: { return q5k_4(x); }
    default: { return block32_at(row, col, src_k); }
  }
}
