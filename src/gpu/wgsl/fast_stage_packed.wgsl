// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Packed weight staging entry for gemm_fast.wgsl (references @binding(3) `w`).

fn stage_w_entry(n0: u32, k0: u32, lane: u32) {
  stage_w_tile(n0, k0, lane);
}
