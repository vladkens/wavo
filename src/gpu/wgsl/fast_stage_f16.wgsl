// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Native F16 weight staging entry for gemm_fast.wgsl (references @binding(3) `wf16`).

fn stage_w_entry(n0: u32, k0: u32, lane: u32) {
  stage_wf16_tile(n0, k0, lane);
}
