// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer sigmoid gate: o[r][c] = x[r * sx + ox + c] * sigmoid(g[r * sg + og + c]).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c >= p.cols) {
    return;
  }
  let r = wg.y;
  gt_o[r * p.so + c] = gt_x[r * p.sx + p.ox + c] * sigmoid(gt_g[r * p.sg + p.og + c]);
}
