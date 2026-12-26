// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Indirect exact F32 fallback for compact Q8_0 GEMM.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (!claim_wg(wg, nwg, lid)) {
    return;
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let m0 = wg.y * 64u;
  let col0 = wg.x * 64u + tx * 4u;
  let k4 = p.k >> 2u;
  for (var ri = 0u; ri < 8u; ri++) {
    let row = m0 + ty + ri * 8u;
    if (row >= p.m) {
      continue;
    }
    let row_off = row * (p.n + p.dual);
    let a_off = row * k4;
    for (var ci = 0u; ci < 4u; ci++) {
      let col = col0 + ci;
      if (col < p.n) {
        var sum = 0.0;
        for (var q = 0u; q < k4; q++) {
          sum += dot(half4(a4[a_off + q]), half4(q8_dequant_at(col, q)));
        }
        epilogue(row_off, col, sum);
      }
    }
  }
}
