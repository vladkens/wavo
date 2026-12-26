// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable F16-staged F32 GEMM on non-cooperative GPUs with shader-f16.

fn exact_row_f32(row: u32, n0: u32, tx: u32) -> vec4<f32> {
  if (row >= p.m) {
    return vec4<f32>(0.0);
  }
  let k4 = p.k >> 2u;
  let a_off = row * k4;
  var out = vec4<f32>(0.0);
  for (var ci = 0u; ci < 4u; ci++) {
    let col = n0 + tx + ci * 16u;
    if (col < p.n) {
      let w_off = col * k4;
      var sum = 0.0;
      for (var q = 0u; q < k4; q++) {
        sum += dot(half4(a4[a_off + q]), half4(wf32[w_off + q]));
      }
      out[ci] = sum;
    }
  }
  return out;
}

fn exact_acc_f32(m0: u32, n0: u32, tx: u32, ty: u32) -> Acc {
  var acc: Acc;
  acc.c0 = exact_row_f32(m0 + ty, n0, tx);
  acc.c1 = exact_row_f32(m0 + ty + 16u, n0, tx);
  if (ROWS == 64u) {
    acc.c2 = exact_row_f32(m0 + ty + 32u, n0, tx);
    acc.c3 = exact_row_f32(m0 + ty + 48u, n0, tx);
  }
  return acc;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let total_steps = p.k >> 5u;
  if (total_steps == 0u) {
    return;
  }
  let origin = tile_origin(wg);
  let n0 = origin.x;
  let m0 = origin.y;
  let tx = lid % 16u;
  let ty = lid / 16u;
  let ar = lid / 8u;
  let ak = lid % 8u;
  let r = m0 + ar;
  let a_row0 = r * (p.k >> 2u) + ak;
  let a_row1 = (r + 32u) * (p.k >> 2u) + ak;
  let col = lid / 4u;
  let kw = lid % 4u;
  let w_base = (n0 + col) * (p.k >> 2u) + (kw << 1u);
  let at_row = ty << 3u;
  stage_a(0u, ar, ak, load_a(r, a_row0, a_row1, 0u));
  stage_w(0u, kw, col, vec4<f16>(wf32[w_base]), vec4<f16>(wf32[w_base + 1u]));
  workgroupBarrier();
  var acc: Acc;
  let last_step = total_steps - 1u;
  for (var k_step = 0u; k_step < last_step; k_step++) {
    let cur = (k_step & 1u) << 9u;
    let nxt = cur ^ 512u;
    let a_off = (k_step + 1u) << 3u;
    let nav = load_a(r, a_row0, a_row1, a_off);
    let nw0 = wf32[w_base + a_off];
    let nw1 = wf32[w_base + a_off + 1u];
    acc = fma_tile(cur, at_row, tx, acc);
    stage_a(nxt, ar, ak, nav);
    stage_w(nxt, kw, col, vec4<f16>(nw0), vec4<f16>(nw1));
    workgroupBarrier();
  }
  acc = fma_tile((last_step & 1u) << 9u, at_row, tx, acc);
  if (acc_non_finite(acc)) {
    acc = exact_acc_f32(m0, n0, tx, ty);
  }
  store_tile(m0, n0, tx, ty, acc);
}
