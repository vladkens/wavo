// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// K-quant GEMV for k % 256 == 0 and cols % 32 == 0: 8 groups of 32 lanes, 4 rows per group
// (32 rows per workgroup), 16 weights per lane. Hoists `a`, `sum_a`, and column-derived scale
// and high-bit offsets across all 4 rows, looping `ri = 0..4` to keep VGPR pressure low.

struct KCol {
  bl: u32,
  ql_off: u32,
  qh_off: u32,
  qh_sh: u32,
  g_off: u32,
  g_sh: u32,
  s_off: u32,
  s_sh: u32,
}

fn k_col(col: u32) -> KCol {
  let local = col & 255u;
  let g = (local >> 4u) + 2u;
  let sub = local >> 5u;
  return KCol(
    col >> 8u,
    local >> 3u,
    32u + select(sub, local >> 4u, WTYPE == 8u),
    (local >> 2u) & 4u,
    g >> 2u,
    (g & 3u) * 8u,
    sub >> 2u,
    (sub & 3u) * 8u,
  );
}

fn dot_k16(row: u32, bpr: u32, kc: KCol,
           a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>, sum_a: f32) -> f32 {
  let block = row * bpr + kc.bl;
  let sb = block * 5u;
  switch WTYPE {
    case 7u: {
      let q = block * 32u + kc.ql_off;
      let s = q4k_q5k_dm_at(sb, kc.s_off, kc.s_sh);
      return dot_k16_codes(q4k_u8x16(w[q], w[q + 1u]), a0, a1, a2, a3) * s.x - sum_a * s.y;
    }
    case 8u: {
      let bw = block * 48u;
      let q = bw + kc.ql_off;
      let d_sc = q6k_scale_at(sb, kc.g_off, kc.g_sh);
      let d = dot_k16_codes(q6k_u8x16(w[q], w[q + 1u], w[bw + kc.qh_off]), a0, a1, a2, a3);
      return (d - 32.0 * sum_a) * d_sc;
    }
    default: {
      let bw = block * 40u;
      let q = bw + kc.ql_off;
      let qh = w[bw + kc.qh_off] >> kc.qh_sh;
      let s = q4k_q5k_dm_at(sb, kc.s_off, kc.s_sh);
      return dot_k16_codes(q5k_u8x16(w[q], w[q + 1u], qh), a0, a1, a2, a3) * s.x - sum_a * s.y;
    }
  }
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid & 31u;
  let row0 = (wg.x * 8u + (lid >> 5u)) * 4u;
  let nj = p.k >> 4u;
  let bpr = p.k >> 8u;
  var acc0 = 0.0;
  var acc1 = 0.0;
  var acc2 = 0.0;
  var acc3 = 0.0;
  for (var j = lane; j < nj; j += 32u) {
    let a0 = a4[4u * j];
    let a1 = a4[4u * j + 1u];
    let a2 = a4[4u * j + 2u];
    let a3 = a4[4u * j + 3u];
    let sa = (a0 + a1) + (a2 + a3);
    let sum_a = sa.x + sa.y + sa.z + sa.w;
    let kc = k_col(j << 4u);
    var r0 = row0;
    for (var ri = 0u; ri < 4u; ri++) {
      let v = dot_k16(r0, bpr, kc, a0, a1, a2, a3, sum_a);
      if (ri == 0u) {
        acc0 += v;
      } else if (ri == 1u) {
        acc1 += v;
      } else if (ri == 2u) {
        acc2 += v;
      } else {
        acc3 += v;
      }
      r0 += 1u;
    }
  }
  let t0 = group_sum(acc0, lid);
  let t1 = group_sum(acc1, lid);
  let t2 = group_sum(acc2, lid);
  let t3 = group_sum(acc3, lid);
  if (lane == 0u) {
    store_one(p.offset + row0, t0 + bias[row0]);
    store_one(p.offset + row0 + 1u, t1 + bias[row0 + 1u]);
    store_one(p.offset + row0 + 2u, t2 + bias[row0 + 2u]);
    store_one(p.offset + row0 + 3u, t3 + bias[row0 + 3u]);
  }
}
