// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched 8-row unrolled RMSNorm+SwiGLU GEMV (matches emit_gemv_b8(B8Kind::RmsSwiGlu)).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let pair = (wg.y * 65535u + wg.x) * 4u + grp;
  let valid = pair < p.n;
  let pw = min(pair, p.n - 1u);
  let up_row = 2u * pw;
  let gate_row = up_row + 1u;
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;
  var u0 = 0.0; var u1 = 0.0; var u2 = 0.0; var u3 = 0.0; var u4 = 0.0; var u5 = 0.0; var u6 = 0.0; var u7 = 0.0;
  var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0; var g4 = 0.0; var g5 = 0.0; var g6 = 0.0; var g7 = 0.0;
  let nj = p.k / 8u;
  let up_w2 = up_row * nj;
  let gate_w2 = gate_row * nj;
  let l_row = lid >> 6u;
  let l_col = lid & 63u;
  let col_h = l_col >> 1u;
  let plane = (l_col & 1u) * hi_off;
  for (var base = 0u; base < nj; base += 32u) {
    let tile_q = 2u * base;
    let load_ok = (tile_q + l_col) < a_stride;
    var nw = vec4<f32>(0.0);
    if (load_ok) { nw = norm_w4[tile_q + l_col]; }
    if (l_row < m && load_ok) {
      let rr = l_row;
      let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
      q0 += dot(xv, xv);
      a_lds[plane + rr * 32u + col_h] = xv * nw;
    }
    if (M_MAX > 2u && (2u + l_row) < m && load_ok) {
      let rr = 2u + l_row;
      let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
      q1 += dot(xv, xv);
      a_lds[plane + rr * 32u + col_h] = xv * nw;
    }
    if (M_MAX > 4u && (4u + l_row) < m && load_ok) {
      let rr = 4u + l_row;
      let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
      q2 += dot(xv, xv);
      a_lds[plane + rr * 32u + col_h] = xv * nw;
    }
    if (M_MAX > 6u && (6u + l_row) < m && load_ok) {
      let rr = 6u + l_row;
      let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
      q3 += dot(xv, xv);
      a_lds[plane + rr * 32u + col_h] = xv * nw;
    }
    workgroupBarrier();
    let j = base + lane;
    if (j < nj) {
      var wua: vec4<f32>; var wub: vec4<f32>;
      var wga: vec4<f32>; var wgb: vec4<f32>;
      if (WTYPE == 2u) {
        let i0 = up_w2 + j;
        let i1 = gate_w2 + j;
        let sc0 = scale(i0 >> 2u);
        let sc1 = scale(i1 >> 2u);
        let wp0 = w2[i0];
        let wp1 = w2[i1];
        wua = vec4<f32>(unpack4xI8(wp0.x)) * sc0;
        wub = vec4<f32>(unpack4xI8(wp0.y)) * sc0;
        wga = vec4<f32>(unpack4xI8(wp1.x)) * sc1;
        wgb = vec4<f32>(unpack4xI8(wp1.y)) * sc1;
      } else {
        let ww0 = load_w8(up_row, j);
        let ww1 = load_w8(gate_row, j);
        wua = ww0.a; wub = ww0.b;
        wga = ww1.a; wgb = ww1.b;
      }
      let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
      u0 += dot(wua, va0) + dot(wub, vb0);
      g0 += dot(wga, va0) + dot(wgb, vb0);
      if (M_MAX > 1u && m > 1u) {
        let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
        u1 += dot(wua, va) + dot(wub, vb);
        g1 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 2u && m > 2u) {
        let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
        u2 += dot(wua, va) + dot(wub, vb);
        g2 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 3u && m > 3u) {
        let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
        u3 += dot(wua, va) + dot(wub, vb);
        g3 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 4u && m > 4u) {
        let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
        u4 += dot(wua, va) + dot(wub, vb);
        g4 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 5u && m > 5u) {
        let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
        u5 += dot(wua, va) + dot(wub, vb);
        g5 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 6u && m > 6u) {
        let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
        u6 += dot(wua, va) + dot(wub, vb);
        g6 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 7u && m > 7u) {
        let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
        u7 += dot(wua, va) + dot(wub, vb);
        g7 += dot(wga, va) + dot(wgb, vb);
      }
    }
    if (base + 32u < nj) { workgroupBarrier(); }
  }
  let gq0 = group_sum(q0, lid);
  if (lane == 0u) { q_red[grp] = gq0; }
  if (M_MAX > 2u) {
    let gq1 = group_sum(q1, lid);
    if (lane == 0u) { q_red[1u * 4u + grp] = gq1; }
  }
  if (M_MAX > 4u) {
    let gq2 = group_sum(q2, lid);
    if (lane == 0u) { q_red[2u * 4u + grp] = gq2; }
  }
  if (M_MAX > 6u) {
    let gq3 = group_sum(q3, lid);
    if (lane == 0u) { q_red[3u * 4u + grp] = gq3; }
  }
  workgroupBarrier();
  let inv_k = 1.0 / f32(p.k);
  if (lid < M_MAX) {
    let ss = q_red[lid * 2u] + q_red[lid * 2u + 1u];
    q_red[16u + lid] = inverseSqrt(ss * inv_k + p.alpha);
  }
  workgroupBarrier();
  let iv = q_red[16u];
  let t = group_sum(u0, lid) * iv; let v = group_sum(g0, lid) * iv;
  if (lane == 0u && valid) { c[r0 * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  if (M_MAX > 1u && m > 1u) {
    let iv = q_red[17u];
    let t = group_sum(u1, lid) * iv; let v = group_sum(g1, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 1u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 2u && m > 2u) {
    let iv = q_red[18u];
    let t = group_sum(u2, lid) * iv; let v = group_sum(g2, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 2u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 3u && m > 3u) {
    let iv = q_red[19u];
    let t = group_sum(u3, lid) * iv; let v = group_sum(g3, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 3u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 4u && m > 4u) {
    let iv = q_red[20u];
    let t = group_sum(u4, lid) * iv; let v = group_sum(g4, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 4u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 5u && m > 5u) {
    let iv = q_red[21u];
    let t = group_sum(u5, lid) * iv; let v = group_sum(g5, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 5u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 6u && m > 6u) {
    let iv = q_red[22u];
    let t = group_sum(u6, lid) * iv; let v = group_sum(g6, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 6u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 7u && m > 7u) {
    let iv = q_red[23u];
    let t = group_sum(u7, lid) * iv; let v = group_sum(g7, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 7u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
}
