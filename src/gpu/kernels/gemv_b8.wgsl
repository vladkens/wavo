// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched 8-row unrolled GEMV (matches emit_gemv_b8(B8Kind::Plain)).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;
  let row1 = row0 + 1u;
  let valid0 = row0 < p.n;
  let valid1 = row1 < p.n;
  let r0w = min(row0, p.n - 1u);
  let r1w = min(row1, p.n - 1u);
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  let c_stride = p.n + p.dual;
  var s0_0 = 0.0; var s0_1 = 0.0; var s0_2 = 0.0; var s0_3 = 0.0; var s0_4 = 0.0; var s0_5 = 0.0; var s0_6 = 0.0; var s0_7 = 0.0;
  var s1_0 = 0.0; var s1_1 = 0.0; var s1_2 = 0.0; var s1_3 = 0.0; var s1_4 = 0.0; var s1_5 = 0.0; var s1_6 = 0.0; var s1_7 = 0.0;
  if (WTYPE >= 2u) {
    let nj = p.k / 8u;
    let r0_w2 = r0w * nj;
    let r1_w2 = r1w * nj;
    let l_row = lid >> 6u;
    let l_col = lid & 63u;
    let col_h = l_col >> 1u;
    let plane = (l_col & 1u) * hi_off;
    for (var base = 0u; base < nj; base += 32u) {
      let tile_q = 2u * base;
      let load_ok = (tile_q + l_col) < a_stride;
      for (var mr = 0u; mr < M_MAX; mr += 2u) {
        let rr = mr + l_row;
        if (rr < m && load_ok) {
          let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
          a_lds[plane + rr * 32u + col_h] = xv;
        }
      }
      workgroupBarrier();
      let j = base + lane;
      if (j < nj) {
        var w0a: vec4<f32>; var w0b: vec4<f32>;
        var w1a: vec4<f32>; var w1b: vec4<f32>;
        if (WTYPE == 2u) {
          let i0 = r0_w2 + j;
          let i1 = r1_w2 + j;
          let sc0 = scale(i0 >> 2u);
          let sc1 = scale(i1 >> 2u);
          let wp0 = w2[i0];
          let wp1 = w2[i1];
          w0a = vec4<f32>(unpack4xI8(wp0.x)) * sc0;
          w0b = vec4<f32>(unpack4xI8(wp0.y)) * sc0;
          w1a = vec4<f32>(unpack4xI8(wp1.x)) * sc1;
          w1b = vec4<f32>(unpack4xI8(wp1.y)) * sc1;
        } else {
          let ww0 = load_w8(r0w, j);
          let ww1 = load_w8(r1w, j);
          w0a = ww0.a; w0b = ww0.b;
          w1a = ww1.a; w1b = ww1.b;
        }
        let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
        s0_0 += dot(w0a, va0) + dot(w0b, vb0);
        s1_0 += dot(w1a, va0) + dot(w1b, vb0);
        if (M_MAX > 1u && m > 1u) {
          let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
          s0_1 += dot(w0a, va) + dot(w0b, vb);
          s1_1 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 2u && m > 2u) {
          let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
          s0_2 += dot(w0a, va) + dot(w0b, vb);
          s1_2 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 3u && m > 3u) {
          let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
          s0_3 += dot(w0a, va) + dot(w0b, vb);
          s1_3 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 4u && m > 4u) {
          let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
          s0_4 += dot(w0a, va) + dot(w0b, vb);
          s1_4 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 5u && m > 5u) {
          let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
          s0_5 += dot(w0a, va) + dot(w0b, vb);
          s1_5 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 6u && m > 6u) {
          let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
          s0_6 += dot(w0a, va) + dot(w0b, vb);
          s1_6 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 7u && m > 7u) {
          let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
          s0_7 += dot(w0a, va) + dot(w0b, vb);
          s1_7 += dot(w1a, va) + dot(w1b, vb);
        }
      }
      if (base + 32u < nj) { workgroupBarrier(); }
    }
  } else {
    let nq = p.k / 4u;
    for (var j = lane; j < nq; j += 32u) {
      let w0 = load_w4(r0w, j);
      let w1 = load_w4(r1w, j);
      let a0 = a4[r0 * a_stride + j];
      s0_0 += dot(w0, a0); s1_0 += dot(w1, a0);
      if (M_MAX > 1u && m > 1u) { let av = a4[(r0 + 1u) * a_stride + j]; s0_1 += dot(w0, av); s1_1 += dot(w1, av); }
      if (M_MAX > 2u && m > 2u) { let av = a4[(r0 + 2u) * a_stride + j]; s0_2 += dot(w0, av); s1_2 += dot(w1, av); }
      if (M_MAX > 3u && m > 3u) { let av = a4[(r0 + 3u) * a_stride + j]; s0_3 += dot(w0, av); s1_3 += dot(w1, av); }
      if (M_MAX > 4u && m > 4u) { let av = a4[(r0 + 4u) * a_stride + j]; s0_4 += dot(w0, av); s1_4 += dot(w1, av); }
      if (M_MAX > 5u && m > 5u) { let av = a4[(r0 + 5u) * a_stride + j]; s0_5 += dot(w0, av); s1_5 += dot(w1, av); }
      if (M_MAX > 6u && m > 6u) { let av = a4[(r0 + 6u) * a_stride + j]; s0_6 += dot(w0, av); s1_6 += dot(w1, av); }
      if (M_MAX > 7u && m > 7u) { let av = a4[(r0 + 7u) * a_stride + j]; s0_7 += dot(w0, av); s1_7 += dot(w1, av); }
    }
  }
  let bv0 = bias[r0w];
  let bv1 = bias[r1w];
  let t0 = group_sum(s0_0, lid); let t1 = group_sum(s1_0, lid);
  if (lane == 0u) {
    if (valid0) { store_one(r0 * c_stride + row0, t0 + bv0); }
    if (valid1) { store_one(r0 * c_stride + row1, t1 + bv1); }
  }
  if (M_MAX > 1u && m > 1u) {
    let t0 = group_sum(s0_1, lid); let t1 = group_sum(s1_1, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 1u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 1u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 2u && m > 2u) {
    let t0 = group_sum(s0_2, lid); let t1 = group_sum(s1_2, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 2u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 2u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 3u && m > 3u) {
    let t0 = group_sum(s0_3, lid); let t1 = group_sum(s1_3, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 3u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 3u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 4u && m > 4u) {
    let t0 = group_sum(s0_4, lid); let t1 = group_sum(s1_4, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 4u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 4u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 5u && m > 5u) {
    let t0 = group_sum(s0_5, lid); let t1 = group_sum(s1_5, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 5u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 5u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 6u && m > 6u) {
    let t0 = group_sum(s0_6, lid); let t1 = group_sum(s1_6, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 6u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 6u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 7u && m > 7u) {
    let t0 = group_sum(s0_7, lid); let t1 = group_sum(s1_7, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 7u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 7u) * c_stride + row1, t1 + bv1); }
    }
  }
}
