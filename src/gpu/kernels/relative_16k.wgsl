// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Compact relative-position attention for GPUs with shader-f16 and small workgroup memory
// (< 25 KiB, e.g. PowerVR BXM-8-256: 16 KiB shared, 128-lane wavefronts). Uses 2 KiB of LDS
// (`rr` 1 KiB + `fx` 512 B + `fp` 512 B): 16 queries x 16 keys per 8x16 workgroup, reading Q/K
// directly from L1 and staging relative-position rows and V quarters in `f16vec4`, while
// accumulating scores, online softmax, and outputs in `f32`. Supports `head_dim <= 128` divisible
// by 4.

var<workgroup> rr: array<vec4<f16>, 128>;
var<workgroup> fx: array<f32, 128>;
var<workgroup> fp: array<f16, 256>;

fn fx_reduce(row: u32, col: u32, v: f32, init: f32, is_max: bool) -> f32 {
  fx[row * 8u + col] = v;
  workgroupBarrier();
  var acc = init;
  for (var i = 0u; i < 8u; i++) {
    let cur = fx[row * 8u + i];
    acc = select(acc + cur, max(acc, cur), is_max);
  }
  return acc;
}

@compute @workgroup_size(8, 16)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) l: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (p.t == 0u) {
    return;
  }
  let h4 = p.head_dim >> 2u;
  let ch4 = p.ch >> 2u;
  let s4 = p.stride >> 2u;
  let q0 = wg.x * 16u;
  let head4 = wg.y * h4;
  let qi = q0 + l.y;
  let qi_ok = min(qi, p.t - 1u);
  let q_base = qi_ok * s4 + head4;
  let qv_base = q_base + 3u * ch4;
  let p_limit = 2u * p.t + 15u;
  var m = -3.0e38;
  var sum = 0.0;
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var o2 = vec4<f32>(0.0);
  var o3 = vec4<f32>(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 16u) {
    let base = i32(j0 + p.t) - i32(q0);
    let k0 = min(j0 + 2u * l.x, p.t - 1u);
    let k1 = min(j0 + 2u * l.x + 1u, p.t - 1u);
    let k0_base = k0 * s4 + ch4 + head4;
    let k1_base = k1 * s4 + ch4 + head4;
    let p0_i = (2u * l.x + 15u - l.y) * 4u;
    var a0 = 0.0;
    var a1 = 0.0;
    var b0 = 0.0;
    var b1 = 0.0;
    for (var c0 = 0u; c0 < h4; c0 += 4u) {
      let pr = lid >> 2u;
      let pc = lid & 3u;
      let rr_i = base + i32(pr);
      let c = c0 + pc;
      var pv = vec4<f32>(0.0);
      if (rr_i >= 0 && u32(rr_i) < p_limit && c < h4) {
        pv = rl_pos[u32(rr_i) * ch4 + head4 + c];
      }
      rr[lid] = vec4<f16>(pv);
      workgroupBarrier();
      if (c0 + 4u <= h4) {
        let qu0 = rl_qk[q_base + c0];
        let qu1 = rl_qk[q_base + c0 + 1u];
        let qu2 = rl_qk[q_base + c0 + 2u];
        let qu3 = rl_qk[q_base + c0 + 3u];
        let qv0 = rl_qk[qv_base + c0];
        let qv1 = rl_qk[qv_base + c0 + 1u];
        let qv2 = rl_qk[qv_base + c0 + 2u];
        let qv3 = rl_qk[qv_base + c0 + 3u];
        a0 += dot(qu0, rl_qk[k0_base + c0])
          + dot(qu1, rl_qk[k0_base + c0 + 1u])
          + dot(qu2, rl_qk[k0_base + c0 + 2u])
          + dot(qu3, rl_qk[k0_base + c0 + 3u]);
        a1 += dot(qu0, rl_qk[k1_base + c0])
          + dot(qu1, rl_qk[k1_base + c0 + 1u])
          + dot(qu2, rl_qk[k1_base + c0 + 2u])
          + dot(qu3, rl_qk[k1_base + c0 + 3u]);
        b0 += dot(qv0, vec4<f32>(rr[p0_i]))
          + dot(qv1, vec4<f32>(rr[p0_i + 1u]))
          + dot(qv2, vec4<f32>(rr[p0_i + 2u]))
          + dot(qv3, vec4<f32>(rr[p0_i + 3u]));
        b1 += dot(qv0, vec4<f32>(rr[p0_i + 4u]))
          + dot(qv1, vec4<f32>(rr[p0_i + 5u]))
          + dot(qv2, vec4<f32>(rr[p0_i + 6u]))
          + dot(qv3, vec4<f32>(rr[p0_i + 7u]));
      } else {
        for (var ci = 0u; ci < 4u; ci++) {
          let cc = c0 + ci;
          if (cc < h4) {
            let qu = rl_qk[q_base + cc];
            let qv = rl_qk[qv_base + cc];
            a0 += dot(qu, rl_qk[k0_base + cc]);
            a1 += dot(qu, rl_qk[k1_base + cc]);
            b0 += dot(qv, vec4<f32>(rr[p0_i + ci]));
            b1 += dot(qv, vec4<f32>(rr[p0_i + 4u + ci]));
          }
        }
      }
      workgroupBarrier();
    }
    let x0 = select(-3.0e38, (a0 + b0) * p.scale, qi < p.t && j0 + 2u * l.x < p.t);
    let x1 = select(-3.0e38, (a1 + b1) * p.scale, qi < p.t && j0 + 2u * l.x + 1u < p.t);
    let top = fx_reduce(l.y, l.x, max(x0, x1), m, true);
    let alpha = exp(m - top);
    m = top;
    let e0 = exp(x0 - top);
    let e1 = exp(x1 - top);
    sum = sum * alpha + e0 + e1;
    o0 *= alpha;
    o1 *= alpha;
    o2 *= alpha;
    o3 *= alpha;
    fp[l.y * 16u + 2u * l.x] = f16(e0);
    fp[l.y * 16u + 2u * l.x + 1u] = f16(e1);
    let vr = lid >> 3u;
    let vc = lid & 7u;
    let vr_ok = j0 + vr < p.t;
    let v_row = (j0 + vr) * s4 + 2u * ch4 + head4 + vc;
    let qtrs = (h4 + 7u) >> 3u;
    for (var qtr = 0u; qtr < qtrs; qtr++) {
      var vv = vec4<f32>(0.0);
      if (vr_ok && qtr * 8u + vc < h4) {
        vv = rl_qk[v_row + qtr * 8u];
      }
      rr[lid] = vec4<f16>(vv);
      workgroupBarrier();
      var acc = vec4<f32>(0.0);
      for (var jj = 0u; jj < 16u; jj++) {
        acc = fma(vec4<f32>(f32(fp[l.y * 16u + jj])), vec4<f32>(rr[jj * 8u + l.x]), acc);
      }
      switch qtr {
        case 0u: { o0 += acc; }
        case 1u: { o1 += acc; }
        case 2u: { o2 += acc; }
        default: { o3 += acc; }
      }
      workgroupBarrier();
    }
  }
  let tot = fx_reduce(l.y, l.x, sum, 0.0, false);
  if (qi < p.t) {
    let base_o = qi * ch4 + head4;
    if (l.x < h4) {
      rl_o[base_o + l.x] = o0 / tot;
    }
    if (l.x + 8u < h4) {
      rl_o[base_o + 8u + l.x] = o1 / tot;
    }
    if (l.x + 16u < h4) {
      rl_o[base_o + 16u + l.x] = o2 / tot;
    }
    if (l.x + 24u < h4) {
      rl_o[base_o + 24u + l.x] = o3 / tot;
    }
  }
}
