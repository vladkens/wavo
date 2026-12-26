// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// GQA-paired batched attention over per-32-element Q8_0 KV cache.

var<workgroup> q0v: array<vec4<f32>, 32>;
var<workgroup> q1v: array<vec4<f32>, 32>;
var<workgroup> vsc: array<vec2<u32>, 256>;
var<workgroup> rv0q: array<vec4<f32>, 256>;
var<workgroup> rv1q: array<vec4<f32>, 256>;

fn online_merge_exp2(m: f32, l: f32, mt: f32, lt: f32) -> vec3<f32> {
  let nm = max(m, mt);
  let a = select(0.0, exp2(m - nm), l > 0.0);
  let b = select(0.0, exp2(mt - nm), lt > 0.0);
  return vec3(nm, a, b);
}

fn load_q4(qb: u32, lid: u32) -> vec4<f32> {
  let d = 4u * lid;
  return half4(vec4(at_q[qb + d], at_q[qb + d + 1u], at_q[qb + d + 2u], at_q[qb + d + 3u]));
}

fn load_vsc(vs0: u32, key_idx: u32, vs_stride: u32, sc_pairs: u32) -> vec2<u32> {
  let vsp = vs0 + key_idx * vs_stride;
  let vs01 = at_sc[vsp];
  var vs23 = 0u;
  if (sc_pairs > 1u) {
    vs23 = at_sc[vsp + 1u];
  }
  return vec2(vs01, vs23);
}

fn q8_dot8_pair(kp: u32, cols: u32, q_base: u32) -> vec2<f32> {
  let k0w = vec4<f32>(unpack4xI8(at_kv[kp + q_base * cols]));
  let k1w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 1u) * cols]));
  let k2w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 2u) * cols]));
  let k3w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 3u) * cols]));
  let k4w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 4u) * cols]));
  let k5w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 5u) * cols]));
  let k6w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 6u) * cols]));
  let k7w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 7u) * cols]));
  let b0 = dot(q0v[q_base], k0w) + dot(q0v[q_base + 1u], k1w)
    + dot(q0v[q_base + 2u], k2w) + dot(q0v[q_base + 3u], k3w)
    + dot(q0v[q_base + 4u], k4w) + dot(q0v[q_base + 5u], k5w)
    + dot(q0v[q_base + 6u], k6w) + dot(q0v[q_base + 7u], k7w);
  let b1 = dot(q1v[q_base], k0w) + dot(q1v[q_base + 1u], k1w)
    + dot(q1v[q_base + 2u], k2w) + dot(q1v[q_base + 3u], k3w)
    + dot(q1v[q_base + 4u], k4w) + dot(q1v[q_base + 5u], k5w)
    + dot(q1v[q_base + 6u], k6w) + dot(q1v[q_base + 7u], k7w);
  return vec2(b0, b1);
}

fn q8_dot8_single(kp: u32, cols: u32, q_base: u32) -> f32 {
  var b = 0.0;
  for (var i = 0u; i < 8u; i++) {
    b += dot(q0v[q_base + i], vec4<f32>(unpack4xI8(at_kv[kp + (q_base + i) * cols])));
  }
  return b;
}

fn write_head_o4(base: u32, t: vec4<f32>, inv: f32) {
  at_o[base] = t.x * inv;
  at_o[base + 1u] = t.y * inv;
  at_o[base + 2u] = t.z * inv;
  at_o[base + 3u] = t.w * inv;
}

fn write_head_p4(base: u32, t: vec4<f32>) {
  at_part[base] = t.x;
  at_part[base + 1u] = t.y;
  at_part[base + 2u] = t.z;
  at_part[base + 3u] = t.w;
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  let phys = lane_phys(p.lane_map, lane, 16u);
  let hd = p.hd;
  let quads = hd / 4u;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  // Scores in the log2 domain for `exp2`; the max is written back in the natural domain below so
  // `q3b_combine`'s `exp` still merges parts.
  let scale = p.scale * 1.4426950408889634;
  let cols = p.cols;
  let group = max(p.group, 1u);
  let stride = p.stride;
  let heads = q3b_ht_heads(p.heads_tpw);
  let tpw = max(q3b_ht_tpw(p.heads_tpw), 1u);
  let kv_heads = num_workgroups.y;
  let kv = wg.y;
  let kv_quads = kv_heads * quads;
  let kv_lane = phys * 2u * kv_quads * cols;
  let k0 = kv_lane + kv * quads * cols;
  let v0 = kv_lane + kv_quads * cols + kv * quads;
  let sc_lane = phys * 2u * kv_heads * sc_pairs * cols;
  let ks0 = sc_lane + kv * sc_pairs * cols;
  let vs0 = sc_lane + kv_heads * sc_pairs * cols + kv * sc_pairs;
  let vs_stride = kv_heads * sc_pairs;
  let part_keys = tpw * KEYS;
  let part_start = wg.x * part_keys;
  let keys = at_pos[phys] + 1u;
  let parts = (p.max_n + part_keys - 1u) / part_keys;

  let groups = 256u / quads;
  let c = lid % quads;
  let g = lid / quads;
  let blk_v = c >> 3u;

  if (group == 2u) {
    let h0 = kv * 2u;
    let h1 = h0 + 1u;
    let qb0 = lane * stride + h0 * hd;
    let qb1 = lane * stride + h1 * hd;
    if (lid < quads) {
      q0v[lid] = load_q4(qb0, lid);
      q1v[lid] = load_q4(qb1, lid);
    }
    workgroupBarrier();

    var m0 = -3.0e38;
    var l0 = 0.0;
    var m1 = -3.0e38;
    var l1 = 0.0;
    var acc_o0 = vec4(0.0);
    var acc_o1 = vec4(0.0);

    for (var t = 0u; t < tpw; t++) {
      let j0 = part_start + t * KEYS;
      if (j0 >= keys) {
        break;
      }
      let n = min(keys - j0, KEYS);
      var x0 = -3.0e38;
      var x1 = -3.0e38;
      if (lid < n) {
        let kp = k0 + j0 + lid;
        let ksp = ks0 + j0 + lid;
        var acc0 = 0.0;
        var acc1 = 0.0;
        for (var sp = 0u; sp < sc_pairs; sp++) {
          let ks = unpack2x16float(at_sc[ksp + sp * cols]);
          let q_lo = sp * 16u;
          let lo = q8_dot8_pair(kp, cols, q_lo);
          acc0 += lo.x * ks.x;
          acc1 += lo.y * ks.x;
          if (q_lo + 8u < quads) {
            let hi = q8_dot8_pair(kp, cols, q_lo + 8u);
            acc0 += hi.x * ks.y;
            acc1 += hi.y * ks.y;
          }
        }
        x0 = acc0 * scale;
        x1 = acc1 * scale;

        vsc[lid] = load_vsc(vs0, j0 + lid, vs_stride, sc_pairs);
      }

      let mv = reduce256_pair(x0, x1, lid, true);
      let mt0 = mv.x;
      let mt1 = mv.y;
      let e0 = select(0.0, exp2(x0 - mt0), lid < n);
      let e1 = select(0.0, exp2(x1 - mt1), lid < n);
      att_s[lid] = e0;
      s1[lid] = e1;
      let lv = reduce256_pair(e0, e1, lid, false);
      let lt0 = lv.x;
      let lt1 = lv.y;

      var o0 = vec4(0.0);
      var o1 = vec4(0.0);
      if (g < groups) {
        let vp = v0 + j0 * kv_quads + c;
        let v_word = blk_v >> 1u;
        let v_lane = blk_v & 1u;
        var j = g;
        let step = groups;
        for (; j + 3u * step < n; j += 4u * step) {
          let w0 = vec4<f32>(unpack4xI8(at_kv[vp + j * kv_quads]));
          let w1 = vec4<f32>(unpack4xI8(at_kv[vp + (j + step) * kv_quads]));
          let w2 = vec4<f32>(unpack4xI8(at_kv[vp + (j + 2u * step) * kv_quads]));
          let w3 = vec4<f32>(unpack4xI8(at_kv[vp + (j + 3u * step) * kv_quads]));
          let sc0 = unpack2x16float(vsc[j][v_word])[v_lane];
          let sc1 = unpack2x16float(vsc[j + step][v_word])[v_lane];
          let sc2 = unpack2x16float(vsc[j + 2u * step][v_word])[v_lane];
          let sc3 = unpack2x16float(vsc[j + 3u * step][v_word])[v_lane];
          o0 += (att_s[j] * sc0) * w0
            + (att_s[j + step] * sc1) * w1
            + (att_s[j + 2u * step] * sc2) * w2
            + (att_s[j + 3u * step] * sc3) * w3;
          o1 += (s1[j] * sc0) * w0
            + (s1[j + step] * sc1) * w1
            + (s1[j + 2u * step] * sc2) * w2
            + (s1[j + 3u * step] * sc3) * w3;
        }
        for (; j < n; j += step) {
          let wv = vec4<f32>(unpack4xI8(at_kv[vp + j * kv_quads]));
          let sc = unpack2x16float(vsc[j][v_word])[v_lane];
          o0 += (att_s[j] * sc) * wv;
          o1 += (s1[j] * sc) * wv;
        }
      }

      if (t == 0u) {
        m0 = mt0;
        l0 = lt0;
        acc_o0 = o0;
        m1 = mt1;
        l1 = lt1;
        acc_o1 = o1;
      } else {
        let m0_next = online_merge_exp2(m0, l0, mt0, lt0);
        acc_o0 = acc_o0 * m0_next.y + o0 * m0_next.z;
        l0 = l0 * m0_next.y + lt0 * m0_next.z;
        m0 = m0_next.x;

        let m1_next = online_merge_exp2(m1, l1, mt1, lt1);
        acc_o1 = acc_o1 * m1_next.y + o1 * m1_next.z;
        l1 = l1 * m1_next.y + lt1 * m1_next.z;
        m1 = m1_next.x;
      }
      if (t + 1u < tpw) {
        workgroupBarrier();
      }
    }
    rv0q[lid] = acc_o0;
    rv1q[lid] = acc_o1;
    workgroupBarrier();

    let p0 = ((lane * heads + h0) * parts + wg.x) * (hd + 2u);
    let p1 = ((lane * heads + h1) * parts + wg.x) * (hd + 2u);
    if (lid < quads) {
      var t0 = vec4(0.0);
      var t1 = vec4(0.0);
      for (var k = 0u; k < groups; k++) {
        t0 += rv0q[k * quads + lid];
        t1 += rv1q[k * quads + lid];
      }
      if (parts == 1u) {
        write_head_o4((lane * heads + h0) * hd + 4u * lid, t0, 1.0 / l0);
        write_head_o4((lane * heads + h1) * hd + 4u * lid, t1, 1.0 / l1);
      } else {
        write_head_p4(p0 + 4u * lid, t0);
        write_head_p4(p1 + 4u * lid, t1);
      }
    }
    if (lid == 0u) {
      at_part[p0 + hd] = m0 * 0.6931471805599453;
      at_part[p0 + hd + 1u] = l0;
      at_part[p1 + hd] = m1 * 0.6931471805599453;
      at_part[p1 + hd + 1u] = l1;
    }
    return;
  }

  for (var qh = 0u; qh < group; qh++) {
    let h = kv * group + qh;
    let qb = lane * stride + h * hd;
    if (lid < quads) {
      q0v[lid] = load_q4(qb, lid);
    }
    workgroupBarrier();
    var m = -3.0e38;
    var l = 0.0;
    var acc_o = vec4(0.0);
    for (var t = 0u; t < tpw; t++) {
      let j0 = part_start + t * KEYS;
      if (j0 >= keys) {
        break;
      }
      let n = min(keys - j0, KEYS);
      var x = -3.0e38;
      if (lid < n) {
        let kp = k0 + j0 + lid;
        let ksp = ks0 + j0 + lid;
        var acc = 0.0;
        for (var sp = 0u; sp < sc_pairs; sp++) {
          let ks = unpack2x16float(at_sc[ksp + sp * cols]);
          let q_lo = sp * 16u;
          acc += q8_dot8_single(kp, cols, q_lo) * ks.x;
          if (q_lo + 8u < quads) {
            acc += q8_dot8_single(kp, cols, q_lo + 8u) * ks.y;
          }
        }
        x = acc * scale;
        vsc[lid] = load_vsc(vs0, j0 + lid, vs_stride, sc_pairs);
      }
      let mt = reduce(x, lid, true);
      let e = select(0.0, exp2(x - mt), lid < n);
      att_s[lid] = e;
      let lt = reduce(e, lid, false);
      var o = vec4(0.0);
      if (g < groups) {
        let vp = v0 + j0 * kv_quads + c;
        let v_word = blk_v >> 1u;
        let v_lane = blk_v & 1u;
        for (var j = g; j < n; j += groups) {
          let wv = vec4<f32>(unpack4xI8(at_kv[vp + j * kv_quads]));
          let sc = unpack2x16float(vsc[j][v_word])[v_lane];
          o += (att_s[j] * sc) * wv;
        }
      }
      if (t == 0u) {
        m = mt;
        l = lt;
        acc_o = o;
      } else {
        let mn = online_merge_exp2(m, l, mt, lt);
        acc_o = acc_o * mn.y + o * mn.z;
        l = l * mn.y + lt * mn.z;
        m = mn.x;
      }
      if (t + 1u < tpw) {
        workgroupBarrier();
      }
    }
    rv0q[lid] = acc_o;
    workgroupBarrier();
    let part = ((lane * heads + h) * parts + wg.x) * (hd + 2u);
    if (lid < quads) {
      var t_sum = vec4(0.0);
      for (var k = 0u; k < groups; k++) {
        t_sum += rv0q[k * quads + lid];
      }
      if (parts == 1u) {
        write_head_o4((lane * heads + h) * hd + 4u * lid, t_sum, 1.0 / l);
      } else {
        write_head_p4(part + 4u * lid, t_sum);
      }
    }
    if (lid == 0u) {
      at_part[part + hd] = m * 0.6931471805599453;
      at_part[part + hd + 1u] = l;
    }
    workgroupBarrier();
  }
}
