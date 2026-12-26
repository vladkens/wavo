// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// GQA-paired batched attention over contiguous `[lanes][cols][kv]` F16 KV cache.

var<workgroup> att_q: array<f32, 128>;
var<workgroup> q1: array<f32, 128>;
var<workgroup> rv0: array<vec2<f32>, 256>;
var<workgroup> rv1: array<vec2<f32>, 256>;

fn online_merge_exp(m: f32, l: f32, mt: f32, lt: f32) -> vec3<f32> {
  let nm = max(m, mt);
  let a = select(0.0, exp(m - nm), l > 0.0);
  let b = select(0.0, exp(mt - nm), lt > 0.0);
  return vec3(nm, a, b);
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
  let pairs = hd / 2u;
  let scale = p.scale;
  let cols = p.cols;
  let group = max(p.group, 1u);
  let stride = p.stride;
  let heads = q3b_ht_heads(p.heads_tpw);
  let tpw = max(q3b_ht_tpw(p.heads_tpw), 1u);
  let kv_heads = num_workgroups.y;
  let kv = wg.y;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = phys * 2u * kv_pairs * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v0 = kv_lane + kv_pairs * cols + kv * pairs;
  let part_keys = tpw * KEYS;
  let part_start = wg.x * part_keys;
  let keys = at_pos[phys] + 1u;
  let parts = (p.max_n + part_keys - 1u) / part_keys;

  if (group == 2u) {
    let h0 = kv * 2u;
    let h1 = h0 + 1u;
    let qb0 = lane * stride + h0 * hd;
    let qb1 = lane * stride + h1 * hd;
    for (var i = lid; i < hd; i += 256u) {
      att_q[i] = to_half(at_q[qb0 + i]);
      q1[i] = to_half(at_q[qb1 + i]);
    }
    workgroupBarrier();

    let groups = 256u / pairs;
    let c = lid % pairs;
    let g = lid / pairs;
    var m0 = -3.0e38;
    var l0 = 0.0;
    var m1 = -3.0e38;
    var l1 = 0.0;
    var acc_o0 = vec2(0.0);
    var acc_o1 = vec2(0.0);

    for (var t = 0u; t < tpw; t++) {
      let j0 = part_start + t * KEYS;
      if (j0 >= keys) {
        break;
      }
      let n = min(keys - j0, KEYS);
      var x0 = -3.0e38;
      var x1 = -3.0e38;
      if (lid < n) {
        let xs = kv_dot_k_pair(k0 + j0 + lid, cols, pairs) * scale;
        x0 = xs.x;
        x1 = xs.y;
      }

      let mv = reduce256_pair(x0, x1, lid, true);
      let mt0 = mv.x;
      let mt1 = mv.y;
      let e0 = select(0.0, exp(x0 - mt0), lid < n);
      let e1 = select(0.0, exp(x1 - mt1), lid < n);
      att_s[lid] = e0;
      s1[lid] = e1;
      let lv = reduce256_pair(e0, e1, lid, false);
      let lt0 = lv.x;
      let lt1 = lv.y;

      var o0 = vec2(0.0);
      var o1 = vec2(0.0);
      if (g < groups) {
        let oo = kv_v_acc_pair(v0 + j0 * kv_pairs + c, kv_pairs, g, groups, n);
        o0 = oo.xy;
        o1 = oo.zw;
      }

      if (t == 0u) {
        m0 = mt0;
        l0 = lt0;
        acc_o0 = o0;
        m1 = mt1;
        l1 = lt1;
        acc_o1 = o1;
      } else {
        let m0_next = online_merge_exp(m0, l0, mt0, lt0);
        acc_o0 = acc_o0 * m0_next.y + o0 * m0_next.z;
        l0 = l0 * m0_next.y + lt0 * m0_next.z;
        m0 = m0_next.x;

        let m1_next = online_merge_exp(m1, l1, mt1, lt1);
        acc_o1 = acc_o1 * m1_next.y + o1 * m1_next.z;
        l1 = l1 * m1_next.y + lt1 * m1_next.z;
        m1 = m1_next.x;
      }
      if (t + 1u < tpw) {
        workgroupBarrier();
      }
    }
    rv0[lid] = acc_o0;
    rv1[lid] = acc_o1;
    workgroupBarrier();

    let p0 = ((lane * heads + h0) * parts + wg.x) * (hd + 2u);
    let p1 = ((lane * heads + h1) * parts + wg.x) * (hd + 2u);
    if (lid < pairs) {
      var t0 = vec2(0.0);
      var t1 = vec2(0.0);
      for (var k = 0u; k < groups; k++) {
        t0 += rv0[k * pairs + lid];
        t1 += rv1[k * pairs + lid];
      }
      if (parts == 1u) {
        let o_base0 = (lane * heads + h0) * hd + 2u * lid;
        let o_base1 = (lane * heads + h1) * hd + 2u * lid;
        at_o[o_base0] = t0.x / l0;
        at_o[o_base0 + 1u] = t0.y / l0;
        at_o[o_base1] = t1.x / l1;
        at_o[o_base1 + 1u] = t1.y / l1;
      } else {
        at_part[p0 + 2u * lid] = t0.x;
        at_part[p0 + 2u * lid + 1u] = t0.y;
        at_part[p1 + 2u * lid] = t1.x;
        at_part[p1 + 2u * lid + 1u] = t1.y;
      }
    }
    if (lid == 0u) {
      at_part[p0 + hd] = m0;
      at_part[p0 + hd + 1u] = l0;
      at_part[p1 + hd] = m1;
      at_part[p1 + hd + 1u] = l1;
    }
    return;
  }

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  for (var qh = 0u; qh < group; qh++) {
    let h = kv * group + qh;
    let qb = lane * stride + h * hd;
    for (var i = lid; i < hd; i += 256u) {
      att_q[i] = to_half(at_q[qb + i]);
    }
    workgroupBarrier();
    var m = -3.0e38;
    var l = 0.0;
    var acc_o = vec2(0.0);
    for (var t = 0u; t < tpw; t++) {
      let j0 = part_start + t * KEYS;
      if (j0 >= keys) {
        break;
      }
      let n = min(keys - j0, KEYS);
      var x = -3.0e38;
      if (lid < n) {
        x = kv_dot_k(k0 + j0 + lid, cols, pairs) * scale;
      }
      let mt = reduce(x, lid, true);
      let e = select(0.0, exp(x - mt), lid < n);
      att_s[lid] = e;
      let lt = reduce(e, lid, false);
      var o = vec2(0.0);
      if (g < groups) {
        o = kv_v_acc(v0 + j0 * kv_pairs + c, kv_pairs, g, groups, n);
      }
      if (t == 0u) {
        m = mt;
        l = lt;
        acc_o = o;
      } else {
        let mn = online_merge_exp(m, l, mt, lt);
        acc_o = acc_o * mn.y + o * mn.z;
        l = l * mn.y + lt * mn.z;
        m = mn.x;
      }
      if (t + 1u < tpw) {
        workgroupBarrier();
      }
    }
    rv0[lid] = acc_o;
    workgroupBarrier();
    let part = ((lane * heads + h) * parts + wg.x) * (hd + 2u);
    if (lid < pairs) {
      var t_sum = vec2(0.0);
      for (var k = 0u; k < groups; k++) {
        t_sum += rv0[k * pairs + lid];
      }
      if (parts == 1u) {
        let at = (lane * heads + h) * hd + 2u * lid;
        at_o[at] = t_sum.x / l;
        at_o[at + 1u] = t_sum.y / l;
      } else {
        at_part[part + 2u * lid] = t_sum.x;
        at_part[part + 2u * lid + 1u] = t_sum.y;
      }
    }
    if (lid == 0u) {
      at_part[part + hd] = m;
      at_part[part + hd + 1u] = l;
    }
    workgroupBarrier();
  }
}
