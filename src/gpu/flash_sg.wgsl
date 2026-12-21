// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// attention.wgsl's flash attention (no relative positions, head_dim <= 64, multiple of 4) for
// non-cooperative adapters with subgroups >= 8: register-hoisted f16-packed queries shared via
// subgroupShuffle, f16-packed k/v shared tiles (8 KiB total LDS), exp2 softmax, and 8-lane
// subgroup reductions. A dispatch with t == 0 is a probe: it writes the subgroup size and count to
// the first two floats of o.

struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  v_stride: u32,
  v_offset: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> fl_qk: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> fl_v: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fl_o: array<vec4<f32>>;

// k as [column][key quad] (all 64 dims), later v as [key][column quad], packed as 4×f16.
var<workgroup> fk: array<vec2<u32>, 512>;
// Exponentiated block probabilities P[32 keys][16 query pairs].
var<workgroup> fp: array<vec2<f32>, 512>;

fn pack4(v: vec4<f32>) -> vec2<u32> {
  return vec2(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn unpack4(u: vec2<u32>) -> vec4<f32> {
  return vec4(unpack2x16float(u.x), unpack2x16float(u.y));
}

fn max_lanes(v: vec2<f32>) -> vec2<f32> {
  var r = max(v, subgroupShuffleXor(v, 1u));
  r = max(r, subgroupShuffleXor(r, 2u));
  return max(r, subgroupShuffleXor(r, 4u));
}

fn sum_lanes(v: vec2<f32>) -> vec2<f32> {
  var r = v + subgroupShuffleXor(v, 1u);
  r += subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 4u);
}

fn load_q_chunk(
  c0: u32,
  r: u32,
  base_r: u32,
  h4: u32,
  s4: u32,
  head4: u32,
  lx: u32,
) -> vec4<u32> {
  let c = c0 + lx;
  var x = vec4(0.0);
  var y = vec4(0.0);
  if (c < h4) {
    if (r < p.t) {
      x = fl_qk[(base_r + r) * s4 + head4 + c];
    }
    if (r + 1u < p.t) {
      y = fl_qk[(base_r + r + 1u) * s4 + head4 + c];
    }
  }
  return vec4(
    pack2x16float(vec2(x.x, y.x)),
    pack2x16float(vec2(x.y, y.y)),
    pack2x16float(vec2(x.z, y.z)),
    pack2x16float(vec2(x.w, y.w)),
  );
}

@compute @workgroup_size(128)
fn flash(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  let l = vec2(lid & 7u, lid >> 3u);
  if (p.t == 0u) {
    let aligned = subgroupAll((sg_lane & 7u) == l.x && subgroupShuffle(l.y, sg_lane & ~7u) == l.y);
    if (lid == 0u) {
      fl_o[0] = vec4(select(0.0, f32(width), aligned), f32(count), 0.0, 0.0);
    }
    return;
  }
  let h4 = p.head_dim / 4u;
  let ch4 = p.ch / 4u;
  let s4 = p.stride / 4u;
  let vs4 = p.v_stride / 4u;
  let vo4 = p.v_offset / 4u;
  let q0 = wg.x * 32u;
  let base_r = wg.z * p.t;
  let head4 = wg.y * h4;
  let r0 = 2u * l.y;
  let row_base = sg_lane & ~7u;
  // Hoist up to 64 columns of q per query pair into 8 u32 registers per lane.
  let qc0 = load_q_chunk(0u, q0 + r0, base_r, h4, s4, head4, l.x);
  let qc1 = load_q_chunk(8u, q0 + r0, base_r, h4, s4, head4, l.x);
  let keys = 4u * l.x + vec4(0u, 1u, 2u, 3u);
  let ls = p.scale * 1.4426950408889634;
  let kr_off = 4u * (lid % 8u);
  let kc = lid / 8u;
  let k_lane = lid % 8u;
  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    let r = j0 + kr_off;
    var k0 = vec4(0.0);
    var k1 = vec4(0.0);
    var k2 = vec4(0.0);
    var k3 = vec4(0.0);
    if (kc < h4) {
      if (r < p.t) { k0 = fl_qk[(base_r + r) * s4 + ch4 + head4 + kc]; }
      if (r + 1u < p.t) { k1 = fl_qk[(base_r + r + 1u) * s4 + ch4 + head4 + kc]; }
      if (r + 2u < p.t) { k2 = fl_qk[(base_r + r + 2u) * s4 + ch4 + head4 + kc]; }
      if (r + 3u < p.t) { k3 = fl_qk[(base_r + r + 3u) * s4 + ch4 + head4 + kc]; }
    }
    let ko = 4u * kc * 8u + k_lane;
    fk[ko] = pack4(vec4(k0.x, k1.x, k2.x, k3.x));
    fk[ko + 8u] = pack4(vec4(k0.y, k1.y, k2.y, k3.y));
    fk[ko + 16u] = pack4(vec4(k0.z, k1.z, k2.z, k3.z));
    fk[ko + 24u] = pack4(vec4(k0.w, k1.w, k2.w, k3.w));
    workgroupBarrier();
    var s0 = vec4(0.0);
    var s1 = vec4(0.0);
    for (var col = 0u; col < 8u; col++) {
      let src = row_base + col;
      let qv = array(
        subgroupShuffle(qc0.x, src),
        subgroupShuffle(qc0.y, src),
        subgroupShuffle(qc0.z, src),
        subgroupShuffle(qc0.w, src),
      );
      for (var i = 0u; i < 4u; i++) {
        let c = col * 4u + i;
        let q = unpack2x16float(qv[i]);
        let k = unpack4(fk[c * 8u + l.x]);
        s0 += q.x * k;
        s1 += q.y * k;
      }
    }
    if (h4 > 8u) {
      for (var col = 0u; col < 8u; col++) {
        let src = row_base + col;
        let qv = array(
          subgroupShuffle(qc1.x, src),
          subgroupShuffle(qc1.y, src),
          subgroupShuffle(qc1.z, src),
          subgroupShuffle(qc1.w, src),
        );
        for (var i = 0u; i < 4u; i++) {
          let c = 32u + col * 4u + i;
          let q = unpack2x16float(qv[i]);
          let k = unpack4(fk[c * 8u + l.x]);
          s0 += q.x * k;
          s1 += q.y * k;
        }
      }
    }
    let valid = keys < vec4(p.t - j0);
    let x0 = select(vec4(-3.0e38), s0 * ls, valid);
    let x1 = select(vec4(-3.0e38), s1 * ls, valid);
    let row_max = vec2(
      max(max(x0.x, x0.y), max(x0.z, x0.w)),
      max(max(x1.x, x1.y), max(x1.z, x1.w)),
    );
    let top = max(m, max_lanes(row_max));
    let alpha = exp2(m - top);
    m = top;
    let e0 = exp2(x0 - top.x);
    let e1 = exp2(x1 - top.y);
    sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));
    oa0 *= alpha.x;
    ob0 *= alpha.x;
    oa1 *= alpha.y;
    ob1 *= alpha.y;
    fp[4u * l.x * 16u + l.y] = vec2(e0.x, e1.x);
    fp[(4u * l.x + 1u) * 16u + l.y] = vec2(e0.y, e1.y);
    fp[(4u * l.x + 2u) * 16u + l.y] = vec2(e0.z, e1.z);
    fp[(4u * l.x + 3u) * 16u + l.y] = vec2(e0.w, e1.w);
    workgroupBarrier();
    for (var e = lid; e < 512u; e += 128u) {
      let vr = e / 16u;
      let vc = e % 16u;
      var x = vec4(0.0);
      if (j0 + vr < p.t && vc < h4) {
        x = fl_v[(base_r + j0 + vr) * vs4 + vo4 + head4 + vc];
      }
      fk[e] = pack4(x);
    }
    workgroupBarrier();
    for (var j = 0u; j < 32u; j++) {
      let pj = fp[j * 16u + l.y];
      let va = unpack4(fk[j * 16u + l.x]);
      let vb = unpack4(fk[j * 16u + 8u + l.x]);
      oa0 += pj.x * va;
      ob0 += pj.x * vb;
      oa1 += pj.y * va;
      ob1 += pj.y * vb;
    }
    if (j0 + 32u < p.t) {
      workgroupBarrier();
    }
  }
  let inv = 1.0 / sum_lanes(sum);
  let o = (base_r + q0 + r0) * ch4 + head4;
  if (q0 + r0 < p.t) {
    if (l.x < h4) {
      fl_o[o + l.x] = oa0 * inv.x;
    }
    if (8u + l.x < h4) {
      fl_o[o + 8u + l.x] = ob0 * inv.x;
    }
  }
  if (q0 + r0 + 1u < p.t) {
    if (l.x < h4) {
      fl_o[o + ch4 + l.x] = oa1 * inv.y;
    }
    if (8u + l.x < h4) {
      fl_o[o + ch4 + 8u + l.x] = ob1 * inv.y;
    }
  }
}
