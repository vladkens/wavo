// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// attention.wgsl's relative-position attention with f16-packed shared tiles, base-2 exponential,
// and subgroup reductions across the 8 key-lanes per query pair. A dispatch with t == 0 is a probe:
// it writes the subgroup size and count to the first two floats of o.

struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  v_stride: u32,
  v_offset: u32,
  relative: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> rl_qk: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> rl_v: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rl_pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> rl_o: array<vec4<f32>>;

// The chunk's k as [column][key quad] packed as 4×f16.
var<workgroup> rk: array<vec2<u32>, 256>;
// The chunk's 64 rows of positions as [column][row quad] packed as 2×(2×f16); later reused for
// half a block of v (64 columns packed as [key][column quad]).
var<workgroup> rr2: array<vec2<u32>, 512>;
// Exponentiated block probabilities P[32 keys][16 query pairs].
var<workgroup> fp: array<vec2<f32>, 512>;

// Four scalar columns of (q + u, q + v) for one query pair, packed as 4×f16 per column.
struct Q4 {
  x: vec2<u32>,
  y: vec2<u32>,
  z: vec2<u32>,
  w: vec2<u32>,
}

fn load_q(c0: u32, r: u32, h4: u32, s4: u32, ch4: u32, head4: u32, lx: u32) -> Q4 {
  let c = c0 + lx;
  var u0 = vec4(0.0);
  var u1 = vec4(0.0);
  var v0 = vec4(0.0);
  var v1 = vec4(0.0);
  if (c < h4) {
    if (r < p.t) {
      u0 = rl_qk[r * s4 + head4 + c];
      v0 = rl_qk[r * s4 + 3u * ch4 + head4 + c];
    }
    if (r + 1u < p.t) {
      u1 = rl_qk[(r + 1u) * s4 + head4 + c];
      v1 = rl_qk[(r + 1u) * s4 + 3u * ch4 + head4 + c];
    }
  }
  return Q4(
    pack4(vec4(u0.x, u1.x, v0.x, v1.x)),
    pack4(vec4(u0.y, u1.y, v0.y, v1.y)),
    pack4(vec4(u0.z, u1.z, v0.z, v1.z)),
    pack4(vec4(u0.w, u1.w, v0.w, v1.w)),
  );
}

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

// Stages columns 64·half.. of v for keys j0.. into rr2 (dead after the QK loop).
fn stage_v(half: u32, j0: u32, head4: u32, lid: u32) {
  for (var e = lid; e < 512u; e += 128u) {
    let r = e / 16u;
    let c = 16u * half + e % 16u;
    var x = vec4(0.0);
    if (j0 + r < p.t && c < p.head_dim / 4u) {
      x = rl_v[(j0 + r) * p.v_stride / 4u + p.v_offset / 4u + head4 + c];
    }
    rr2[e] = pack4(x);
  }
  workgroupBarrier();
}

@compute @workgroup_size(128)
fn relative(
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
      rl_o[0] = vec4(select(0.0, f32(width), aligned), f32(count), 0.0, 0.0);
    }
    return;
  }
  let h4 = p.head_dim / 4u;
  let ch4 = p.ch / 4u;
  let s4 = p.stride / 4u;
  let q0 = wg.x * 32u;
  let head4 = wg.y * h4;
  let r0 = 2u * l.y;
  let row_base = sg_lane & ~7u;
  // Hoist (q + u, q + v) into registers once per query tile (head_dim <= 128 -> h4 <= 32).
  let qc0 = load_q(0u, q0 + r0, h4, s4, ch4, head4, l.x);
  let qc1 = load_q(8u, q0 + r0, h4, s4, ch4, head4, l.x);
  let qc2 = load_q(16u, q0 + r0, h4, s4, ch4, head4, l.x);
  let qc3 = load_q(24u, q0 + r0, h4, s4, ch4, head4, l.x);
  let even_y = (l.y & 1u) == 0u;
  let rr_idx = l.x + select(7u, 8u, even_y) - (l.y >> 1u);
  let rr_edge_idx = select(rr_idx + 1u, rr_idx - 1u, even_y);
  let keys = 4u * l.x + vec4(0u, 1u, 2u, 3u);
  let ls = p.scale * 1.4426950408889634;
  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  var oc0 = vec4(0.0);
  var od0 = vec4(0.0);
  var oc1 = vec4(0.0);
  var od1 = vec4(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    let base = i32(j0 + p.t) - i32(q0) - 16;
    var a0 = vec4(0.0);
    var a1 = vec4(0.0);
    var b0 = vec4(0.0);
    var b1 = vec4(0.0);
    for (var c0 = 0u; c0 < h4; c0 += 8u) {
      var qc = qc0;
      if (c0 == 8u) { qc = qc1; }
      else if (c0 == 16u) { qc = qc2; }
      else if (c0 == 24u) { qc = qc3; }
      if (lid < 64u) {
        // Key quad lid % 8, column quad lid / 8.
        let r = j0 + 4u * (lid % 8u);
        let c = c0 + lid / 8u;
        var k: array<vec4<f32>, 4>;
        for (var i = 0u; i < 4u; i++) {
          k[i] = vec4(0.0);
          if (r + i < p.t && c < h4) {
            k[i] = rl_qk[(r + i) * s4 + ch4 + head4 + c];
          }
        }
        let o = 4u * (lid / 8u) * 8u + lid % 8u;
        rk[o] = pack4(vec4(k[0].x, k[1].x, k[2].x, k[3].x));
        rk[o + 8u] = pack4(vec4(k[0].y, k[1].y, k[2].y, k[3].y));
        rk[o + 16u] = pack4(vec4(k[0].z, k[1].z, k[2].z, k[3].z));
        rk[o + 24u] = pack4(vec4(k[0].w, k[1].w, k[2].w, k[3].w));
      }
      {
        // Row quad lid % 16, column quad lid / 16.
        let r = base + 4 * i32(lid % 16u);
        let c = c0 + lid / 16u;
        var x0 = vec4(0.0);
        var y0 = vec4(0.0);
        var x1 = vec4(0.0);
        var y1 = vec4(0.0);
        if (c < h4) {
          if (r >= 0 && u32(r) < 2u * p.t + 15u) {
            x0 = rl_pos[u32(r) * ch4 + head4 + c];
          }
          if (r + 1 >= 0 && u32(r + 1) < 2u * p.t + 15u) {
            y0 = rl_pos[u32(r + 1) * ch4 + head4 + c];
          }
          if (r + 2 >= 0 && u32(r + 2) < 2u * p.t + 15u) {
            x1 = rl_pos[u32(r + 2) * ch4 + head4 + c];
          }
          if (r + 3 >= 0 && u32(r + 3) < 2u * p.t + 15u) {
            y1 = rl_pos[u32(r + 3) * ch4 + head4 + c];
          }
        }
        let o = 4u * (lid / 16u) * 16u + lid % 16u;
        rr2[o] = vec2(pack2x16float(vec2(x0.x, y0.x)), pack2x16float(vec2(x1.x, y1.x)));
        rr2[o + 16u] = vec2(pack2x16float(vec2(x0.y, y0.y)), pack2x16float(vec2(x1.y, y1.y)));
        rr2[o + 32u] = vec2(pack2x16float(vec2(x0.z, y0.z)), pack2x16float(vec2(x1.z, y1.z)));
        rr2[o + 48u] = vec2(pack2x16float(vec2(x0.w, y0.w)), pack2x16float(vec2(x1.w, y1.w)));
      }
      workgroupBarrier();
      for (var col = 0u; col < 8u; col++) {
        let src = row_base + col;
        let qv = array(
          subgroupShuffle(qc.x, src),
          subgroupShuffle(qc.y, src),
          subgroupShuffle(qc.z, src),
          subgroupShuffle(qc.w, src),
        );
        for (var i = 0u; i < 4u; i++) {
          let c = col * 4u + i;
          let q = unpack4(qv[i]);
          let k = unpack4(rk[c * 8u + l.x]);
          let d = rr2[c * 16u + rr_idx];
          let ev = rr2[c * 16u + rr_edge_idx];
          let pa = unpack2x16float(select(d.x, ev.y, even_y));
          let pb = unpack2x16float(select(d.y, d.x, even_y));
          let pc = unpack2x16float(select(ev.x, d.y, even_y));
          a0 += q.x * k;
          a1 += q.y * k;
          b0 += q.z * vec4(pa.y, pb.x, pb.y, pc.x);
          b1 += q.w * vec4(pa.x, pa.y, pb.x, pb.y);
        }
      }
      if (c0 + 8u < h4) {
        workgroupBarrier();
      }
    }
    let valid = keys < vec4(p.t - j0);
    let x0 = select(vec4(-3.0e38), (a0 + b0) * ls, valid);
    let x1 = select(vec4(-3.0e38), (a1 + b1) * ls, valid);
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
    oc0 *= alpha.x;
    od0 *= alpha.x;
    oa1 *= alpha.y;
    ob1 *= alpha.y;
    oc1 *= alpha.y;
    od1 *= alpha.y;
    fp[4u * l.x * 16u + l.y] = vec2(e0.x, e1.x);
    fp[(4u * l.x + 1u) * 16u + l.y] = vec2(e0.y, e1.y);
    fp[(4u * l.x + 2u) * 16u + l.y] = vec2(e0.z, e1.z);
    fp[(4u * l.x + 3u) * 16u + l.y] = vec2(e0.w, e1.w);
    workgroupBarrier();
    stage_v(0u, j0, head4, lid);
    for (var j = 0u; j < 32u; j++) {
      let pj = fp[j * 16u + l.y];
      let va = unpack4(rr2[j * 16u + l.x]);
      let vb = unpack4(rr2[j * 16u + 8u + l.x]);
      oa0 += pj.x * va;
      ob0 += pj.x * vb;
      oa1 += pj.y * va;
      ob1 += pj.y * vb;
    }
    if (p.head_dim > 64u) {
      workgroupBarrier();
      stage_v(1u, j0, head4, lid);
      for (var j = 0u; j < 32u; j++) {
        let pj = fp[j * 16u + l.y];
        let va = unpack4(rr2[j * 16u + l.x]);
        let vb = unpack4(rr2[j * 16u + 8u + l.x]);
        oc0 += pj.x * va;
        od0 += pj.x * vb;
        oc1 += pj.y * va;
        od1 += pj.y * vb;
      }
    }
    if (j0 + 32u < p.t) {
      workgroupBarrier();
    }
  }
  let inv = 1.0 / sum_lanes(sum);
  let o = (q0 + r0) * ch4 + head4;
  var out = array(oa0 * inv.x, ob0 * inv.x, oc0 * inv.x, od0 * inv.x);
  var out1 = array(oa1 * inv.y, ob1 * inv.y, oc1 * inv.y, od1 * inv.y);
  for (var u = 0u; u < 4u; u++) {
    let c = 8u * u + l.x;
    if (c < h4) {
      if (q0 + r0 < p.t) {
        rl_o[o + c] = out[u];
      }
      if (q0 + r0 + 1u < p.t) {
        rl_o[o + ch4 + c] = out1[u];
      }
    }
  }
}
