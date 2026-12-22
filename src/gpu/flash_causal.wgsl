// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Tiled causal GQA flash attention for LM prefill (`Pass::attend_rows`) on subgroup-aligned GPUs:
// 32 queries × 32 keys per workgroup over `decode.wgsl`'s F16 KV cache, with register-hoisted
// f16-packed queries shared via subgroupShuffle, 8 KiB total LDS (tiled in 64-dim halves for
// head_dim <= 128), exp2 softmax, and 8-lane subgroup reductions.

struct Params {
  rows: u32,
  pos: u32,
  cols: u32,
  stride: u32,
  heads: u32,
  hd: u32,
  group: u32,
  scale: f32,
  kv_off: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> fc_q: array<f32>;
@group(0) @binding(1) var<storage, read> fc_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> fc_o: array<f32>;

// One 64-dim half of K as [col 0..63][key quad 0..7], then one 64-dim half of V as
// [key 0..31][col quad 0..15], packed as 4×f16 (4 KiB).
var<workgroup> fk: array<vec2<u32>, 512>;
// Exponentiated block probabilities P[32 keys][16 query pairs] (4 KiB).
var<workgroup> fp: array<vec2<f32>, 512>;

fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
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

fn load_q_chunk(c0: u32, r: u32, hd: u32, stride: u32, h_off: u32, lx: u32) -> vec4<u32> {
  let d = 4u * (c0 + lx);
  var x = vec4(0.0);
  var y = vec4(0.0);
  if (d + 3u < hd) {
    if (r < p.rows) {
      let a = r * stride + h_off + d;
      x = vec4(
        to_half(fc_q[a]),
        to_half(fc_q[a + 1u]),
        to_half(fc_q[a + 2u]),
        to_half(fc_q[a + 3u]),
      );
    }
    if (r + 1u < p.rows) {
      let b = (r + 1u) * stride + h_off + d;
      y = vec4(
        to_half(fc_q[b]),
        to_half(fc_q[b + 1u]),
        to_half(fc_q[b + 2u]),
        to_half(fc_q[b + 3u]),
      );
    }
  }
  return vec4(
    pack2x16float(vec2(x.x, y.x)),
    pack2x16float(vec2(x.y, y.y)),
    pack2x16float(vec2(x.z, y.z)),
    pack2x16float(vec2(x.w, y.w)),
  );
}

fn load_k_half(
  lid: u32,
  k0: u32,
  pairs: u32,
  pair_base: u32,
  j0: u32,
  max_key: u32,
) {
  let kq = lid & 7u;
  let lp0 = lid >> 3u;
  let k_base = j0 + 4u * kq;
  for (var t = 0u; t < 2u; t++) {
    let lp = lp0 + t * 16u;
    let pair = pair_base + lp;
    var w0 = 0u;
    var w1 = 0u;
    var w2 = 0u;
    var w3 = 0u;
    if (pair < pairs) {
      let at = p.kv_off + k0 + pair * p.cols + k_base;
      if (k_base < max_key) { w0 = fc_kv[at]; }
      if (k_base + 1u < max_key) { w1 = fc_kv[at + 1u]; }
      if (k_base + 2u < max_key) { w2 = fc_kv[at + 2u]; }
      if (k_base + 3u < max_key) { w3 = fc_kv[at + 3u]; }
    }
    fk[(2u * lp) * 8u + kq] = vec2((w0 & 0xffffu) | (w1 << 16u), (w2 & 0xffffu) | (w3 << 16u));
    fk[(2u * lp + 1u) * 8u + kq] =
      vec2((w0 >> 16u) | (w1 & 0xffff0000u), (w2 >> 16u) | (w3 & 0xffff0000u));
  }
}

fn load_v_half(
  lid: u32,
  v0: u32,
  kv_pairs: u32,
  pairs: u32,
  pair_base: u32,
  j0: u32,
  max_key: u32,
) {
  for (var e = lid; e < 512u; e += 128u) {
    let vr = e / 16u;
    let vc = e % 16u;
    let pi = pair_base + 2u * vc;
    var v = vec2(0u);
    if (j0 + vr < max_key && pi + 1u < pairs) {
      let at = p.kv_off + v0 + (j0 + vr) * kv_pairs + pi;
      v = vec2(fc_kv[at], fc_kv[at + 1u]);
    }
    fk[e] = v;
  }
}

fn score_chunk(qc: vec4<u32>, col_base: u32, row_base: u32, lx: u32) -> array<vec4<f32>, 2> {
  var s0 = vec4(0.0);
  var s1 = vec4(0.0);
  for (var col = 0u; col < 8u; col++) {
    let src = row_base + col;
    let qv = array(
      subgroupShuffle(qc.x, src),
      subgroupShuffle(qc.y, src),
      subgroupShuffle(qc.z, src),
      subgroupShuffle(qc.w, src),
    );
    for (var i = 0u; i < 4u; i++) {
      let c = col_base + col * 4u + i;
      let q = unpack2x16float(qv[i]);
      let k = unpack4(fk[c * 8u + lx]);
      s0 += q.x * k;
      s1 += q.y * k;
    }
  }
  return array(s0, s1);
}

@compute @workgroup_size(128)
fn flash_causal(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) sg_size: u32,
) {
  let lid = sg_id * sg_size + sg_lane;
  let hd = p.hd;
  let pairs = hd / 2u;
  let h4 = hd / 4u;
  let q0 = wg.x * 32u;
  let h = wg.y;
  let group = max(p.group, 1u);
  let kv = h / group;
  let k0 = kv * pairs * p.cols;
  let kv_pairs = (p.heads / group) * pairs;
  let v0 = kv_pairs * p.cols + kv * pairs;
  let h_off = h * hd;

  let lx = lid & 7u;
  let ly = lid >> 3u;
  let r0 = 2u * ly;
  let row_base = sg_lane & ~7u;

  let qc0 = load_q_chunk(0u, q0 + r0, hd, p.stride, h_off, lx);
  let qc1 = load_q_chunk(8u, q0 + r0, hd, p.stride, h_off, lx);
  var qc2 = vec4(0u);
  var qc3 = vec4(0u);
  if (h4 > 16u) {
    qc2 = load_q_chunk(16u, q0 + r0, hd, p.stride, h_off, lx);
  }
  if (h4 > 24u) {
    qc3 = load_q_chunk(24u, q0 + r0, hd, p.stride, h_off, lx);
  }

  let qa_pos = p.pos + q0 + r0;
  let qb_pos = qa_pos + 1u;
  let max_key = min(p.pos + p.rows, p.pos + q0 + 32u);
  let key_offs = 4u * lx + vec4(0u, 1u, 2u, 3u);
  let ls = p.scale * 1.4426950408889634;

  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  var oa2 = vec4(0.0);
  var ob2 = vec4(0.0);
  var oa3 = vec4(0.0);
  var ob3 = vec4(0.0);

  for (var j0 = 0u; j0 < max_key; j0 += 32u) {
    load_k_half(lid, k0, pairs, 0u, j0, max_key);
    workgroupBarrier();
    let p0 = score_chunk(qc0, 0u, row_base, lx);
    var s0 = p0[0];
    var s1 = p0[1];
    if (h4 > 8u) {
      let p1 = score_chunk(qc1, 32u, row_base, lx);
      s0 += p1[0];
      s1 += p1[1];
    }
    if (h4 > 16u) {
      workgroupBarrier();
      load_k_half(lid, k0, pairs, 32u, j0, max_key);
      workgroupBarrier();
      let p2 = score_chunk(qc2, 0u, row_base, lx);
      s0 += p2[0];
      s1 += p2[1];
      if (h4 > 24u) {
        let p3 = score_chunk(qc3, 32u, row_base, lx);
        s0 += p3[0];
        s1 += p3[1];
      }
    }

    let keys = vec4(j0) + key_offs;
    let mask_a = (keys <= vec4(qa_pos)) & (keys < vec4(max_key));
    let mask_b = (keys <= vec4(qb_pos)) & (keys < vec4(max_key));
    let x0 = select(vec4(-3.0e38), s0 * ls, mask_a);
    let x1 = select(vec4(-3.0e38), s1 * ls, mask_b);
    let row_max = vec2(
      max(max(x0.x, x0.y), max(x0.z, x0.w)),
      max(max(x1.x, x1.y), max(x1.z, x1.w)),
    );
    let top = max(m, max_lanes(row_max));
    let alpha = select(vec2(1.0), exp2(m - top), top > m);
    m = top;
    let e0 = select(vec4(0.0), exp2(x0 - top.x), mask_a);
    let e1 = select(vec4(0.0), exp2(x1 - top.y), mask_b);
    sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));

    oa0 *= alpha.x;
    ob0 *= alpha.x;
    oa1 *= alpha.y;
    ob1 *= alpha.y;
    if (h4 > 16u) {
      oa2 *= alpha.x;
      ob2 *= alpha.x;
      oa3 *= alpha.y;
      ob3 *= alpha.y;
    }

    fp[4u * lx * 16u + ly] = vec2(e0.x, e1.x);
    fp[(4u * lx + 1u) * 16u + ly] = vec2(e0.y, e1.y);
    fp[(4u * lx + 2u) * 16u + ly] = vec2(e0.z, e1.z);
    fp[(4u * lx + 3u) * 16u + ly] = vec2(e0.w, e1.w);
    workgroupBarrier();

    let n_keys = min(32u, max_key - j0);
    load_v_half(lid, v0, kv_pairs, pairs, 0u, j0, max_key);
    workgroupBarrier();
    for (var j = 0u; j < n_keys; j++) {
      let pj = fp[j * 16u + ly];
      let va = unpack4(fk[j * 16u + lx]);
      let vb = unpack4(fk[j * 16u + 8u + lx]);
      oa0 += pj.x * va;
      ob0 += pj.x * vb;
      oa1 += pj.y * va;
      ob1 += pj.y * vb;
    }
    if (h4 > 16u) {
      workgroupBarrier();
      load_v_half(lid, v0, kv_pairs, pairs, 32u, j0, max_key);
      workgroupBarrier();
      for (var j = 0u; j < n_keys; j++) {
        let pj = fp[j * 16u + ly];
        let va = unpack4(fk[j * 16u + lx]);
        let vb = unpack4(fk[j * 16u + 8u + lx]);
        oa2 += pj.x * va;
        ob2 += pj.x * vb;
        oa3 += pj.y * va;
        ob3 += pj.y * vb;
      }
    }
    if (j0 + 32u < max_key) {
      workgroupBarrier();
    }
  }

  let sl = sum_lanes(sum);
  let inv = vec2(select(0.0, 1.0 / sl.x, sl.x > 0.0), select(0.0, 1.0 / sl.y, sl.y > 0.0));
  let c0 = 4u * lx;
  if (q0 + r0 < p.rows) {
    let dst = (q0 + r0) * p.heads * hd + h_off;
    if (c0 + 3u < hd) {
      let v = oa0 * inv.x;
      fc_o[dst + c0] = v.x;
      fc_o[dst + c0 + 1u] = v.y;
      fc_o[dst + c0 + 2u] = v.z;
      fc_o[dst + c0 + 3u] = v.w;
    }
    if (c0 + 35u < hd) {
      let v = ob0 * inv.x;
      fc_o[dst + c0 + 32u] = v.x;
      fc_o[dst + c0 + 33u] = v.y;
      fc_o[dst + c0 + 34u] = v.z;
      fc_o[dst + c0 + 35u] = v.w;
    }
    if (c0 + 67u < hd) {
      let v = oa2 * inv.x;
      fc_o[dst + c0 + 64u] = v.x;
      fc_o[dst + c0 + 65u] = v.y;
      fc_o[dst + c0 + 66u] = v.z;
      fc_o[dst + c0 + 67u] = v.w;
    }
    if (c0 + 99u < hd) {
      let v = ob2 * inv.x;
      fc_o[dst + c0 + 96u] = v.x;
      fc_o[dst + c0 + 97u] = v.y;
      fc_o[dst + c0 + 98u] = v.z;
      fc_o[dst + c0 + 99u] = v.w;
    }
  }
  if (q0 + r0 + 1u < p.rows) {
    let dst = (q0 + r0 + 1u) * p.heads * hd + h_off;
    if (c0 + 3u < hd) {
      let v = oa1 * inv.y;
      fc_o[dst + c0] = v.x;
      fc_o[dst + c0 + 1u] = v.y;
      fc_o[dst + c0 + 2u] = v.z;
      fc_o[dst + c0 + 3u] = v.w;
    }
    if (c0 + 35u < hd) {
      let v = ob1 * inv.y;
      fc_o[dst + c0 + 32u] = v.x;
      fc_o[dst + c0 + 33u] = v.y;
      fc_o[dst + c0 + 34u] = v.z;
      fc_o[dst + c0 + 35u] = v.w;
    }
    if (c0 + 67u < hd) {
      let v = oa3 * inv.y;
      fc_o[dst + c0 + 64u] = v.x;
      fc_o[dst + c0 + 65u] = v.y;
      fc_o[dst + c0 + 66u] = v.z;
      fc_o[dst + c0 + 67u] = v.w;
    }
    if (c0 + 99u < hd) {
      let v = ob3 * inv.y;
      fc_o[dst + c0 + 96u] = v.x;
      fc_o[dst + c0 + 97u] = v.y;
      fc_o[dst + c0 + 98u] = v.z;
      fc_o[dst + c0 + 99u] = v.w;
    }
  }
}
