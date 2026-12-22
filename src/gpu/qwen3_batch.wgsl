// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched single-step Qwen3/MOSS decoder kernels over a contiguous `[lanes][cols][kv]` F16 KV
// cache, with per-lane `pos_buf[lane]` and `active_mask` skipping stopped lanes.
// Portable WGSL (no subgroup ops here): `Gpu::qwen3_batch` swaps `reduce256`/`reduce128`/`sum64`
// on adapters with `wgpu::Features::SUBGROUP`.

struct Params {
  a: u32,
  b: u32,
  c: u32,
  d: u32,
  e: u32,
  f: u32,
  g: u32,
  h: u32,
}

var<immediate> p: Params;

fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

var<workgroup> red: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;

// Sum over 64-thread workgroup. Replaced with subgroupAdd on SUBGROUP GPUs.
fn sum64(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    if (lid < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// Sum (or max) over 256-thread workgroup. Replaced with subgroup reduction on SUBGROUP GPUs.
fn reduce256(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
      } else {
        red[lid] += red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// Paired sum (or max) over 256-thread workgroup with shared barriers, preserving each head's
// arithmetic order. Replaced with subgroup reduction on SUBGROUP GPUs.
fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  red[lid] = v0;
  red2[lid] = v1;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
        red2[lid] = max(red2[lid], red2[lid + h]);
      } else {
        red[lid] += red[lid + h];
        red2[lid] += red2[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = vec2(red[0], red2[0]);
  workgroupBarrier();
  return r;
}

// Sum (or max) over 128-thread workgroup. Replaced with subgroup reduction on SUBGROUP GPUs.
fn reduce128(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var h = 64u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
      } else {
        red[lid] += red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// Per-lane Q/K RMSNorm + NeoX RoPE (in place on compact `qkv`) and F16 KV pack into contiguous
// `[lanes][cols][kv]` cache. Compact row `wg.y` maps to physical KV lane `(p.g >> (4*wg.y)) & 0xf`.
// a: heads, b: kv_heads, c: hd (<= 256), d: eps bits, e: cols, f: stride, g: lane_map (4 bits/lane),
// h: rope_dim | (rope_first << 31) | (no_norm << 30). Set no_norm for a model without learned Q/K
// head norms (Llama-family): the normalisation and weights are skipped and the pairs
// (2i, 2i + 1) rotate (interleaved RoPE) instead of NeoX (i, i + hd/2).
// Grid: (heads + 2 * kv_heads, n_active, 1).
@group(0) @binding(0) var<storage, read_write> qnp_x: array<f32>;
@group(0) @binding(1) var<storage, read> qnp_w: array<f32>;
@group(0) @binding(2) var<storage, read> qnp_rope: array<f32>;
@group(0) @binding(3) var<storage, read_write> qnp_kv: array<u32>;
@group(0) @binding(4) var<storage, read> qnp_pos: array<u32>;

var<workgroup> qnp_tmp: array<f32, 256>;

@compute @workgroup_size(64)
fn qkv_norm_pack_b(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.a;
  let kv_heads = p.b;
  let hd = p.c;
  let cols = p.e;
  let stride = p.f;
  let rope_first = (p.h >> 31u) != 0u;
  let no_norm = ((p.h >> 30u) & 1u) != 0u;
  let rope_dim = p.h & 0x3fffffffu;
  let compact = wg.y;
  let phys = (p.g >> (4u * compact)) & 0xfu;
  let head = wg.x;
  let pos = qnp_pos[phys];
  let pairs = hd / 2u;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = phys * 2u * kv_pairs * cols;

  // V head: copy/pack directly into `[lanes][cols][kv]` V section.
  if (head >= heads + kv_heads) {
    let vh = head - (heads + kv_heads);
    let src = compact * stride + (heads + kv_heads + vh) * hd;
    let dst = kv_lane + kv_pairs * cols + pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      let v0 = to_half(qnp_x[src + 2u * i]);
      let v1 = to_half(qnp_x[src + 2u * i + 1u]);
      qnp_kv[dst + i] = pack2x16float(vec2(v0, v1));
    }
    return;
  }

  let is_k = head >= heads;
  let eps = bitcast<f32>(p.d);
  let base = compact * stride + head * hd;
  let w_off = select(0u, hd, is_k);

  // Fast register-resident path for HD=128, full rope (MOSS / Qwen3 / Riva): each thread owns one
  // pair, NeoX `(lid, lid + 64)` or, with no_norm, interleaved `(2*lid, 2*lid + 1)`, avoiding
  // staging round-trips (0 barriers for Q, 1 for K pack).
  if (hd == 128u && rope_dim == 128u) {
    let i0 = select(lid, 2u * lid, no_norm);
    let i1 = select(lid + 64u, 2u * lid + 1u, no_norm);
    let x0 = qnp_x[base + i0];
    let x1 = qnp_x[base + i1];
    // The reduction (and its barrier) always runs; no_norm only ignores its result.
    let inv = select(inverseSqrt(sum64(x0 * x0 + x1 * x1, lid) / 128.0 + eps), 1.0, no_norm);
    let tbl = pos * 128u;
    let co = qnp_rope[tbl + lid];
    let si = qnp_rope[tbl + 64u + lid];
    let w0 = select(qnp_w[w_off + lid], 1.0, no_norm);
    let w1 = select(qnp_w[w_off + 64u + lid], 1.0, no_norm);
    var r0: f32;
    var r1: f32;
    if (rope_first) {
      let a0 = x0 * inv;
      let a1 = x1 * inv;
      r0 = (a0 * co - a1 * si) * w0;
      r1 = (a1 * co + a0 * si) * w1;
    } else {
      let a0 = x0 * inv * w0;
      let a1 = x1 * inv * w1;
      r0 = a0 * co - a1 * si;
      r1 = a1 * co + a0 * si;
    }
    if (!is_k) {
      qnp_x[base + i0] = r0;
      qnp_x[base + i1] = r1;
    } else {
      qnp_tmp[i0] = r0;
      qnp_tmp[i1] = r1;
      workgroupBarrier();
      let kh = head - heads;
      let dst_base = kv_lane + kh * 64u * cols + pos;
      let v0 = to_half(qnp_tmp[2u * lid]);
      let v1 = to_half(qnp_tmp[2u * lid + 1u]);
      qnp_kv[dst_base + lid * cols] = pack2x16float(vec2(v0, v1));
    }
    return;
  }

  var ss = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = qnp_x[base + i];
    qnp_tmp[i] = v;
    ss += v * v;
  }
  // The reduction (and its barrier) always runs; no_norm only ignores its result.
  let inv = select(inverseSqrt(sum64(ss, lid) / f32(hd) + eps), 1.0, no_norm);
  workgroupBarrier();

  if (rope_first) {
    // Apply RoPE to normalized values, then multiply by learned norm weights.
    let half = rope_dim / 2u;
    let tbl = pos * rope_dim;
    for (var i = lid; i < hd; i += 64u) {
      qnp_tmp[i] *= inv;
    }
    workgroupBarrier();
    for (var i = lid; i < half; i += 64u) {
      let i0 = select(i, 2u * i, no_norm);
      let i1 = select(i + half, 2u * i + 1u, no_norm);
      let x0 = qnp_tmp[i0];
      let x1 = qnp_tmp[i1];
      let co = qnp_rope[tbl + i];
      let si = qnp_rope[tbl + half + i];
      qnp_tmp[i0] = x0 * co - x1 * si;
      qnp_tmp[i1] = x1 * co + x0 * si;
    }
    workgroupBarrier();
    for (var i = lid; i < hd; i += 64u) {
      let v = qnp_tmp[i] * select(qnp_w[w_off + i], 1.0, no_norm);
      qnp_tmp[i] = v;
      if (!is_k) {
        qnp_x[base + i] = v;
      }
    }
  } else {
    // Multiply by learned norm weights first, then apply NeoX or interleaved RoPE.
    for (var i = lid; i < hd; i += 64u) {
      qnp_tmp[i] = qnp_tmp[i] * inv * select(qnp_w[w_off + i], 1.0, no_norm);
    }
    workgroupBarrier();
    let half = rope_dim / 2u;
    let tbl = pos * rope_dim;
    for (var i = lid; i < half; i += 64u) {
      let i0 = select(i, 2u * i, no_norm);
      let i1 = select(i + half, 2u * i + 1u, no_norm);
      let x0 = qnp_tmp[i0];
      let x1 = qnp_tmp[i1];
      let co = qnp_rope[tbl + i];
      let si = qnp_rope[tbl + half + i];
      qnp_tmp[i0] = x0 * co - x1 * si;
      qnp_tmp[i1] = x1 * co + x0 * si;
    }
    workgroupBarrier();
    if (!is_k) {
      for (var i = lid; i < hd; i += 64u) {
        qnp_x[base + i] = qnp_tmp[i];
      }
    }
  }

  if (is_k) {
    let kh = head - heads;
    let dst_base = kv_lane + kh * pairs * cols + pos;
    for (var i = lid; i < pairs; i += 64u) {
      let v0 = to_half(qnp_tmp[2u * i]);
      let v1 = to_half(qnp_tmp[2u * i + 1u]);
      qnp_kv[dst_base + i * cols] = pack2x16float(vec2(v0, v1));
    }
  }
}

const KEYS: u32 = 256u;

@group(0) @binding(0) var<storage, read> at_q: array<f32>;
@group(0) @binding(1) var<storage, read> at_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> at_part: array<f32>;
@group(0) @binding(3) var<storage, read_write> at_o: array<f32>;
@group(0) @binding(4) var<storage, read> at_pos: array<u32>;

var<workgroup> q0: array<f32, 128>;
var<workgroup> q1: array<f32, 128>;
var<workgroup> s0: array<f32, 256>;
var<workgroup> s1: array<f32, 256>;
var<workgroup> rv0: array<vec2<f32>, 256>;
var<workgroup> rv1: array<vec2<f32>, 256>;

// GQA-paired batched attention over contiguous `[lanes][cols][kv]` F16 cache.
// Compact row `wg.z` maps to physical KV lane `(p.g >> (4*wg.z)) & 0xf`.
// Each workgroup processes `tpw * KEYS` keys (`tpw = max(p.h >> 16, 1)`) via online softmax so
// medium contexts (`<= 1024` keys at `tpw = 4`) finish in a single part without `combine_b`.
// For `group == 2` (MOSS / Qwen3), each workgroup loads a KV head once and computes both Q heads
// `2*kv` and `2*kv + 1` in registers (cutting KV DRAM traffic in half).
// a: max_n, b: hd (<= 128), c: scale bits, d: cols, e: group (1 or 2), f: stride, g: lane_map,
// h: heads | (tpw << 16).
// Grid: (ceil(max_n / (tpw * 256)), kv_heads, n_active).
@compute @workgroup_size(256)
fn attend_b(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  let phys = (p.g >> (4u * lane)) & 0xfu;
  let hd = p.b;
  let pairs = hd / 2u;
  let scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let stride = p.f;
  let heads = p.h & 0xffffu;
  let tpw = max(p.h >> 16u, 1u);
  let kv_heads = num_workgroups.y;
  let kv = wg.y;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = phys * 2u * kv_pairs * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v0 = kv_lane + kv_pairs * cols + kv * pairs;
  let part_keys = tpw * KEYS;
  let part_start = wg.x * part_keys;
  let keys = at_pos[phys] + 1u;
  let parts = (p.a + part_keys - 1u) / part_keys;

  if (group == 2u) {
    let h0 = kv * 2u;
    let h1 = h0 + 1u;
    let qb0 = lane * stride + h0 * hd;
    let qb1 = lane * stride + h1 * hd;
    for (var i = lid; i < hd; i += 256u) {
      q0[i] = to_half(at_q[qb0 + i]);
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
        var acc0 = 0.0;
        var acc1 = 0.0;
        let kp = k0 + j0 + lid;
        var i = 0u;
        for (; i + 7u < pairs; i += 8u) {
          let kv0 = unpack2x16float(at_kv[kp + i * cols]);
          let kv1 = unpack2x16float(at_kv[kp + (i + 1u) * cols]);
          let kv2 = unpack2x16float(at_kv[kp + (i + 2u) * cols]);
          let kv3 = unpack2x16float(at_kv[kp + (i + 3u) * cols]);
          let kv4 = unpack2x16float(at_kv[kp + (i + 4u) * cols]);
          let kv5 = unpack2x16float(at_kv[kp + (i + 5u) * cols]);
          let kv6 = unpack2x16float(at_kv[kp + (i + 6u) * cols]);
          let kv7 = unpack2x16float(at_kv[kp + (i + 7u) * cols]);
          let d = 2u * i;
          acc0 += q0[d] * kv0.x + q0[d + 1u] * kv0.y
            + q0[d + 2u] * kv1.x + q0[d + 3u] * kv1.y
            + q0[d + 4u] * kv2.x + q0[d + 5u] * kv2.y
            + q0[d + 6u] * kv3.x + q0[d + 7u] * kv3.y
            + q0[d + 8u] * kv4.x + q0[d + 9u] * kv4.y
            + q0[d + 10u] * kv5.x + q0[d + 11u] * kv5.y
            + q0[d + 12u] * kv6.x + q0[d + 13u] * kv6.y
            + q0[d + 14u] * kv7.x + q0[d + 15u] * kv7.y;
          acc1 += q1[d] * kv0.x + q1[d + 1u] * kv0.y
            + q1[d + 2u] * kv1.x + q1[d + 3u] * kv1.y
            + q1[d + 4u] * kv2.x + q1[d + 5u] * kv2.y
            + q1[d + 6u] * kv3.x + q1[d + 7u] * kv3.y
            + q1[d + 8u] * kv4.x + q1[d + 9u] * kv4.y
            + q1[d + 10u] * kv5.x + q1[d + 11u] * kv5.y
            + q1[d + 12u] * kv6.x + q1[d + 13u] * kv6.y
            + q1[d + 14u] * kv7.x + q1[d + 15u] * kv7.y;
        }
        for (; i < pairs; i++) {
          let k = unpack2x16float(at_kv[kp + i * cols]);
          acc0 += q0[2u * i] * k.x + q0[2u * i + 1u] * k.y;
          acc1 += q1[2u * i] * k.x + q1[2u * i + 1u] * k.y;
        }
        x0 = acc0 * scale;
        x1 = acc1 * scale;
      }

      let mv = reduce256_pair(x0, x1, lid, true);
      let mt0 = mv.x;
      let mt1 = mv.y;
      let e0 = select(0.0, exp(x0 - mt0), lid < n);
      let e1 = select(0.0, exp(x1 - mt1), lid < n);
      s0[lid] = e0;
      s1[lid] = e1;
      let lv = reduce256_pair(e0, e1, lid, false);
      let lt0 = lv.x;
      let lt1 = lv.y;

      var o0 = vec2(0.0);
      var o1 = vec2(0.0);
      if (g < groups) {
        let vp = v0 + j0 * kv_pairs + c;
        var j = g;
        let step = groups;
        for (; j + 3u * step < n; j += 4u * step) {
          let w0 = unpack2x16float(at_kv[vp + j * kv_pairs]);
          let w1 = unpack2x16float(at_kv[vp + (j + step) * kv_pairs]);
          let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * kv_pairs]);
          let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * kv_pairs]);
          o0 += s0[j] * w0 + s0[j + step] * w1 + s0[j + 2u * step] * w2 + s0[j + 3u * step] * w3;
          o1 += s1[j] * w0 + s1[j + step] * w1 + s1[j + 2u * step] * w2 + s1[j + 3u * step] * w3;
        }
        for (; j < n; j += step) {
          let wv = unpack2x16float(at_kv[vp + j * kv_pairs]);
          o0 += s0[j] * wv;
          o1 += s1[j] * wv;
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
        let nm0 = max(m0, mt0);
        let a0 = select(0.0, exp(m0 - nm0), l0 > 0.0);
        let b0 = select(0.0, exp(mt0 - nm0), lt0 > 0.0);
        acc_o0 = acc_o0 * a0 + o0 * b0;
        l0 = l0 * a0 + lt0 * b0;
        m0 = nm0;

        let nm1 = max(m1, mt1);
        let a1 = select(0.0, exp(m1 - nm1), l1 > 0.0);
        let b1 = select(0.0, exp(mt1 - nm1), lt1 > 0.0);
        acc_o1 = acc_o1 * a1 + o1 * b1;
        l1 = l1 * a1 + lt1 * b1;
        m1 = nm1;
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

  // General GQA fallback (e.g., group == 1, 4, 8): loops query heads sharing the same KV head.
  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  for (var qh = 0u; qh < group; qh++) {
    let h = kv * group + qh;
    let qb = lane * stride + h * hd;
    for (var i = lid; i < hd; i += 256u) {
      q0[i] = to_half(at_q[qb + i]);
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
        var acc = 0.0;
        let kp = k0 + j0 + lid;
        for (var i = 0u; i < pairs; i++) {
          let k = unpack2x16float(at_kv[kp + i * cols]);
          acc += q0[2u * i] * k.x + q0[2u * i + 1u] * k.y;
        }
        x = acc * scale;
      }
      let mt = reduce256(x, lid, true);
      let e = select(0.0, exp(x - mt), lid < n);
      s0[lid] = e;
      let lt = reduce256(e, lid, false);
      var o = vec2(0.0);
      if (g < groups) {
        let vp = v0 + j0 * kv_pairs + c;
        for (var j = g; j < n; j += groups) {
          o += s0[j] * unpack2x16float(at_kv[vp + j * kv_pairs]);
        }
      }
      if (t == 0u) {
        m = mt;
        l = lt;
        acc_o = o;
      } else {
        let nm = max(m, mt);
        let a = select(0.0, exp(m - nm), l > 0.0);
        let b = select(0.0, exp(mt - nm), lt > 0.0);
        acc_o = acc_o * a + o * b;
        l = l * a + lt * b;
        m = nm;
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

@group(0) @binding(0) var<storage, read> cb_part: array<f32>;
@group(0) @binding(1) var<storage, read_write> cb_o: array<f32>;

var<workgroup> cb_w: array<f32, 256>;

// Merges `attend_b` parts for all compact active lanes when `max_n > tpw * KEYS`.
// a: max_n, b: hd, h: heads | (tpw << 16). Grid: (heads, n_active, 1).
// Requires `parts = ceil(max_n / (tpw * KEYS)) <= 256`.
@compute @workgroup_size(128)
fn combine_b(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.y;
  let hd = p.b;
  let heads = num_workgroups.x;
  let tpw = max(p.h >> 16u, 1u);
  let part_keys = tpw * KEYS;
  let parts = (p.a + part_keys - 1u) / part_keys;
  let head = lane * heads + wg.x;
  let base = head * parts * (hd + 2u);
  let stride = hd + 2u;

  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  if (parts <= 128u) {
    let m = reduce128(mc, lid, true);
    let w = select(0.0, exp(mc - m), lid < parts);
    cb_w[lid] = w;
    let inv = 1.0 / reduce128(w * lc, lid, false);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let wc = cb_w[c];
        if (wc > 0.0) {
          o += wc * cb_part[base + c * stride + i];
        }
      }
      cb_o[head * hd + i] = o * inv;
    }
    return;
  }
  if (lid == 0u) {
    var m = -3.0e38;
    for (var c = 0u; c < parts; c++) {
      m = max(m, cb_part[base + c * stride + hd]);
    }
    var l = 0.0;
    for (var c = 0u; c < parts; c++) {
      let at = base + c * stride + hd;
      let w = exp(cb_part[at] - m);
      cb_w[c] = w;
      l += w * cb_part[at + 1u];
    }
    let inv = 1.0 / l;
    for (var c = 0u; c < parts; c++) {
      cb_w[c] *= inv;
    }
  }
  workgroupBarrier();
  for (var i = lid; i < hd; i += 128u) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let wc = cb_w[c];
      if (wc > 0.0) {
        o += wc * cb_part[base + c * stride + i];
      }
    }
    cb_o[head * hd + i] = o;
  }
}

// Max over each 32-thread half of a 64-thread workgroup. Replaced with subgroupMax on SUBGROUP GPUs.
fn max32(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  let half_off = lid & 32u;
  let sub = lid & 31u;
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (sub < s) {
      red[half_off + sub] = max(red[half_off + sub], red[half_off + sub + s]);
    }
    workgroupBarrier();
  }
  let r = red[half_off];
  workgroupBarrier();
  return r;
}

// Clamps to finite binary16 max so extreme outliers never pack `inf` scales and poison softmax.
fn half_scale(amax: f32) -> f32 {
  return to_half(min(amax / 127.0, 65504.0));
}

fn pack_i8x4(a: i32, b: i32, c: i32, d: i32) -> u32 {
  return (u32(a) & 0xffu)
    | ((u32(b) & 0xffu) << 8u)
    | ((u32(c) & 0xffu) << 16u)
    | ((u32(d) & 0xffu) << 24u);
}

// Quantizes `rows` of K and V from `[rows][stride]` F32 into a lane's per-32-element Q8_0 KV
// cache (`cache`: `[lanes][2][kv_heads][quads][cols]` K / `[cols][kv_heads][quads]` V;
// `scales`: `[lanes][2][kv_heads][sc_pairs][cols]` K / `[cols][kv_heads][sc_pairs]` V).
// Each 64-thread workgroup handles one scale pair (up to 2 consecutive 32-element blocks) for
// one `(row, head)`, avoiding any cross-workgroup races on packed F16 scale words.
// a: rows, b: kv_heads, c: hd (multiple of 32, <= 128), d: cols, e: pos, f: src, g: stride,
// h: lane.
// Grid: (rows, 2 * kv_heads * sc_pairs, 1).
@group(0) @binding(0) var<storage, read> pq8_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pq8_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> pq8_sc: array<u32>;

var<workgroup> pq8_abs: array<f32, 64>;
var<workgroup> pq8_q: array<i32, 64>;

@compute @workgroup_size(64)
fn pack_q8_at(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kv_heads = p.b;
  let hd = p.c;
  let cols = p.d;
  let pos = p.e + wg.x;
  let src_off = p.f;
  let stride = p.g;
  let lane = p.h;
  let quads = hd / 4u;
  let kv_quads = kv_heads * quads;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let total_k = kv_heads * sc_pairs;
  let is_v = wg.y >= total_k;
  let y = select(wg.y, wg.y - total_k, is_v);
  let kh = y / sc_pairs;
  let sp = y % sc_pairs;
  let dim0 = sp * 64u;
  let valid = (dim0 + lid) < hd;
  let row_base = wg.x * stride + src_off + select(0u, kv_heads * hd, is_v) + kh * hd;
  var val = 0.0;
  if (valid) {
    val = pq8_x[row_base + dim0 + lid];
  }
  let half_off = lid & 32u;
  let sub = lid & 31u;
  let amax = max32(abs(val), lid);
  let sc = half_scale(amax);
  let inv = select(0.0, 1.0 / sc, sc > 0.0);
  pq8_q[lid] = clamp(i32(round(val * inv)), -127, 127);
  if (sub == 0u) {
    pq8_abs[half_off] = sc;
  }
  workgroupBarrier();

  let kv_lane = lane * 2u * kv_quads * cols;
  let sc_lane = lane * 2u * kv_heads * sc_pairs * cols;
  let q_base = sp * 16u;
  if (lid < 16u && q_base + lid < quads) {
    let word = pack_i8x4(
      pq8_q[4u * lid],
      pq8_q[4u * lid + 1u],
      pq8_q[4u * lid + 2u],
      pq8_q[4u * lid + 3u],
    );
    if (!is_v) {
      pq8_kv[kv_lane + kh * quads * cols + (q_base + lid) * cols + pos] = word;
    } else {
      pq8_kv[kv_lane + kv_quads * cols + pos * kv_quads + kh * quads + q_base + lid] = word;
    }
  }
  if (lid == 0u) {
    let sc0 = pq8_abs[0];
    let sc1 = select(0.0, pq8_abs[32], dim0 + 32u < hd);
    let packed = pack2x16float(vec2(sc0, sc1));
    if (!is_v) {
      pq8_sc[sc_lane + kh * sc_pairs * cols + sp * cols + pos] = packed;
    } else {
      pq8_sc[sc_lane + kv_heads * sc_pairs * cols + (pos * kv_heads + kh) * sc_pairs + sp] =
        packed;
    }
  }
}

// Per-lane Q/K RMSNorm + NeoX RoPE (in place on compact `qkv`) and per-32-element Q8_0 KV pack
// into contiguous `[lanes][2][kv_heads][quads][cols]` data + `[lanes][2][kv_heads][sc_pairs][cols]`
// F16 scale buffers.
// a: heads, b: kv_heads, c: hd (multiple of 32, <= 128), d: eps bits, e: cols, f: stride,
// g: lane_map (4 bits/lane), h: rope_dim | (rope_first << 31) | (no_norm << 30). With no_norm the
// learned Q/K norms are skipped and the pairs (2i, 2i + 1) rotate (interleaved RoPE).
// Grid: (heads + 2 * kv_heads, n_active, 1).
@group(0) @binding(5) var<storage, read_write> qnp_sc: array<u32>;

var<workgroup> qnp_abs: array<f32, 64>;
var<workgroup> qnp_q: array<i32, 64>;

@compute @workgroup_size(64)
fn qkv_norm_pack_b_q8(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let heads = p.a;
  let kv_heads = p.b;
  let hd = p.c;
  let cols = p.e;
  let stride = p.f;
  let rope_first = (p.h >> 31u) != 0u;
  let no_norm = ((p.h >> 30u) & 1u) != 0u;
  let rope_dim = p.h & 0x3fffffffu;
  let compact = wg.y;
  let phys = (p.g >> (4u * compact)) & 0xfu;
  let head = wg.x;
  let pos = qnp_pos[phys];
  let quads = hd / 4u;
  let kv_quads = kv_heads * quads;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let kv_lane = phys * 2u * kv_quads * cols;
  let sc_lane = phys * 2u * kv_heads * sc_pairs * cols;

  // V head: quantize directly from compact `qkv` into V data + V scales.
  if (head >= heads + kv_heads) {
    let vh = head - (heads + kv_heads);
    let src = compact * stride + (heads + kv_heads + vh) * hd;
    let v_dst = kv_lane + kv_quads * cols + pos * kv_quads + vh * quads;
    let vs_dst = sc_lane + kv_heads * sc_pairs * cols + (pos * kv_heads + vh) * sc_pairs;
    let half_off = lid & 32u;
    let sub = lid & 31u;
    for (var sp = 0u; sp < sc_pairs; sp++) {
      let dim0 = sp * 64u;
      let valid = (dim0 + lid) < hd;
      var val = 0.0;
      if (valid) {
        val = qnp_x[src + dim0 + lid];
      }
      let amax = max32(abs(val), lid);
      let sc = half_scale(amax);
      let inv = select(0.0, 1.0 / sc, sc > 0.0);
      qnp_q[lid] = clamp(i32(round(val * inv)), -127, 127);
      if (sub == 0u) {
        qnp_abs[half_off] = sc;
      }
      workgroupBarrier();
      let q_base = sp * 16u;
      if (lid < 16u && q_base + lid < quads) {
        qnp_kv[v_dst + q_base + lid] = pack_i8x4(
          qnp_q[4u * lid],
          qnp_q[4u * lid + 1u],
          qnp_q[4u * lid + 2u],
          qnp_q[4u * lid + 3u],
        );
      }
      if (lid == 0u) {
        let sc0 = qnp_abs[0];
        let sc1 = select(0.0, qnp_abs[32], dim0 + 32u < hd);
        qnp_sc[vs_dst + sp] = pack2x16float(vec2(sc0, sc1));
      }
      if (sp + 1u < sc_pairs) {
        workgroupBarrier();
      }
    }
    return;
  }

  let is_k = head >= heads;
  let eps = bitcast<f32>(p.d);
  let base = compact * stride + head * hd;
  let w_off = select(0u, hd, is_k);

  if (hd == 128u && rope_dim == 128u) {
    let i0 = select(lid, 2u * lid, no_norm);
    let i1 = select(lid + 64u, 2u * lid + 1u, no_norm);
    let x0 = qnp_x[base + i0];
    let x1 = qnp_x[base + i1];
    // The reduction (and its barrier) always runs; no_norm only ignores its result.
    let inv = select(inverseSqrt(sum64(x0 * x0 + x1 * x1, lid) / 128.0 + eps), 1.0, no_norm);
    let tbl = pos * 128u;
    let co = qnp_rope[tbl + lid];
    let si = qnp_rope[tbl + 64u + lid];
    let w0 = select(qnp_w[w_off + lid], 1.0, no_norm);
    let w1 = select(qnp_w[w_off + 64u + lid], 1.0, no_norm);
    var r0: f32;
    var r1: f32;
    if (rope_first) {
      let a0 = x0 * inv;
      let a1 = x1 * inv;
      r0 = (a0 * co - a1 * si) * w0;
      r1 = (a1 * co + a0 * si) * w1;
    } else {
      let a0 = x0 * inv * w0;
      let a1 = x1 * inv * w1;
      r0 = a0 * co - a1 * si;
      r1 = a1 * co + a0 * si;
    }
    if (!is_k) {
      qnp_x[base + i0] = r0;
      qnp_x[base + i1] = r1;
      return;
    }
    qnp_tmp[i0] = r0;
    qnp_tmp[i1] = r1;
    workgroupBarrier();
  } else {
    var ss = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = qnp_x[base + i];
      qnp_tmp[i] = v;
      ss += v * v;
    }
    // The reduction (and its barrier) always runs; no_norm only ignores its result.
    let inv = select(inverseSqrt(sum64(ss, lid) / f32(hd) + eps), 1.0, no_norm);
    workgroupBarrier();
    if (rope_first) {
      let half = rope_dim / 2u;
      let tbl = pos * rope_dim;
      for (var i = lid; i < hd; i += 64u) {
        qnp_tmp[i] *= inv;
      }
      workgroupBarrier();
      for (var i = lid; i < half; i += 64u) {
        let i0 = select(i, 2u * i, no_norm);
        let i1 = select(i + half, 2u * i + 1u, no_norm);
        let x0 = qnp_tmp[i0];
        let x1 = qnp_tmp[i1];
        let co = qnp_rope[tbl + i];
        let si = qnp_rope[tbl + half + i];
        qnp_tmp[i0] = x0 * co - x1 * si;
        qnp_tmp[i1] = x1 * co + x0 * si;
      }
      workgroupBarrier();
      for (var i = lid; i < hd; i += 64u) {
        let v = qnp_tmp[i] * select(qnp_w[w_off + i], 1.0, no_norm);
        qnp_tmp[i] = v;
        if (!is_k) {
          qnp_x[base + i] = v;
        }
      }
    } else {
      for (var i = lid; i < hd; i += 64u) {
        qnp_tmp[i] = qnp_tmp[i] * inv * select(qnp_w[w_off + i], 1.0, no_norm);
      }
      workgroupBarrier();
      let half = rope_dim / 2u;
      let tbl = pos * rope_dim;
      for (var i = lid; i < half; i += 64u) {
        let i0 = select(i, 2u * i, no_norm);
        let i1 = select(i + half, 2u * i + 1u, no_norm);
        let x0 = qnp_tmp[i0];
        let x1 = qnp_tmp[i1];
        let co = qnp_rope[tbl + i];
        let si = qnp_rope[tbl + half + i];
        qnp_tmp[i0] = x0 * co - x1 * si;
        qnp_tmp[i1] = x1 * co + x0 * si;
      }
      workgroupBarrier();
      if (!is_k) {
        for (var i = lid; i < hd; i += 64u) {
          qnp_x[base + i] = qnp_tmp[i];
        }
      }
    }
    if (!is_k) {
      return;
    }
  }

  let kh = head - heads;
  let k_dst = kv_lane + kh * quads * cols + pos;
  let ks_dst = sc_lane + kh * sc_pairs * cols + pos;
  let half_off = lid & 32u;
  let sub = lid & 31u;
  for (var sp = 0u; sp < sc_pairs; sp++) {
    let dim0 = sp * 64u;
    let valid = (dim0 + lid) < hd;
    var val = 0.0;
    if (valid) {
      val = qnp_tmp[dim0 + lid];
    }
    let amax = max32(abs(val), lid);
    let sc = half_scale(amax);
    let inv = select(0.0, 1.0 / sc, sc > 0.0);
    qnp_q[lid] = clamp(i32(round(val * inv)), -127, 127);
    if (sub == 0u) {
      qnp_abs[half_off] = sc;
    }
    workgroupBarrier();
    let q_base = sp * 16u;
    if (lid < 16u && q_base + lid < quads) {
      qnp_kv[k_dst + (q_base + lid) * cols] = pack_i8x4(
        qnp_q[4u * lid],
        qnp_q[4u * lid + 1u],
        qnp_q[4u * lid + 2u],
        qnp_q[4u * lid + 3u],
      );
    }
    if (lid == 0u) {
      let sc0 = qnp_abs[0];
      let sc1 = select(0.0, qnp_abs[32], dim0 + 32u < hd);
      qnp_sc[ks_dst + sp * cols] = pack2x16float(vec2(sc0, sc1));
    }
    if (sp + 1u < sc_pairs) {
      workgroupBarrier();
    }
  }
}

@group(0) @binding(5) var<storage, read> at_sc: array<u32>;

var<workgroup> q0v: array<vec4<f32>, 32>;
var<workgroup> q1v: array<vec4<f32>, 32>;
var<workgroup> vsc: array<vec2<u32>, 256>;
var<workgroup> rv0q: array<vec4<f32>, 256>;
var<workgroup> rv1q: array<vec4<f32>, 256>;

// GQA-paired batched attention over per-32-element Q8_0 KV cache (47% less KV bandwidth and VRAM
// than F16). Writes the same `at_part`/`at_o` layout as `attend_b` so `combine_b` is reused.
// a: max_n, b: hd (multiple of 32, <= 128), c: scale bits, d: cols, e: group (1 or 2), f: stride,
// g: lane_map, h: heads | (tpw << 16).
// Grid: (ceil(max_n / (tpw * 256)), kv_heads, n_active).
@compute @workgroup_size(256)
fn attend_b_q8(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  let phys = (p.g >> (4u * lane)) & 0xfu;
  let hd = p.b;
  let quads = hd / 4u;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let stride = p.f;
  let heads = p.h & 0xffffu;
  let tpw = max(p.h >> 16u, 1u);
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
  let parts = (p.a + part_keys - 1u) / part_keys;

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
      let d = 4u * lid;
      q0v[lid] = vec4(
        to_half(at_q[qb0 + d]),
        to_half(at_q[qb0 + d + 1u]),
        to_half(at_q[qb0 + d + 2u]),
        to_half(at_q[qb0 + d + 3u]),
      );
      q1v[lid] = vec4(
        to_half(at_q[qb1 + d]),
        to_half(at_q[qb1 + d + 1u]),
        to_half(at_q[qb1 + d + 2u]),
        to_half(at_q[qb1 + d + 3u]),
      );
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
          var b0 = 0.0;
          var b1 = 0.0;
          let k0w = vec4<f32>(unpack4xI8(at_kv[kp + q_lo * cols]));
          let k1w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 1u) * cols]));
          let k2w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 2u) * cols]));
          let k3w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 3u) * cols]));
          let k4w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 4u) * cols]));
          let k5w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 5u) * cols]));
          let k6w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 6u) * cols]));
          let k7w = vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + 7u) * cols]));
          b0 = dot(q0v[q_lo], k0w) + dot(q0v[q_lo + 1u], k1w)
            + dot(q0v[q_lo + 2u], k2w) + dot(q0v[q_lo + 3u], k3w)
            + dot(q0v[q_lo + 4u], k4w) + dot(q0v[q_lo + 5u], k5w)
            + dot(q0v[q_lo + 6u], k6w) + dot(q0v[q_lo + 7u], k7w);
          b1 = dot(q1v[q_lo], k0w) + dot(q1v[q_lo + 1u], k1w)
            + dot(q1v[q_lo + 2u], k2w) + dot(q1v[q_lo + 3u], k3w)
            + dot(q1v[q_lo + 4u], k4w) + dot(q1v[q_lo + 5u], k5w)
            + dot(q1v[q_lo + 6u], k6w) + dot(q1v[q_lo + 7u], k7w);
          acc0 += b0 * ks.x;
          acc1 += b1 * ks.x;
          if (q_lo + 8u < quads) {
            let q_hi = q_lo + 8u;
            let h0w = vec4<f32>(unpack4xI8(at_kv[kp + q_hi * cols]));
            let h1w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 1u) * cols]));
            let h2w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 2u) * cols]));
            let h3w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 3u) * cols]));
            let h4w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 4u) * cols]));
            let h5w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 5u) * cols]));
            let h6w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 6u) * cols]));
            let h7w = vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + 7u) * cols]));
            let c0 = dot(q0v[q_hi], h0w) + dot(q0v[q_hi + 1u], h1w)
              + dot(q0v[q_hi + 2u], h2w) + dot(q0v[q_hi + 3u], h3w)
              + dot(q0v[q_hi + 4u], h4w) + dot(q0v[q_hi + 5u], h5w)
              + dot(q0v[q_hi + 6u], h6w) + dot(q0v[q_hi + 7u], h7w);
            let c1 = dot(q1v[q_hi], h0w) + dot(q1v[q_hi + 1u], h1w)
              + dot(q1v[q_hi + 2u], h2w) + dot(q1v[q_hi + 3u], h3w)
              + dot(q1v[q_hi + 4u], h4w) + dot(q1v[q_hi + 5u], h5w)
              + dot(q1v[q_hi + 6u], h6w) + dot(q1v[q_hi + 7u], h7w);
            acc0 += c0 * ks.y;
            acc1 += c1 * ks.y;
          }
        }
        x0 = acc0 * scale;
        x1 = acc1 * scale;

        let vsp = vs0 + (j0 + lid) * vs_stride;
        let vs01 = at_sc[vsp];
        var vs23 = 0u;
        if (sc_pairs > 1u) {
          vs23 = at_sc[vsp + 1u];
        }
        vsc[lid] = vec2(vs01, vs23);
      }

      let mv = reduce256_pair(x0, x1, lid, true);
      let mt0 = mv.x;
      let mt1 = mv.y;
      let e0 = select(0.0, exp(x0 - mt0), lid < n);
      let e1 = select(0.0, exp(x1 - mt1), lid < n);
      s0[lid] = e0;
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
          o0 += (s0[j] * sc0) * w0
            + (s0[j + step] * sc1) * w1
            + (s0[j + 2u * step] * sc2) * w2
            + (s0[j + 3u * step] * sc3) * w3;
          o1 += (s1[j] * sc0) * w0
            + (s1[j + step] * sc1) * w1
            + (s1[j + 2u * step] * sc2) * w2
            + (s1[j + 3u * step] * sc3) * w3;
        }
        for (; j < n; j += step) {
          let wv = vec4<f32>(unpack4xI8(at_kv[vp + j * kv_quads]));
          let sc = unpack2x16float(vsc[j][v_word])[v_lane];
          o0 += (s0[j] * sc) * wv;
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
        let nm0 = max(m0, mt0);
        let a0 = select(0.0, exp(m0 - nm0), l0 > 0.0);
        let b0 = select(0.0, exp(mt0 - nm0), lt0 > 0.0);
        acc_o0 = acc_o0 * a0 + o0 * b0;
        l0 = l0 * a0 + lt0 * b0;
        m0 = nm0;

        let nm1 = max(m1, mt1);
        let a1 = select(0.0, exp(m1 - nm1), l1 > 0.0);
        let b1 = select(0.0, exp(mt1 - nm1), lt1 > 0.0);
        acc_o1 = acc_o1 * a1 + o1 * b1;
        l1 = l1 * a1 + lt1 * b1;
        m1 = nm1;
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
        let o_base0 = (lane * heads + h0) * hd + 4u * lid;
        let o_base1 = (lane * heads + h1) * hd + 4u * lid;
        let inv0 = 1.0 / l0;
        let inv1 = 1.0 / l1;
        at_o[o_base0] = t0.x * inv0;
        at_o[o_base0 + 1u] = t0.y * inv0;
        at_o[o_base0 + 2u] = t0.z * inv0;
        at_o[o_base0 + 3u] = t0.w * inv0;
        at_o[o_base1] = t1.x * inv1;
        at_o[o_base1 + 1u] = t1.y * inv1;
        at_o[o_base1 + 2u] = t1.z * inv1;
        at_o[o_base1 + 3u] = t1.w * inv1;
      } else {
        at_part[p0 + 4u * lid] = t0.x;
        at_part[p0 + 4u * lid + 1u] = t0.y;
        at_part[p0 + 4u * lid + 2u] = t0.z;
        at_part[p0 + 4u * lid + 3u] = t0.w;
        at_part[p1 + 4u * lid] = t1.x;
        at_part[p1 + 4u * lid + 1u] = t1.y;
        at_part[p1 + 4u * lid + 2u] = t1.z;
        at_part[p1 + 4u * lid + 3u] = t1.w;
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

  // General GQA fallback (`group != 2`).
  for (var qh = 0u; qh < group; qh++) {
    let h = kv * group + qh;
    let qb = lane * stride + h * hd;
    if (lid < quads) {
      let d = 4u * lid;
      q0v[lid] = vec4(
        to_half(at_q[qb + d]),
        to_half(at_q[qb + d + 1u]),
        to_half(at_q[qb + d + 2u]),
        to_half(at_q[qb + d + 3u]),
      );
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
          var b0 = 0.0;
          for (var i = 0u; i < 8u; i++) {
            b0 += dot(q0v[q_lo + i], vec4<f32>(unpack4xI8(at_kv[kp + (q_lo + i) * cols])));
          }
          acc += b0 * ks.x;
          if (q_lo + 8u < quads) {
            let q_hi = q_lo + 8u;
            var b1 = 0.0;
            for (var i = 0u; i < 8u; i++) {
              b1 += dot(q0v[q_hi + i], vec4<f32>(unpack4xI8(at_kv[kp + (q_hi + i) * cols])));
            }
            acc += b1 * ks.y;
          }
        }
        x = acc * scale;
        let vsp = vs0 + (j0 + lid) * vs_stride;
        let vs01 = at_sc[vsp];
        var vs23 = 0u;
        if (sc_pairs > 1u) {
          vs23 = at_sc[vsp + 1u];
        }
        vsc[lid] = vec2(vs01, vs23);
      }
      let mt = reduce256(x, lid, true);
      let e = select(0.0, exp(x - mt), lid < n);
      s0[lid] = e;
      let lt = reduce256(e, lid, false);
      var o = vec4(0.0);
      if (g < groups) {
        let vp = v0 + j0 * kv_quads + c;
        let v_word = blk_v >> 1u;
        let v_lane = blk_v & 1u;
        for (var j = g; j < n; j += groups) {
          let wv = vec4<f32>(unpack4xI8(at_kv[vp + j * kv_quads]));
          let sc = unpack2x16float(vsc[j][v_word])[v_lane];
          o += (s0[j] * sc) * wv;
        }
      }
      if (t == 0u) {
        m = mt;
        l = lt;
        acc_o = o;
      } else {
        let nm = max(m, mt);
        let a = select(0.0, exp(m - nm), l > 0.0);
        let b = select(0.0, exp(mt - nm), lt > 0.0);
        acc_o = acc_o * a + o * b;
        l = l * a + lt * b;
        m = nm;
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
        let at = (lane * heads + h) * hd + 4u * lid;
        let inv = 1.0 / l;
        at_o[at] = t_sum.x * inv;
        at_o[at + 1u] = t_sum.y * inv;
        at_o[at + 2u] = t_sum.z * inv;
        at_o[at + 3u] = t_sum.w * inv;
      } else {
        at_part[part + 4u * lid] = t_sum.x;
        at_part[part + 4u * lid + 1u] = t_sum.y;
        at_part[part + 4u * lid + 2u] = t_sum.z;
        at_part[part + 4u * lid + 3u] = t_sum.w;
      }
    }
    if (lid == 0u) {
      at_part[part + hd] = m;
      at_part[part + hd + 1u] = l;
    }
    workgroupBarrier();
  }
}
