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
// h: rope_dim | (rope_first << 31).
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
  let rope_dim = p.h & 0x7fffffffu;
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

  // Fast register-resident path for HD=128, full NeoX RoPE (MOSS / Qwen3): each thread owns one
  // NeoX pair `(lid, lid + 64)`, avoiding staging round-trips (0 barriers for Q, 1 for K pack).
  if (hd == 128u && rope_dim == 128u) {
    let x0 = qnp_x[base + lid];
    let x1 = qnp_x[base + lid + 64u];
    let inv = inverseSqrt(sum64(x0 * x0 + x1 * x1, lid) / 128.0 + eps);
    let tbl = pos * 128u;
    let co = qnp_rope[tbl + lid];
    let si = qnp_rope[tbl + 64u + lid];
    let w0 = qnp_w[w_off + lid];
    let w1 = qnp_w[w_off + 64u + lid];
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
      qnp_x[base + lid] = r0;
      qnp_x[base + lid + 64u] = r1;
    } else {
      qnp_tmp[lid] = r0;
      qnp_tmp[lid + 64u] = r1;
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
  let inv = inverseSqrt(sum64(ss, lid) / f32(hd) + eps);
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
      let x0 = qnp_tmp[i];
      let x1 = qnp_tmp[i + half];
      let co = qnp_rope[tbl + i];
      let si = qnp_rope[tbl + half + i];
      qnp_tmp[i] = x0 * co - x1 * si;
      qnp_tmp[i + half] = x1 * co + x0 * si;
    }
    workgroupBarrier();
    for (var i = lid; i < hd; i += 64u) {
      let v = qnp_tmp[i] * qnp_w[w_off + i];
      qnp_tmp[i] = v;
      if (!is_k) {
        qnp_x[base + i] = v;
      }
    }
  } else {
    // Multiply by learned norm weights first, then apply NeoX RoPE.
    for (var i = lid; i < hd; i += 64u) {
      qnp_tmp[i] = qnp_tmp[i] * inv * qnp_w[w_off + i];
    }
    workgroupBarrier();
    let half = rope_dim / 2u;
    let tbl = pos * rope_dim;
    for (var i = lid; i < half; i += 64u) {
      let x0 = qnp_tmp[i];
      let x1 = qnp_tmp[i + half];
      let co = qnp_rope[tbl + i];
      let si = qnp_rope[tbl + half + i];
      qnp_tmp[i] = x0 * co - x1 * si;
      qnp_tmp[i + half] = x1 * co + x0 * si;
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
      let n = select(0u, min(keys - j0, KEYS), keys > j0);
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
      let n = select(0u, min(keys - j0, KEYS), keys > j0);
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
