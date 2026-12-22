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

// Per-lane Q/K RMSNorm + NeoX RoPE (in place on `qkv`) and F16 KV pack into contiguous
// `[lanes][cols][kv]` cache. Supports `rope_first` via bit 31 of `p.g` (`rope_first = (p.g >> 31u) != 0u`).
// a: heads, b: kv_heads, c: hd (<= 256), d: eps bits, e: cols, f: stride, g: active_mask | (rope_first << 31),
// h: rope_dim (<= hd, 0 disables RoPE).
// Grid: (heads + 2 * kv_heads, batch, 1).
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
  let active_mask = p.g & 0x7fffffffu;
  let rope_first = (p.g >> 31u) != 0u;
  let rope_dim = p.h;
  let lane = wg.y;
  if (((active_mask >> lane) & 1u) == 0u) {
    return;
  }
  let head = wg.x;
  let pos = qnp_pos[lane];
  let pairs = hd / 2u;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = lane * 2u * kv_pairs * cols;

  // V head: copy/pack directly into `[lanes][cols][kv]` V section.
  if (head >= heads + kv_heads) {
    let vh = head - (heads + kv_heads);
    let src = lane * stride + (heads + kv_heads + vh) * hd;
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
  let base = lane * stride + head * hd;
  let w_off = select(0u, hd, is_k);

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
// For `group == 2` (MOSS / Qwen3), each workgroup loads a KV head once and computes both Q heads
// `2*kv` and `2*kv + 1` in registers (cutting KV DRAM traffic in half).
// a: max_n, b: hd (<= 128), c: scale bits, d: cols, e: group (1 or 2), f: stride, g: active_mask,
// h: heads.
// Grid: (ceil(max_n / 256), kv_heads, batch).
@compute @workgroup_size(256)
fn attend_b(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  if (((p.g >> lane) & 1u) == 0u) {
    return;
  }
  let hd = p.b;
  let pairs = hd / 2u;
  let scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let stride = p.f;
  let heads = p.h;
  let kv_heads = num_workgroups.y;
  let kv = wg.y;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = lane * 2u * kv_pairs * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v0 = kv_lane + kv_pairs * cols + kv * pairs;
  let j0 = wg.x * KEYS;
  let keys = at_pos[lane] + 1u;
  let parts = (p.a + KEYS - 1u) / KEYS;
  let n = select(0u, min(keys - j0, KEYS), keys > j0);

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

    let m0 = reduce256(x0, lid, true);
    let m1 = reduce256(x1, lid, true);
    let e0 = select(0.0, exp(x0 - m0), lid < n);
    let e1 = select(0.0, exp(x1 - m1), lid < n);
    s0[lid] = e0;
    s1[lid] = e1;
    let l0 = reduce256(e0, lid, false);
    let l1 = reduce256(e1, lid, false);

    let groups = 256u / pairs;
    let c = lid % pairs;
    let g = lid / pairs;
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
    rv0[lid] = o0;
    rv1[lid] = o1;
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
    let m = reduce256(x, lid, true);
    let e = select(0.0, exp(x - m), lid < n);
    s0[lid] = e;
    let l = reduce256(e, lid, false);
    var o = vec2(0.0);
    if (g < groups) {
      let vp = v0 + j0 * kv_pairs + c;
      for (var j = g; j < n; j += groups) {
        o += s0[j] * unpack2x16float(at_kv[vp + j * kv_pairs]);
      }
    }
    rv0[lid] = o;
    workgroupBarrier();
    let part = ((lane * heads + h) * parts + wg.x) * (hd + 2u);
    if (lid < pairs) {
      var t = vec2(0.0);
      for (var k = 0u; k < groups; k++) {
        t += rv0[k * pairs + lid];
      }
      if (parts == 1u) {
        let at = (lane * heads + h) * hd + 2u * lid;
        at_o[at] = t.x / l;
        at_o[at + 1u] = t.y / l;
      } else {
        at_part[part + 2u * lid] = t.x;
        at_part[part + 2u * lid + 1u] = t.y;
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

// Merges `attend_b` parts for all active lanes when `max_n > KEYS`.
// a: max_n, b: hd, g: active_mask. Grid: (heads, batch, 1).
// Requires `parts = ceil(max_n / KEYS) <= 256`.
@compute @workgroup_size(128)
fn combine_b(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.y;
  if (((p.g >> lane) & 1u) == 0u) {
    return;
  }
  let hd = p.b;
  let heads = num_workgroups.x;
  let parts = (p.a + KEYS - 1u) / KEYS;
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
