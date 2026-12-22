// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Decoder kernels: attention of one query per head (or of a row of queries per head, each to the
// keys up to its own position) over an F16 K/V cache, split over workgroups of keys, and F32 rows
// packed into such a cache. A cache of `cols` positions with d
// dims (all heads) holds f16 pairs: K transposed, word i·cols + j for pair i of position j, then
// V by position, word (d/2)·cols + j·d/2 + i. With K transposed, the threads of `attend` (one key
// each) read consecutive words.

struct Params {
  // attend: keys; pack: rows.
  n: u32,
  // attend: dims per head; pack: d.
  dim: u32,
  scale: f32,
  // The cache's positions.
  cols: u32,
  // pack: the position of the first row; attend: query heads per K/V head (grouped-query
  // attention), 0 or 1 for one each.
  col: u32,
  // pack: the first source float; attend: the first query row. Then floats per source (query)
  // row, and the base u32 offset into the KV cache (0 for single-lane caches).
  src: u32,
  stride: u32,
  kv_off: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> at_q: array<f32>;
@group(0) @binding(1) var<storage, read> at_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> at_part: array<f32>;
@group(0) @binding(3) var<storage, read_write> at_o: array<f32>;

// Keys per workgroup.
const KEYS: u32 = 256u;

// A key per thread, head_dim up to 128.
var<workgroup> q: array<f32, 128>;
var<workgroup> s: array<f32, 256>;
var<workgroup> red: array<f32, 256>;
var<workgroup> rv: array<vec2<f32>, 256>;

// Sum (or max) over the 256-thread workgroup. subgroup.wgsl has the fast version.
fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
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

// Sum (or max) over a 128-thread workgroup. subgroup.wgsl has the fast version.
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

// Workgroup (c, h, r): head h's query of row src + r (`stride` floats apart; R rows) against its
// keys c·KEYS.. up to n − R + 1 + r (causal: the last row reads n), those of K/V head h / group: the
// scores' maximum m, the sum l of exp(score − m) and the sum of exp(score − m)·V, as part
// [r][h][c][head_dim + 2]: the sums of V, then m and l. `combine` merges the parts of each head of
// each row; with one part per head (n ≤ KEYS) the workgroup writes o itself, as `combine` would.
// The query is rounded to f16, as the reference's flash attention stores it.
@compute @workgroup_size(256)
fn attend(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let pairs = hd / 2u;
  let h = wg.y;
  let r = wg.z;
  let group = max(p.col, 1u);
  let kv = h / group;
  let k0 = p.kv_off + kv * pairs * p.cols;
  let v_stride = num_workgroups.y / group * pairs;
  let v0 = p.kv_off + v_stride * p.cols + kv * pairs;
  for (var i = lid; i < hd; i += 256u) {
    q[i] = to_half(at_q[(p.src + r) * p.stride + h * hd + i]);
  }
  workgroupBarrier();
  let j0 = wg.x * KEYS;
  let keys = p.n + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  var x = -3.0e38;
  if (lid < n) {
    // 8 loads in flight at a time, summed in order.
    var acc = 0.0;
    let kp = k0 + j0 + lid;
    var i = 0u;
    for (; i + 7u < pairs; i += 8u) {
      let kv0 = unpack2x16float(at_kv[kp + i * p.cols]);
      let kv1 = unpack2x16float(at_kv[kp + (i + 1u) * p.cols]);
      let kv2 = unpack2x16float(at_kv[kp + (i + 2u) * p.cols]);
      let kv3 = unpack2x16float(at_kv[kp + (i + 3u) * p.cols]);
      let kv4 = unpack2x16float(at_kv[kp + (i + 4u) * p.cols]);
      let kv5 = unpack2x16float(at_kv[kp + (i + 5u) * p.cols]);
      let kv6 = unpack2x16float(at_kv[kp + (i + 6u) * p.cols]);
      let kv7 = unpack2x16float(at_kv[kp + (i + 7u) * p.cols]);
      acc += q[2u * i] * kv0.x + q[2u * i + 1u] * kv0.y;
      acc += q[2u * i + 2u] * kv1.x + q[2u * i + 3u] * kv1.y;
      acc += q[2u * i + 4u] * kv2.x + q[2u * i + 5u] * kv2.y;
      acc += q[2u * i + 6u] * kv3.x + q[2u * i + 7u] * kv3.y;
      acc += q[2u * i + 8u] * kv4.x + q[2u * i + 9u] * kv4.y;
      acc += q[2u * i + 10u] * kv5.x + q[2u * i + 11u] * kv5.y;
      acc += q[2u * i + 12u] * kv6.x + q[2u * i + 13u] * kv6.y;
      acc += q[2u * i + 14u] * kv7.x + q[2u * i + 15u] * kv7.y;
    }
    for (; i < pairs; i++) {
      let k = unpack2x16float(at_kv[kp + i * p.cols]);
      acc += q[2u * i] * k.x + q[2u * i + 1u] * k.y;
    }
    x = acc * p.scale;
  }
  let m = reduce(x, lid, true);
  var e = 0.0;
  if (lid < n) {
    e = exp(x - m);
  }
  s[lid] = e;
  let l = reduce(e, lid, false);
  // Thread (g, c) sums V pair c over keys g, g + groups, ...
  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    // 4 loads in flight at a time, summed in order.
    let vp = v0 + j0 * v_stride + c;
    var j = g;
    let step = groups;
    for (; j + 3u * step < n; j += 4u * step) {
      let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
      let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
      let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
      let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
      o += s[j] * w0 + s[j + step] * w1 + s[j + 2u * step] * w2 + s[j + 3u * step] * w3;
    }
    for (; j < n; j += step) {
      o += s[j] * unpack2x16float(at_kv[vp + j * v_stride]);
    }
  }
  rv[lid] = o;
  workgroupBarrier();
  let parts = (p.n + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let at = ((p.src + r) * num_workgroups.y + h) * hd + 2u * lid;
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
}

@group(0) @binding(0) var<storage, read> cb_part: array<f32>;
@group(0) @binding(1) var<storage, read_write> cb_o: array<f32>;

var<workgroup> cb_w: array<f32, 256>;

// One workgroup per head and row: attend's parts rescaled to their common maximum, summed and
// normalized into o [rows][heads · head_dim] from row src on.
@compute @workgroup_size(128)
fn combine(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let parts = (p.n + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let base = head * parts * (hd + 2u);
  let stride = hd + 2u;
  if (parts == 1u) {
    for (var i = lid; i < hd; i += 128u) {
      cb_o[(p.src * num_workgroups.x + head) * hd + i] = cb_part[base + i] / cb_part[base + hd + 1u];
    }
    return;
  }
  if (parts <= 128u) {
    var mc = -3.0e38;
    var lc = 0.0;
    if (lid < parts) {
      let at = base + lid * stride + hd;
      mc = cb_part[at];
      lc = cb_part[at + 1u];
    }
    let m = reduce128(mc, lid, true);
    let w = select(0.0, exp(mc - m), lid < parts);
    cb_w[lid] = w;
    let inv = 1.0 / reduce128(w * lc, lid, false);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        o += cb_w[c] * cb_part[base + c * stride + i];
      }
      cb_o[(p.src * num_workgroups.x + head) * hd + i] = o * inv;
    }
    return;
  }
  if (parts > 256u) {
    if (lid == 0u) {
      var m = -3.0e38;
      for (var c = 0u; c < parts; c++) {
        m = max(m, cb_part[base + c * stride + hd]);
      }
      var l = 0.0;
      for (var c = 0u; c < parts; c++) {
        let at = base + c * stride + hd;
        l += exp(cb_part[at] - m) * cb_part[at + 1u];
      }
      cb_w[0] = m;
      cb_w[1] = 1.0 / l;
    }
    workgroupBarrier();
    let m = cb_w[0];
    let inv = cb_w[1];
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let w = exp(cb_part[base + c * stride + hd] - m) * inv;
        o += w * cb_part[base + c * stride + i];
      }
      cb_o[(p.src * num_workgroups.x + head) * hd + i] = o;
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
      o += cb_w[c] * cb_part[base + c * stride + i];
    }
    cb_o[(p.src * num_workgroups.x + head) * hd + i] = o;
  }
}

@group(0) @binding(0) var<storage, read> pk_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pk_y: array<u32>;

var<workgroup> pk_tile: array<u32, 272>;

// n rows of x, each K then V (2·d floats from src + j·stride), into the cache at positions col..:
// pair i of row j is x[2i], x[2i + 1] (of V for i ≥ d/2). One row: a thread per pair; more:
// 16 rows × 16 pairs per workgroup, reading coalesced along pairs and transposing K in LDS so
// both reads and writes are coalesced.
@compute @workgroup_size(256)
fn pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.dim / 2u;
  if (p.n == 1u) {
    let i = wg.x * 256u + lid;
    if (i >= p.dim) {
      return;
    }
    let x = p.src + 2u * i;
    var at = i * p.cols + p.col;
    if (i >= half) {
      at = half * p.cols + p.col * half + i - half;
    }
    pk_y[p.kv_off + at] = pack2x16float(vec2(to_half(pk_x[x]), to_half(pk_x[x + 1u])));
    return;
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let j0 = wg.x * 16u;
  let i0 = wg.y * 16u;
  let jr = j0 + ty;
  let ir = i0 + tx;
  var packed = 0u;
  if (jr < p.n && ir < p.dim) {
    let x = p.src + jr * p.stride + 2u * ir;
    packed = pack2x16float(vec2(to_half(pk_x[x]), to_half(pk_x[x + 1u])));
  }
  if (i0 >= half) {
    if (jr < p.n && ir < p.dim) {
      pk_y[p.kv_off + half * p.cols + (p.col + jr) * half + ir - half] = packed;
    }
    return;
  }
  if (i0 + 15u < half) {
    pk_tile[ty * 17u + tx] = packed;
    workgroupBarrier();
    let iw = i0 + ty;
    let jw = j0 + tx;
    if (jw < p.n && iw < p.dim) {
      pk_y[p.kv_off + iw * p.cols + p.col + jw] = pk_tile[tx * 17u + ty];
    }
    return;
  }
  if (jr < p.n && ir < p.dim) {
    var at = ir * p.cols + p.col + jr;
    if (ir >= half) {
      at = half * p.cols + (p.col + jr) * half + ir - half;
    }
    pk_y[p.kv_off + at] = packed;
  }
}

// gemm.wgsl's rounding to the nearest f16: pack2x16float truncates on DX12 (RTX 4060).
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}
