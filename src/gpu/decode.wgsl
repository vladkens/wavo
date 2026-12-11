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
  // row.
  src: u32,
  stride: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> at_q: array<f32>;
@group(0) @binding(1) var<storage, read> at_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> at_part: array<f32>;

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

// Workgroup (c, h, r): head h's query of row src + r (`stride` floats apart; R rows) against its
// keys c·KEYS.. up to n − R + 1 + r (causal: the last row reads n), those of K/V head h / group: the
// scores' maximum m, the sum l of exp(score − m) and the sum of exp(score − m)·V, as part
// [r][h][c][head_dim + 2]: the sums of V, then m and l. `combine` merges the parts of each head of
// each row. The query is rounded to f16, as the reference's flash attention stores it.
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
  let k0 = kv * pairs * p.cols;
  let v_stride = num_workgroups.y / group * pairs;
  let v0 = v_stride * p.cols + kv * pairs;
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
    var acc = 0.0;
    for (var i = 0u; i < pairs; i++) {
      let k = unpack2x16float(at_kv[k0 + i * p.cols + j0 + lid]);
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
    for (var j = g; j < n; j += groups) {
      o += s[j] * unpack2x16float(at_kv[v0 + (j0 + j) * v_stride + c]);
    }
  }
  rv[lid] = o;
  workgroupBarrier();
  let part = ((r * num_workgroups.y + h) * ((p.n + KEYS - 1u) / KEYS) + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += rv[k * pairs + lid];
    }
    at_part[part + 2u * lid] = t.x;
    at_part[part + 2u * lid + 1u] = t.y;
  }
  if (lid == 0u) {
    at_part[part + hd] = m;
    at_part[part + hd + 1u] = l;
  }
}

@group(0) @binding(0) var<storage, read> cb_part: array<f32>;
@group(0) @binding(1) var<storage, read_write> cb_o: array<f32>;

// One workgroup per head and row: attend's parts rescaled to their common maximum, summed and
// normalized into o [rows][heads · head_dim] from row src on.
@compute @workgroup_size(64)
fn combine(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let parts = (p.n + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let base = head * parts * (hd + 2u);
  var m = -3.0e38;
  for (var c = 0u; c < parts; c++) {
    m = max(m, cb_part[base + c * (hd + 2u) + hd]);
  }
  var l = 0.0;
  for (var c = 0u; c < parts; c++) {
    let at = base + c * (hd + 2u) + hd;
    l += exp(cb_part[at] - m) * cb_part[at + 1u];
  }
  for (var i = lid; i < hd; i += 64u) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let at = base + c * (hd + 2u);
      o += exp(cb_part[at + hd] - m) * cb_part[at + i];
    }
    cb_o[(p.src * num_workgroups.x + head) * hd + i] = o / l;
  }
}

@group(0) @binding(0) var<storage, read> pk_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pk_y: array<u32>;

// n rows of x, each K then V (2·d floats from src + j·stride), into the cache at positions col..:
// pair i of row j is x[2i], x[2i + 1] (of V for i ≥ d/2). One row: a thread per pair; more: 64
// rows × 4 pairs per workgroup, so the transposed K is written in runs of 64 positions.
@compute @workgroup_size(256)
fn pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  var i = wg.x * 256u + lid;
  var j = 0u;
  if (p.n > 1u) {
    i = wg.y * 4u + lid / 64u;
    j = wg.x * 64u + lid % 64u;
  }
  let half = p.dim / 2u;
  if (i >= p.dim || j >= p.n) {
    return;
  }
  let x = p.src + j * p.stride + 2u * i;
  var at = i * p.cols + p.col + j;
  if (i >= half) {
    at = half * p.cols + (p.col + j) * half + i - half;
  }
  pk_y[at] = pack2x16float(vec2(to_half(pk_x[x]), to_half(pk_x[x + 1u])));
}

// gemm.wgsl's rounding to the nearest f16: pack2x16float truncates on DX12 (RTX 4060).
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}
