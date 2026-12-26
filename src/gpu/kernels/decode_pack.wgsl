// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Packs K (transposed) and V (row-major) F32 rows into an F16 KV cache.

var<workgroup> pk_tile: array<u32, 272>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.dim / 2u;
  if (p.rows == 1u) {
    let i = wg.x * 256u + lid;
    if (i >= p.dim) {
      return;
    }
    let x = p.src + 2u * i;
    var at = i * p.cols + p.col;
    if (i >= half) {
      at = half * p.cols + p.col * half + i - half;
    }
    pk_y[p.kv_off + at] = pack_half2(pk_x[x], pk_x[x + 1u]);
    return;
  }
  let tx = lid & 15u;
  let ty = lid >> 4u;
  let j0 = wg.x * 16u;
  let i0 = wg.y * 16u;
  let jr = j0 + ty;
  let ir = i0 + tx;
  var packed = 0u;
  if (jr < p.rows && ir < p.dim) {
    let x = p.src + jr * p.stride + 2u * ir;
    packed = pack_half2(pk_x[x], pk_x[x + 1u]);
  }
  if (i0 >= half) {
    if (jr < p.rows && ir < p.dim) {
      pk_y[p.kv_off + half * p.cols + (p.col + jr) * half + ir - half] = packed;
    }
    return;
  }
  if (i0 + 15u < half) {
    pk_tile[ty * 17u + tx] = packed;
    workgroupBarrier();
    let iw = i0 + ty;
    let jw = j0 + tx;
    if (jw < p.rows && iw < p.dim) {
      pk_y[p.kv_off + iw * p.cols + p.col + jw] = pk_tile[tx * 17u + ty];
    }
    return;
  }
  if (jr < p.rows && ir < p.dim) {
    var at = ir * p.cols + p.col + jr;
    if (ir >= half) {
      at = half * p.cols + (p.col + jr) * half + ir - half;
    }
    pk_y[p.kv_off + at] = packed;
  }
}
