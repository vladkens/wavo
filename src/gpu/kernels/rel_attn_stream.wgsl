// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Streaming Transformer-XL relative-position attention over `[T_cache | T_q]` virtual keys/values.
// `ra_qkv` is `[T_q][4*ch]` (`[q+u | k_new | v_new | q+v]`), `ra_kc`/`ra_vc` are `[T_cache][ch]`,
// `ra_pos` is `[T_cache + 2*T_q - 1][ch]` (row r is rel pos `T_virt - 1 - r`), output `ra_o` is
// `[T_q][ch]`. Params: t=T_q, ch=ch, head_dim=hd, scale=1/sqrt(hd), stride=T_cache, pad=valid_cache.
// Grid: (T_q, heads, 1).

fn ra_key(j: u32, t_cache: u32, col: u32) -> f32 {
  if (j < t_cache) {
    return ra_kc[j * p.ch + col];
  }
  return ra_qkv[(j - t_cache) * 4u * p.ch + p.ch + col];
}

fn ra_val(j: u32, t_cache: u32, col: u32) -> f32 {
  if (j < t_cache) {
    return ra_vc[j * p.ch + col];
  }
  return ra_qkv[(j - t_cache) * 4u * p.ch + 2u * p.ch + col];
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let qi = wg.x;
  let h = wg.y;
  let hd = p.head_dim;
  let t_cache = p.stride;
  let t_virt = t_cache + p.t;
  let first_valid = t_cache - p.pad;
  let h_off = h * hd;
  let q_base = qi * 4u * p.ch;
  let p_base = (p.t - 1u - qi) * p.ch + h_off;
  let ls = p.scale * 1.4426950408889634;

  // Fast tiled path for head_dim <= 128: one thread per column keeps q+u, q+v, and acc in
  // registers, skips invalid cache prefix keys, and reduces 8 keys per 3 barriers using disjoint
  // row[0..1024] -> red[0..128] -> red[128..136] stages (FXC-safe, zero subgroup ops).
  if (hd <= 128u) {
    let in_hd = lid < hd;
    var qu = 0.0;
    var qv = 0.0;
    if (in_hd) {
      qu = ra_qkv[q_base + h_off + lid];
      qv = ra_qkv[q_base + 3u * p.ch + h_off + lid];
    }
    var m = -3.0e38;
    var denom = 0.0;
    var acc = 0.0;
    for (var j0 = first_valid; j0 < t_virt; j0 += 8u) {
      for (var k = 0u; k < 8u; k++) {
        let j = j0 + k;
        var d = 0.0;
        if (j < t_virt && in_hd) {
          d = qu * ra_key(j, t_cache, h_off + lid) + qv * ra_pos[p_base + j * p.ch + lid];
        }
        row[k * 128u + lid] = d;
      }
      workgroupBarrier();
      let rb = (lid >> 4u) * 128u + (lid & 15u) * 8u;
      red[lid] = ((row[rb] + row[rb + 1u]) + (row[rb + 2u] + row[rb + 3u]))
        + ((row[rb + 4u] + row[rb + 5u]) + (row[rb + 6u] + row[rb + 7u]));
      workgroupBarrier();
      if (lid < 8u) {
        let sb = lid * 16u;
        var s = 0.0;
        for (var i = 0u; i < 16u; i++) {
          s += red[sb + i];
        }
        red[128u + lid] = s * ls;
      }
      workgroupBarrier();
      let n_k = min(8u, t_virt - j0);
      var nm = m;
      for (var k = 0u; k < n_k; k++) {
        nm = max(nm, red[128u + k]);
      }
      let alpha = select(0.0, exp2(m - nm), denom > 0.0);
      m = nm;
      denom *= alpha;
      if (in_hd) {
        acc *= alpha;
      }
      for (var k = 0u; k < n_k; k++) {
        let beta = exp2(red[128u + k] - nm);
        denom += beta;
        if (in_hd) {
          acc += beta * ra_val(j0 + k, t_cache, h_off + lid);
        }
      }
    }
    if (in_hd && denom > 0.0) {
      ra_o[qi * p.ch + h_off + lid] = acc / denom;
    }
    return;
  }

  // Fallback for head_dim > 128 (up to 512): stage q+u and q+v in row[] and reduce per key.
  for (var c = lid; c < hd; c += 128u) {
    row[c] = ra_qkv[q_base + h_off + c];
    row[hd + c] = ra_qkv[q_base + 3u * p.ch + h_off + c];
  }
  workgroupBarrier();
  var m = -3.0e38;
  var denom = 0.0;
  var acc0 = 0.0;
  var acc1 = 0.0;
  for (var j = first_valid; j < t_virt; j++) {
    var dot = 0.0;
    let pr = p_base + j * p.ch;
    for (var c = lid; c < hd; c += 128u) {
      dot += row[c] * ra_key(j, t_cache, h_off + c) + row[hd + c] * ra_pos[pr + c];
    }
    red[lid] = dot;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
      if (lid < st) {
        red[lid] += red[lid + st];
      }
      workgroupBarrier();
    }
    let score = red[0] * ls;
    let nm = max(m, score);
    let alpha = select(0.0, exp2(m - nm), denom > 0.0);
    let beta = exp2(score - nm);
    denom = denom * alpha + beta;
    m = nm;
    if (lid < hd) {
      acc0 = acc0 * alpha + beta * ra_val(j, t_cache, h_off + lid);
    }
    if (lid + 128u < hd) {
      acc1 = acc1 * alpha + beta * ra_val(j, t_cache, h_off + lid + 128u);
    }
    workgroupBarrier();
  }
  if (denom > 0.0) {
    if (lid < hd) {
      ra_o[qi * p.ch + h_off + lid] = acc0 / denom;
    }
    if (lid + 128u < hd) {
      ra_o[qi * p.ch + h_off + lid + 128u] = acc1 / denom;
    }
  }
}
