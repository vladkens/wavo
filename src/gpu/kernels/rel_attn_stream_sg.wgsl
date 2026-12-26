// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup fast path for `Pass::rel_attn_stream` at head_dim = 128: two queries per 64-thread
// workgroup (one query per 32 lanes, vec4<f32> per lane), 2-key unrolled online exp2 softmax,
// zero workgroup barriers, zero LDS. Works identically on Wave32 (e.g. RADV cswave32) and Wave64.
// A dispatch with t == 0 is a probe: it writes (subgroup_size, num_subgroups) to ra_o[0].xy.

struct Kv4 {
  k: vec4<f32>,
  v: vec4<f32>,
}

fn load_kv4(j: u32, t_cache: u32, ch4: u32, h4: u32, sl: u32) -> Kv4 {
  if (j < t_cache) {
    let off = j * ch4 + h4 + sl;
    return Kv4(ra_kc[off], ra_vc[off]);
  }
  let off = (j - t_cache) * 4u * ch4 + h4 + sl;
  return Kv4(ra_qkv[off + ch4], ra_qkv[off + 2u * ch4]);
}

fn sum32(v: f32) -> f32 {
  var r = v + subgroupShuffleXor(v, 1u);
  r += subgroupShuffleXor(r, 2u);
  r += subgroupShuffleXor(r, 4u);
  r += subgroupShuffleXor(r, 8u);
  return r + subgroupShuffleXor(r, 16u);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  let half = lid >> 5u;
  let sl = lid & 31u;
  if (p.t == 0u) {
    let aligned = subgroupAll((sg_lane & 31u) == sl && subgroupShuffle(half, sg_lane & ~31u) == half);
    if (lid == 0u) {
      ra_o[0] = vec4(select(0.0, f32(width), aligned), f32(count), 0.0, 0.0);
    }
    return;
  }
  let qi = wg.x * 2u + half;
  if (qi >= p.t) {
    return;
  }
  let h = wg.y;
  let ch4 = p.ch >> 2u;
  let h4 = h * 32u;
  let t_cache = p.stride;
  let t_virt = t_cache + p.t;
  let first_valid = t_cache - p.pad;
  let q_base = qi * 4u * ch4 + h4;
  let p_base = (p.t - 1u - qi) * ch4 + h4;
  let ls = p.scale * 1.4426950408889634;
  let qu = ra_qkv[q_base + sl];
  let qv = ra_qkv[q_base + 3u * ch4 + sl];
  var m = -3.0e38;
  var denom = 0.0;
  var acc = vec4(0.0);
  var j = first_valid;
  for (; j + 1u < t_virt; j += 2u) {
    let j1 = j + 1u;
    let kv0 = load_kv4(j, t_cache, ch4, h4, sl);
    let kv1 = load_kv4(j1, t_cache, ch4, h4, sl);
    let d0 = dot(qu, kv0.k) + dot(qv, ra_pos[p_base + j * ch4 + sl]);
    let d1 = dot(qu, kv1.k) + dot(qv, ra_pos[p_base + j1 * ch4 + sl]);
    let s0 = sum32(d0) * ls;
    let s1 = sum32(d1) * ls;
    let nm = max(m, max(s0, s1));
    let alpha = select(0.0, exp2(m - nm), denom > 0.0);
    let e0 = exp2(s0 - nm);
    let e1 = exp2(s1 - nm);
    denom = denom * alpha + e0 + e1;
    m = nm;
    acc = acc * alpha + e0 * kv0.v + e1 * kv1.v;
  }
  if (j < t_virt) {
    let kv = load_kv4(j, t_cache, ch4, h4, sl);
    let d = dot(qu, kv.k) + dot(qv, ra_pos[p_base + j * ch4 + sl]);
    let score = sum32(d) * ls;
    let nm = max(m, score);
    let alpha = select(0.0, exp2(m - nm), denom > 0.0);
    let beta = exp2(score - nm);
    denom = denom * alpha + beta;
    m = nm;
    acc = acc * alpha + beta * kv.v;
  }
  if (denom > 0.0) {
    ra_o[qi * ch4 + h4 + sl] = acc / denom;
  }
}
