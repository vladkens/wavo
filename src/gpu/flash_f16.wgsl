// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// attention.wgsl's flash attention (same Params and layouts, no relative positions) on 16×16
// cooperative matrices with f16 operands and F32 accumulators, heads of head_dim ≤ 64, a multiple of
// 4, adapted from ggml's `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp`. A workgroup of
// four subgroups takes 64 queries of one head. Per block of 32 keys it stages k and transposed v as
// f16 in shared memory; each subgroup scores its 16 queries (q fragments in registers), runs their
// softmax and adds the probabilities (rounded to f16) times v onto its output fragments, also in
// registers, rescaled through shared memory when a row's maximum grows. (Letting the maximum lag by up to 8, as
// flash.wgsl does, kept the speed but moved a GigaAM e2e-ctc token by a frame.) A dispatch with
// t == 0 is a probe: it writes the subgroup size and count to the first two floats of o.

// `compile_fast` prepends `enable` directives and `const WG` (128 at Wave32, 256 at Wave64).

struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  v_stride: u32,
  v_offset: u32,
}

var<immediate> p: Params;

alias AM = coop_mat16x16<f16, A>;
alias BM = coop_mat16x16<f16, B>;
alias CM = coop_mat16x16<f32, C>;

// Row strides of k/q (`KS`), transposed v/p (`KV`), and f32 scores (`SS`), padded against bank
// conflicts. 68 and 36 halfs (34 and 18 dwords) avoid 16-row LDS bank conflicts on RADV; NVIDIA
// (Wave32) returns garbage unless a stride is a multiple of 16 bytes, as Vulkan requires.
const KS: u32 = select(68u, 72u, WG == 128u);
const KV: u32 = select(36u, 40u, WG == 128u);
const SS: u32 = 36u;
// Four subgroups per workgroup: 128 threads at Wave32 (2 lanes/row, 16 keys), 256 at Wave64 (4
// lanes/row, 8 keys). `WG` is prepended as a `const` because function-scope `sv` sizes off `KEYS`.
const WIDTH: u32 = WG / 4u;
const KEYS: u32 = 512u / WIDTH;

@group(0) @binding(0) var<storage, read> qk: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;

// k (first the workgroup's q in 0..4352) as f16 [32][KS] at 0 (reused per iteration for p [4][16][KV]),
// and transposed v [64][KV] at VT so P·V loads columns contiguously with coopLoad<BM>.
const VT: u32 = 64u * KV;
var<workgroup> kv: array<f16, max(64u * KS, 2u * VT)>;
// Per subgroup the scores [16][SS], then an output fragment while it is rescaled or written.
var<workgroup> sc: array<f32, 64u * SS>;
// Per subgroup and row the output's factor, then the probabilities' sum.
var<workgroup> rows: array<f32, 128>;

fn put_k(i: u32, x: vec4<f32>) {
  kv[i] = f16(x.x);
  kv[i + 1u] = f16(x.y);
  kv[i + 2u] = f16(x.z);
  kv[i + 3u] = f16(x.w);
}

fn put_v(i: u32, x: vec4<f32>) {
  kv[VT + i] = f16(x.x);
  kv[VT + i + KV] = f16(x.y);
  kv[VT + i + 2u * KV] = f16(x.z);
  kv[VT + i + 3u * KV] = f16(x.w);
}

// `f` + the probabilities of 32 keys times columns c..c + 16 of v.
fn pv(f: CM, p0: AM, p1: AM, c: u32) -> CM {
  let v0 = VT + c * KV;
  let f1 = coopMultiplyAdd(p0, coopLoad<BM>(&kv[v0], KV), f);
  return coopMultiplyAdd(p1, coopLoad<BM>(&kv[v0 + 16u], KV), f1);
}

// `f` with each row times its factor in `rows`, through the subgroup's scores at `at`.
fn rescale(f: CM, at: u32, x: u32, sl: u32) -> CM {
  coopStoreT(f, &sc[at], 16u);
  subgroupBarrier();
  for (var e = sl; e < 256u; e += WIDTH) {
    sc[at + e] *= rows[x + e / 16u];
  }
  subgroupBarrier();
  return coopLoadT<CM>(&sc[at], 16u);
}

// Writes columns c..c + 16 of the output fragment `f` over the sums, rows below t.
fn finish(f: CM, at: u32, x: u32, sl: u32, q0: u32, head: u32, c: u32) {
  coopStoreT(f, &sc[at], 16u);
  subgroupBarrier();
  for (var e = sl; e < 256u; e += WIDTH) {
    let r = e / 16u;
    if (q0 + r < p.t && c + e % 16u < p.head_dim) {
      o[(q0 + r) * p.ch + head + c + e % 16u] = sc[at + e] / rows[x + 16u + r];
    }
  }
  subgroupBarrier();
}

@compute @workgroup_size(WG)
fn flash(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_invocation_id) sl: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.t == 0u) {
    if (lid == 0u) {
      o[0] = f32(width);
      o[1] = f32(count);
    }
    return;
  }
  let hd = p.head_dim;
  let h4 = hd / 4u;
  let head = wg.y * hd;
  // Element e of a 64-row tile: row e / 16, column quad e % 16.
  for (var e = lid; e < 1024u; e += WG) {
    let r = wg.x * 64u + e / 16u;
    var x = vec4(0.0);
    if (r < p.t && e % 16u < h4) {
      x = qk[(r * p.stride + head) / 4u + e % 16u];
    }
    put_k(e / 16u * KS + e % 16u * 4u, x);
  }
  workgroupBarrier();
  let qa = sg * 16u * KS;
  let qf0 = coopLoadT<AM>(&kv[qa], KS);
  let qf1 = coopLoadT<AM>(&kv[qa + 16u], KS);
  let qf2 = coopLoadT<AM>(&kv[qa + 32u], KS);
  let qf3 = coopLoadT<AM>(&kv[qa + 48u], KS);
  workgroupBarrier();
  let q0 = wg.x * 64u + sg * 16u;
  let sb = sg * 16u * SS;
  let pb = sg * 16u * KV;
  let x = sg * 32u;
  // A lane takes slice h of row r's keys.
  let r = sl % 16u;
  let h = sl / 16u * KEYS;
  var o0: CM;
  var o1: CM;
  var o2: CM;
  var o3: CM;
  // The row's maximum and sum, the same in all lanes of the row.
  var m = -3.0e38;
  var l = 0.0;
  let scale2 = p.scale * 1.4426950408889634;
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    for (var e = lid; e < 512u; e += WG) {
      let rk = e / 16u;
      let ck = e % 16u;
      let j = j0 + rk;
      var kx = vec4(0.0);
      var vx = vec4(0.0);
      if (j < p.t && ck < h4) {
        kx = qk[(j * p.stride + p.ch + head) / 4u + ck];
        vx = v[(j * p.v_stride + p.v_offset + head) / 4u + ck];
      }
      put_k(rk * KS + ck * 4u, kx);
      put_v(ck * 4u * KV + rk, vx);
    }
    workgroupBarrier();
    // Column-major loads of k rows give kᵀ.
    var s0: CM;
    var s1: CM;
    s0 = coopMultiplyAdd(qf0, coopLoad<BM>(&kv[0], KS), s0);
    s1 = coopMultiplyAdd(qf0, coopLoad<BM>(&kv[16u * KS], KS), s1);
    if (hd > 16u) {
      s0 = coopMultiplyAdd(qf1, coopLoad<BM>(&kv[16u], KS), s0);
      s1 = coopMultiplyAdd(qf1, coopLoad<BM>(&kv[16u * KS + 16u], KS), s1);
    }
    if (hd > 32u) {
      s0 = coopMultiplyAdd(qf2, coopLoad<BM>(&kv[32u], KS), s0);
      s1 = coopMultiplyAdd(qf2, coopLoad<BM>(&kv[16u * KS + 32u], KS), s1);
    }
    if (hd > 48u) {
      s0 = coopMultiplyAdd(qf3, coopLoad<BM>(&kv[48u], KS), s0);
      s1 = coopMultiplyAdd(qf3, coopLoad<BM>(&kv[16u * KS + 48u], KS), s1);
    }
    workgroupBarrier();
    coopStoreT(s0, &sc[sb], SS);
    coopStoreT(s1, &sc[sb + 16u], SS);
    subgroupBarrier();
    let row = sb + r * SS + h;
    let lim = i32(p.t) - i32(j0 + h);
    var top = -3.0e38;
    var sv: array<vec4<f32>, KEYS / 4u>;
    for (var k = 0u; k < KEYS / 4u; k++) {
      let at = row + 4u * k;
      let v = vec4(sc[at], sc[at + 1u], sc[at + 2u], sc[at + 3u]);
      let ok = vec4(0, 1, 2, 3) + i32(4u * k) < vec4(lim);
      let s = select(vec4(-3.0e38), v, ok);
      sv[k] = s;
      top = max(top, max(max(s.x, s.y), max(s.z, s.w)));
    }
    top = max(top, subgroupShuffleXor(top, 16u));
    if (WIDTH > 32u) {
      top = max(top, subgroupShuffleXor(top, 32u));
    }
    top *= scale2;
    let alpha = exp2(m - max(m, top));
    m = max(m, top);
    var sum = 0.0;
    for (var k = 0u; k < KEYS / 4u; k++) {
      let ok = vec4(0, 1, 2, 3) + i32(4u * k) < vec4(lim);
      let e = vec4<f16>(select(vec4(0.0), exp2(sv[k] * scale2 - m), ok));
      let p_at = pb + r * KV + h + 4u * k;
      kv[p_at] = e.x;
      kv[p_at + 1u] = e.y;
      kv[p_at + 2u] = e.z;
      kv[p_at + 3u] = e.w;
      sum += f32(e.x) + f32(e.y) + f32(e.z) + f32(e.w);
    }
    sum += subgroupShuffleXor(sum, 16u);
    if (WIDTH > 32u) {
      sum += subgroupShuffleXor(sum, 32u);
    }
    l = l * alpha + sum;
    if (sl < 16u) {
      rows[x + sl] = alpha;
    }
    subgroupBarrier();
    let rescaled = subgroupAny(alpha != 1.0);
    if (j0 > 0u && rescaled) {
      o0 = rescale(o0, sb, x, sl);
      if (hd > 16u) {
        o1 = rescale(o1, sb, x, sl);
      }
      if (hd > 32u) {
        o2 = rescale(o2, sb, x, sl);
      }
      if (hd > 48u) {
        o3 = rescale(o3, sb, x, sl);
      }
    }
    let p0 = coopLoadT<AM>(&kv[pb], KV);
    let p1 = coopLoadT<AM>(&kv[pb + 16u], KV);
    o0 = pv(o0, p0, p1, 0u);
    if (hd > 16u) {
      o1 = pv(o1, p0, p1, 16u);
    }
    if (hd > 32u) {
      o2 = pv(o2, p0, p1, 32u);
    }
    if (hd > 48u) {
      o3 = pv(o3, p0, p1, 48u);
    }
    if (j0 + 32u < p.t) {
      workgroupBarrier();
    }
  }
  if (sl < 16u) {
    rows[x + 16u + sl] = l;
  }
  subgroupBarrier();
  finish(o0, sb, x, sl, q0, head, 0u);
  if (hd > 16u) {
    finish(o1, sb, x, sl, q0, head, 16u);
  }
  if (hd > 32u) {
    finish(o2, sb, x, sl, q0, head, 32u);
  }
  if (hd > 48u) {
    finish(o3, sb, x, sl, q0, head, 48u);
  }
}
