// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Fused single-token q_norm + k_norm + NeoX RoPE + F16 KV cache pack for GQA decoder steps.

var<workgroup> qp_tmp: array<f32, 128>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.heads;
  let kvh = p.kv_heads;
  let hd = p.hd;
  let half = hd / 2u;
  let pairs = half;
  let cols = p.cols;
  let pos = p.pos;
  let kv_pairs = kvh * pairs;
  let q_len = heads * hd;
  let kv_len = kvh * hd;
  let h = wg.x;

  if (h >= heads + kvh) {
    let vh = h - heads - kvh;
    let src = q_len + kv_len + vh * hd;
    let dst = kv_pairs * cols + pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      qp_kv[dst + i] = pack_half2(hn_x[src + 2u * i], hn_x[src + 2u * i + 1u]);
    }
    return;
  }

  let is_k = h >= heads;
  let idx = select(h, h - heads, is_k);
  let at = select(idx * hd, q_len + idx * hd, is_k);
  // skip_norm == 1: no learned head norm, only the rotation. The reduction still runs (a barrier
  // is never under a branch), but its result is ignored.
  let skip = p.skip_norm == 1u;
  let w_off = select(select(0u, hd, is_k), 0u, skip);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = hn_x[at + i];
    s += v * v;
  }
  let r = select(inverseSqrt(sum64(s, lid) / f32(hd) + p.eps), 1.0, skip);
  let t = pos * hd;
  for (var i = lid; i < half; i += 64u) {
    let i0 = select(i, 2u * i, skip);
    let i1 = select(half + i, 2u * i + 1u, skip);
    let w0 = select(hn_w[w_off + i], 1.0, skip);
    let w1 = select(hn_w[w_off + half + i], 1.0, skip);
    let rot = norm_rotate_pair(
      hn_x[at + i0],
      hn_x[at + i1],
      w0,
      w1,
      hn_t[t + i],
      hn_t[t + half + i],
      r,
      p.rope_first == 1u,
    );
    if (is_k) {
      qp_tmp[i0] = rot.x;
      qp_tmp[i1] = rot.y;
    } else {
      hn_x[at + i0] = rot.x;
      hn_x[at + i1] = rot.y;
    }
  }
  if (is_k) {
    workgroupBarrier();
    let dst_base = idx * pairs * cols + pos;
    for (var i = lid; i < pairs; i += 64u) {
      qp_kv[dst_base + i * cols] = pack_half2(qp_tmp[2u * i], qp_tmp[2u * i + 1u]);
    }
  }
}
