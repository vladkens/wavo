// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 F16 KV cache packer: K then V by position as pairs of F16.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kvh = p.kv_heads;
  let hd = p.hd;
  let pairs = hd / 2u;
  let h = wg.x;
  let row = wg.y;
  let src = (p.src_row + row) * kvh * hd + h * hd;
  let k_len = p.cols * kvh * pairs;
  let dst = (p.pos + row) * kvh * pairs + h * pairs;
  for (var i = lid; i < pairs; i += 64u) {
    kp_kv[dst + i] = pack_half2(kp_k[src + 2u * i], kp_k[src + 2u * i + 1u]);
    kp_kv[k_len + dst + i] = pack_half2(kp_v[src + 2u * i], kp_v[src + 2u * i + 1u]);
  }
}
