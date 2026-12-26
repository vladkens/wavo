// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Paired 8-wide unrolled F16 pair K dot product sharing KV loads across `att_q` and `q1`.

fn kv_dot_k_pair(kp: u32, cols: u32, pairs: u32) -> vec2<f32> {
  var acc0 = 0.0;
  var acc1 = 0.0;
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
    acc0 += att_q[2u * i] * kv0.x + att_q[2u * i + 1u] * kv0.y;
    acc0 += att_q[2u * i + 2u] * kv1.x + att_q[2u * i + 3u] * kv1.y;
    acc0 += att_q[2u * i + 4u] * kv2.x + att_q[2u * i + 5u] * kv2.y;
    acc0 += att_q[2u * i + 6u] * kv3.x + att_q[2u * i + 7u] * kv3.y;
    acc0 += att_q[2u * i + 8u] * kv4.x + att_q[2u * i + 9u] * kv4.y;
    acc0 += att_q[2u * i + 10u] * kv5.x + att_q[2u * i + 11u] * kv5.y;
    acc0 += att_q[2u * i + 12u] * kv6.x + att_q[2u * i + 13u] * kv6.y;
    acc0 += att_q[2u * i + 14u] * kv7.x + att_q[2u * i + 15u] * kv7.y;
    acc1 += q1[2u * i] * kv0.x + q1[2u * i + 1u] * kv0.y;
    acc1 += q1[2u * i + 2u] * kv1.x + q1[2u * i + 3u] * kv1.y;
    acc1 += q1[2u * i + 4u] * kv2.x + q1[2u * i + 5u] * kv2.y;
    acc1 += q1[2u * i + 6u] * kv3.x + q1[2u * i + 7u] * kv3.y;
    acc1 += q1[2u * i + 8u] * kv4.x + q1[2u * i + 9u] * kv4.y;
    acc1 += q1[2u * i + 10u] * kv5.x + q1[2u * i + 11u] * kv5.y;
    acc1 += q1[2u * i + 12u] * kv6.x + q1[2u * i + 13u] * kv6.y;
    acc1 += q1[2u * i + 14u] * kv7.x + q1[2u * i + 15u] * kv7.y;
  }
  for (; i < pairs; i++) {
    let k = unpack2x16float(at_kv[kp + i * cols]);
    acc0 += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
    acc1 += q1[2u * i] * k.x + q1[2u * i + 1u] * k.y;
  }
  return vec2(acc0, acc1);
}
