// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Paired 4-wide unrolled F16 V accumulation sharing V loads across `att_s` and `s1`.

fn kv_v_acc_pair(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec4<f32> {
  var o0 = vec2(0.0);
  var o1 = vec2(0.0);
  var j = g;
  for (; j + 3u * step < n; j += 4u * step) {
    let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
    let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
    let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
    let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
    o0 += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
    o1 += s1[j] * w0 + s1[j + step] * w1 + s1[j + 2u * step] * w2 + s1[j + 3u * step] * w3;
  }
  for (; j < n; j += step) {
    let wv = unpack2x16float(at_kv[vp + j * v_stride]);
    o0 += att_s[j] * wv;
    o1 += s1[j] * wv;
  }
  return vec4(o0, o1);
}
