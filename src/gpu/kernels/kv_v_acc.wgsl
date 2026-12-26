// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// 4-wide unrolled F16 V weighted accumulation (matches emit_kv_v_acc).

fn kv_v_acc(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec2<f32> {
  var o = vec2(0.0);
  var j = g;
  for (; j + 3u * step < n; j += 4u * step) {
    let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
    let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
    let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
    let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
    o += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
  }
  for (; j < n; j += step) {
    o += att_s[j] * unpack2x16float(at_kv[vp + j * v_stride]);
  }
  return o;
}
