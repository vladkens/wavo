// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Conformer conv_glu accumulator reading `conv_h`, `conv_w`, `conv_b`, and `p.{t,ch,kernel}`.

fn conv_glu_acc(t: u32, i: u32, pad: u32) -> f32 {
  var acc = conv_b[i];
  for (var k = 0u; k < p.kernel; k++) {
    // Source frame plus the padding.
    let src = t + k;
    if (src >= pad && src - pad < p.t) {
      let base = (src - pad) * 2u * p.ch;
      acc += conv_w[i * p.kernel + k] * conv_h[base + i] / (1.0 + exp(-conv_h[base + p.ch + i]));
    }
  }
  return acc;
}
