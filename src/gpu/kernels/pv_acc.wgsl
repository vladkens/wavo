// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Dynamic-key P×V accumulator over `fk` (4×f16 packed) matching `shader::emit_pv_acc`.

fn pv_acc_fk(n_keys: u32, lx: u32, ly: u32) -> PvOut {
  var a0 = vec4(0.0);
  var b0 = vec4(0.0);
  var a1 = vec4(0.0);
  var b1 = vec4(0.0);
  for (var j = 0u; j < n_keys; j++) {
    let pj = fp[j * 16u + ly];
    let va = unpack4(fk[j * 16u + lx]);
    let vb = unpack4(fk[j * 16u + 8u + lx]);
    a0 += pj.x * va;
    b0 += pj.x * vb;
    a1 += pj.y * va;
    b1 += pj.y * vb;
  }
  return PvOut(a0, b0, a1, b1);
}
