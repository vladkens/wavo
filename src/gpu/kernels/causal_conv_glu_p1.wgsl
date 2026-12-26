// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Pass 1 of streaming causal Conformer conv module (portable, FXC-safe): GLU + causal depthwise
// 1D conv + distributed trailing-cache write across (ceil(ch / 64), T_q).

fn ccg_glu(frame: u32, c: u32) -> f32 {
  let base = frame * 2u * p.ch;
  return ccg_h[base + c] / (1.0 + exp(-ccg_h[base + p.ch + c]));
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 64u + lid;
  let t = wg.y;
  let ch = p.ch;
  if (c >= ch) {
    return;
  }
  let k_pad = p.kernel - 1u;
  let write_cache = t + k_pad >= p.t;
  let dst_row = t + k_pad - p.t;
  var acc = 0.0;
  for (var k = 0u; k < p.kernel; k++) {
    let vidx = t + k;
    var xv = 0.0;
    if (vidx < k_pad) {
      xv = ccg_cache[vidx * ch + c];
    } else {
      xv = ccg_glu(vidx - k_pad, c);
      // Reuse this frame's GLU value for the trailing cache window instead of recomputing it
      // in workgroup 0.
      if (k == k_pad && write_cache) {
        ccg_cache_out_p1[dst_row * ch + c] = xv;
      }
    }
    acc += ccg_w[c * p.kernel + k] * xv;
  }
  ccg_y_p1[t * ch + c] = acc;
  // When t_q < k_pad, row 0 copies the surviving prefix rows straight from ccg_cache.
  if (t == 0u && p.t < k_pad) {
    let keep = k_pad - p.t;
    for (var r = 0u; r < keep; r++) {
      ccg_cache_out_p1[r * ch + c] = ccg_cache[(p.t + r) * ch + c];
    }
  }
}
