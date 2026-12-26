// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Frame-level Diarization Dependent Transformation (FDDT): diagonal affine per STNO channel
// (silence, target, non-target, overlap) mixed by fddt_m [4][t] into fddt_x [t][ch] in place.
// Grid: (ceil(ch / 256), t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let t = id.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  let x = fddt_x[idx];
  let y = fddt_m[t] * (x * fddt_w[c] + fddt_b[c])
    + fddt_m[p.t + t] * (x * fddt_w[p.ch + c] + fddt_b[p.ch + c])
    + fddt_m[2u * p.t + t] * (x * fddt_w[2u * p.ch + c] + fddt_b[2u * p.ch + c])
    + fddt_m[3u * p.t + t] * (x * fddt_w[3u * p.ch + c] + fddt_b[3u * p.ch + c]);
  fddt_x[idx] = y;
}
