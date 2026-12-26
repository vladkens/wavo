// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Depthwise 3×3 stride-2 padding-1 conv + bias from a chunk buffer x into output rows t0 + wg.y of
// y. One workgroup per output pixel, channels across its threads.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  for (var c = lid; c < p.ch; c += 256u) {
    var acc = b[c];
    for (var i = 0u; i < 3u; i++) {
      // Input row plus the padding; it is row 2·wg.y + i of the chunk.
      let ti = 2u * (p.t0 + wg.y) + i;
      for (var j = 0u; j < 3u; j++) {
        let fi = 2u * wg.x + j;
        if (ti >= 1u && ti <= p.t && fi >= 1u && fi <= p.f) {
          acc += w[(i * 3u + j) * p.ch + c] * x[((2u * wg.y + i) * p.f + fi - 1u) * p.ch + c];
        }
      }
    }
    y[((p.t0 + wg.y) * half(p.f) + wg.x) * p.ch + c] = acc;
  }
}
