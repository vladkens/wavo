// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer 3×3 im2col over batched images [t][f][ch], rows padded to width (multiple of 32).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) groups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let e = wg.x * 256u + lid;
  if (e >= p.fo * p.width) {
    return;
  }
  let i = wg.y;
  let j = e / p.width;
  let col = e % p.width;
  var v = 0.0;
  if (col < p.ch * 9u) {
    let ch = col / 9u;
    var r = col % 9u;
    if (ic_transposed(p.pad_flags) == 1u) {
      r = r % 3u * 3u + r / 3u;
    }
    let pt = ic_pt(p.pad_flags);
    let pf = ic_pf(p.pad_flags);
    let ti = p.stride * i + r / 3u;
    let fi = p.stride * j + r % 3u;
    if (ti >= pt && ti - pt < p.t && fi >= pf && fi - pf < p.f) {
      let image = (ic_first(p.pad_flags) + wg.z) * p.t * p.f;
      v = ic_x[(image + (ti - pt) * p.f + fi - pf) * p.cs + ch];
    }
  }
  ic_col[((wg.z * groups.y + i) * p.fo + j) * p.width + col] = v;
}
