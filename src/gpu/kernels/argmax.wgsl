// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// The index of the largest of x[p.offset..p.offset + p.t], the lowest one on a tie, as the bits of
// am_out[p.out_idx]: one pass keeping the first of each thread's largest over 4 loads at a time in
// index order.

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  var mx = -3.0e38;
  var at = 0u;
  let base = p.offset;
  for (var i = lid; i < p.t; i += 1024u) {
    // Loads past the end read the last value, skipped below.
    let e = p.t - 1u;
    let v = vec4(
      am_x[base + i],
      am_x[base + min(i + 256u, e)],
      am_x[base + min(i + 512u, e)],
      am_x[base + min(i + 768u, e)],
    );
    for (var k = 0u; k < 4u; k++) {
      let j = i + 256u * k;
      if (j < p.t && v[k] > mx) {
        mx = v[k];
        at = j;
      }
    }
  }
  let m = reduce(mx, lid, true);
  let first = reduce(select(-3.0e38, -f32(at), mx == m), lid, true);
  if (lid == 0u) {
    am_out[p.out_idx] = u32(-first);
  }
}
