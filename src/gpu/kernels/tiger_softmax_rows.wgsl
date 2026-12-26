// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Row softmax over scores [seq_len, scores_ld], scaling [0..seq_len) and zeroing [seq_len..seq_len_k).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.x;
  let seq_len = p.seq_len;
  let ld = p.scores_ld;
  let seq_len_k = p.seq_len_k;
  let scale = p.scale;
  let base = row * ld;

  var m = -3.0e38;
  for (var i = lid; i < seq_len; i += WG) {
    m = max(m, sm_s[base + i] * scale);
  }
  let row_max = reduce(m, lid, true);

  var acc = 0.0;
  for (var i = lid; i < seq_len; i += WG) {
    let e = exp(sm_s[base + i] * scale - row_max);
    sm_s[base + i] = e;
    acc += e;
  }
  let inv = 1.0 / reduce(acc, lid, false);

  for (var i = lid; i < seq_len; i += WG) {
    sm_s[base + i] *= inv;
  }
  for (var i = seq_len + lid; i < seq_len_k; i += WG) {
    sm_s[base + i] = 0.0;
  }
}
