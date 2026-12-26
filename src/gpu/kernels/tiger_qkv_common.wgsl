// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Q/K/V padding zeroer for `qkv_post` and `qkv_post_tiled`.

fn zero_qkv_pad(
  start: u32,
  stride: u32,
  seq_len: u32,
  seq_len_n: u32,
  qk_dim_p: u32,
  v_dim: u32,
  v_dim_n: u32,
  seq_len_k: u32,
) {
  let k_pad = (seq_len_n - seq_len) * qk_dim_p;
  let k_pad_off = seq_len * qk_dim_p;
  for (var z = start; z < k_pad; z += stride) {
    qp_k[k_pad_off + z] = 0.0;
  }
  let v_pad = (v_dim_n - v_dim) * seq_len_k;
  let v_pad_off = v_dim * seq_len_k;
  for (var z = start; z < v_pad; z += stride) {
    qp_vt[v_pad_off + z] = 0.0;
  }
}
