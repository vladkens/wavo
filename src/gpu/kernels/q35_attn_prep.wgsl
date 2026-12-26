// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack over packed rows.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  attn_prep_impl(
    wg.x,
    (p.start_row + wg.y) * p.stride,
    p.pos + wg.y,
    p.lane,
    q35_hc_heads(p.counts),
    q35_hc_kv_heads(p.counts),
    q35_hr_hd(p.dims),
    q35_hr_rope_dim(p.dims),
    p.cols,
    p.eps,
    lid,
  );
}
