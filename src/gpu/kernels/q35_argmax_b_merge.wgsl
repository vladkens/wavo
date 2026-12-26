// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Stage 2 of batched per-lane argmax: merges chunk pairs with lowest-index tie-breaking.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.x;
  let parts = p.parts;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    return;
  }
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  for (var i = lid; i < parts; i += 256u) {
    let o = (lane * parts + i) * 2u;
    let v = bitcast<f32>(ambm_in[o]);
    let idx = ambm_in[o + 1u];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  argmax_reduce256(best_v, best_i, lid);
  if (lid == 0u) {
    ambm_out[p.out_off + lane] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}
