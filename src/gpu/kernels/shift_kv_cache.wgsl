// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shifts rolling K/V caches `[t_cache][ch]` left by `append = min(t_q, t_cache)` and appends the
// newest `append` rows of K (col offset `ch`) and V (col offset `2*ch`) from `sk_qkv` `[t_q][4*ch]`
// into distinct temporary buffers `sk_ko`/`sk_vo` `[t_cache][ch]`.
// Params: t=t_q, ch=ch, stride=t_cache.
// Grid: (ceil(ch / 256), t_cache, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let r = wg.y;
  let t_cache = p.stride;
  if (c >= p.ch || r >= t_cache) {
    return;
  }
  let append = min(p.t, t_cache);
  let keep = t_cache - append;
  let dst = r * p.ch + c;
  if (r < keep) {
    let src = (r + append) * p.ch + c;
    sk_ko[dst] = sk_kc[src];
    sk_vo[dst] = sk_vc[src];
  } else {
    let qi = p.t - append + (r - keep);
    let base = qi * 4u * p.ch;
    sk_ko[dst] = sk_qkv[base + p.ch + c];
    sk_vo[dst] = sk_qkv[base + 2u * p.ch + c];
  }
}
