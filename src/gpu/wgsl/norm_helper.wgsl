// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared LayerNorm element helper reading `norm_x`, `norm_g`, `norm_b`, and `p.ch`.

fn normalized(t: u32, i: u32, st: vec2<f32>) -> f32 {
  return (norm_x[t * p.ch + i] - st.x) * st.y * norm_g[i] + norm_b[i];
}
