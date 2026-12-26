// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared strided argmax scan helper reading `am_x`, `p.t`, and `argmax_reduce256`.

fn argmax_scan(base: u32, start: u32, step: u32, lid: u32) {
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  for (var i = start; i < p.t; i += step) {
    let v = am_x[base + i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  argmax_reduce256(best_v, best_i, lid);
}
