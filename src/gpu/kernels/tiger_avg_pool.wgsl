// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared adaptive average pool 1D source range helper.

fn avg_pool_bounds(pos: u32, src_len: u32, dst_len: u32) -> vec2<u32> {
  return vec2(
    (pos * src_len) / dst_len,
    min(((pos + 1u) * src_len + dst_len - 1u) / dst_len, src_len),
  );
}
