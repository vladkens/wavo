// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Physical KV/state lane index of a compact row from a `bits`-wide active-lane bitmask.

fn lane_phys(map: u32, lane: u32, bits: u32) -> u32 {
  var seen = 0u;
  for (var i = 0u; i < bits; i++) {
    if (((map >> i) & 1u) != 0u) {
      if (seen == lane) { return i; }
      seen += 1u;
    }
  }
  return 0u;
}
