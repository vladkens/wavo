// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared argmax bindings for ops_test.wgsl.

@group(0) @binding(0) var<storage, read> am_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> am_out: array<u32>;
