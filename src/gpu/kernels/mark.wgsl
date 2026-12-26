// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Writes the call's number p.call to slot p.slot of mk_marks once mk_after (bound only to order
// this after its last writer) is written: proof that a submission ran to its end.

@compute @workgroup_size(WG)
fn main() {
  mk_marks[p.slot] = p.call | (bitcast<u32>(mk_after[0]) & 0u);
}
