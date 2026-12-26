// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared causal gated GQA attention helper over F16 KV cache (expects `at_*` bindings, `reduce`, `kv_dot_k`, `kv_v_acc`, `sigmoid`).

var<workgroup> att_q: array<f32, 256>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> att_rv: array<vec2<f32>, 256>;

fn attend_gated_impl(
  max_n: u32,
  part_row: u32,
  kv_lane_idx: u32,
  keys: u32,
  q_base: u32,
  out_head_base: u32,
  h: u32,
  hd: u32,
  scale: f32,
  cols: u32,
  group: u32,
  nwg_y: u32,
  wg_x: u32,
  lid: u32,
) {
  let pairs = hd / 2u;
  let kv = h / group;
  let v_stride = (nwg_y / group) * pairs;
  let kv_lane = kv_lane_idx * 2u * v_stride * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v0 = kv_lane + v_stride * cols + kv * pairs;
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let j0 = wg_x * KEYS;
  let n = select(0u, min(keys - j0, KEYS), keys > j0);
  var x = -3.0e38;
  if (lid < n) {
    x = kv_dot_k(k0 + j0 + lid, cols, pairs) * scale;
  }
  let m = reduce(x, lid, true);
  var e = 0.0;
  if (lid < n) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    o = kv_v_acc(v0 + j0 * v_stride + c, v_stride, g, groups, n);
  }
  att_rv[lid] = o;
  workgroupBarrier();

  let parts = (max_n + KEYS - 1u) / KEYS;
  let part = ((part_row * nwg_y + h) * parts + wg_x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let gate_base = q_base + hd + 2u * lid;
      let at = out_head_base * hd + 2u * lid;
      at_o[at] = (t.x / l) * sigmoid(at_q[gate_base]);
      at_o[at + 1u] = (t.y / l) * sigmoid(at_q[gate_base + 1u]);
    } else {
      at_part[part + 2u * lid] = t.x;
      at_part[part + 2u * lid + 1u] = t.y;
    }
  }
  if (lid == 0u) {
    at_part[part + hd] = m;
    at_part[part + hd + 1u] = l;
  }
}
