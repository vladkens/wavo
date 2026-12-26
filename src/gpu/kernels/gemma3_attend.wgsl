// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 sliding-window GQA attention over an F16 KV cache.

var<workgroup> att_q: array<f32, 256>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> att_rv: array<vec2<f32>, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let pairs = hd / 2u;
  let att_scale = p.scale;
  let cols = p.cols;
  let group = max(p.group, 1u);
  let h = wg.y;
  let r = wg.z;
  let kv = h / group;
  let kvh = num_workgroups.y / group;
  let stride = kvh * pairs;
  let k_len = cols * stride;
  let q_base = (p.first + r) * p.stride + h * hd;
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let j0 = wg.x * KEYS;
  let keys = p.keys + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  let start = select(0u, max(keys, p.window) - p.window, p.window > 0u && keys > p.window);
  var x = -3.0e38;
  if (lid < n && j0 + lid >= start) {
    x = kv_dot_k((j0 + lid) * stride + kv * pairs, pairs) * att_scale;
  }
  let m = reduce(x, lid, true);
  var e = 0.0;
  if (lid < n && j0 + lid >= start) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    o = kv_v_acc(k_len + kv * pairs + c + j0 * stride, stride, g, groups, n);
  }
  att_rv[lid] = o;
  workgroupBarrier();

  let parts = (p.keys + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let at = ((p.first + r) * num_workgroups.y + h) * hd + 2u * lid;
      at_o[at] = t.x / l;
      at_o[at + 1u] = t.y / l;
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
