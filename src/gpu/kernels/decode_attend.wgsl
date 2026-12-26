// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Decoder causal GQA attention over a transposed F16 K/V cache.

var<workgroup> att_q: array<f32, 128>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> rv: array<vec2<f32>, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let pairs = hd / 2u;
  let h = wg.y;
  let r = wg.z;
  let group = max(p.group, 1u);
  let kv = h / group;
  let k0 = p.kv_off + kv * pairs * p.cols;
  let v_stride = num_workgroups.y / group * pairs;
  let v0 = p.kv_off + v_stride * p.cols + kv * pairs;
  for (var i = lid; i < hd; i += 256u) {
    att_q[i] = to_half(at_q[(p.src + r) * p.stride + h * hd + i]);
  }
  workgroupBarrier();
  let j0 = wg.x * KEYS;
  let keys = p.n + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  var x = -3.0e38;
  if (lid < n) {
    x = kv_dot_k(k0 + j0 + lid, p.cols, pairs) * p.scale;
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
  rv[lid] = o;
  workgroupBarrier();
  let parts = (p.n + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let at = ((p.src + r) * num_workgroups.y + h) * hd + 2u * lid;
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
