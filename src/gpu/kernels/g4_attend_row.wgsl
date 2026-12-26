// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared online-softmax causal attention helper over Gemma 4 F16-packed KV caches (head_dim <= 512).

const G4_TILE: u32 = 256u;
var<workgroup> g4_w: array<f32, 256>;

fn g4_attend_row(row: u32, h: u32, pos: u32, base: u32, lid: u32) {
  let hd = p.head_dim;
  let heads = p.heads;
  let kvh = p.kv_heads;
  let kh = h / (heads / kvh);
  let qb = row * heads * hd + h * hd;
  let ob = qb;
  var start = 0u;
  if (p.window != 0u && pos + 1u > p.window) {
    start = pos + 1u - p.window;
  }
  let count = pos + 1u - start;
  let pairs = hd / 2u;

  let c0 = lid;
  let c1 = lid + 64u;
  let c2 = lid + 128u;
  let c3 = lid + 192u;
  var o0 = vec2(0.0);
  var o1 = vec2(0.0);
  var o2 = vec2(0.0);
  var o3 = vec2(0.0);
  var mx = -3.0e38;
  var lsum = 0.0;

  let tiles = (count + G4_TILE - 1u) / G4_TILE;
  for (var tile = 0u; tile < tiles; tile++) {
    let t0 = tile * G4_TILE;
    let tn = min(G4_TILE, count - t0);
    for (var t = lid; t < tn; t += 64u) {
      let kw = (((base + start + t0 + t) * kvh + kh) * hd) / 2u;
      var s = 0.0;
      for (var i = 0u; i < pairs; i++) {
        let kp = unpack2x16float(g4_k[kw + i]);
        s += dot(vec2(g4_q[qb + 2u * i], g4_q[qb + 2u * i + 1u]), kp);
      }
      g4_w[t] = s;
    }
    workgroupBarrier();
    var tm = -3.0e38;
    for (var t = lid; t < tn; t += 64u) {
      tm = max(tm, g4_w[t]);
    }
    let nm = max(mx, max64(tm, lid));
    let corr = exp(mx - nm);
    mx = nm;
    lsum *= corr;
    o0 *= corr;
    o1 *= corr;
    o2 *= corr;
    o3 *= corr;
    for (var t = lid; t < tn; t += 64u) {
      let w = exp(g4_w[t] - mx);
      g4_w[t] = w;
      lsum += w;
    }
    workgroupBarrier();
    for (var t = 0u; t < tn; t++) {
      let w = g4_w[t];
      let vw = (((base + start + t0 + t) * kvh + kh) * hd) / 2u;
      if (c0 < pairs) {
        o0 += w * unpack2x16float(g4_v[vw + c0]);
      }
      if (c1 < pairs) {
        o1 += w * unpack2x16float(g4_v[vw + c1]);
      }
      if (c2 < pairs) {
        o2 += w * unpack2x16float(g4_v[vw + c2]);
      }
      if (c3 < pairs) {
        o3 += w * unpack2x16float(g4_v[vw + c3]);
      }
    }
    workgroupBarrier();
  }

  let total = sum64(lsum, lid);
  let s = select(0.0, 1.0 / total, total > 0.0);
  if (c0 < pairs) {
    g4_o[ob + 2u * c0] = o0.x * s;
    g4_o[ob + 2u * c0 + 1u] = o0.y * s;
  }
  if (c1 < pairs) {
    g4_o[ob + 2u * c1] = o1.x * s;
    g4_o[ob + 2u * c1 + 1u] = o1.y * s;
  }
  if (c2 < pairs) {
    g4_o[ob + 2u * c2] = o2.x * s;
    g4_o[ob + 2u * c2 + 1u] = o2.y * s;
  }
  if (c3 < pairs) {
    g4_o[ob + 2u * c3] = o3.x * s;
    g4_o[ob + 2u * c3 + 1u] = o3.y * s;
  }
}
