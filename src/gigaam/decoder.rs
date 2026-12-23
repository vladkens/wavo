// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Greedy decoding on the CPU. RNN-T: embedding + one LSTM layer as the predictor, joint network
//! `out(relu(enc + pred(h)))`; the encoder side of the joint is projected on the GPU. CTC: argmax
//! per frame over logits computed on the GPU, then collapse. Hotwords rank the RNN-T's token
//! logits again when the model picks a token (`hotwords`); CTC takes none.

use crate::cpu::{dot, rows4};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::hotwords::Boost;

/// At most this many tokens per encoder frame.
const MAX_SYMBOLS: usize = 10;
/// Taken off blank's logit in the first [START_FRAMES] until the first token. Audio that starts
/// right on the speech (a dictation opens the microphone as the person starts talking) splits the
/// first word's weight over several tokens ("К", "Как", "О" at 0.30, 0.09, 0.05 against blank's
/// 0.48), and greedy then drops the word, often the phrase up to the next clear one. Past them,
/// on every frame, it writes letters twice ("смержилл"): there v4 takes [BLANK_PENALTY] off.
const START_BLANK_PENALTY: f32 = 2.0;
/// Taken off blank's logit by v4 when it picks a frame's first token past [START_FRAMES] (not
/// the tokens after it in the frame: that writes letters twice). v4 drops short words mid-phrase
/// where blank wins by a hair, and the encoder hears them: on 1000 dictations of one person,
/// against the vote of five models, it loses 1.26% of words, 0.43% with this, and writes 1.37%
/// the vote lacks instead of 0.45%, mostly short words, and 5 doubled letters. FLEURS: WER ru
/// 3.52 → 3.44%, en 4.94 → 4.94; with case and punctuation ru 9.44 → 9.00, en 13.15 → 12.38.
pub const BLANK_PENALTY: f32 = 1.0;
/// The frames [START_BLANK_PENALTY] covers, a multiple of [SPAN]: 160 ms. FLEURS clips cut at the
/// speech lose their first word to v4 in 15 of 775 in Russian and 32 of 647 in English (25 and 52
/// without the penalty, 13 and 30 with no limit). Past the speech it writes into silence: with no
/// limit v4 hears "They are the first time." in 1 s of zeros, and with 6 frames Multilingual-v2
/// "Okay." in 12 of 159 cuts of a microphone's room tone, against 1 with 4.
const START_FRAMES: usize = 4;
/// Frames scored at once while the predictor output stays fixed.
const SPAN: usize = 2;
const _: () = assert!(START_FRAMES.is_multiple_of(SPAN));

pub struct Decoder {
  hidden: usize,
  joint: usize,
  blank: usize,
  /// `[vocab][hidden]`
  embed: Vec<f32>,
  /// `[4·hidden][hidden]`, gates i, f, g, o.
  wx: Vec<f32>,
  wh: Vec<f32>,
  /// `bias_ih + bias_hh`
  bias: Vec<f32>,
  /// `[joint][hidden]`, rows padded to a multiple of 4.
  pred_w: Vec<f32>,
  pred_b: Vec<f32>,
  /// `[vocab][joint]`, rows padded to a multiple of 4.
  out_w: Vec<f32>,
  out_b: Vec<f32>,
  /// Taken off blank's logit past [START_FRAMES] when a frame's first token is picked.
  penalty: f32,
}

/// The LSTM's state and its next one, swapped after each step.
struct State {
  h: Vec<f32>,
  c: Vec<f32>,
  nh: Vec<f32>,
  nc: Vec<f32>,
}

/// The joint's buffers, reused over frames and tokens.
struct Joint {
  z: Vec<f32>,
  logits: Vec<f32>,
  /// The token logits a hotword rerank takes.
  tokens: Vec<f32>,
  /// The chosen token of each frame scored.
  span: Vec<usize>,
}

/// Reused across `decode`'s frames and tokens: no allocation in the inner loops.
struct Scratch {
  /// The predictor's input, a token's embedding or zeros.
  x: Vec<f32>,
  state: State,
  gx: Vec<f32>,
  gh: Vec<f32>,
  pred: Vec<f32>,
  joint: Joint,
}

impl Scratch {
  fn new(d: &Decoder) -> Self {
    let (n, j) = (d.hidden, d.joint);
    Self {
      x: vec![0.0; n],
      state: State { h: vec![0.0; n], c: vec![0.0; n], nh: vec![0.0; n], nc: vec![0.0; n] },
      gx: vec![0.0; 4 * n],
      gh: vec![0.0; 4 * n],
      pred: vec![0.0; j],
      joint: Joint {
        z: vec![0.0; j],
        logits: vec![0.0; d.out_w.len() / j],
        tokens: vec![0.0; d.out_b.len()],
        span: Vec::with_capacity(SPAN),
      },
    }
  }
}

/// `out = w·z` for one frame `z` of `k` values: `matmul`'s dots, one row at a time.
fn matvec_into(w: &[f32], z: &[f32], k: usize, out: &mut [f32]) {
  for (o, row) in out.iter_mut().zip(w.chunks_exact(k)) {
    *o = dot(row, z);
  }
}

impl Decoder {
  pub fn new(
    g: &Gguf,
    hidden: usize,
    joint: usize,
    vocab: usize,
    blank: usize,
    penalty: f32,
  ) -> Result<Self> {
    let t = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| t.to_f32());
    Ok(Self {
      hidden,
      joint,
      blank,
      penalty,
      embed: t("pred.embed.weight", &[hidden, vocab])?,
      wx: t("pred.lstm.0.Wx", &[hidden, 4 * hidden])?,
      wh: t("pred.lstm.0.Wh", &[hidden, 4 * hidden])?,
      bias: t("pred.lstm.0.bias", &[4 * hidden])?,
      pred_w: rows4(t("joint.pred.weight", &[hidden, joint])?, hidden),
      pred_b: t("joint.pred.bias", &[joint])?,
      out_w: rows4(t("joint.out.weight", &[joint, vocab])?, joint),
      out_b: t("joint.out.bias", &[vocab])?,
    })
  }

  /// Greedy search over `enc` `[frames][joint]` (encoder projection with bias): `(token, frame)`
  /// pairs. The predictor and `boost`'s state advance only on a token, so frames are scored `SPAN`
  /// at a time against one predictor output, and the frames after a token again.
  pub fn decode(&self, enc: &[f32], boost: Option<&Boost>) -> Vec<(u32, u32)> {
    let (n, j) = (self.hidden, self.joint);
    let mut s = Scratch::new(self);
    s.x.fill(0.0);
    self.lstm(&s.x, &mut s.state, &mut s.gx, &mut s.gh);
    self.predict(&s.state.h, &mut s.pred);
    let mut at = boost.map_or(0, Boost::start);

    let (mut out, frames, mut t) = (Vec::new(), enc.len() / j, 0);
    while t < frames {
      // Until a token, `t` steps by `SPAN`: the span ends within `START_FRAMES` too.
      let penalty =
        if out.is_empty() && t < START_FRAMES { START_BLANK_PENALTY } else { self.penalty };
      let frames_at = &enc[t * j..(t + SPAN).min(frames) * j];
      self.joint(frames_at, &s.pred, penalty, boost.map(|b| (b, at)), &mut s.joint);
      let Some(skip) = s.joint.span.iter().position(|&token| token != self.blank) else {
        t += s.joint.span.len();
        continue;
      };

      t += skip;
      let mut token = s.joint.span[skip];
      for _ in 0..MAX_SYMBOLS {
        out.push((token as u32, t as u32));
        s.x.copy_from_slice(&self.embed[token * n..][..n]);
        self.lstm(&s.x, &mut s.state, &mut s.gx, &mut s.gh);
        self.predict(&s.state.h, &mut s.pred);
        at = boost.map_or(0, |b| b.next(at, token));
        self.joint(&enc[t * j..][..j], &s.pred, 0.0, boost.map(|b| (b, at)), &mut s.joint);
        token = s.joint.span[0];
        if token == self.blank {
          break;
        }
      }

      t += 1;
    }

    out
  }

  /// One LSTM step on `x` from `st`'s state, into `st.nh`/`st.nc`, then swapped in.
  fn lstm(&self, x: &[f32], st: &mut State, gx: &mut [f32], gh: &mut [f32]) {
    let n = self.hidden;
    matvec_into(&self.wx, x, n, gx);
    matvec_into(&self.wh, &st.h, n, gh);
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    for j in 0..n {
      let gate = |i: usize| self.bias[i] + gx[i] + gh[i];
      let (i, f, g, o) = (gate(j), gate(n + j), gate(2 * n + j), gate(3 * n + j));
      st.nc[j] = sigmoid(f) * st.c[j] + sigmoid(i) * g.tanh();
      st.nh[j] = sigmoid(o) * st.nc[j].tanh();
    }
    std::mem::swap(&mut st.h, &mut st.nh);
    std::mem::swap(&mut st.c, &mut st.nc);
  }

  fn predict(&self, h: &[f32], pred: &mut [f32]) {
    matvec_into(&self.pred_w, h, self.hidden, pred);
    for (d, b) in pred.iter_mut().zip(&self.pred_b) {
      *d += b;
    }
  }

  /// The token of each frame in `enc` into `s.span`, blank's logit lowered by `penalty`, with
  /// `boost` in its state: see `choose`.
  fn joint(
    &self,
    enc: &[f32],
    pred: &[f32],
    penalty: f32,
    boost: Option<(&Boost, usize)>,
    s: &mut Joint,
  ) {
    for ((z, &e), &p) in s.z.iter_mut().zip(enc).zip(pred) {
      *z = (e + p).max(0.0);
    }
    matvec_into(&self.out_w, &s.z, self.joint, &mut s.logits);
    let rows = self.out_w.len() / self.joint;
    s.span.clear();
    for l in s.logits.chunks_exact(rows) {
      s.span.push(choose(l, &self.out_b, self.blank, penalty, boost, &mut s.tokens));
    }
  }
}

/// The token of the joint's outputs `d` plus `bias`, blank's lowered by `penalty`: the argmax, ties
/// to the lowest id, and when that isn't blank, `boost` picks it again.
fn choose(
  d: &[f32],
  bias: &[f32],
  blank: usize,
  penalty: f32,
  boost: Option<(&Boost, usize)>,
  logits: &mut Vec<f32>,
) -> usize {
  let mut best = (0, f32::NEG_INFINITY);
  for (v, (d, b)) in d.iter().zip(bias).enumerate() {
    let logit = d + b - if v == blank { penalty } else { 0.0 };
    if logit > best.1 {
      best = (v, logit);
    }
  }

  match boost {
    Some((b, state)) if best.0 != blank => {
      logits.clear();
      logits.extend(d.iter().zip(bias).map(|(d, b)| d + b));
      b.pick(state, logits, blank)
    }
    _ => best.0,
  }
}

/// Greedy CTC over `logits` `[frames][classes]`: per-frame argmax (ties go to the lowest id; the
/// reference takes it after a log-softmax, which only shifts each row), repeats of the previous
/// frame's label dropped, then blanks. Returns `(token, frame)` pairs; a token's frame is the
/// first of its run.
pub fn ctc(logits: &[f32], classes: usize, blank: usize) -> Vec<(u32, u32)> {
  let mut out = Vec::new();
  let mut prev = None;
  for (t, row) in logits.chunks_exact(classes).enumerate() {
    let mut best = (0, row[0]);
    for (v, &x) in row.iter().enumerate().skip(1) {
      if x > best.1 {
        best = (v, x);
      }
    }
    if prev != Some(best.0) && best.0 != blank {
      out.push((best.0 as u32, t as u32));
    }
    prev = Some(best.0);
  }
  out
}

#[cfg(test)]
mod tests {
  use crate::hotwords::Boost;

  #[test]
  fn hotwords_rank_tokens_not_blank() {
    // The term 4 5: from 4, token 5 earns 3. Blank is 0.
    let boost = Boost::new(&[(vec![4, 5], 1)], 3.0, None);
    let after = boost.next(boost.start(), 4);
    let bias = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let d = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let mut logits = Vec::new();
    assert_eq!(super::choose(&d, &bias, 0, 0.0, None, &mut logits), 6);
    assert_eq!(super::choose(&d, &bias, 0, 0.0, Some((&boost, after)), &mut logits), 5);
    let start = boost.start();
    assert_eq!(
      super::choose(&d, &bias, 0, 0.0, Some((&boost, start)), &mut logits),
      6,
      "nothing begun"
    );
    let d = [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(
      super::choose(&d, &bias, 0, 0.0, Some((&boost, after)), &mut logits),
      0,
      "blank stays"
    );
  }

  #[test]
  fn penalty_lowers_only_blank() {
    // Blank (0) leads token 2 by 1: a penalty of 2 lets the token through, the others stay put.
    let bias = [0.0; 4];
    let d = [3.0, 1.0, 2.0, 0.5];
    let mut logits = Vec::new();
    assert_eq!(super::choose(&d, &bias, 0, 0.0, None, &mut logits), 0);
    assert_eq!(super::choose(&d, &bias, 0, 2.0, None, &mut logits), 2);
    assert_eq!(super::choose(&d, &bias, 0, 0.5, None, &mut logits), 0, "still ahead");
  }
}
