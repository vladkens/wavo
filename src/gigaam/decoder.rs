// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Greedy decoding on the CPU. RNN-T: embedding + one LSTM layer as the predictor, joint network
//! `out(relu(enc + pred(h)))`; the encoder side of the joint is projected on the GPU. CTC: argmax
//! per frame over logits computed on the GPU, then collapse. Hotwords rank the RNN-T's token
//! logits again when the model picks a token (`hotwords`); CTC takes none.

use crate::cpu::{matmul, rows4};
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

struct State {
  h: Vec<f32>,
  c: Vec<f32>,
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
    let zero = State { h: vec![0.0; n], c: vec![0.0; n] };
    let mut next = self.lstm(&vec![0.0; n], &zero);
    let mut pred = self.predict(&next.h);
    let mut at = boost.map_or(0, Boost::start);

    let (mut out, frames, mut t) = (Vec::new(), enc.len() / j, 0);
    while t < frames {
      // Until a token, `t` steps by `SPAN`: the span ends within `START_FRAMES` too.
      let penalty =
        if out.is_empty() && t < START_FRAMES { START_BLANK_PENALTY } else { self.penalty };
      let frames_at = &enc[t * j..(t + SPAN).min(frames) * j];
      let span = self.joint(frames_at, &pred, penalty, boost.map(|b| (b, at)));
      let Some(skip) = span.iter().position(|&token| token != self.blank) else {
        t += span.len();
        continue;
      };

      t += skip;
      let mut token = span[skip];
      for _ in 0..MAX_SYMBOLS {
        out.push((token as u32, t as u32));
        next = self.lstm(&self.embed[token * n..][..n], &next);
        pred = self.predict(&next.h);
        at = boost.map_or(0, |b| b.next(at, token));
        token = self.joint(&enc[t * j..][..j], &pred, 0.0, boost.map(|b| (b, at)))[0];
        if token == self.blank {
          break;
        }
      }

      t += 1;
    }

    out
  }

  fn lstm(&self, x: &[f32], s: &State) -> State {
    let n = self.hidden;
    let (gx, gh) = (matmul(&self.wx, x, n), matmul(&self.wh, &s.h, n));
    let gate = |i: usize| self.bias[i] + gx[i] + gh[i];
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut next = State { h: vec![0.0; n], c: vec![0.0; n] };
    for j in 0..n {
      let (i, f, g, o) = (gate(j), gate(n + j), gate(2 * n + j), gate(3 * n + j));
      next.c[j] = sigmoid(f) * s.c[j] + sigmoid(i) * g.tanh();
      next.h[j] = sigmoid(o) * next.c[j].tanh();
    }
    next
  }

  fn predict(&self, h: &[f32]) -> Vec<f32> {
    let d = matmul(&self.pred_w, h, self.hidden);
    d.iter().zip(&self.pred_b).map(|(d, b)| b + d).collect()
  }

  /// The token of each frame in `enc`, blank's logit lowered by `penalty`, with `boost` in its
  /// state: see `choose`.
  fn joint(
    &self,
    enc: &[f32],
    pred: &[f32],
    penalty: f32,
    boost: Option<(&Boost, usize)>,
  ) -> Vec<usize> {
    let z: Vec<f32> = (enc.chunks_exact(self.joint))
      .flat_map(|e| e.iter().zip(pred).map(|(e, p)| (e + p).max(0.0)))
      .collect();
    let logits = matmul(&self.out_w, &z, self.joint);
    (logits.chunks_exact(self.out_w.len() / self.joint))
      .map(|l| choose(l, &self.out_b, self.blank, penalty, boost))
      .collect()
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
      let mut logits: Vec<f32> = d.iter().zip(bias).map(|(d, b)| d + b).collect();
      b.pick(state, &mut logits, blank)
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
    assert_eq!(super::choose(&d, &bias, 0, 0.0, None), 6);
    assert_eq!(super::choose(&d, &bias, 0, 0.0, Some((&boost, after))), 5);
    assert_eq!(super::choose(&d, &bias, 0, 0.0, Some((&boost, boost.start()))), 6, "nothing begun");
    let d = [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(super::choose(&d, &bias, 0, 0.0, Some((&boost, after))), 0, "blank stays");
  }

  #[test]
  fn penalty_lowers_only_blank() {
    // Blank (0) leads token 2 by 1: a penalty of 2 lets the token through, the others stay put.
    let bias = [0.0; 4];
    let d = [3.0, 1.0, 2.0, 0.5];
    assert_eq!(super::choose(&d, &bias, 0, 0.0, None), 0);
    assert_eq!(super::choose(&d, &bias, 0, 2.0, None), 2);
    assert_eq!(super::choose(&d, &bias, 0, 0.5, None), 0, "still ahead");
  }
}
