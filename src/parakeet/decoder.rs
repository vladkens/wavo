// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! TDT greedy decoding on the CPU: a predictor of stacked LSTM layers over the last emitted token,
//! and a joint `out(relu(enc + pred(h)))` whose outputs are the token logits, then one logit per
//! duration (how many frames to advance). The encoder side of the joint is projected on the GPU.
//! Q8_0 weights stay Q8_0. Q4_0 and Q5_0 are stored as signed codes with the block scale, so an
//! LSTM step and a joint (V3's: 13.5 MB) stay in the performance cores' L2. Q4_K keeps nibbles
//! and the f32 products `d·scale` and `dmin·min` per 32 weights; the dot subtracts the minimum
//! in that pass. Q4_1 and Q5_1 expand to f32 because each block has a minimum. F32 and F16 ones
//! (some converted models) are kept as f32. Hotwords rank the token logits again when the model
//! picks a token (`hotwords`).

use crate::cpu::{Matrix, matvecs_into};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::hotwords::Boost;

pub struct Decoder {
  hidden: usize,
  joint: usize,
  /// Token classes, blank included.
  classes: usize,
  blank: usize,
  durations: Vec<usize>,
  /// How many symbols the search may emit: per frame, or over the whole clip.
  budget: SymbolBudget,
  /// `[classes][hidden]`
  embed: Matrix,
  lstm: Vec<Lstm>,
  /// `[joint][hidden]`
  pred_w: Matrix,
  pred_b: Vec<f32>,
  /// `[classes + durations][joint]`
  out_w: Matrix,
  out_b: Vec<f32>,
}

struct Lstm {
  /// `[4·hidden][hidden]`, gates i, f, g, o.
  wx: Matrix,
  wh: Matrix,
  /// `bias_ih + bias_hh`
  bias: Vec<f32>,
}

/// How many symbols the search may emit: `PerFrame` resets on each frame advance, `Global`
/// counts every decision of the clip (Parakeet Ultra's `max_symbols` per frame overall).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymbolBudget {
  PerFrame(usize),
  Global(usize),
}

impl Decoder {
  pub fn new(g: &Gguf, classes: usize, blank: usize) -> Result<Self> {
    let u = |key: &str| g.get::<u32>(&format!("stt.parakeet.{key}")).map(|v| v as usize);
    let (hidden, joint) = (u("predictor.hidden")?, u("joint.hidden")?);
    let durations = g.array::<i32>("stt.parakeet.tdt.durations")?;
    let max_symbols = u("tdt.max_symbols")?;
    g.check("stt.parakeet.joint.activation", &["relu"])?;
    g.check("stt.parakeet.predictor.vocab", &[classes as u32])?;
    if u("joint.num_extra_outputs")? != durations.len() || durations.iter().any(|&d| d < 0) {
      bail!("TDT durations {durations:?} don't match the joint's extra outputs");
    }
    if durations.is_empty() {
      bail!("TDT durations are empty");
    }
    let global = match g.optional::<&str>("stt.parakeet.tdt.symbol_budget")? {
      None | Some("per_frame") => false,
      Some("global") => true,
      Some(other) => bail!("stt.parakeet.tdt.symbol_budget is {other:?}"),
    };
    if max_symbols == 0 {
      bail!("stt.parakeet.tdt.max_symbols is 0");
    }
    if hidden == 0 || joint == 0 {
      bail!("parakeet: predictor.hidden {hidden} or joint.hidden {joint} is 0");
    }
    if classes == 0 || blank >= classes {
      bail!("parakeet: {classes} token classes, blank {blank}");
    }
    let budget =
      if global { SymbolBudget::Global(max_symbols) } else { SymbolBudget::PerFrame(max_symbols) };
    let t = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| t.to_f32());
    let q = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| Matrix::new(&t));
    let lstm = (0..u("predictor.n_layers")?)
      .map(|l| {
        Ok(Lstm {
          wx: q(&format!("pred.lstm.{l}.Wx"), &[hidden, 4 * hidden])?,
          wh: q(&format!("pred.lstm.{l}.Wh"), &[hidden, 4 * hidden])?,
          bias: t(&format!("pred.lstm.{l}.bias"), &[4 * hidden])?,
        })
      })
      .collect::<Result<_>>()?;
    let outputs = classes + durations.len();
    Ok(Self {
      hidden,
      joint,
      classes,
      blank,
      durations: durations.into_iter().map(|d| d as usize).collect(),
      budget,
      embed: q("pred.embed.weight", &[hidden, classes])?,
      lstm,
      pred_w: q("joint.pred.weight", &[hidden, joint])?,
      pred_b: t("joint.pred.bias", &[joint])?,
      out_w: q("joint.out.weight", &[joint, outputs])?,
      out_b: t("joint.out.bias", &[outputs])?,
    })
  }

  /// Greedy search over `enc`, rows of `width` that start with the joint's encoder projection
  /// (with bias), biased by `boost`. Returns `(token, frame)` pairs. The first predictor input and
  /// state are zeros.
  pub fn decode(&self, enc: &[f32], width: usize, boost: Option<&Boost>) -> Vec<(u32, u32)> {
    if width == 0 {
      return Vec::new();
    }
    let j = self.joint;
    let state_len = 2 * self.lstm.len() * self.hidden;
    let mut sc = DecoderScratch {
      state: vec![0.0; state_len],
      next: vec![0.0; state_len],
      x: vec![0.0; self.hidden],
      gx: vec![0.0; 4 * self.hidden],
      gh: vec![0.0; 4 * self.hidden],
      pred: vec![0.0; j],
      z: vec![0.0; j],
      logits: vec![0.0; self.out_w.len()],
    };
    self.predict(None, &mut sc);
    let mut at = boost.map_or(0, Boost::start);
    greedy(enc.len() / width, self.blank, &self.durations, self.budget, |t, emitted| {
      if let Some(token) = emitted {
        std::mem::swap(&mut sc.state, &mut sc.next);
        self.predict(Some(token), &mut sc);
        at = boost.map_or(0, |b| b.next(at, token));
      }
      self.joint(&enc[t * width..][..j], &mut sc, boost.map(|b| (b, at)))
    })
  }

  /// One step of the LSTM layers from `sc.state` (per layer h, then c) on the embedding of `token`,
  /// or zeros. Writes the next state to `sc.next` and the joint's predictor projection to
  /// `sc.pred`.
  fn predict(&self, token: Option<usize>, sc: &mut DecoderScratch) {
    let n = self.hidden;
    match token {
      None => sc.x.fill(0.0),
      Some(t) => self.embed.row_into(t, &mut sc.x),
    }
    for ((l, s), out) in
      self.lstm.iter().zip(sc.state.chunks_exact(2 * n)).zip(sc.next.chunks_exact_mut(2 * n))
    {
      let (h, c) = s.split_at(n);
      matvecs_into([(&l.wx, &sc.x, &mut sc.gx), (&l.wh, h, &mut sc.gh)]);
      let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
      let gate = |i: usize| sc.gx[i] + sc.gh[i] + l.bias[i];
      let (nh, nc) = out.split_at_mut(n);
      for k in 0..n {
        let (i, f, g, o) = (gate(k), gate(n + k), gate(2 * n + k), gate(3 * n + k));
        nc[k] = sigmoid(f) * c[k] + sigmoid(i) * g.tanh();
        nh[k] = sigmoid(o) * nc[k].tanh();
      }
      sc.x.copy_from_slice(nh);
    }
    matvecs_into([(&self.pred_w, &sc.x, &mut sc.pred)]);
    for (d, b) in sc.pred.iter_mut().zip(&self.pred_b) {
      *d += b;
    }
  }

  /// The joint's token and duration index for one frame, with `boost` in its state.
  fn joint(
    &self,
    enc: &[f32],
    sc: &mut DecoderScratch,
    boost: Option<(&Boost, usize)>,
  ) -> (usize, usize) {
    for ((z, &e), &p) in sc.z.iter_mut().zip(enc).zip(&sc.pred) {
      *z = (e + p).max(0.0);
    }
    matvecs_into([(&self.out_w, &sc.z, &mut sc.logits)]);
    for (d, b) in sc.logits.iter_mut().zip(&self.out_b) {
      *d += b;
    }
    choose(&mut sc.logits, self.classes, self.blank, boost)
  }
}

struct DecoderScratch {
  state: Vec<f32>,
  next: Vec<f32>,
  x: Vec<f32>,
  gx: Vec<f32>,
  gh: Vec<f32>,
  pred: Vec<f32>,
  z: Vec<f32>,
  logits: Vec<f32>,
}

/// The token and duration index of the joint's `logits` (`classes` tokens, then durations), each
/// the first maximum; `boost` picks a non-blank token again.
fn choose(
  logits: &mut [f32],
  classes: usize,
  blank: usize,
  boost: Option<(&Boost, usize)>,
) -> (usize, usize) {
  let (tokens, durations) = logits.split_at_mut(classes);
  let token = match (argmax(tokens), boost) {
    (token, Some((b, state))) if token != blank => b.pick(state, tokens, blank),
    (token, _) => token,
  };

  (token, argmax(durations))
}

fn argmax(v: &[f32]) -> usize {
  let mut best = 0;
  for (i, &x) in v.iter().enumerate() {
    if x > v[best] {
      best = i;
    }
  }
  best
}

/// TDT greedy search over `frames`, as `decode_tdt_greedy` in transcribe.cpp's
/// `src/arch/parakeet/decoder.cpp`. `joint(t, emitted)` scores frame t and returns the token and
/// duration index; `emitted` is the token of the previous decision if it emitted one, for the
/// predictor to step on. A token is emitted at the current frame; then the frame advances by the
/// duration, and a blank of duration 0 moves on one frame. `budget`: decisions on one frame are
/// capped at `SymbolBudget::PerFrame`'s count, or `SymbolBudget::Global`'s over the whole clip,
/// `max_symbols` times the frames (saturating, so a crafted value can't overflow).
fn greedy(
  frames: usize,
  blank: usize,
  durations: &[usize],
  budget: SymbolBudget,
  mut joint: impl FnMut(usize, Option<usize>) -> (usize, usize),
) -> Vec<(u32, u32)> {
  let (max_symbols, global) = match budget {
    SymbolBudget::PerFrame(n) => (n, false),
    SymbolBudget::Global(n) => (n, true),
  };
  let (mut out, mut t, mut symbols, mut emitted) = (Vec::new(), 0, 0, None);
  let mut left = if global { max_symbols.saturating_mul(frames) } else { usize::MAX };
  while t < frames && left > 0 {
    let (token, d) = joint(t, emitted.take());
    if token != blank {
      out.push((token as u32, t as u32));
      emitted = Some(token);
    }

    if global {
      left -= 1;
      t += if token == blank { durations[d].max(1) } else { durations[d] };
      continue;
    }

    t += durations[d];
    symbols += 1;
    if durations[d] != 0 {
      symbols = 0;
    } else if symbols >= max_symbols || token == blank {
      t += 1;
      symbols = 0;
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use crate::hotwords::Boost;

  const BLANK: usize = 9;

  /// Per decision: the frame, and the token passed to the predictor.
  type Calls = Vec<(usize, Option<usize>)>;

  /// `greedy` over scripted decisions.
  fn run(
    frames: usize,
    durations: &[usize],
    script: &[(usize, usize)],
  ) -> (Vec<(u32, u32)>, Calls) {
    run_budget(frames, durations, super::SymbolBudget::PerFrame(10), script)
  }

  fn run_budget(
    frames: usize,
    durations: &[usize],
    budget: super::SymbolBudget,
    script: &[(usize, usize)],
  ) -> (Vec<(u32, u32)>, Calls) {
    let mut calls = Vec::new();
    let mut script = script.iter();
    let out = super::greedy(frames, BLANK, durations, budget, |t, emitted| {
      calls.push((t, emitted));
      *script.next().expect("script too short")
    });
    assert!(script.next().is_none(), "script too long");
    (out, calls)
  }

  #[test]
  fn blank_moves_on_and_tokens_stay() {
    // Duration indices map to the metadata values: 2 → 3 frames.
    let script = [(BLANK, 0), (5, 0), (6, 2), (BLANK, 1), (7, 1)];
    let (out, calls) = run(6, &[0, 1, 3], &script);
    assert_eq!(out, [(5, 1), (6, 1), (7, 5)]);
    assert_eq!(calls, [(0, None), (1, None), (1, Some(5)), (4, Some(6)), (5, None)]);
  }

  #[test]
  fn ten_decisions_per_frame() {
    // Frame 0: ten tokens of duration 0, then the cap moves on. Frame 1: nine tokens and a blank
    // of duration 0, which is the tenth decision.
    let mut script = vec![(5, 0); 19];
    script.extend([(BLANK, 0), (6, 1)]);
    let (out, calls) = run(3, &[0, 1], &script);
    let frames: Vec<u32> = out.iter().map(|&(_, t)| t).collect();
    assert_eq!(frames, [vec![0; 10], vec![1; 9], vec![2]].concat());
    assert_eq!(calls.iter().filter(|c| c.0 == 1).count(), 10);
  }

  #[test]
  fn global_budget() {
    // Twelve tokens on frame 0, past the per-frame cap of 10, and a blank; then the budget of
    // 10 · 2 decisions ends the search on frame 1, without a blank.
    let mut script = vec![(5, 0); 12];
    script.push((BLANK, 0));
    script.extend([(6, 0); 7]);
    let (out, calls) = run_budget(2, &[0, 1], super::SymbolBudget::Global(10), &script);
    let frames: Vec<u32> = out.iter().map(|&(_, t)| t).collect();
    assert_eq!(frames, [vec![0; 12], vec![1; 7]].concat());
    assert_eq!(calls.len(), 20);
  }

  #[test]
  fn global_budget_saturates() {
    // `usize::MAX` symbols over two frames would overflow `max_symbols * frames`; the search
    // runs its script instead of panicking.
    let mut script = vec![(5, 0); 3];
    script.extend([(BLANK, 1); 2]);
    let (out, calls) = run_budget(2, &[0, 1], super::SymbolBudget::Global(usize::MAX), &script);
    assert_eq!(out, [(5, 0), (5, 0), (5, 0)]);
    assert_eq!(calls.len(), 5);
    assert_eq!(super::SymbolBudget::Global(usize::MAX), super::SymbolBudget::Global(usize::MAX));
    assert_ne!(super::SymbolBudget::Global(1), super::SymbolBudget::PerFrame(1));
  }

  #[test]
  fn hotwords_rank_tokens_not_blank() {
    // The term 4 5: from 4, token 5 earns 3.
    let boost = Boost::new(&[(vec![4, 5], 1)], 3.0, None);
    let after = boost.next(boost.start(), 4);
    // Logits of tokens 0..10 (blank 9), then of two durations.
    let mut logits = vec![0.0; 12];
    (logits[6], logits[5], logits[BLANK], logits[11]) = (2.0, 0.0, 1.0, 1.0);
    let plain = super::choose(&mut logits.clone(), 10, BLANK, None);
    assert_eq!(plain, (6, 1));
    assert_eq!(super::choose(&mut logits.clone(), 10, BLANK, Some((&boost, after))), (5, 1));
    // Where the model picks blank, blank it stays, however near the term's token.
    logits[BLANK] = 2.5;
    assert_eq!(super::choose(&mut logits, 10, BLANK, Some((&boost, after))), (BLANK, 1));
  }
}
