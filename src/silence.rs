// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Long runs of digital silence cut short before a model hears them.

use crate::Token;

/// What a run of exact zeros keeps, in samples (0.5 s).
const KEEP: usize = 8000;
/// Cuts are whole mel hops (10 ms), so token times move by whole milliseconds.
const HOP: usize = 160;

/// Each cut: where it is in the squeezed audio and how many samples it took out.
pub type Cuts = Vec<(usize, usize)>;

/// `pcm` with each run of exact zeros longer than [`KEEP`] cut down to it from its middle, and the
/// cuts. `None` when there is nothing to cut.
pub fn squeeze(pcm: &[f32]) -> Option<(Vec<f32>, Cuts)> {
  let (mut out, mut cuts, mut from, mut i) = (Vec::new(), Vec::new(), 0, 0);
  while let Some(start) = pcm[i..].iter().position(|&x| x == 0.0).map(|p| i + p) {
    i = pcm[start..].iter().position(|&x| x != 0.0).map_or(pcm.len(), |p| start + p);
    let cut = (i - start).saturating_sub(KEEP) / HOP * HOP;
    if cut > 0 {
      let at = start + (i - start - cut) / 2;
      out.extend_from_slice(&pcm[from..at]);
      cuts.push((out.len(), cut));
      from = at + cut;
    }
  }

  if cuts.is_empty() {
    return None;
  }

  out.extend_from_slice(&pcm[from..]);
  Some((out, cuts))
}

/// Moves the times of tokens from audio [`squeeze`]d with `cuts` back to the audio before it.
pub fn restore(tokens: &mut [Token], cuts: &[(usize, usize)]) {
  for t in tokens {
    let at = t.start_ms as usize * 16;
    let shift: usize = cuts.iter().take_while(|c| c.0 <= at).map(|c| c.1).sum();
    t.start_ms += (shift / 16) as u32;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Runs of zeros of the given lengths in samples, each after a sample holding its own index + 1.
  fn audio(runs: &[usize]) -> Vec<f32> {
    let mut pcm = Vec::new();
    for &n in runs {
      pcm.push(pcm.len() as f32 + 1.0);
      pcm.extend(std::iter::repeat_n(0.0, n));
    }
    pcm
  }

  #[test]
  fn short_runs_stay() {
    assert!(squeeze(&audio(&[0, KEEP, KEEP + HOP - 1, 100])).is_none());
    assert!(squeeze(&[]).is_none());
    assert!(squeeze(&vec![-0.0; KEEP]).is_none());
  }

  #[test]
  fn long_runs_are_cut_to_keep() {
    let mut pcm = vec![-0.0; 3 * KEEP]; // digital silence first, -0.0 too
    pcm.extend(audio(&[5 * KEEP + 7, KEEP, 2 * KEEP + 300]));
    let (out, cuts) = squeeze(&pcm).unwrap();
    let removed: usize = cuts.iter().map(|c| c.1).sum();
    assert_eq!(out.len(), pcm.len() - removed);
    assert_eq!(cuts.len(), 3);
    assert!(cuts.iter().all(|c| c.1 % HOP == 0), "{cuts:?}");
    let speech = |x: &[f32]| x.iter().copied().filter(|&v| v != 0.0).collect::<Vec<_>>();
    assert_eq!(speech(&out), speech(&pcm));
    let mut run = 0;
    for &x in out.iter().chain([1.0].iter()) {
      if x != 0.0 {
        assert!(run < KEEP + HOP, "a run of {run}");
        run = 0;
      } else {
        run += 1;
      }
    }
  }

  #[test]
  fn restore_finds_the_same_samples() {
    let pcm = audio(&[3 * KEEP + 1000, 16 * 20, 2 * KEEP, KEEP + 5 * HOP, 0]);
    let (out, cuts) = squeeze(&pcm).unwrap();
    // A token per nonzero sample on a whole millisecond: it moves back onto that sample.
    let at: Vec<usize> = (0..out.len()).filter(|&i| out[i] != 0.0 && i % 16 == 0).collect();
    let mut tokens: Vec<Token> =
      at.iter().map(|&i| Token { start_ms: (i / 16) as u32, ..Default::default() }).collect();
    restore(&mut tokens, &cuts);
    for (t, &i) in tokens.iter().zip(&at) {
      assert_eq!(pcm[t.start_ms as usize * 16], out[i]);
    }
  }
}
