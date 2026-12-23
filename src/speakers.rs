// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Speaker turns and the speaker-attributed transcript.

use std::collections::HashMap;
use std::ops::Range;

use crate::Transcript;

/// A stretch of audio where one speaker talks, from
/// [`Diarizer::diarize`](crate::Diarizer::diarize). Two speakers' turns overlap where they talk at
/// once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Turn {
  /// The speaker, from 0: speakers are numbered in the order they first talk in the audio, so the
  /// same voice has the same number throughout one call, but not across calls.
  pub speaker: u32,
  /// Start in milliseconds from the start of the audio, a multiple of the model's 10 ms frame.
  pub start_ms: u32,
  /// End in milliseconds, a multiple of 10 after `start_ms`.
  pub end_ms: u32,
}

/// Consecutive words of one speaker in a [`Transcript`], from [`Transcript::utterances`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Utterance {
  /// The speaker as in [`Turn::speaker`]; `None` only when there were no turns at all.
  pub speaker: Option<u32>,
  /// Where its first word starts, in milliseconds from the start of the audio.
  pub start_ms: u32,
  /// Where its last word ends, in milliseconds, as [`Word::end_ms`](crate::Word::end_ms).
  pub end_ms: u32,
  /// Its words, as in [`Transcript::text`].
  pub text: String,
  /// Its tokens: a range of [`Transcript::tokens`].
  pub tokens: Range<usize>,
}

/// A non-speech acoustic event annotation in a [`Transcript`], such as laughter, applause, or
/// music, separated from spoken [`Transcript::text`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AcousticEvent {
  /// Start of the enclosing segment, in milliseconds from the start of the audio.
  pub start_ms: u32,
  /// End of the enclosing segment, in milliseconds from the start of the audio.
  pub end_ms: u32,
  /// Speaker index (0-based, as in [`Utterance::speaker`]), when attributed to a speaker.
  pub speaker: Option<u32>,
  /// Event label without delimiters (for example `"laughter"` or `"music"`).
  pub label: String,
}

impl Transcript {
  /// The transcript cut into utterances by speaker, given the [`Turn`]s of the same audio: each
  /// of its [`words`](Transcript::words) goes to the speaker whose turns overlap the word's span
  /// most, or when none does to the speaker of the nearest turn; consecutive words of a speaker
  /// make an utterance. The utterances hold every token, in order; there are none without words.
  ///
  /// The attribution is only as fine as the words' times: per word for Parakeet and GigaAM; per
  /// segment for Whisper; none for Moonshine. An utterance's text is its tokens' pieces, `▁` as a
  /// space, trimmed. When `turns` is empty and the transcript already carries speaker-attributed
  /// [`Transcript::utterances`] from a joint model such as MOSS, those utterances are returned as
  /// they are.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
  /// let diarizer = wavo::Diarizer::load("nemotron-3-diarization-q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// let transcript = model.transcribe(&pcm)?;
  /// for u in transcript.utterances(&diarizer.diarize(&pcm)?) {
  ///   println!("Speaker {}: {}", u.speaker.map_or(0, |s| s + 1), u.text);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn utterances(&self, turns: &[Turn]) -> Vec<Utterance> {
    if turns.is_empty() && !self.utterances.is_empty() {
      return self.utterances.clone();
    }

    let mut out: Vec<Utterance> = Vec::new();
    for w in self.words() {
      let speaker = speaker(turns, w.start_ms, w.end_ms);
      match out.last_mut() {
        Some(u) if u.speaker == speaker => (u.end_ms, u.tokens.end) = (w.end_ms, w.tokens.end),
        last => {
          // Spaces between words, which no word holds, go to the utterance before.
          if let Some(u) = last {
            u.tokens.end = w.tokens.start;
          }

          let (start_ms, end_ms) = (w.start_ms, w.end_ms);
          out.push(Utterance { speaker, start_ms, end_ms, tokens: w.tokens, ..Default::default() });
        }
      }
    }

    if let Some(u) = out.first_mut() {
      u.tokens.start = 0;
    }

    if let Some(u) = out.last_mut() {
      u.tokens.end = self.tokens.len();
    }

    for u in &mut out {
      let text: String =
        self.tokens[u.tokens.clone()].iter().map(|t| t.piece.replace('▁', " ")).collect();
      u.text = text.trim().to_string();
    }

    out
  }
}

/// Applies a `0`-based speaker relabel map to a transcript's utterances and acoustic events,
/// compacting resulting IDs in order of first appearance.
pub(crate) fn apply_speaker_map(t: &mut Transcript, remap: &[u32]) {
  apply_speaker_map_slice(&mut t.utterances, &mut t.events, remap);
}

/// Applies a `0`-based speaker relabel map to standalone `utterances` and `events`, compacting
/// resulting IDs in order of first appearance.
pub(crate) fn apply_speaker_map_slice(
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  remap: &[u32],
) {
  if remap.is_empty() {
    return;
  }
  let mut dense: HashMap<u32, u32> = HashMap::new();
  let mut map_one = |s: u32| -> u32 {
    let target = remap.get(s as usize).copied().unwrap_or(s);
    let next = dense.len() as u32;
    *dense.entry(target).or_insert(next)
  };
  for u in utterances {
    if let Some(s) = u.speaker.as_mut() {
      *s = map_one(*s);
    }
  }
  for e in events {
    if let Some(s) = e.speaker.as_mut() {
      *s = map_one(*s);
    }
  }
}

/// Per speaker, the milliseconds of `turns` that overlap `start..end`, in first-seen order:
/// speakers with no overlap are left out.
fn overlaps(turns: &[Turn], start: u32, end: u32) -> Vec<(u32, u32)> {
  let overlap = |t: &Turn| end.min(t.end_ms).saturating_sub(start.max(t.start_ms));
  let mut by: Vec<(u32, u32)> = Vec::new();
  for t in turns {
    let ms = overlap(t);
    if ms == 0 {
      continue;
    }

    match by.iter_mut().find(|b| b.0 == t.speaker) {
      Some(b) => b.1 += ms,
      None => by.push((t.speaker, ms)),
    }
  }

  by
}

/// The speaker whose turns overlap `start..end` most (the lower one on a tie), else the speaker of
/// the nearest turn.
fn speaker(turns: &[Turn], start: u32, end: u32) -> Option<u32> {
  let gap = |t: &Turn| t.start_ms.saturating_sub(end).max(start.saturating_sub(t.end_ms));
  let by = overlaps(turns, start, end);
  let best = by.iter().min_by_key(|b| (std::cmp::Reverse(b.1), b.0));
  best.map(|b| b.0).or_else(|| turns.iter().min_by_key(|t| (gap(t), t.speaker)).map(|t| t.speaker))
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::Token;

  fn transcript(pieces: &[(&str, u32)]) -> Transcript {
    let token = |&(piece, start_ms): &(&str, u32)| {
      let mut t = Token::default();
      (t.piece, t.start_ms) = (piece.to_string(), start_ms);
      t
    };
    Transcript { tokens: pieces.iter().map(token).collect(), ..Default::default() }
  }

  fn turn(speaker: u32, start_ms: u32, end_ms: u32) -> Turn {
    Turn { speaker, start_ms, end_ms }
  }

  fn said(t: &Transcript, turns: &[Turn]) -> Vec<(Option<u32>, String, u32, u32)> {
    t.utterances(turns).into_iter().map(|u| (u.speaker, u.text, u.start_ms, u.end_ms)).collect()
  }

  #[test]
  fn words_follow_turns() {
    let t = transcript(&[
      ("▁Hel", 0),
      ("lo", 80),
      ("▁there.", 400),
      ("▁Hi", 2000),
      ("!", 2080),
      ("▁Bye", 5000),
    ]);
    let turns = [turn(0, 0, 1200), turn(1, 1900, 2500), turn(0, 4800, 5600)];
    let u = |s, text: &str, a, b| (Some(s), text.to_string(), a, b);
    assert_eq!(
      said(&t, &turns),
      [u(0, "Hello there.", 0, 600), u(1, "Hi!", 2000, 2280), u(0, "Bye", 5000, 5200)]
    );
    let all = t.utterances(&turns);
    assert_eq!(all.iter().map(|u| u.tokens.clone()).collect::<Vec<_>>(), [0..3, 3..5, 5..6]);

    // A word goes to the speaker it overlaps longer; in a pause to the nearest turn.
    let turns = [turn(1, 0, 300), turn(0, 300, 2000), turn(1, 1900, 2500)];
    assert_eq!(
      said(&t, &turns),
      [u(1, "Hello", 0, 280), u(0, "there.", 400, 600), u(1, "Hi! Bye", 2000, 5200)]
    );
    assert_eq!(said(&t, &[]), [(None, "Hello there. Hi! Bye".into(), 0, 5200)]);
    // The pause after a word isn't the word's: the next speaker's turn starting in it doesn't
    // take the word.
    let t = transcript(&[("▁Not", 0), ("▁now.", 300), ("▁Why?", 1100)]);
    let turns = [turn(0, 0, 550), turn(1, 600, 1600)];
    assert_eq!(said(&t, &turns), [u(0, "Not now.", 0, 500), u(1, "Why?", 1100, 1300)]);
    // A piece without `▁` continues its word past a pause, in the speaker of the word's start.
    let t = transcript(&[("▁ask", 3600), ("▁not", 3920), ("hing", 4960), (".", 4960)]);
    let turns = [turn(0, 3300, 4590), turn(1, 5220, 9610)];
    assert_eq!(said(&t, &turns), [u(0, "ask nothing.", 3600, 4920)]);
    assert!(Transcript::default().utterances(&turns).is_empty());
  }

  #[test]
  fn segments_and_spaces() {
    // Whisper: a segment's tokens share its start, and its words its speaker.
    let t = transcript(&[(" A", 0), (" b", 0), (" c.", 0), (" Next", 3000)]);
    let turns = [turn(0, 0, 700), turn(1, 700, 4000)];
    let got: Vec<_> = said(&t, &turns).into_iter().map(|u| (u.0, u.1)).collect();
    assert_eq!(got, [(Some(0), "A b c.".into()), (Some(1), "Next".into())]);
    // A character vocabulary: a space token starts each word, timed by its first letter.
    let t = transcript(&[("д", 0), ("а", 40), (" ", 80), ("н", 2000), ("е", 2040), ("т", 2080)]);
    let turns = [turn(0, 0, 500), turn(1, 1800, 2500)];
    let got: Vec<_> = said(&t, &turns).into_iter().map(|u| (u.0, u.1)).collect();
    assert_eq!(got, [(Some(0), "да".into()), (Some(1), "нет".into())]);
    assert_eq!(said(&t, &[turn(0, 0, 3000)])[0].1, "да нет");
    // Whisper's segments of text without spaces: a pause starts a word.
    let t = transcript(&[("我们", 0), ("走吧。", 0), ("好", 2000)]);
    let turns = [turn(0, 0, 1500), turn(1, 1900, 3000)];
    let got: Vec<_> = said(&t, &turns).into_iter().map(|u| (u.0, u.1)).collect();
    assert_eq!(got, [(Some(0), "我们走吧。".into()), (Some(1), "好".into())]);
  }

  #[test]
  fn zero_overlap_turns_are_skipped() {
    // Only speaker 1's turn overlaps 1000..1200: the others add no (speaker, 0) entries.
    let turns = [turn(0, 0, 200), turn(1, 950, 1150), turn(0, 5000, 6000)];
    assert_eq!(overlaps(&turns, 1000, 1200), [(1, 150)]);

    // A speaker's overlapping turns add up, a non-overlapping one in between adds nothing.
    let turns = [turn(0, 0, 600), turn(1, 100, 200), turn(0, 500, 900), turn(1, 700, 900)];
    assert_eq!(overlaps(&turns, 400, 800), [(0, 500), (1, 100)]);

    // In a pause no turn overlaps, so the word goes to the nearest turn.
    let t = transcript(&[("▁word", 1000)]);
    let turns = [turn(0, 0, 200), turn(1, 3000, 4000)];
    assert_eq!(said(&t, &turns), [(Some(0), "word".into(), 1000, 1200)]);
  }

  #[test]
  fn native_utterances_returned_when_turns_empty() {
    let mut t = transcript(&[("▁Hi.", 100), ("▁Bye.", 900)]);
    t.utterances = vec![
      Utterance { speaker: Some(0), start_ms: 100, end_ms: 600, text: "Hi.".into(), tokens: 0..1 },
      Utterance {
        speaker: Some(1),
        start_ms: 900,
        end_ms: 1400,
        text: "Bye.".into(),
        tokens: 1..2,
      },
    ];
    assert_eq!(t.utterances(&[]), t.utterances);
    // Explicit external turns still override native utterances.
    let got = said(&t, &[turn(0, 0, 2000)]);
    assert_eq!(got, [(Some(0), "Hi. Bye.".into(), 100, 1100)]);
  }
}
