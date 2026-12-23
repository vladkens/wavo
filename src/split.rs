// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Long audio split at its quietest moments, by frame energy without a VAD model (the pieces of
//! [`Options::vad`](crate::Options::vad) are its speech instead), and the pieces' transcripts
//! joined back into one.

use std::ops::Range;

use crate::Transcript;

/// Samples per energy frame (10 ms); cuts fall on frame starts.
const FRAME: usize = 160;
/// Frames in the window that picks a pause (300 ms): long enough to prefer pauses between
/// sentences to gaps between words.
const WINDOW: usize = 30;
/// The last piece is at least this many samples (1 s).
pub(crate) const MIN_TAIL: usize = 16000;
/// The shortest piece `split` makes, in ms.
pub(crate) const MIN_MS: u32 = 5000;

/// Splits 16 kHz audio at its quietest moments into pieces of at most `max_ms` milliseconds, and
/// returns their sample ranges: contiguous, covering all of `pcm`, one range when it fits.
///
/// Each cut lies between `max_ms / 2` and `max_ms` into its piece (and 1 s before the end): in the
/// latest 300 ms window there with at most twice the least energy, at its quietest 10 ms. Only
/// relative energy counts, so the level and steady noise don't matter, and without a pause the
/// cut still lands on a quiet moment. It is no voice activity detection: silence stays in the
/// pieces ([`Vad::speech`](crate::Vad::speech) finds the speech instead). `max_ms` below 5000
/// counts as 5000; `u32::MAX` (49 days) keeps any real recording in one piece. It never fails:
/// empty audio gives one empty range.
///
/// [`Model::transcribe_long`](crate::Model::transcribe_long) splits with it; use it directly to
/// transcribe the pieces in your own way, and shift each piece's token `start_ms` by its start
/// (`range.start / 16` ms; cuts fall on whole milliseconds).
///
/// # Examples
///
/// ```
/// let pcm = vec![0.0f32; 16_000 * 40]; // 40 s
/// let pieces = wavo::split(&pcm, 15_000);
/// assert_eq!(pieces.len(), 3);
/// assert!(pieces.iter().all(|r| r.len() <= 16 * 15_000));
/// assert_eq!((pieces[0].start, pieces[2].end), (0, pcm.len()));
/// ```
pub fn split(pcm: &[f32], max_ms: u32) -> Vec<Range<usize>> {
  let max = max_samples(max_ms);
  // Audio that fits takes no energy pass.
  let fits = pcm.len() <= max;
  let energy: Vec<f32> = match fits {
    true => Vec::new(),
    false => frame_energy(pcm),
  };
  let (mut out, mut start) = (Vec::new(), 0);
  while pcm.len() - start > max {
    let cut = next_cut(pcm.len(), &energy, start, max);
    out.push(start..cut);
    start = cut;
  }
  out.push(start..pcm.len());
  out
}

/// `max_ms` as samples: below [`MIN_MS`] counts as it.
pub(crate) fn max_samples(max_ms: u32) -> usize {
  (max_ms.max(MIN_MS) as usize).saturating_mul(16)
}

/// The energy of each 10 ms frame of `pcm`: the sum of its squared samples.
fn frame_energy(pcm: &[f32]) -> Vec<f32> {
  pcm
    .chunks(FRAME)
    .map(|f| {
      // Eight independent accumulators break the serial FP add chain so LLVM vectorizes it.
      let mut acc = [0.0f32; 8];
      let (chunks, tail) = f.as_chunks::<8>();
      for c in chunks {
        for i in 0..8 {
          acc[i] += c[i] * c[i];
        }
      }
      for (i, &x) in tail.iter().enumerate() {
        acc[i] += x * x;
      }
      ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
    })
    .collect()
}

/// Quietest cut frame inside `energy` (`energy[0]` corresponds to frame `first`).
fn quietest_cut(energy: &[f32], first: usize) -> usize {
  let sums: Vec<f32> =
    (0..=energy.len() - WINDOW).map(|f| energy[f..f + WINDOW].iter().sum()).collect();
  let least = sums.iter().copied().fold(f32::INFINITY, f32::min);
  // None only when every sum is NaN: then the latest window.
  let quiet = sums.iter().rposition(|&s| s <= 2.0 * least);
  let window = quiet.unwrap_or(sums.len() - 1);
  let frames = (window..window + WINDOW).rev();
  (first + frames.min_by(|&a, &b| energy[a].total_cmp(&energy[b])).unwrap()) * FRAME
}

/// The cut ending the piece of `pcm` that starts at `start` (a frame start) and may run `max`
/// samples, in the audio of `len` samples whose frame energies are `energy`: what [`split`] cuts
/// at there. `len - start` must be past `max`.
fn next_cut(len: usize, energy: &[f32], start: usize, max: usize) -> usize {
  let first = (start + max / 2) / FRAME;
  let end = (start + max).min(len - MIN_TAIL) / FRAME;
  quietest_cut(&energy[first..end], first)
}

/// The cut [`split`] would make in `pcm` at its first piece (`max_ms` below 5000 counts as 5000):
/// `None` when it fits in one piece.
pub(crate) fn cut_one(pcm: &[f32], max_ms: u32) -> Option<usize> {
  let max = max_samples(max_ms);
  if pcm.len() <= max {
    return None;
  }
  let first = (max / 2) / FRAME;
  let end = max.min(pcm.len() - MIN_TAIL) / FRAME;
  let energy = frame_energy(&pcm[first * FRAME..(end * FRAME).min(pcm.len())]);
  Some(quietest_cut(&energy, first))
}

/// Appends the transcript of the next piece, its token times already from the start of the
/// audio: texts joined with a space, an empty one skipped, and none where Chinese or Japanese text
/// goes on, which has no spaces. With a character vocabulary (`chars`), whose words have no `▁`,
/// the space also starts the piece's first token unless it is a space.
pub(crate) fn append(out: &mut Transcript, mut part: Transcript, chars: bool) {
  let last = out.text.chars().rev().find(|c| c.is_alphabetic());
  let unspaced = last.is_some_and(cjk) && chinese_or_japanese(&part.text);
  if !unspaced && !part.text.is_empty() && !out.text.is_empty() {
    out.text.push(' ');
    if let (true, Some(first)) = (chars, part.tokens.first_mut())
      && !first.piece.starts_with(' ')
    {
      first.piece.insert(0, ' ');
    }
  }

  let tok_base = out.tokens.len();
  for u in &mut part.utterances {
    u.tokens.start += tok_base;
    u.tokens.end += tok_base;
  }

  out.text += &part.text;
  out.tokens.extend(part.tokens);
  out.utterances.extend(part.utterances);
  out.events.extend(part.events);
}

/// Whether most letters of `text` are Chinese characters or kana, as the reference's
/// `is_chinese_or_japanese_script` in `src/arch/cohere_v2/text.cpp`.
pub(crate) fn chinese_or_japanese(text: &str) -> bool {
  let letters = text.chars().filter(|c| c.is_alphabetic());
  2 * letters.clone().filter(|&c| cjk(c)).count() > letters.count()
}

/// Whether `c` is a Chinese character (CJK ideographs and their extensions) or kana.
fn cjk(c: char) -> bool {
  let c = c as u32;
  [
    0x4E00..=0x9FFF,
    0x3400..=0x4DBF,
    0x20000..=0x2A6DF,
    0x2A700..=0x2B73F,
    0x2B740..=0x2B81F,
    0x2B820..=0x2CEAF,
    0xF900..=0xFAFF,
    0x2F800..=0x2FA1F,
    0x3040..=0x30FF,
    0x31F0..=0x31FF,
    0xFF66..=0xFF9F,
  ]
  .iter()
  .any(|r| r.contains(&c))
}

#[cfg(test)]
mod tests {
  use std::f32::consts::TAU;

  use super::*;

  const SEC: usize = 16000;

  /// Speech-like tone bursts at 0.5 with the given pauses (start and length in ms) filled by
  /// `floor`-level noise.
  fn audio(ms: usize, pauses: &[(usize, usize)], floor: f32) -> Vec<f32> {
    let mut x = 1u32;
    let mut noise = move || {
      x = x.wrapping_mul(1664525).wrapping_add(1013904223);
      floor * ((x >> 8) as f32 / (1 << 23) as f32 - 1.0)
    };
    (0..ms * 16)
      .map(|i| {
        let t = i / 16;
        if pauses.iter().any(|&(s, n)| (s..s + n).contains(&t)) {
          noise()
        } else {
          // a 180 Hz voice whose level swings at 4 Hz, like syllables, never reaching zero
          let level = 0.3 + 0.2 * (TAU * 4.0 * i as f32 / 16000.0).sin();
          level * (TAU * 180.0 * i as f32 / 16000.0).sin() + noise()
        }
      })
      .collect()
  }

  fn check_ranges(ranges: &[Range<usize>], len: usize, max: usize) {
    assert_eq!(ranges.first().unwrap().start, 0);
    assert_eq!(ranges.last().unwrap().end, len);
    for pair in ranges.windows(2) {
      assert_eq!(pair[0].end, pair[1].start, "contiguous");
      assert_eq!(pair[0].end % FRAME, 0, "cut on a frame start");
      assert!(pair[0].len() >= max / 2 - FRAME, "{:?}", pair[0]);
    }
    assert!(ranges.iter().all(|r| r.len() <= max), "{ranges:?}");
    assert!(ranges.last().unwrap().len() >= MIN_TAIL, "{ranges:?}");
  }

  #[test]
  fn short_audio_is_one_range() {
    let one = |pcm: &[f32], max| match &split(pcm, max)[..] {
      [range] => range.clone(),
      ranges => panic!("{ranges:?}"),
    };
    assert_eq!(one(&audio(25_000, &[(10_000, 500)], 0.0), 25_000), 0..25 * SEC);
    assert_eq!(one(&audio(60_000, &[], 0.0), u32::MAX), 0..60 * SEC);
    assert_eq!(one(&[], 25_000), 0..0);
  }

  #[test]
  fn cuts_in_the_pause_nearest_the_limit() {
    // The first piece may end between 12.5 and 25 s: the pause at 8 s is too early and the one
    // at 21 s beats the one at 14 s. The second may end between ~34 s and 46.4 s (1 s before the
    // end), so in the pause at 45 s, not the one at 33 s.
    let pauses = [(8_000, 600), (14_000, 400), (21_000, 500), (33_000, 300), (45_000, 400)];
    for floor in [0.0, 0.01] {
      let pcm = audio(47_400, &pauses, floor);
      let ranges = split(&pcm, 25_000);
      check_ranges(&ranges, pcm.len(), 25 * SEC);
      let cuts: Vec<usize> = ranges[1..].iter().map(|r| r.start / 16).collect();
      assert_eq!(cuts.len(), 2, "{cuts:?}");
      assert!((21_000..21_500).contains(&cuts[0]), "{cuts:?}");
      assert!((45_000..45_400).contains(&cuts[1]), "{cuts:?}");
      let quiet = split(&pcm.iter().map(|x| x * 0.01).collect::<Vec<_>>(), 25_000);
      assert_eq!(quiet, ranges, "the level doesn't matter");
    }
  }

  #[test]
  fn without_pauses_cuts_stay_in_range() {
    let pcm = audio(130_000, &[], 0.001);
    let ranges = split(&pcm, 25_000);
    check_ranges(&ranges, pcm.len(), 25 * SEC);
    assert!(ranges.len() >= 6, "{ranges:?}");
    let pcm = audio(60_000, &[], 0.0); // no noise: windows repeat exactly
    let ranges = split(&pcm, 5_000);
    check_ranges(&ranges, pcm.len(), 5 * SEC);
    assert_eq!(split(&pcm, 1_000), ranges, "under 5 s counts as 5 s");
    let nan = vec![f32::NAN; 12 * SEC];
    check_ranges(&split(&nan, 5_000), nan.len(), 5 * SEC);
  }

  /// Cutting one piece at a time off the front is the same as splitting the whole.
  #[test]
  fn cut_one_matches_split() {
    let pauses = [(8_000, 600), (21_000, 500), (45_000, 400)];
    for (ms, floor) in [(47_400, 0.0), (130_000, 0.001), (12_000, 0.0)] {
      let pcm = audio(ms, &pauses, floor);
      for max in [5_000, 15_000, 25_000, u32::MAX] {
        let mut cuts = Vec::new();
        let mut rest = &pcm[..];
        while let Some(cut) = cut_one(rest, max) {
          cuts.push(pcm.len() - rest.len() + cut);
          rest = &rest[cut..];
        }
        let expected: Vec<usize> = split(&pcm, max).iter().skip(1).map(|r| r.start).collect();
        assert_eq!(cuts, expected, "{ms} ms at {max}");
      }
    }

    // Exact fit, an empty tail and an empty audio cut nothing.
    let exact = vec![0.5f32; 5_000 * 16];
    assert_eq!(cut_one(&exact, 5_000), None);
    assert_eq!(cut_one(&[], 25_000), None);
    let past = [&exact[..], &[0.0; 16]].concat();
    let cut = cut_one(&past, 5_000).unwrap();
    assert!((5_000 * 16 / 2..=5_000 * 16).contains(&cut), "{cut}");
    assert!(past.len() - cut >= MIN_TAIL, "the tail stays");

    // Equal-energy 6 s audio pushed as [5.010 s, 0.990 s] must wait for `max + MIN_TAIL` so the
    // streaming cut matches `split` (4.990 s) instead of clamping to 4.000 s.
    let equal = vec![0.1f32; 6 * 16_000];
    let need = max_samples(5_000) + MIN_TAIL;
    assert!(5_010 * 16 < need);
    assert_eq!(equal.len(), need);
    let expected = split(&equal, 5_000)[0].end;
    assert_eq!(cut_one(&equal, 5_000).unwrap(), expected);
  }

  #[test]
  fn append_joins_texts_and_starts_each_piece_with_a_word() {
    let part = |text: &str, pieces: &[&str]| Transcript {
      text: text.into(),
      tokens: (pieces.iter().enumerate())
        .map(|(i, &piece)| crate::Token { id: i as u32, piece: piece.into(), ..Default::default() })
        .collect(),
      language: None,
      utterances: Vec::new(),
      events: Vec::new(),
    };
    let join = |chars, parts: &[(&str, &[&str])]| {
      let mut t = Transcript::default();
      parts.iter().for_each(|&(text, pieces)| append(&mut t, part(text, pieces), chars));
      let ids: Vec<u32> = t.tokens.iter().map(|t| t.id).collect();
      let pieces: Vec<String> = t.tokens.into_iter().map(|t| t.piece).collect();
      (t.text, pieces, ids)
    };

    // Characters (GigaAM ctc and rnnt): an empty piece is skipped, a space token that the text
    // drops stays alone.
    let (text, pieces, ids) = join(
      true,
      &[("ab c", &["a", "b", " ", "c"]), ("", &[]), ("de", &["d", "e"]), ("f", &[" ", "f"])],
    );
    assert_eq!(text, "ab c de f");
    assert_eq!(pieces, ["a", "b", " ", "c", " d", "e", " ", "f"]);
    assert_eq!(ids, [0, 1, 2, 3, 0, 1, 0, 1]);

    // Other vocabularies keep their pieces: `▁`, a leading space, or none (Chinese).
    let (text, pieces, _) = join(false, &[("a", &["▁a"]), ("b", &[" b"]), ("中文", &["中", "文"])]);
    assert_eq!(text, "a b 中文");
    assert_eq!(pieces, ["▁a", " b", "中", "文"]);

    // Chinese and Japanese go on without a space, past punctuation and a word in Latin letters.
    let parts: &[(&str, &[&str])] = &[("中文。", &[]), ("日本語", &[]), ("iPhone 很好", &[])];
    assert_eq!(join(false, parts).0, "中文。日本語 iPhone 很好");
    let parts: &[(&str, &[&str])] = &[("用 iPhone", &[]), ("很好", &[]), ("ok", &[])];
    assert_eq!(join(false, parts).0, "用 iPhone 很好 ok");
  }
}
