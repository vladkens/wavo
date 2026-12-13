// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! A transcript's words with their times.

use std::ops::Range;

use crate::Transcript;

/// The longest a word is taken to last, in milliseconds, when the next one starts later or there
/// is none.
pub(crate) const WORD_MS: u32 = 1000;
/// How long a word is taken to last after its last token starts, in milliseconds: about a token,
/// so that the pause after it doesn't count. On AMI's test meetings this gives 7% fewer words to
/// the wrong speaker than spans that run until the next word.
const TAIL_MS: u32 = 200;

/// A word of a [`Transcript`], from [`Transcript::words`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Word {
  /// Where it starts, in milliseconds from the start of the audio: the start of its first token
  /// that is more than a space.
  pub start_ms: u32,
  /// Where it ends, in milliseconds, after `start_ms`: when the next word starts, at most 200 ms
  /// after its last token starts and 1 s after its own start.
  pub end_ms: u32,
  /// Its text: its tokens' pieces, `▁` as a space, without the spaces around it; never empty.
  pub text: String,
  /// Its tokens: a range of [`Transcript::tokens`].
  pub tokens: Range<usize>,
}

impl Transcript {
  /// The transcript's words in order, with their times. A word starts at a token whose piece
  /// starts with `▁` or a space, or, in a vocabulary without `▁`, that starts more than 1 s after
  /// the token before; a word of only spaces is left out. Joined with a space between them, the
  /// words read as [`text`](Transcript::text), but where a word's first piece starts without a
  /// space: text without spaces, such as Whisper's Chinese, cut at a pause.
  ///
  /// A word's span runs from its first token that is more than a space (a space token of a
  /// character vocabulary comes right after the word before) until the next word starts, at most
  /// 200 ms after its last token starts, so that the pause after it isn't the word's, and 1 s after
  /// its own start; words that start together share their span to the next start.
  ///
  /// The times are only as fine as the model's token times: per word for Parakeet and GigaAM
  /// (their encoder frames, 80 ms and 40 ms); per segment for Whisper, whose tokens carry their
  /// segment's start, so a segment's words all span its first second; none for Moonshine, whose
  /// tokens all start at 0, or at their piece's start from
  /// [`Model::transcribe_long`](crate::Model::transcribe_long). An
  /// [`Aligner`](crate::Aligner) times any model's words to 80 ms.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// for w in model.transcribe(&pcm)?.words() {
  ///   println!("{:>6} to {:>6} ms  {}", w.start_ms, w.end_ms, w.text);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn words(&self) -> Vec<Word> {
    let tokens = &self.tokens;
    // A pause starts a word too: between Whisper's segments of text without spaces. SentencePiece
    // marks every word's start with `▁`, so there a piece without one continues a word, however
    // late it comes.
    let marked = tokens.iter().any(|t| t.piece.starts_with('▁'));
    let firsts: Vec<usize> = (0..tokens.len())
      .filter(|&i| {
        i == 0
          || tokens[i].piece.starts_with(['▁', ' '])
          || !marked && tokens[i].start_ms > tokens[i - 1].start_ms.saturating_add(WORD_MS)
      })
      .collect();

    // Until the spans below, `end_ms` holds the start of the word's last token.
    let blank = |i: &usize| tokens[*i].piece.chars().all(|c| c == '▁' || c.is_whitespace());
    let mut words: Vec<Word> = (firsts.iter().enumerate())
      .filter_map(|(k, &first)| {
        let end = firsts.get(k + 1).copied().unwrap_or(tokens.len());
        let shown = (first..end).find(|i| !blank(i))?;
        let text: String = tokens[first..end].iter().map(|t| t.piece.replace('▁', " ")).collect();
        let (start_ms, end_ms) = (tokens[shown].start_ms, tokens[end - 1].start_ms);
        Some(Word { start_ms, end_ms, text: text.trim().to_string(), tokens: first..end })
      })
      .collect();

    // Words that start together (a Whisper segment's, untimed) share their span to the next start.
    let mut later = u32::MAX;
    for k in (0..words.len()).rev() {
      let (start, last) = (words[k].start_ms, words[k].end_ms);
      if let Some(next) = words.get(k + 1).filter(|w| w.start_ms != start) {
        later = next.start_ms;
      }

      let together = k > 0 && words[k - 1].start_ms == start
        || words.get(k + 1).is_some_and(|w| w.start_ms == start);
      let tail = if together { u32::MAX } else { last.saturating_add(TAIL_MS) };
      words[k].end_ms = later.min(start.saturating_add(WORD_MS)).min(tail).max(start + 1);
    }

    words
  }
}

#[cfg(test)]
mod tests {
  use crate::{Token, Transcript};

  fn transcript(pieces: &[(&str, u32)]) -> Transcript {
    let token = |&(piece, start_ms): &(&str, u32)| {
      let mut t = Token::default();
      (t.piece, t.start_ms) = (piece.to_string(), start_ms);
      t
    };
    Transcript { tokens: pieces.iter().map(token).collect(), ..Default::default() }
  }

  fn words(pieces: &[(&str, u32)]) -> Vec<(String, u32, u32)> {
    let t = transcript(pieces);
    t.words().into_iter().map(|w| (w.text, w.start_ms, w.end_ms)).collect()
  }

  fn w(text: &str, start_ms: u32, end_ms: u32) -> (String, u32, u32) {
    (text.to_string(), start_ms, end_ms)
  }

  #[test]
  fn sentencepiece() {
    let t = transcript(&[
      ("▁Hel", 0),
      ("lo", 80),
      (",", 160),
      ("▁there.", 400),
      ("▁", 2000),
      ("20", 2080),
      ("▁Bye", 5000),
    ]);
    let got: Vec<_> =
      t.words().into_iter().map(|w| (w.text, w.start_ms, w.end_ms, w.tokens)).collect();
    assert_eq!(
      got,
      [
        ("Hello,".into(), 0, 360, 0..3),
        ("there.".into(), 400, 600, 3..4),
        ("20".into(), 2080, 2280, 4..6),
        ("Bye".into(), 5000, 5200, 6..7),
      ]
    );
    // A piece without `▁` continues its word past a pause; a word ends at the next one's start.
    let got = words(&[("▁ask", 3600), ("▁not", 3920), ("hing", 4960), (".", 4960), ("▁Yes", 5000)]);
    assert_eq!(got, [w("ask", 3600, 3800), w("nothing.", 3920, 4920), w("Yes", 5000, 5200)]);
    // A word of only `▁` is left out.
    assert_eq!(words(&[("▁Hi", 0), ("▁", 100), ("▁", 900)]), [w("Hi", 0, 200)]);
    assert!(Transcript::default().words().is_empty());
  }

  #[test]
  fn characters_joined_from_pieces() {
    // A space token starts each word, timed by its first letter; the second piece's first token
    // carries the space between the pieces' texts.
    let got = words(&[
      ("д", 0),
      ("а", 40),
      (" ", 80),
      ("н", 600),
      ("е", 640),
      ("т", 680),
      (" о", 25000),
      ("к", 25040),
    ]);
    assert_eq!(got, [w("да", 0, 240), w("нет", 600, 880), w("ок", 25000, 25240)]);
    let t = transcript(&[("д", 0), ("а", 40), (" ", 80), ("н", 600), (" ", 640)]);
    let ranges: Vec<_> = t.words().into_iter().map(|w| w.tokens).collect();
    assert_eq!(ranges, [0..2, 2..4]);
  }

  #[test]
  fn whisper_segments() {
    // A segment's words share its start, and so its span to the next segment's start or its
    // first second.
    let got = words(&[(" A", 0), (" b", 0), (" c.", 0), (" Next", 3000), (" One", 3500)]);
    let spans: Vec<_> = got.iter().map(|w| (w.1, w.2)).collect();
    assert_eq!(spans, [(0, 1000), (0, 1000), (0, 1000), (3000, 3200), (3500, 3700)]);
    let got = words(&[(" A", 0), (" b", 0), (" Next", 600)]);
    assert_eq!(got, [w("A", 0, 600), w("b", 0, 600), w("Next", 600, 800)]);
    // Text without spaces: a pause starts a word.
    assert_eq!(
      words(&[("我们", 0), ("走吧。", 0), ("好", 2000)]),
      [w("我们走吧。", 0, 200), w("好", 2000, 2200)]
    );
  }

  #[test]
  fn moonshine_zeros() {
    // No times: a piece's words share its first second, a word alone a token's 200 ms.
    let got = words(&[("▁Hel", 0), ("lo", 0), ("▁world.", 0), ("▁And", 30000), ("▁on", 30000)]);
    assert_eq!(
      got,
      [w("Hello", 0, 1000), w("world.", 0, 1000), w("And", 30000, 31000), w("on", 30000, 31000)]
    );
    assert_eq!(words(&[("▁Hi.", 0)]), [w("Hi.", 0, 200)]);
  }
}
