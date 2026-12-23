// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! SentencePiece pieces with byte fallback, as transcribe.cpp's `decode_sentencepiece`
//! (`src/transcribe-tokenizer.cpp`): a piece `<0xHH>` is that raw byte, `▁` is a space, and other
//! pieces (`<s>`, `</s>`, `<<ST_N>>`) print as they are spelled. Parakeet, GigaAM and Moonshine
//! vocabularies; a character vocabulary has no byte pieces. `encode` spells text the way the model
//! writes it, for hotwords.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;

use crate::error::{Error, Result};
use crate::whisper::tokenizer::pieces;

pub struct Tokenizer {
  /// Token bytes, concatenated: the piece's UTF-8, or the one byte of a byte token. Token i is
  /// `bytes[ends[i - 1]..ends[i]]`.
  bytes: Vec<u8>,
  ends: Vec<u32>,
  /// Per token, whether text is spelled with it: SentencePiece's normal and user-defined pieces,
  /// not unknown, control or byte ones. Empty when the model never encodes.
  spells: Vec<bool>,
  /// `tokenizer.ggml.scores`: minus the merge rank in a BPE vocabulary, a log-probability in a
  /// unigram one.
  scores: Vec<f32>,
  /// Built on the first `encode`, so loading never pays for it.
  speller: OnceLock<Speller>,
}

/// What `Tokenizer::encode` looks pieces up in.
struct Speller {
  /// The pieces that spell text, and their ids.
  ids: HashMap<Box<str>, u32>,
  /// The piece of a space: `▁`, or ` ` in a character vocabulary.
  space: Option<(Box<str>, u32)>,
  /// The longest piece, in characters.
  longest: usize,
  /// Fractional scores: a unigram vocabulary (GigaAM v3 e2e), though the GGUF says `bpe`.
  unigram: bool,
  /// Whether any piece has a capital letter.
  cased: bool,
  /// Whether word pieces carry the `▁` (Parakeet), not a separator token between words.
  joined: bool,
}

impl Tokenizer {
  /// The vocabulary `tokenizer.ggml.tokens`.
  ///
  /// # Panics
  ///
  /// Panics if `vocab` has more than `u32::MAX` tokens or its decoded bytes exceed `u32::MAX`
  /// (4 GiB).
  pub fn new(vocab: &[&str]) -> Self {
    assert!(u32::try_from(vocab.len()).is_ok(), "vocabulary exceeds u32::MAX tokens");
    let mut bytes = Vec::with_capacity(vocab.iter().map(|p| p.len()).sum());
    let mut ends = Vec::with_capacity(vocab.len());
    for piece in vocab {
      let hex = piece.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'));
      match hex.filter(|h| h.len() == 2).and_then(|h| u8::from_str_radix(h, 16).ok()) {
        Some(b) => bytes.push(b),
        None => bytes.extend_from_slice(piece.as_bytes()),
      }
      ends.push(u32::try_from(bytes.len()).expect("vocabulary exceeds 4 GiB"));
    }
    bytes.shrink_to_fit();

    Self { bytes, ends, spells: Vec::new(), scores: Vec::new(), speller: OnceLock::new() }
  }

  /// With what [`encode`](Self::encode) needs: `tokenizer.ggml.token_type` and
  /// `tokenizer.ggml.scores`, one per token.
  ///
  /// A `scores` list that is short of the vocabulary leaves it unspellable rather than
  /// half-scored: a loader that can fail calls [`try_spelling`](Self::try_spelling) instead.
  pub fn spelling(mut self, types: &[i32], scores: Vec<f32>) -> Self {
    if self.try_spelling(types, scores).is_err() {
      self.spells.clear();
    }
    self
  }

  /// [`spelling`](Self::spelling), but a `scores` list that is neither empty nor one per token
  /// is an error: [`encode`](Self::encode) reads a piece's score by its id, so a truncated
  /// `tokenizer.ggml.scores` would index past its end.
  pub fn try_spelling(&mut self, types: &[i32], scores: Vec<f32>) -> Result<()> {
    if !scores.is_empty() && scores.len() < self.len() {
      return Err(Error::Model(format!(
        "tokenizer.ggml.scores has {} entries for {} tokens",
        scores.len(),
        self.len()
      )));
    }
    // SentencePiece token types 1 and 4: normal and user-defined.
    self.spells = types.iter().map(|t| matches!(t, 1 | 4)).collect();
    self.scores = scores;
    Ok(())
  }

  pub fn len(&self) -> usize {
    self.ends.len()
  }

  fn bytes(&self, id: usize) -> &[u8] {
    let end = self.ends[id] as usize;
    let start = id.checked_sub(1).map_or(0, |prev| self.ends[prev] as usize);
    &self.bytes[start..end]
  }

  /// One piece per id: the vocabulary piece (`▁` kept), and for byte tokens the characters they
  /// complete (see `whisper::tokenizer::pieces`).
  pub fn pieces(&self, ids: &[usize]) -> Vec<String> {
    pieces(|id| self.bytes(id), ids)
  }

  fn speller(&self) -> &Speller {
    self.speller.get_or_init(|| {
      let mut ids: HashMap<Box<str>, u32> = HashMap::new();
      for id in (0..self.len()).filter(|&id| self.spells.get(id) == Some(&true)) {
        if let Ok(piece) = std::str::from_utf8(self.bytes(id))
          && !piece.is_empty()
        {
          ids.entry(piece.into()).or_insert(id as u32);
        }
      }

      let pieces = || ids.keys().map(|p| &**p);
      let space = ["▁", " "].into_iter().find_map(|s| Some((s.into(), *ids.get(s)?)));
      Speller {
        space,
        longest: pieces().map(|p| p.chars().count()).max().unwrap_or(0),
        unigram: self.scores.iter().any(|s| s.fract() != 0.0),
        cased: pieces().any(|p| p.chars().any(char::is_uppercase)),
        joined: pieces().any(|p| p != "▁" && p.starts_with('▁')),
        ids,
      }
    })
  }

  /// Whether the model writes capital letters.
  pub fn cased(&self) -> bool {
    self.speller().cased
  }

  /// The token between words when word pieces don't carry the `▁`: a `▁` or a space token. `None`
  /// when they do (Parakeet), or without a space piece.
  pub fn separator(&self) -> Option<u32> {
    let s = self.speller();
    s.space.as_ref().filter(|_| !s.joined).map(|s| s.1)
  }

  /// The ids that spell `text` from a word start, as SentencePiece with a dummy prefix: BPE merges
  /// the lowest-id pair first, as transcribe.cpp's `encode_sentencepiece_bpe`; unigram takes the
  /// best-scoring segmentation. `None` when a character has no piece, or `text` is blank.
  pub fn encode(&self, text: &str) -> Option<Vec<u32>> {
    let s = self.speller();
    let space: &str = &s.space.as_ref()?.0;
    let text = normalize(text);
    if text.is_empty() {
      return None;
    }

    let spelled = format!(" {text}").replace(' ', space);
    let piece = |r: Range<usize>| s.ids.get(&spelled[r]).copied();
    let bounds: Vec<usize> =
      spelled.char_indices().map(|(i, _)| i).chain([spelled.len()]).collect();
    if s.unigram {
      return viterbi(&bounds, s.longest, |r| {
        let id = piece(r)?;
        Some((id, *self.scores.get(id as usize)?))
      });
    }

    let mut symbols: Vec<Range<usize>> = bounds.windows(2).map(|w| w[0]..w[1]).collect();
    let pair = |a: &Range<usize>, b: &Range<usize>| piece(a.start..b.end);
    let mut pairs: Vec<Option<u32>> = symbols.windows(2).map(|w| pair(&w[0], &w[1])).collect();
    while let Some((_, i)) = pairs.iter().enumerate().filter_map(|(i, p)| Some(((*p)?, i))).min() {
      let end = symbols.remove(i + 1).end;
      symbols[i].end = end;
      pairs.remove(i);
      if i > 0 {
        pairs[i - 1] = pair(&symbols[i - 1], &symbols[i]);
      }

      if i < pairs.len() {
        pairs[i] = pair(&symbols[i], &symbols[i + 1]);
      }
    }

    symbols.into_iter().map(piece).collect()
  }
}

/// SentencePiece's `nmt_nfkc`, approximated as transcribe.cpp does, with whitespace runs collapsed
/// and the ends trimmed.
fn normalize(text: &str) -> String {
  let mut out = String::with_capacity(text.len());
  for c in text.chars() {
    match c as u32 {
      0x2026 => out += "...",
      0xFF01..=0xFF5E => out.push((c as u32 - 0xFF01 + 0x21) as u8 as char),
      0xFB00..=0xFB04 => out += ["ff", "fi", "fl", "ffi", "ffl"][c as usize - 0xFB00],
      _ if c.is_whitespace() => out.push(' '),
      _ => out.push(c),
    }
  }

  out.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// The segmentation of the text between `bounds` (character boundaries) into pieces of up to
/// `longest` characters with the highest summed score; `piece` gives a span's id and score.
fn viterbi(
  bounds: &[usize],
  longest: usize,
  piece: impl Fn(Range<usize>) -> Option<(u32, f32)>,
) -> Option<Vec<u32>> {
  let n = bounds.len() - 1;
  // Per boundary: the best score up to it, and the last piece's id and start.
  let mut best: Vec<Option<(f32, u32, usize)>> = vec![None; n + 1];
  for i in 0..n {
    let from = match (i, best[i]) {
      (0, _) => 0.0,
      (_, Some(b)) => b.0,
      (_, None) => continue,
    };

    for j in i + 1..=n.min(i + longest) {
      let Some((id, score)) = piece(bounds[i]..bounds[j]) else { continue };
      if best[j].is_none_or(|b| from + score > b.0) {
        best[j] = Some((from + score, id, i));
      }
    }
  }

  let mut out = Vec::new();
  let mut j = n;
  while j > 0 {
    let (_, id, i) = best[j]?;
    out.push(id);
    j = i;
  }

  out.reverse();
  Some(out)
}

/// The text of `pieces` without its one leading space, as the reference trims it. A byte token
/// never spells `▁`: SentencePiece has the piece.
pub fn text(pieces: &[String]) -> String {
  let text = pieces.concat().replace('▁', " ");
  text.strip_prefix(' ').map(str::to_string).unwrap_or(text)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn byte_fallback_and_spaces() {
    // "й" is D0 B9 over two byte tokens, "ש" D7 A9 over two more after a word piece; a control
    // token prints as spelled, and a piece that only looks like a byte stays text.
    let vocab = ["▁And", "▁so", "<0xD0>", "<0xB9>", "</s>", "▁שלום", "<0xD7>", "<0xA9>", "<0xZZ>"];
    let t = Tokenizer::new(&vocab);
    let pieces = t.pieces(&[0, 1, 2, 3, 4]);
    assert_eq!(pieces, ["▁And", "▁so", "", "й", "</s>"]);
    assert_eq!(text(&pieces), "And soй</s>");
    assert_eq!(t.pieces(&[5, 6, 7, 8]), ["▁שלום", "", "ש", "<0xZZ>"]);
    // Only one leading space goes.
    assert_eq!(text(&t.pieces(&[1, 1])), "so so");
  }

  /// A tokenizer of `vocab`, every piece normal, with `scores`, or BPE ranks without.
  fn tokenizer(vocab: &[&str], scores: &[f32]) -> Tokenizer {
    let scores = match scores {
      [] => (0..vocab.len()).map(|i| -(i as f32)).collect(),
      s => s.to_vec(),
    };

    Tokenizer::new(vocab).spelling(&vec![1; vocab.len()], scores)
  }

  #[test]
  fn bpe_merges_the_lowest_id_first() {
    // "▁Quirk▁Q" : ▁Q (0) merges before Qu (1), then ▁Qu can't form; uirk merges up from u+i.
    let vocab = ["▁Q", "Qu", "ir", "uir", "uirk", "▁", "Q", "u", "i", "r", "k", "<unk>"];
    let mut t = tokenizer(&vocab, &[]);
    t.spells[11] = false;
    let spell = |ids: Vec<u32>| ids.iter().map(|&i| vocab[i as usize]).collect::<Vec<_>>();
    assert_eq!(spell(t.encode("Quirk").unwrap()), ["▁Q", "uirk"]);
    // Spaces are the space piece, runs of them one, the ends trimmed.
    assert_eq!(spell(t.encode("  Q \t Q ").unwrap()), ["▁Q", "▁Q"]);
    // A character without a piece, the unknown piece's spelling included, fails; so does nothing.
    assert_eq!(t.encode("Quirx"), None);
    assert_eq!(t.encode("<unk>"), None);
    assert_eq!(t.encode(" \n "), None);
    assert!(t.cased());
    assert_eq!(t.separator(), None, "word pieces carry the ▁");
  }

  #[test]
  fn unigram_takes_the_best_segmentation() {
    // Merges by id would stop at ▁ + до (no ▁д); the scores pick ▁до + лжны over ▁должны's
    // lower one.
    let vocab = ["▁", "до", "л", "ж", "н", "ы", "д", "о", "▁до", "лжны", "▁должны"];
    let scores = [-1.0, -2.5, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -2.0, -2.5, -5.0];
    let t = tokenizer(&vocab, &scores);
    assert_eq!(t.encode("должны"), Some(vec![8, 9]));
    assert!(!t.cased());
    assert_eq!(t.separator(), None, "▁до carries the ▁");
  }

  #[test]
  fn truncated_scores_are_an_error_not_a_panic() {
    let vocab = ["▁", "до", "л", "ж", "н", "ы", "д", "о", "▁до", "лжны", "▁должны"];
    let types = vec![1; vocab.len()];

    let mut t = Tokenizer::new(&vocab);
    let err = t.try_spelling(&types, vec![-1.0, -2.5]).unwrap_err();
    assert!(err.to_string().contains("2 entries for 11 tokens"), "{err}");

    // The infallible form drops the short list, so `encode` has nothing to index past.
    let t = Tokenizer::new(&vocab).spelling(&types, vec![-1.0, -2.5]);
    assert_eq!(t.encode("должны"), None);
    assert_eq!(t.encode("до"), None);

    // An empty list is not truncated: a BPE vocabulary has no scores.
    let mut t = Tokenizer::new(&vocab);
    assert!(t.try_spelling(&types, Vec::new()).is_ok());
    assert_eq!(t.separator(), None);
  }

  #[test]
  fn characters_and_a_space_token() {
    // GigaAM's characters: a space token, no ▁ and no capitals.
    let vocab = [" ", "а", "б", "в", "<blank>"];
    let t = Tokenizer::new(&vocab).spelling(&[1, 1, 1, 1, 3], vec![0.0; 5]);
    assert_eq!(t.encode("ба ба"), Some(vec![0, 2, 1, 0, 2, 1]));
    assert_eq!(t.encode("б<blank>"), None);
    assert_eq!(t.separator(), Some(0));
    assert!(!t.cased());
    // Multilingual-v2: pieces without ▁, which goes between words.
    let vocab = ["▁", "Ам", "А", "м"];
    let t = tokenizer(&vocab, &[]);
    assert_eq!(t.encode("Ам Ам"), Some(vec![0, 1, 0, 1]));
    assert_eq!(t.separator(), Some(0));
  }

  #[test]
  fn normalizes_as_nmt_nfkc() {
    assert_eq!(normalize("ﬁle…\u{a0}ＡＢ\tx\n"), "file... AB x");
  }
}
