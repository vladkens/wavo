// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Tekken's (Mistral) pre-tokenizer: the pieces of the regex its `tokenizer.json` uses, before the
//! byte-level BPE merges them.
//!
//! ```text
//! [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//!   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//!   |\p{N}
//!   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//!   |\s*[\r\n]+
//!   |\s+(?!\S)
//!   |\s+
//! ```
//!
//! The two word alternatives split a run at its case changes (`HelloWorld` -> `Hello`, `World`),
//! as the Mistral tokenizer does.

use crate::whisper::tokenizer::is_letter;

/// Splits `text` into the pieces Tekken's pre-tokenizer yields, in order and without loss.
pub(crate) fn pieces(text: &str) -> Vec<&str> {
  let cs: Vec<(usize, char)> = text.char_indices().collect();
  let mut out = Vec::new();
  let mut i = 0;
  while i < cs.len() {
    // Every character matches some alternative; `max` only guards against a splitter bug.
    let end = next(&cs, i).max(i + 1);
    let start = cs[i].0;
    let stop = cs.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[start..stop]);
    i = end;
  }
  out
}

/// The first alternative of the regex to match at `i`, as the end index it reaches.
fn next(cs: &[(usize, char)], i: usize) -> usize {
  if let Some(end) = words(cs, i) {
    return end;
  }
  if cs[i].1.is_numeric() {
    return i + 1;
  }
  if let Some(end) = punct(cs, i) {
    return end;
  }
  spaces(cs, i)
}

/// `\p{M}`: a combining mark. `super::is_mark` covers the common scripts' ranges, and
/// `Alphabetic` marks (Indic vowel signs and the like) are marks that are not `\p{L}`.
fn is_mark(c: char) -> bool {
  super::is_mark(c) || (c.is_alphabetic() && !is_letter(c))
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: letters that are not lowercase, and marks.
fn is_upper(c: char) -> bool {
  is_mark(c) || (is_letter(c) && !c.is_lowercase())
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: letters that are not uppercase, and marks.
fn is_lower(c: char) -> bool {
  is_mark(c) || (is_letter(c) && !c.is_uppercase())
}

/// `[^\r\n\p{L}\p{N}]`: the optional character before a word.
fn is_prefix(c: char) -> bool {
  c != '\r' && c != '\n' && !is_letter(c) && !c.is_numeric()
}

/// The two word alternatives, with the optional prefix tried first as the regex does.
fn words(cs: &[(usize, char)], i: usize) -> Option<usize> {
  let prefix = is_prefix(cs[i].1).then_some(i + 1);
  if let Some(p) = prefix
    && let Some(end) = upper_star_lower_plus(cs, p)
  {
    return Some(end);
  }
  if let Some(end) = upper_star_lower_plus(cs, i) {
    return Some(end);
  }
  if let Some(p) = prefix
    && let Some(end) = upper_plus_lower_star(cs, p)
  {
    return Some(end);
  }
  upper_plus_lower_star(cs, i)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`, backtracking the greedy star
/// until the plus matches at least one.
fn upper_star_lower_plus(cs: &[(usize, char)], start: usize) -> Option<usize> {
  let n = cs.len();
  let mut upper_end = start;
  while upper_end < n && is_upper(cs[upper_end].1) {
    upper_end += 1;
  }
  let mut p = upper_end;
  loop {
    if p < n && is_lower(cs[p].1) {
      let mut end = p;
      while end < n && is_lower(cs[end].1) {
        end += 1;
      }
      return Some(end);
    }
    if p == start {
      return None;
    }
    p -= 1;
  }
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`.
fn upper_plus_lower_star(cs: &[(usize, char)], start: usize) -> Option<usize> {
  let n = cs.len();
  if start >= n || !is_upper(cs[start].1) {
    return None;
  }
  let mut j = start;
  while j < n && is_upper(cs[j].1) {
    j += 1;
  }
  while j < n && is_lower(cs[j].1) {
    j += 1;
  }
  Some(j)
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n/]*`: a leading space only when punctuation follows it.
fn punct(cs: &[(usize, char)], i: usize) -> Option<usize> {
  let n = cs.len();
  let mut j = if cs[i].1 == ' ' { i + 1 } else { i };
  let start = j;
  while j < n && !cs[j].1.is_whitespace() && !is_letter(cs[j].1) && !cs[j].1.is_numeric() {
    j += 1;
  }
  if j == start {
    return None;
  }
  while j < n && matches!(cs[j].1, '\r' | '\n' | '/') {
    j += 1;
  }
  Some(j)
}

/// `\s*[\r\n]+|\s+(?!\S)|\s+`: up to the last newline of a whitespace run, else the whole run at
/// the end of the text or before a lone space, else all but its last character, which goes with
/// what follows.
fn spaces(cs: &[(usize, char)], i: usize) -> usize {
  let n = cs.len();
  let mut j = i;
  let mut last_newline = None;
  while j < n && cs[j].1.is_whitespace() {
    if matches!(cs[j].1, '\r' | '\n') {
      last_newline = Some(j + 1);
    }
    j += 1;
  }
  if let Some(newline) = last_newline {
    newline
  } else if j == n || j <= i + 1 {
    j
  } else {
    j - 1
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn splits_words_at_case_changes() {
    assert_eq!(pieces("hello world"), ["hello", " world"]);
    assert_eq!(pieces("HelloWorld"), ["Hello", "World"]);
    assert_eq!(pieces("iPhone"), ["i", "Phone"]);
    assert_eq!(pieces("ABCdef"), ["ABCdef"]);
    assert_eq!(pieces("don't"), ["don", "'t"]);
  }

  #[test]
  fn splits_numbers_one_digit_at_a_time() {
    assert_eq!(pieces("12345"), ["1", "2", "3", "4", "5"]);
    assert_eq!(pieces("P3-Quattro"), ["P", "3", "-Quattro"]);
  }

  #[test]
  fn punctuation_takes_a_leading_space_and_trailing_slashes() {
    assert_eq!(pieces("hello, world!"), ["hello", ",", " world", "!"]);
    assert_eq!(pieces("a//b"), ["a", "//", "b"]);
    assert_eq!(pieces(" x"), [" x"]);
  }

  #[test]
  fn whitespace_runs_keep_their_newlines() {
    assert_eq!(pieces("a\n\nb"), ["a", "\n\n", "b"]);
    assert_eq!(pieces("hello\n  world"), ["hello", "\n", " ", " world"]);
    assert_eq!(pieces("a   b  "), ["a", "  ", " b", "  "]);
  }

  #[test]
  fn non_latin_scripts_stay_whole() {
    assert_eq!(pieces("Привет мир"), ["Привет", " мир"]);
    assert_eq!(pieces("你好，世界"), ["你好", "，世界"]);
  }
}
