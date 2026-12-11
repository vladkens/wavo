// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GPT-2 byte-level BPE: each character of a vocabulary piece stands for one byte
//! (`bytes_to_unicode`), so a token is a byte string that may end inside a UTF-8 character. Text
//! is encoded (Qwen's, not Whisper's) through `tokenizer.ggml.merges` over the pieces of Qwen2's
//! pre-tokenizer.

use std::collections::HashMap;

use crate::error::{Result, bail};
use crate::gguf::Gguf;

pub struct Tokenizer {
  /// Token bytes, concatenated; token i is `bytes[ends[i - 1]..ends[i]]`.
  bytes: Vec<u8>,
  ends: Vec<usize>,
}

/// GPT-2's `bytes_to_unicode`: the byte each character up to U+01FF stands for. Printable bytes
/// stand for themselves, the other 68 for U+0100 on.
fn byte_chars() -> [Option<u8>; 512] {
  let mut byte = [None; 512];
  let mut next = 256;
  for b in 0..256usize {
    let printable = matches!(b, 33..=126 | 161..=172 | 174..=255);
    let c = if printable { b } else { (next, next += 1).0 };
    byte[c] = Some(b as u8);
  }
  byte
}

impl Tokenizer {
  pub fn new(g: &Gguf) -> Result<Self> {
    g.check("tokenizer.ggml.model", &["gpt2"])?;
    let byte = byte_chars();
    let (mut bytes, mut ends) = (Vec::new(), Vec::new());
    for piece in g.array::<&str>("tokenizer.ggml.tokens")? {
      for c in piece.chars() {
        // Other characters (special tokens) pass through as UTF-8, as the reference decodes them.
        match byte.get(c as usize).copied().flatten() {
          Some(b) => bytes.push(b),
          None => bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
        }
      }
      ends.push(bytes.len());
    }
    if ends.is_empty() {
      bail!("empty vocabulary");
    }
    Ok(Self { bytes, ends })
  }

  pub fn len(&self) -> usize {
    self.ends.len()
  }

  pub fn bytes(&self, id: usize) -> &[u8] {
    &self.bytes[if id == 0 { 0 } else { self.ends[id - 1] }..self.ends[id]]
  }

  /// The id of the piece spelled `s`, searched from the end, where the special tokens are: a
  /// forward scan for each of 99 languages took 8 ms at load.
  pub fn find(&self, s: &str) -> Option<usize> {
    (0..self.len()).rev().find(|&i| self.bytes(i) == s.as_bytes())
  }
}

/// The merges of `tokenizer.ggml.merges`, to encode text as the reference's tokenizer does.
pub struct Merges {
  /// Per pair of adjacent tokens, the rank of their merge and the token it makes.
  pairs: HashMap<(u32, u32), (u32, u32)>,
  /// The token of each byte.
  bytes: [u32; 256],
}

impl Merges {
  /// The merges of a vocabulary with Qwen2's pre-tokenizer.
  pub fn new(g: &Gguf) -> Result<Self> {
    g.check("tokenizer.ggml.pre", &["qwen2"])?;
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let ids: HashMap<&str, u32> = tokens.iter().enumerate().map(|(i, &t)| (t, i as u32)).collect();
    let mut bytes = [u32::MAX; 256];
    for (c, b) in byte_chars().iter().enumerate() {
      let c = char::from_u32(c as u32).unwrap().to_string();
      if let (Some(b), Some(&id)) = (b, ids.get(c.as_str())) {
        bytes[*b as usize] = id;
      }
    }
    if bytes.contains(&u32::MAX) {
      bail!("a byte has no token");
    }
    let merges = g.array::<&str>("tokenizer.ggml.merges")?;
    let mut pairs = HashMap::with_capacity(merges.len());
    for (rank, m) in merges.iter().enumerate() {
      let Some((a, b)) = m.split_once(' ') else { bail!("merge {m:?} is not a pair") };
      let id = |s: &str| ids.get(s).copied();
      let (Some(a), Some(b), Some(ab)) = (id(a), id(b), id(&format!("{a}{b}"))) else {
        bail!("merge {m:?} of tokens not in the vocabulary");
      };
      pairs.entry((a, b)).or_insert((rank as u32, ab));
    }
    Ok(Self { pairs, bytes })
  }

  /// The tokens of `text`: each piece of `pieces(text)` from its bytes, merging the pair of the
  /// lowest rank everywhere it is until none is left, as GPT-2's `bpe`.
  pub fn encode(&self, text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for piece in pieces_of(text) {
      let mut ids: Vec<u32> = piece.bytes().map(|b| self.bytes[b as usize]).collect();
      loop {
        let best = (ids.windows(2).filter_map(|w| self.pairs.get(&(w[0], w[1]))))
          .min_by_key(|m| m.0)
          .copied();
        let Some((rank, merged)) = best else { break };
        let mut next = Vec::with_capacity(ids.len());
        let mut i = 0;
        while i < ids.len() {
          let pair = ids.get(i + 1).and_then(|&b| self.pairs.get(&(ids[i], b)));
          if pair.is_some_and(|m| m.0 == rank) {
            next.push(merged);
            i += 2;
          } else {
            next.push(ids[i]);
            i += 1;
          }
        }
        ids = next;
      }
      out.extend(ids);
    }
    out
  }
}

/// `text` cut as Qwen2's pre-tokenizer regex cuts it, with Rust's alphabetic and numeric
/// characters for `\p{L}` and `\p{N}`:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
fn pieces_of(text: &str) -> Vec<&str> {
  let c: Vec<(usize, char)> = text.char_indices().collect();
  let at = |i: usize| c.get(i).map(|x| x.1);
  let letter = |i: usize| at(i).is_some_and(char::is_alphabetic);
  let other = |x: char| !x.is_whitespace() && !x.is_alphabetic() && !x.is_numeric();
  let newline = |x: char| x == '\r' || x == '\n';
  let mut out = Vec::new();
  let mut i = 0;
  while i < c.len() {
    let x = c[i].1;
    let lower = |j: usize| at(j).map(|x| x.to_ascii_lowercase());
    let end = match x {
      '\'' if matches!(lower(i + 1), Some('s' | 't' | 'm' | 'd')) => i + 2,
      '\''
        if matches!(
          (lower(i + 1), lower(i + 2)),
          (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l'))
        ) =>
      {
        i + 3
      }
      _ if letter(i) || (!newline(x) && !x.is_numeric() && letter(i + 1)) => {
        let mut j = i + 1;
        while letter(j) {
          j += 1;
        }
        j
      }
      _ if x.is_numeric() => i + 1,
      _ if other(x) || (x == ' ' && at(i + 1).is_some_and(other)) => {
        let mut j = i + 1;
        while at(j).is_some_and(other) {
          j += 1;
        }
        while at(j).is_some_and(newline) {
          j += 1;
        }
        j
      }
      _ => {
        // A run of whitespace: up to its last newline, else all of it at the end of the text or
        // before a lone space, else all but its last character, which goes with what follows.
        let mut j = i;
        while at(j).is_some_and(char::is_whitespace) {
          j += 1;
        }
        match (i..j).rev().find(|&k| newline(c[k].1)) {
          Some(k) => k + 1,
          None if j == c.len() || j - i == 1 => j,
          None => j - 1,
        }
      }
    };
    let to = c.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[c[i].0..to]);
    i = end;
  }
  out
}

/// Splits the bytes of `ids` (`bytes(id)` each) into one piece per token: a character goes to the
/// token that completes it, so the pieces are valid UTF-8 (some empty) and concatenate to the
/// decoded text. Bytes that are not UTF-8 become U+FFFD.
pub fn pieces<'a>(bytes: impl Fn(usize) -> &'a [u8], ids: &[usize]) -> Vec<String> {
  let mut pending = Vec::new();
  let mut out: Vec<String> = Vec::with_capacity(ids.len());
  for &id in ids {
    pending.extend_from_slice(bytes(id));
    let done = match std::str::from_utf8(&pending) {
      Ok(_) => pending.len(),
      // An incomplete character at the end waits for the next token; anything else is invalid.
      Err(e) if e.error_len().is_none() => e.valid_up_to(),
      Err(_) => pending.len(),
    };
    out.push(String::from_utf8_lossy(&pending[..done]).into_owned());
    pending.drain(..done);
  }
  if let Some(last) = out.last_mut() {
    *last += &String::from_utf8_lossy(&pending);
  }
  out
}

/// Trims ASCII whitespace, as the reference does.
pub fn trim(s: &str) -> &str {
  s.trim_matches([' ', '\t', '\n', '\r'])
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn split_characters_go_to_the_token_that_completes_them() {
    // "日" is E6 97 A5, split over two tokens; then " a" and an invalid lone byte.
    let raw: [&[u8]; 4] = [b"\xe6\x97", b"\xa5", b" a", b"\xff"];
    let mut t = Tokenizer { bytes: Vec::new(), ends: Vec::new() };
    for r in raw {
      t.bytes.extend_from_slice(r);
      t.ends.push(t.bytes.len());
    }
    let bytes = |id| t.bytes(id);
    assert_eq!(pieces(bytes, &[0, 1, 2]), ["", "日", " a"]);
    assert_eq!(pieces(bytes, &[2, 0]), [" a", "\u{fffd}"]);
    assert_eq!(pieces(bytes, &[3, 2]), ["\u{fffd}", " a"]);
    assert_eq!(t.find(" a"), Some(2));
    assert_eq!(trim("\t x \n"), "x");
  }

  #[test]
  fn qwen2_pieces() {
    let cases: [(&str, &[&str]); 7] = [
      ("language Chinese", &["language", " Chinese"]),
      ("IT'S 42", &["IT", "'S", " ", "4", "2"]),
      ("P3-Quattro O3-Omni", &["P", "3", "-Quattro", " O", "3", "-Omni"]),
      ("a   b  ", &["a", "  ", " b", "  "]),
      ("你好，世界", &["你好", "，世界"]),
      ("Hi!\n\n  Yo", &["Hi", "!\n\n", " ", " Yo"]),
      ("x \t\n y", &["x", " \t\n", " y"]),
    ];
    for (text, want) in cases {
      assert_eq!(pieces_of(text), want, "{text:?}");
    }
  }
}
