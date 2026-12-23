// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Text from token bytes: a vocabulary's tokens may end inside a UTF-8 character, so the pieces
//! are decoded as a stream.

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

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn split_characters_go_to_the_token_that_completes_them() {
    // "日" is E6 97 A5, split over two tokens; then " a" and an invalid lone byte.
    let raw: [&[u8]; 4] = [b"\xe6\x97", b"\xa5", b" a", b"\xff"];
    let bytes = |id: usize| raw[id];
    assert_eq!(pieces(bytes, &[0, 1, 2]), ["", "日", " a"]);
    assert_eq!(pieces(bytes, &[2, 0]), [" a", "\u{fffd}"]);
    assert_eq!(pieces(bytes, &[3, 2]), ["\u{fffd}", " a"]);
  }
}
