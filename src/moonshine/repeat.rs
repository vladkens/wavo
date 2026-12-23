// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The stop rule for a greedy decoder stuck repeating itself, as transcribe.cpp's
//! `src/transcribe-repetition-guard.h`: a block of tokens repeating at the tail counts as a loop
//! once it has enough copies, many more for short blocks, so emphatic repetition survives. The
//! guard itself is [`crate::qwen3`]'s, shared with the other greedy decoders.

use crate::qwen3::{Bar, STOP, TRIM, repeating, trim as keep};

/// Drops every copy but the first of a block repeating at the end of `ids` under `bar`; whether
/// there was one.
fn trim(ids: &mut Vec<usize>, bar: Bar) -> bool {
  let Some(block) = repeating(ids, bar) else { return false };
  ids.truncate(keep(ids, block));
  true
}

/// After each token: on a loop, trims `ids` to one copy and returns true, so decoding stops.
pub fn stop(ids: &mut Vec<usize>) -> bool {
  trim(ids, STOP)
}

/// Once, when decoding reached the token budget before the end: drops a repeating tail.
pub fn trim_at_budget(ids: &mut Vec<usize>) {
  trim(ids, TRIM);
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn loops_stop_and_repeats_stay() {
    // 63 copies of one token are emphasis, 64 a loop.
    let mut ids = vec![5; 63];
    assert!(!stop(&mut ids));
    ids.push(5);
    assert!(stop(&mut ids));
    assert_eq!(ids, [5]);
    // An 8-token block needs 8 copies, after a prefix that stays.
    let block: Vec<usize> = (10..18).collect();
    let mut ids = [vec![1, 2], block.repeat(7)].concat();
    assert!(!stop(&mut ids));
    ids.extend(&block);
    assert!(stop(&mut ids));
    assert_eq!(ids, [vec![1, 2], block.clone()].concat());
    // A 48-token block stops at 4 copies (192 tokens).
    let block: Vec<usize> = (100..148).collect();
    let mut ids = block.repeat(3);
    assert!(!stop(&mut ids));
    ids.extend(&block);
    assert!(stop(&mut ids));
    assert_eq!(ids, block);
    // At the budget 3 copies of a block of 11 (33 tokens) go, 3 of a block of 10 (30) stay.
    let block: Vec<usize> = (20..31).collect();
    let mut ids = [vec![1], block.repeat(3)].concat();
    trim_at_budget(&mut ids);
    assert_eq!(ids, [vec![1], block].concat());
    let mut ids = (20..30).collect::<Vec<_>>().repeat(3);
    trim_at_budget(&mut ids);
    assert_eq!(ids.len(), 30);
  }

  #[test]
  fn edges() {
    // Nothing to trim in an empty or single-token tail.
    let mut ids = Vec::new();
    assert!(!stop(&mut ids));
    trim_at_budget(&mut ids);
    assert!(ids.is_empty());
    let mut ids = vec![1];
    assert!(!stop(&mut ids));
    assert_eq!(ids, [1]);
  }
}
