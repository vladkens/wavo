// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Hotwords: the terms of `Options::hotwords` biasing a greedy transducer decoder, ported from
//! transcribe.cpp's phrase boosting (`src/transcribe-phrase-boost.cpp`, v0.5.2). The terms, spelled
//! in the model's tokens from a word start, become an Aho-Corasick automaton over token ids, and
//! the decoder keeps one state of it:
//!
//! - the model's own argmax decides between blank and a token; only when it picks a token are the
//!   non-blank tokens ranked again, so a word is never written where the model writes none;
//! - a token that extends the current partial match earns `score` logits, but for a term's first
//!   piece, often a short, common word start;
//! - a token that breaks the match gives back what the unfinished match earned, and may start a new
//!   one through the failure links;
//! - a completed term keeps its bonus. A term completed only as the tail of a longer, unfinished
//!   one ("York City" inside "New York City") is not kept when that one breaks.
//!
//! This is shallow fusion with a boosting tree (icefall's `ContextGraph`, NeMo's phrase boosting),
//! cut down to one greedy hypothesis. Without terms the decoders never get here.

use std::collections::VecDeque;

use crate::sentencepiece::Tokenizer;

const ROOT: usize = 0;

pub struct Boost {
  nodes: Vec<Node>,
  /// Per state, the tokens that rank differently from a token that leaves every term, with what
  /// they earn over it, sorted by token: those that extend the match, and those that fall back
  /// onto the later part of another term.
  bonus: Vec<Vec<(u32, f32)>>,
  /// The state a piece of audio starts in.
  start: usize,
}

#[derive(Default)]
struct Node {
  /// `(token, node)`, sorted by token.
  children: Vec<(u32, usize)>,
  fail: usize,
  /// What a match up to here has earned.
  earned: f32,
  /// The part of `earned` that completed terms keep.
  locked: f32,
}

fn child(nodes: &[Node], state: usize, token: u32) -> Option<usize> {
  let c = &nodes[state].children;
  c.binary_search_by_key(&token, |x| x.0).ok().map(|i| c[i].1)
}

impl Boost {
  /// The automaton of `phrases`, each token ids and how many of its first tokens earn nothing;
  /// every later token earns `score` logits (natural log). Empty phrases are skipped, duplicates
  /// merge. A piece of audio starts as if `start` was just written: the token between words when
  /// the first word has none before it.
  pub fn new(phrases: &[(Vec<u32>, usize)], score: f32, start: Option<u32>) -> Self {
    let mut nodes = vec![Node::default()];
    let mut end = vec![false];
    for (phrase, free) in phrases.iter().filter(|p| !p.0.is_empty()) {
      let mut state = ROOT;
      for (depth, &token) in phrase.iter().enumerate() {
        state = match child(&nodes, state, token) {
          Some(next) => next,
          None => {
            let next = nodes.len();
            let earned = nodes[state].earned + if depth < *free { 0.0 } else { score };
            nodes.push(Node { earned, ..Node::default() });
            end.push(false);
            let c = &mut nodes[state].children;
            c.insert(c.partition_point(|x| x.0 < token), (token, next));
            next
          }
        };
      }

      end[state] = true;
    }

    // Failure links and kept bonuses, breadth first, so that a node's parent and the target of its
    // failure link are done before it.
    let mut queue = VecDeque::from([ROOT]);
    while let Some(u) = queue.pop_front() {
      for i in 0..nodes[u].children.len() {
        let (token, v) = nodes[u].children[i];
        let mut f = nodes[u].fail;
        while f != ROOT && child(&nodes, f, token).is_none() {
          f = nodes[f].fail;
        }

        nodes[v].fail = child(&nodes, f, token).filter(|&t| t != v).unwrap_or(ROOT);
        nodes[v].locked = if end[v] { nodes[v].earned } else { nodes[u].locked };
        queue.push_back(v);
      }
    }

    // What each token earns from each state over one that leaves every term, along the failure
    // chain, the deepest match first. Extending keeps what was earned; falling back gives back
    // the unfinished part, keeps the completed terms, and earns the matching suffix again. The
    // root's children earn nothing on any path, so the chain stops before the root: a large list
    // doesn't copy them into every state.
    let mut bonus = Vec::with_capacity(nodes.len());
    for s in 0..nodes.len() {
      let mut out: Vec<(u32, f32)> = Vec::new();
      let mut f = s;
      while f != ROOT {
        for &(token, target) in &nodes[f].children {
          let at = out.partition_point(|x| x.0 < token);
          if out.get(at).is_some_and(|x| x.0 == token) {
            continue;
          }

          let kept = if f == s { nodes[s].locked } else { 0.0 };
          out.insert(at, (token, nodes[target].earned - kept));
        }

        f = nodes[f].fail;
      }

      out.retain(|x| x.1 != 0.0);
      bonus.push(out);
    }

    let mut boost = Self { nodes, bonus, start: ROOT };
    boost.start = start.map_or(ROOT, |t| boost.next(ROOT, t as usize));
    boost
  }

  /// Whether no term made it into the automaton.
  pub fn is_empty(&self) -> bool {
    self.nodes.len() <= 1
  }

  /// The state a piece of audio starts in.
  pub fn start(&self) -> usize {
    self.start
  }

  /// The state after writing `token` in `state`.
  pub fn next(&self, mut state: usize, token: usize) -> usize {
    let token = token as u32;
    loop {
      if let Some(next) = child(&self.nodes, state, token) {
        return next;
      }

      if state == ROOT {
        return ROOT;
      }

      state = self.nodes[state].fail;
    }
  }

  /// The token to write in `state` once the model has picked one over blank: the argmax of the
  /// token `logits` with what each would earn, blank left out. Changes `logits`.
  pub fn pick(&self, state: usize, logits: &mut [f32], blank: usize) -> usize {
    for &(token, bonus) in &self.bonus[state] {
      if let Some(logit) = logits.get_mut(token as usize) {
        *logit += bonus;
      }
    }

    logits[blank] = f32::NEG_INFINITY;
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
      if x > logits[best] {
        best = i;
      }
    }

    best
  }
}

/// The automaton of `terms` for a model with the tokenizer `tok`, `None` when it can spell none of
/// them. `score` is the family's bonus per matched token. `letters`: the tokens after a term's
/// first piece that earn nothing too, 1 with a character vocabulary, where that piece is a letter.
///
/// Each term is spelled as written and with its first letter's case flipped, as sentence position
/// decides it; all in lowercase for a model without capitals. A spelling the model can't write
/// (a character it has no piece for) is skipped. A term starts at a word: with the `▁` its first
/// piece carries (Parakeet, then its first piece earns nothing, as in transcribe.cpp), or the
/// separator token before it (GigaAM's characters and Multilingual-v2, then that token and the
/// piece after it earn nothing).
pub fn build(tok: &Tokenizer, terms: &[String], score: f32, letters: usize) -> Option<Boost> {
  let separator = tok.separator();
  let free = if separator.is_some() { 2 } else { 1 } + letters;
  let cased = tok.cased();
  let mut phrases = Vec::new();
  for term in terms {
    let spellings = match cased {
      true => [Some(term.clone()), flip(term)],
      false => [Some(term.to_lowercase()), None],
    };
    phrases.extend(spellings.into_iter().flatten().filter_map(|t| Some((tok.encode(&t)?, free))));
  }

  phrases.sort_unstable();
  phrases.dedup();
  let boost = Boost::new(&phrases, score, separator);
  (!boost.is_empty()).then_some(boost)
}

/// `term` with the case of its first letter flipped, in any script; `None` when it starts with no
/// cased letter.
fn flip(term: &str) -> Option<String> {
  let term = term.trim_start();
  let mut chars = term.chars();
  let first = chars.next()?;
  let flipped: String = match () {
    _ if first.is_uppercase() => first.to_lowercase().collect(),
    _ if first.is_lowercase() => first.to_uppercase().collect(),
    _ => return None,
  };
  Some(flipped + chars.as_str())
}

#[cfg(test)]
mod tests {
  use super::*;

  impl Boost {
    /// What writing `token` in `state` earns: transcribe.cpp's `PhraseBoost::delta`.
    fn delta(&self, state: usize, token: u32) -> f32 {
      let n = &self.nodes[state];
      let bonus = self.bonus[state].iter().find(|b| b.0 == token).map_or(0.0, |b| b.1);
      n.locked - n.earned + bonus
    }

    /// Writes `tokens` from the start; the summed score and the state reached.
    fn walk(&self, tokens: &[u32]) -> (f32, usize) {
      let (mut total, mut state) = (0.0, self.start);
      for &t in tokens {
        total += self.delta(state, t);
        state = self.next(state, t as usize);
      }

      (total, state)
    }
  }

  fn boost(phrases: &[&[u32]], free: usize) -> Boost {
    let phrases: Vec<_> = phrases.iter().map(|p| (p.to_vec(), free)).collect();
    Boost::new(&phrases, 1.0, None)
  }

  /// transcribe.cpp's `tests/phrase_boost_unit.cpp`: the scores are the whole contract, as a wrong
  /// one either invents terms or never finds them.
  #[test]
  fn scores_as_the_reference() {
    let b = boost(&[&[1, 2, 3], &[2, 4], &[], &[1, 2, 3]], 1);
    // A term's first piece earns nothing; each later matched piece earns the score; an unrelated
    // token earns nothing.
    assert_eq!(b.delta(ROOT, 1), 0.0, "start a term");
    assert_eq!(b.delta(b.next(ROOT, 1), 2), 1.0, "continue a term");
    assert_eq!(b.delta(ROOT, 9), 0.0, "unrelated from the root");
    assert_eq!(b.walk(&[1, 2, 3]).0, 2.0, "a complete term");
    assert_eq!(b.walk(&[1, 2, 3, 9, 9]).0, 2.0, "a completed term keeps its bonus");
    // A broken match gives back exactly what it had earned.
    assert_eq!(b.walk(&[1, 2, 9]).0, 0.0, "broken");
    assert_eq!(b.walk(&[1, 9]).0, 0.0, "broken at once");
    // Falling back keeps the suffix that matches another term: 1 2 then 4 completes 2 4 through
    // the failure link, and keeps it.
    assert_eq!(b.walk(&[1, 2, 4]).0, 1.0, "a suffix completes another term");
    assert_eq!(b.walk(&[1, 2, 4, 9]).0, 1.0, "and keeps it");

    // A term completed only as the tail of a longer unfinished match is not kept when that match
    // breaks: 2 3 inside 1 2 3 4.
    let tail = boost(&[&[1, 2, 3, 4], &[2, 3]], 1);
    assert_eq!(tail.walk(&[2, 3, 9]).0, 1.0, "the tail term on its own");
    assert_eq!(tail.walk(&[1, 2, 3, 9]).0, 0.0, "the tail term inside a broken match");

    // No phrases: empty, and every score is zero.
    let none = boost(&[], 1);
    assert!(none.is_empty());
    assert_eq!(none.delta(ROOT, 1), 0.0);
  }

  #[test]
  fn picks_with_the_scores_and_never_blank() {
    let b = boost(&[&[1, 2, 3], &[2, 4]], 1);
    let (_, s12) = b.walk(&[1, 2]);
    // Blank (5) is the highest but out; 3 would complete 1 2 3 and beats 0, which would break it.
    let logits = [2.5, 0.0, -1.0, 1.8, 0.5, 9.0];
    let mut boosted = logits;
    assert_eq!(b.pick(s12, &mut boosted, 5), 3);
    // The same as the argmax of logit + delta over the non-blank tokens.
    let scored: Vec<f32> = (0..5).map(|t| logits[t] + b.delta(s12, t as u32)).collect();
    let best = (0..5).fold(0, |m, t| if scored[t] > scored[m] { t } else { m });
    assert_eq!(best, 3);
    // From the start, nothing earns: the best non-blank token, the first on a tie.
    assert_eq!(b.pick(ROOT, &mut [1.0, 3.0, 3.0, 0.0, 0.0, 9.0], 5), 1);
  }

  #[test]
  fn free_tokens_and_the_start_state() {
    // A separator (7) and a letter are free: the bonus starts at the third token.
    let b = Boost::new(&[(vec![7, 1, 2, 3], 3)], 1.0, Some(7));
    assert_eq!(b.walk(&[1, 2, 3]).0, 1.0, "from the start, after an implied separator");
    assert_eq!(b.walk(&[4, 7, 1, 2, 3]).0, 1.0, "after a word");
    assert_eq!(b.walk(&[4, 1, 2, 3]).0, 0.0, "not inside a word");
  }

  #[test]
  fn spells_each_term_from_a_word_start() {
    // Parakeet-like: word pieces carry the ▁, BPE ranks by id.
    let vocab = ["▁Q", "▁q", "ir", "uir", "uirk", "▁", "Q", "q", "u", "i", "r", "k", "<blank>"];
    let mut types = vec![1; vocab.len()];
    types[12] = 3;
    let scores = (0..vocab.len()).map(|i| -(i as f32)).collect();
    let tok = Tokenizer::new(&vocab).spelling(&types, scores);
    let b = build(&tok, &["Quirk".into(), "Quirx".into()], 3.0, 0).unwrap();
    // As written and flipped; Quirx has no x, so only Quirk's spellings are in it.
    assert_eq!(b.walk(&[0, 4]).0, 3.0);
    assert_eq!(b.walk(&[1, 4]).0, 3.0);
    assert_eq!(b.start(), ROOT);
    assert!(build(&tok, &["xyz".into()], 3.0, 0).is_none());

    // GigaAM's characters: lowercase, a space token before the word, two letters free.
    let vocab = [" ", "а", "б", "в", "<blank>"];
    let tok = Tokenizer::new(&vocab).spelling(&[1, 1, 1, 1, 3], vec![0.0; 5]);
    let b = build(&tok, &["Бабв".into()], 1.0, 1).unwrap();
    assert_eq!(b.walk(&[2, 1, 2, 3]).0, 2.0, "at the start of the audio");
    assert_eq!(b.walk(&[1, 0, 2, 1, 2, 3]).0, 2.0, "after a word");
    assert_eq!(b.walk(&[1, 2, 1, 2, 3]).0, 0.0, "inside one");
  }

  #[test]
  fn flips_the_first_letter() {
    assert_eq!(flip("Postgres").as_deref(), Some("postgres"));
    assert_eq!(flip("москва").as_deref(), Some("Москва"));
    assert_eq!(flip("3D"), None);
  }
}
