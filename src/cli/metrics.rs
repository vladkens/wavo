// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Corpus MT scores (chrF, chrF++, BLEU) and subtitle readability diagnostics.
//!
//! Normalization is deliberately small and dependency-free: [`nfc`] composes precomposed UTF-8
//! plus the common Cyrillic and Latin combining pairs it documents. It is not a full Unicode
//! normalization implementation.

#![allow(dead_code)] // The CLI wires these helpers in as commands are added.

use std::collections::HashMap;
use std::hash::Hash;

/// A small NFC fold for precomposed UTF-8 and common combining pairs.
///
/// It maps Cyrillic `и` + breve to `й` and `е` + diaeresis to `ё` (uppercase too), plus Latin base
/// letters with acute, grave, circumflex, tilde, diaeresis, or cedilla to their precomposed forms.
/// Unsupported pairs and lone marks pass through unchanged; combining marks are not reordered.
/// This needs no `unicode-normalization` crate and leaves already precomposed text unchanged.
pub fn nfc(text: &str) -> String {
  let chars: Vec<char> = text.chars().collect();
  let mut out = String::with_capacity(text.len());
  let mut i = 0;
  while i < chars.len() {
    let c = chars[i];
    if let Some(composed) = chars.get(i + 1).and_then(|&next| compose(c, next)) {
      out.push(composed);
      i += 2;
    } else {
      out.push(c);
      i += 1;
    }
  }
  out
}

/// The precomposed form of `base` followed by `mark`, if this helper knows it.
fn compose(base: char, mark: char) -> Option<char> {
  Some(match (base, mark) {
    // Cyrillic: breve and diaeresis.
    ('и', '\u{0306}') => 'й',
    ('И', '\u{0306}') => 'Й',
    ('у', '\u{0306}') => 'ў',
    ('У', '\u{0306}') => 'Ў',
    ('е', '\u{0308}') => 'ё',
    ('Е', '\u{0308}') => 'Ё',
    // Latin acute.
    ('a', '\u{0301}') => 'á',
    ('A', '\u{0301}') => 'Á',
    ('c', '\u{0301}') => 'ć',
    ('C', '\u{0301}') => 'Ć',
    ('e', '\u{0301}') => 'é',
    ('E', '\u{0301}') => 'É',
    ('i', '\u{0301}') => 'í',
    ('I', '\u{0301}') => 'Í',
    ('n', '\u{0301}') => 'ń',
    ('N', '\u{0301}') => 'Ń',
    ('o', '\u{0301}') => 'ó',
    ('O', '\u{0301}') => 'Ó',
    ('s', '\u{0301}') => 'ś',
    ('S', '\u{0301}') => 'Ś',
    ('u', '\u{0301}') => 'ú',
    ('U', '\u{0301}') => 'Ú',
    ('y', '\u{0301}') => 'ý',
    ('Y', '\u{0301}') => 'Ý',
    ('z', '\u{0301}') => 'ź',
    ('Z', '\u{0301}') => 'Ź',
    // Latin grave.
    ('a', '\u{0300}') => 'à',
    ('A', '\u{0300}') => 'À',
    ('e', '\u{0300}') => 'è',
    ('E', '\u{0300}') => 'È',
    ('i', '\u{0300}') => 'ì',
    ('I', '\u{0300}') => 'Ì',
    ('o', '\u{0300}') => 'ò',
    ('O', '\u{0300}') => 'Ò',
    ('u', '\u{0300}') => 'ù',
    ('U', '\u{0300}') => 'Ù',
    ('y', '\u{0300}') => 'ỳ',
    ('Y', '\u{0300}') => 'Ỳ',
    // Latin circumflex.
    ('a', '\u{0302}') => 'â',
    ('A', '\u{0302}') => 'Â',
    ('c', '\u{0302}') => 'ĉ',
    ('C', '\u{0302}') => 'Ĉ',
    ('e', '\u{0302}') => 'ê',
    ('E', '\u{0302}') => 'Ê',
    ('g', '\u{0302}') => 'ĝ',
    ('G', '\u{0302}') => 'Ĝ',
    ('h', '\u{0302}') => 'ĥ',
    ('H', '\u{0302}') => 'Ĥ',
    ('i', '\u{0302}') => 'î',
    ('I', '\u{0302}') => 'Î',
    ('j', '\u{0302}') => 'ĵ',
    ('J', '\u{0302}') => 'Ĵ',
    ('o', '\u{0302}') => 'ô',
    ('O', '\u{0302}') => 'Ô',
    ('s', '\u{0302}') => 'ŝ',
    ('S', '\u{0302}') => 'Ŝ',
    ('u', '\u{0302}') => 'û',
    ('U', '\u{0302}') => 'Û',
    ('w', '\u{0302}') => 'ŵ',
    ('W', '\u{0302}') => 'Ŵ',
    ('y', '\u{0302}') => 'ŷ',
    ('Y', '\u{0302}') => 'Ŷ',
    // Latin tilde.
    ('a', '\u{0303}') => 'ã',
    ('A', '\u{0303}') => 'Ã',
    ('e', '\u{0303}') => 'ẽ',
    ('E', '\u{0303}') => 'Ẽ',
    ('i', '\u{0303}') => 'ĩ',
    ('I', '\u{0303}') => 'Ĩ',
    ('n', '\u{0303}') => 'ñ',
    ('N', '\u{0303}') => 'Ñ',
    ('o', '\u{0303}') => 'õ',
    ('O', '\u{0303}') => 'Õ',
    ('u', '\u{0303}') => 'ũ',
    ('U', '\u{0303}') => 'Ũ',
    ('y', '\u{0303}') => 'ỹ',
    ('Y', '\u{0303}') => 'Ỹ',
    // Latin diaeresis.
    ('a', '\u{0308}') => 'ä',
    ('A', '\u{0308}') => 'Ä',
    ('e', '\u{0308}') => 'ë',
    ('E', '\u{0308}') => 'Ë',
    ('i', '\u{0308}') => 'ï',
    ('I', '\u{0308}') => 'Ï',
    ('o', '\u{0308}') => 'ö',
    ('O', '\u{0308}') => 'Ö',
    ('u', '\u{0308}') => 'ü',
    ('U', '\u{0308}') => 'Ü',
    ('y', '\u{0308}') => 'ÿ',
    ('Y', '\u{0308}') => 'Ÿ',
    // Latin cedilla.
    ('c', '\u{0327}') => 'ç',
    ('C', '\u{0327}') => 'Ç',
    ('g', '\u{0327}') => 'ģ',
    ('G', '\u{0327}') => 'Ģ',
    ('k', '\u{0327}') => 'ķ',
    ('K', '\u{0327}') => 'Ķ',
    ('l', '\u{0327}') => 'ļ',
    ('L', '\u{0327}') => 'Ļ',
    ('n', '\u{0327}') => 'ņ',
    ('N', '\u{0327}') => 'Ņ',
    ('r', '\u{0327}') => 'ŗ',
    ('R', '\u{0327}') => 'Ŗ',
    ('s', '\u{0327}') => 'ş',
    ('S', '\u{0327}') => 'Ş',
    ('t', '\u{0327}') => 'ţ',
    ('T', '\u{0327}') => 'Ţ',
    _ => return None,
  })
}

/// Whether whitespace stays in character n-grams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpacePolicy {
  /// Drop Unicode whitespace.
  Exclude,
  /// Keep Unicode whitespace as characters.
  Include,
}

impl SpacePolicy {
  fn keeps(self, c: char) -> bool {
    match self {
      Self::Exclude => !c.is_whitespace(),
      Self::Include => true,
    }
  }
}

/// chrF/chrF++ settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChrfConfig {
  /// Highest character n-gram order.
  pub max_order: usize,
  /// Weight of recall in the F-score.
  pub beta: f64,
  /// Keep letter case instead of lowercasing both sides.
  pub case_sensitive: bool,
  /// Whether whitespace counts in character n-grams.
  pub space_policy: SpacePolicy,
  /// Highest word n-gram order; 0 is plain chrF, 2 is chrF++.
  pub word_order: usize,
}

impl Default for ChrfConfig {
  fn default() -> Self {
    Self {
      max_order: 6,
      beta: 2.0,
      case_sensitive: false,
      space_policy: SpacePolicy::Exclude,
      word_order: 0,
    }
  }
}

impl ChrfConfig {
  /// chrF++: the default character settings with word orders 1 and 2.
  pub fn chr_fpp() -> Self {
    Self { word_order: 2, ..Self::default() }
  }
}

/// chrF++ settings: [`ChrfConfig::chr_fpp`] as a free helper.
pub fn chr_fpp() -> ChrfConfig {
  ChrfConfig::chr_fpp()
}

/// Corpus chrF or chrF++ over `(reference, hypothesis)` rows.
///
/// Both sides are NFC-folded, optionally lowercased, and character n-grams are counted for orders
/// `1..=max_order`; word n-grams use [`tokenize_ja`] for orders `1..=word_order`. Matches and
/// denominators are summed per order over all rows, precision and recall are averaged over orders
/// that have reference n-grams, and `F_beta` is scaled to 0..=100.
pub fn corpus_chrf(pairs: &[(&str, &str)], cfg: ChrfConfig) -> f64 {
  let mut orders = vec![OrderCounts::default(); cfg.max_order + cfg.word_order];
  for &(reference, hypothesis) in pairs {
    let reference = folded(reference, cfg.case_sensitive);
    let hypothesis = folded(hypothesis, cfg.case_sensitive);

    let reference_chars: Vec<char> =
      reference.chars().filter(|&c| cfg.space_policy.keeps(c)).collect();
    let hypothesis_chars: Vec<char> =
      hypothesis.chars().filter(|&c| cfg.space_policy.keeps(c)).collect();
    for order in 1..=cfg.max_order {
      add_order(&reference_chars, &hypothesis_chars, order, &mut orders[order - 1]);
    }

    let reference_words = tokenize_ja(&reference);
    let hypothesis_words = tokenize_ja(&hypothesis);
    for order in 1..=cfg.word_order {
      add_order(&reference_words, &hypothesis_words, order, &mut orders[cfg.max_order + order - 1]);
    }
  }
  chrf_from_orders(&orders, cfg.beta)
}

/// Mean of each row's chrF, rather than chrF over the pooled rows.
pub fn macro_chrf(pairs: &[(&str, &str)], cfg: ChrfConfig) -> f64 {
  if pairs.is_empty() {
    return 0.0;
  }
  let sum: f64 = pairs.iter().map(|pair| corpus_chrf(std::slice::from_ref(pair), cfg)).sum();
  sum / pairs.len() as f64
}

fn chrf_from_orders(orders: &[OrderCounts], beta: f64) -> f64 {
  let mut precision = 0.0;
  let mut recall = 0.0;
  let mut valid = 0usize;
  for counts in orders {
    if counts.reference == 0 {
      continue;
    }
    valid += 1;
    if counts.hypothesis > 0 {
      precision += counts.matches as f64 / counts.hypothesis as f64;
    }
    recall += counts.matches as f64 / counts.reference as f64;
  }
  if valid == 0 {
    return 0.0;
  }
  let precision = precision / valid as f64;
  let recall = recall / valid as f64;
  let beta2 = beta * beta;
  let denominator = beta2 * precision + recall;
  if denominator == 0.0 { 0.0 } else { 100.0 * (1.0 + beta2) * precision * recall / denominator }
}

/// Corpus BLEU over `(reference, hypothesis)` rows, as `(score 0..=100, effective orders)`.
///
/// Word tokens come from [`tokenize_ja`], with clipped n-gram matches for orders 1..=4 and the
/// usual brevity penalty. The geometric mean runs over orders that have hypothesis n-grams; without
/// smoothing it stops at the first order with no match. With `smooth`, a zero-match order gets the
/// standard floor `1 / (2 * hypothesis_ngrams)` instead of zero. An empty hypothesis corpus scores
/// `0.0` with no effective orders.
pub fn corpus_bleu(pairs: &[(&str, &str)], case_sensitive: bool, smooth: bool) -> (f64, usize) {
  let mut orders = [OrderCounts::default(); 4];
  let mut reference_len = 0u64;
  let mut hypothesis_len = 0u64;
  for &(reference, hypothesis) in pairs {
    let reference = bleu_tokens(reference, case_sensitive);
    let hypothesis = bleu_tokens(hypothesis, case_sensitive);
    reference_len += reference.len() as u64;
    hypothesis_len += hypothesis.len() as u64;
    for order in 1..=4 {
      add_order(&reference, &hypothesis, order, &mut orders[order - 1]);
    }
  }
  if hypothesis_len == 0 {
    return (0.0, 0);
  }

  let mut log_precision = 0.0;
  let mut effective = 0usize;
  for counts in orders {
    if counts.hypothesis == 0 {
      break;
    }
    let precision = if counts.matches > 0 {
      counts.matches as f64 / counts.hypothesis as f64
    } else if smooth {
      1.0 / (2.0 * counts.hypothesis as f64)
    } else {
      break;
    };
    log_precision += precision.ln();
    effective += 1;
  }
  if effective == 0 {
    return (0.0, 0);
  }

  let ratio = reference_len as f64 / hypothesis_len as f64;
  let brevity = (1.0 - ratio).min(0.0).exp();
  let score = 100.0 * brevity * (log_precision / effective as f64).exp();
  (score, effective)
}

fn bleu_tokens(text: &str, case_sensitive: bool) -> Vec<String> {
  tokenize_ja(&folded(text, case_sensitive))
}

/// Word-like tokens, splitting Japanese Hiragana, Katakana, and Han runs from each other and from
/// alphanumeric words. Unicode punctuation becomes its own token; whitespace separates tokens.
pub fn tokenize_ja(text: &str) -> Vec<String> {
  let mut out = Vec::new();
  let mut run = String::new();
  let mut run_script = None;
  for c in text.chars() {
    if c.is_whitespace() {
      flush_run(&mut run, &mut run_script, &mut out);
      continue;
    }
    if is_mark(c) {
      if run.is_empty() {
        if let Some(last) = out.last_mut() {
          last.push(c);
        } else {
          run_script = Some(Script::Word);
          run.push(c);
        }
      } else {
        run.push(c);
      }
      continue;
    }
    match script(c) {
      Some(script) => {
        if run_script != Some(script) {
          flush_run(&mut run, &mut run_script, &mut out);
          run_script = Some(script);
        }
        run.push(c);
      }
      None => {
        flush_run(&mut run, &mut run_script, &mut out);
        out.push(c.to_string());
      }
    }
  }
  flush_run(&mut run, &mut run_script, &mut out);
  out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Script {
  Hiragana,
  Katakana,
  Han,
  Word,
}

fn script(c: char) -> Option<Script> {
  Some(match c {
    '\u{30fb}' | '\u{309b}' | '\u{309c}' => return None,
    '\u{3040}'..='\u{309f}' => Script::Hiragana,
    '\u{30a0}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}' | '\u{ff66}'..='\u{ff9f}' => Script::Katakana,
    '\u{3005}'..='\u{3007}'
    | '\u{3400}'..='\u{4dbf}'
    | '\u{4e00}'..='\u{9fff}'
    | '\u{f900}'..='\u{faff}'
    | '\u{20000}'..='\u{3fffd}' => Script::Han,
    c if c.is_alphanumeric() => Script::Word,
    _ => return None,
  })
}

fn is_mark(c: char) -> bool {
  matches!(
    c,
    '\u{0300}'..='\u{036f}'
      | '\u{1ab0}'..='\u{1aff}'
      | '\u{1dc0}'..='\u{1dff}'
      | '\u{20d0}'..='\u{20ff}'
      | '\u{3099}'..='\u{309a}'
      | '\u{fe20}'..='\u{fe2f}'
      | '\u{ff9e}'..='\u{ff9f}'
  )
}

fn flush_run(run: &mut String, script: &mut Option<Script>, out: &mut Vec<String>) {
  if !run.is_empty() {
    out.push(std::mem::take(run));
  }
  *script = None;
}

fn folded(text: &str, case_sensitive: bool) -> String {
  let text = nfc(text);
  if case_sensitive { text } else { text.chars().flat_map(|c| c.to_lowercase()).collect() }
}

#[derive(Debug, Clone, Copy, Default)]
struct OrderCounts {
  matches: u64,
  hypothesis: u64,
  reference: u64,
}

fn add_order<T: Eq + Hash>(
  reference: &[T],
  hypothesis: &[T],
  order: usize,
  counts: &mut OrderCounts,
) {
  let mut reference_ngrams: HashMap<&[T], u64> = HashMap::new();
  if reference.len() >= order {
    counts.reference += (reference.len() - order + 1) as u64;
    for ngram in reference.windows(order) {
      *reference_ngrams.entry(ngram).or_default() += 1;
    }
  }
  if hypothesis.len() < order {
    return;
  }

  counts.hypothesis += (hypothesis.len() - order + 1) as u64;
  let mut hypothesis_ngrams: HashMap<&[T], u64> = HashMap::new();
  for ngram in hypothesis.windows(order) {
    *hypothesis_ngrams.entry(ngram).or_default() += 1;
  }
  for (ngram, count) in hypothesis_ngrams {
    if let Some(reference_count) = reference_ngrams.get(ngram) {
      counts.matches += count.min(*reference_count);
    }
  }
}

/// A subtitle cue's text and optional millisecond timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CueTiming<'a> {
  /// Cue text, possibly with line breaks.
  pub text: &'a str,
  /// Start time in milliseconds.
  pub start_ms: Option<u32>,
  /// End time in milliseconds.
  pub end_ms: Option<u32>,
}

/// Subtitle readability diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadabilityReport {
  /// Number of cues.
  pub total_cues: usize,
  /// Cues without a start or an end time.
  pub missing_timing: usize,
  /// Cue display columns over source display columns; 0 when the source is empty.
  pub length_ratio: f64,
  /// Median characters per second over cues with a positive duration.
  pub cps_p50: f64,
  /// 95th percentile characters per second over cues with a positive duration.
  pub cps_p95: f64,
  /// Share (0..=1) of timed cues over 17 characters per second.
  pub over_17_cps: f64,
  /// Share (0..=1) of timed cues over 20 characters per second.
  pub over_20_cps: f64,
  /// Share (0..=1) of cues whose widest line is over 42 display columns.
  pub over_42_cols: f64,
  /// Share (0..=1) of cues with more than two lines.
  pub over_2_lines: f64,
}

/// Measures `cues` against `source_texts`.
///
/// CJK characters count as two display columns, as in `src/cli/subtitles.rs`. Characters per second
/// count text characters (line breaks excluded) over milliseconds; cues without both times or with
/// a non-positive duration are left out of the CPS values and their shares. `over_42_cols` checks
/// each cue's widest line, and `over_2_lines` counts explicit line breaks.
pub fn readability(source_texts: &[&str], cues: &[CueTiming<'_>]) -> ReadabilityReport {
  let total_cues = cues.len();
  let missing_timing =
    cues.iter().filter(|cue| cue.start_ms.is_none() || cue.end_ms.is_none()).count();

  let source_width: usize = source_texts.iter().map(|text| width(text)).sum();
  let cue_width: usize = cues.iter().map(|cue| width(cue.text)).sum();
  let length_ratio = if source_width == 0 { 0.0 } else { cue_width as f64 / source_width as f64 };

  let mut cps: Vec<f64> = cues
    .iter()
    .filter_map(|cue| {
      let (start, end) = (cue.start_ms?, cue.end_ms?);
      let duration = end.checked_sub(start)?;
      (duration > 0).then(|| visible_chars(cue.text) as f64 * 1000.0 / duration as f64)
    })
    .collect();
  cps.sort_by(f64::total_cmp);
  let over_17_cps = share(cps.iter().filter(|&&value| value > 17.0).count(), cps.len());
  let over_20_cps = share(cps.iter().filter(|&&value| value > 20.0).count(), cps.len());
  let (cps_p50, cps_p95) = (percentile(&cps, 0.50), percentile(&cps, 0.95));

  let over_42_cols =
    share(cues.iter().filter(|cue| widest_line(cue.text) > 42).count(), total_cues);
  let over_2_lines =
    share(cues.iter().filter(|cue| cue.text.lines().count() > 2).count(), total_cues);

  ReadabilityReport {
    total_cues,
    missing_timing,
    length_ratio,
    cps_p50,
    cps_p95,
    over_17_cps,
    over_20_cps,
    over_42_cols,
    over_2_lines,
  }
}

fn share(count: usize, total: usize) -> f64 {
  if total == 0 { 0.0 } else { count as f64 / total as f64 }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
  if sorted.is_empty() {
    return 0.0;
  }
  let rank = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
  let lower = rank.floor() as usize;
  let upper = rank.ceil() as usize;
  let fraction = rank - lower as f64;
  sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

fn visible_chars(text: &str) -> usize {
  text.chars().filter(|c| !matches!(c, '\r' | '\n')).count()
}

fn widest_line(text: &str) -> usize {
  text.lines().map(width).max().unwrap_or(0)
}

fn width(text: &str) -> usize {
  text.chars().filter(|c| !matches!(c, '\r' | '\n')).map(|c| if wide(c) { 2 } else { 1 }).sum()
}

/// Whether `c` is as wide as two characters: Chinese, Japanese, Korean and their punctuation.
fn wide(c: char) -> bool {
  matches!(
    c,
    '\u{1100}'..='\u{115f}'
      | '\u{2e80}'..='\u{a4cf}'
      | '\u{ac00}'..='\u{d7a3}'
      | '\u{f900}'..='\u{faff}'
      | '\u{fe30}'..='\u{fe4f}'
      | '\u{ff00}'..='\u{ff60}'
      | '\u{ffe0}'..='\u{ffe6}'
      | '\u{20000}'..='\u{3fffd}'
  )
}

#[cfg(test)]
mod tests {
  use super::*;

  fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-9, "{actual} != {expected}");
  }

  fn cue(text: &str, start_ms: Option<u32>, end_ms: Option<u32>) -> CueTiming<'_> {
    CueTiming { text, start_ms, end_ms }
  }

  fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_string()).collect()
  }

  #[test]
  fn nfc_folds_common_pairs() {
    assert_eq!(nfc("и\u{0306} е\u{0308} И\u{0306} Е\u{0308}"), "й ё Й Ё");
    assert_eq!(nfc("a\u{0301}e\u{0300}i\u{0302}o\u{0303}u\u{0308}n\u{0303}c\u{0327}"), "áèîõüñç");
    assert_eq!(nfc("A\u{0301}E\u{0300}I\u{0302}O\u{0303}U\u{0308}N\u{0303}C\u{0327}"), "ÁÈÎÕÜÑÇ");
    assert_eq!(nfc("Йё"), "Йё");
    assert_eq!(nfc("x\u{0301}"), "x\u{0301}");
  }

  #[test]
  fn chrf_identical_short_and_cyrillic() {
    let cfg = ChrfConfig::default();
    close(corpus_chrf(&[("Hello, world!", "hello, world!")], cfg), 100.0);
    close(corpus_chrf(&[("a", "a")], cfg), 100.0);
    close(corpus_chrf(&[("Ёж", "Е\u{0308}ж")], cfg), 100.0);
    close(corpus_chrf(&[], cfg), 0.0);
    close(corpus_chrf(&[("", "")], cfg), 0.0);
    close(corpus_chrf(&[("abc", "abc"), ("", "")], cfg), 100.0);
  }

  #[test]
  fn chrf_space_policy() {
    let exclude = ChrfConfig::default();
    let include = ChrfConfig { space_policy: SpacePolicy::Include, ..ChrfConfig::default() };
    close(corpus_chrf(&[("a b", "ab")], exclude), 100.0);
    close(corpus_chrf(&[("a b", "ab")], include), 100.0 * 5.0 / 21.0);
  }

  #[test]
  fn chrf_clips_repetitions() {
    close(corpus_chrf(&[("aaa", "aaaaa")], ChrfConfig::default()), 100.0 * 215.0 / 262.0);
  }

  #[test]
  fn chrf_keeps_row_boundaries() {
    close(corpus_chrf(&[("ab", "a"), ("c", "bc")], ChrfConfig::default()), 100.0 / 3.0);
  }

  #[test]
  fn chrf_macro_differs_from_corpus() {
    let pairs = [("a", "a"), ("ab", "")];
    let cfg = ChrfConfig::default();
    close(macro_chrf(&pairs, cfg), 50.0);
    close(corpus_chrf(&pairs, cfg), 100.0 * 5.0 / 26.0);
  }

  #[test]
  fn chrf_word_order_and_punctuation() {
    let word1 = ChrfConfig { max_order: 0, word_order: 1, ..ChrfConfig::default() };
    close(corpus_chrf(&[("a,b", "a, b")], word1), 100.0);

    let word2 = ChrfConfig { max_order: 0, word_order: 2, ..ChrfConfig::default() };
    close(corpus_chrf(&[("a b", "b a")], word2), 50.0);

    assert_eq!(tokenize_ja("a,b"), strings(&["a", ",", "b"]));
    assert_eq!(chr_fpp().word_order, 2);
    assert_eq!(ChrfConfig::chr_fpp().word_order, 2);
  }

  #[test]
  fn chrf_case_sensitivity() {
    let sensitive = ChrfConfig { case_sensitive: true, ..ChrfConfig::default() };
    close(corpus_chrf(&[("A", "a")], sensitive), 0.0);
    close(corpus_chrf(&[("A", "a")], ChrfConfig::default()), 100.0);
  }

  #[test]
  fn bleu_identical_short_and_case() {
    let (score, orders) = corpus_bleu(&[("a b c d", "a b c d")], false, false);
    close(score, 100.0);
    assert_eq!(orders, 4);

    let (score, orders) = corpus_bleu(&[("a b", "a b")], false, false);
    close(score, 100.0);
    assert_eq!(orders, 2);

    assert_eq!(corpus_bleu(&[("a b", "")], false, false), (0.0, 0));
    assert_eq!(corpus_bleu(&[], false, false), (0.0, 0));

    let (score, _) = corpus_bleu(&[("Hello, world!", "hello, world!")], false, false);
    close(score, 100.0);
    let (sensitive, _) = corpus_bleu(&[("Hello, world!", "hello, world!")], true, false);
    assert!(sensitive < 100.0);
  }

  #[test]
  fn bleu_clipping_and_brevity() {
    let (score, orders) = corpus_bleu(&[("a a", "a a a")], false, false);
    close(score, 100.0 * (1.0 / 3.0f64).sqrt());
    assert_eq!(orders, 2);

    let (score, orders) = corpus_bleu(&[("a b c d", "a b")], false, false);
    close(score, 100.0 * (-1.0f64).exp());
    assert_eq!(orders, 2);
  }

  #[test]
  fn bleu_smoothing() {
    assert_eq!(corpus_bleu(&[("a b c d", "w x y z")], false, false), (0.0, 0));
    let (score, orders) = corpus_bleu(&[("a b c d", "w x y z")], false, true);
    close(score, 100.0 * 384.0f64.powf(-0.25));
    assert_eq!(orders, 4);
  }

  #[test]
  fn japanese_tokenization() {
    assert_eq!(tokenize_ja("こんにちは世界"), strings(&["こんにちは", "世界"]));
    assert_eq!(tokenize_ja("カタカナ漢字ひらがな"), strings(&["カタカナ", "漢字", "ひらがな"]));
    assert_eq!(tokenize_ja("東京で大学へ"), strings(&["東京", "で", "大学", "へ"]));
    assert_eq!(tokenize_ja("Hello, 世界!"), strings(&["Hello", ",", "世界", "!"]));

    let (score, orders) = corpus_bleu(&[("こんにちは世界", "こんにちは世界")], false, false);
    close(score, 100.0);
    assert_eq!(orders, 2);
  }

  #[test]
  fn readability_percentiles_and_thresholds() {
    let cues = [
      cue("abcd", Some(0), Some(1000)),
      cue("abcdefgh", Some(0), Some(1000)),
      cue("abcdefghijkl", Some(0), Some(1000)),
      cue("abcdefghijklmnop", Some(0), Some(1000)),
      cue("abcdefghijklmnopqrst", Some(0), Some(1000)),
    ];
    let report = readability(&["abcd"], &cues);
    assert_eq!(report.total_cues, 5);
    assert_eq!(report.missing_timing, 0);
    close(report.length_ratio, 15.0);
    close(report.cps_p50, 12.0);
    close(report.cps_p95, 19.2);
    close(report.over_17_cps, 0.2);
    close(report.over_20_cps, 0.0);
    close(report.over_42_cols, 0.0);
    close(report.over_2_lines, 0.0);

    let exact = [
      cue("12345678901234567", Some(0), Some(1000)),
      cue("123456789012345678", Some(0), Some(1000)),
    ];
    let report = readability(&[], &exact);
    close(report.cps_p50, 17.5);
    close(report.cps_p95, 17.95);
    close(report.over_17_cps, 0.5);
    close(report.over_20_cps, 0.0);
  }

  #[test]
  fn readability_columns_lines_and_missing_timing() {
    let ascii43 = "a".repeat(43);
    let cjk21 = "漢".repeat(21);
    let cjk22 = "漢".repeat(22);
    let cues = [
      cue(&ascii43, Some(0), Some(1000)),
      cue(&cjk21, Some(0), Some(1000)),
      cue(&cjk22, Some(0), Some(1000)),
      cue("a\nb\nc", None, Some(1000)),
    ];
    let report = readability(&[], &cues);
    assert_eq!(report.total_cues, 4);
    assert_eq!(report.missing_timing, 1);
    close(report.over_42_cols, 0.5);
    close(report.over_2_lines, 0.25);
    close(report.over_17_cps, 1.0);
    close(report.over_20_cps, 1.0);
    close(report.cps_p50, 22.0);
    close(report.cps_p95, 40.9);
    close(report.length_ratio, 0.0);
  }

  #[test]
  fn readability_skips_invalid_durations() {
    let cues = [cue("abcdefghij", Some(1000), Some(1000)), cue("ab\ncd", Some(0), Some(1000))];
    let report = readability(&[], &cues);
    assert_eq!(report.missing_timing, 0);
    close(report.cps_p50, 4.0);
    close(report.cps_p95, 4.0);
    close(report.over_17_cps, 0.0);

    let empty = readability(&[], &[]);
    assert_eq!(empty.total_cues, 0);
    close(empty.cps_p50, 0.0);
    close(empty.cps_p95, 0.0);
  }

  #[test]
  fn readability_length_ratio_uses_display_width() {
    let cues = [cue("ab", Some(0), Some(1000)), cue("東京都", Some(0), Some(1000))];
    let report = readability(&["abcd", "東"], &cues);
    close(report.length_ratio, 8.0 / 6.0);
    close(readability(&[], &cues).length_ratio, 0.0);
  }
}
