// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Deterministic, text-redacted dialogue translation error tagger and paired bootstrap CI helper.
//!
//! The tagger emits only structural error tags for a translation row. It never stores or returns
//! source/target dialogue text, so tagged rows are safe to aggregate in review manifests.

#![allow(dead_code)]

/// Structural error labels for a machine-translated dialogue turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorTag {
  /// A numeric token present in the source is missing from the hypothesis.
  DroppedNumber,
  /// A numeric token appears in the hypothesis but not in the source.
  AddedNumber,
  /// The hypothesis copies the source unchanged across a language-changing direction.
  UntranslatedCopy,
  /// The same short phrase is repeated consecutively, a common degeneration symptom.
  RepeatedSpan,
  /// Prompt or chat-template markers leaked into the model output.
  PromptLeakage,
  /// The hypothesis is empty while the source is not.
  EmptyOutput,
  /// An explicit negation marker appears on only one side (heuristic flag, not ground truth).
  NegationMismatch,
}

/// A redacted tagging result. It carries identifiers and tags only, never dialogue text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaggedRow {
  pub id: String,
  pub direction: String,
  pub work_id: String,
  pub tags: Vec<ErrorTag>,
}

/// Tags a translation row using deterministic, text-only heuristics.
///
/// The returned [`TaggedRow`] contains no source or hypothesis text.
pub fn tag_translation(
  id: &str,
  direction: &str,
  work_id: &str,
  source: &str,
  hypothesis: &str,
) -> TaggedRow {
  let mut tags = Vec::new();

  if is_empty_output(source, hypothesis) {
    tags.push(ErrorTag::EmptyOutput);
  }
  if has_prompt_leakage(source, hypothesis) {
    tags.push(ErrorTag::PromptLeakage);
  }
  match number_diff(source, hypothesis) {
    NumberDiff::Missing => tags.push(ErrorTag::DroppedNumber),
    NumberDiff::Added => tags.push(ErrorTag::AddedNumber),
    NumberDiff::Both => {
      tags.push(ErrorTag::DroppedNumber);
      tags.push(ErrorTag::AddedNumber);
    }
    NumberDiff::Equal => {}
  }
  if is_untranslated_copy(direction, source, hypothesis) {
    tags.push(ErrorTag::UntranslatedCopy);
  }
  if has_repeated_span(hypothesis) {
    tags.push(ErrorTag::RepeatedSpan);
  }
  if has_negation_mismatch(source, hypothesis) {
    tags.push(ErrorTag::NegationMismatch);
  }

  TaggedRow {
    id: id.to_owned(),
    direction: direction.to_owned(),
    work_id: work_id.to_owned(),
    tags,
  }
}

fn is_empty_output(source: &str, hypothesis: &str) -> bool {
  hypothesis.trim().is_empty() && !source.trim().is_empty()
}

fn has_prompt_leakage(source: &str, hypothesis: &str) -> bool {
  const MARKERS: &[&str] = &[
    "【Constraints】",
    "【Source Text】",
    "<|im_end|>",
    "<|im_start|>",
    "<think>",
    "</think>",
    "Translate the following segment",
  ];
  if MARKERS.iter().any(|m| hypothesis.contains(m)) {
    return true;
  }
  if has_speaker_tag(hypothesis) && !has_speaker_tag(source) {
    return true;
  }
  let hyp_lower = hypothesis.to_ascii_lowercase();
  let src_lower = source.to_ascii_lowercase();
  hyp_lower.contains("[note:") && !src_lower.contains("[note:")
}

/// Whether `text` contains a context speaker marker such as `[S01]` or `[S52]`.
fn has_speaker_tag(text: &str) -> bool {
  let bytes = text.as_bytes();
  let mut i = 0;
  while i + 3 < bytes.len() {
    if bytes[i] == b'[' && bytes[i + 1] == b'S' {
      let mut j = i + 2;
      while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
      }
      if j > i + 2 && j < bytes.len() && bytes[j] == b']' {
        return true;
      }
    }
    i += 1;
  }
  false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumberDiff {
  Equal,
  Missing,
  Added,
  Both,
}

fn digit_runs(text: &str) -> Vec<String> {
  let mut runs = Vec::new();
  let mut cur = String::new();
  for ch in text.chars() {
    if ch.is_ascii_digit() {
      cur.push(ch);
    } else if !cur.is_empty() {
      runs.push(std::mem::take(&mut cur));
    }
  }
  if !cur.is_empty() {
    runs.push(cur);
  }
  runs
}

fn number_diff(source: &str, hypothesis: &str) -> NumberDiff {
  let mut src = digit_runs(source);
  let mut hyp = digit_runs(hypothesis);
  src.sort();
  hyp.sort();

  let mut missing = false;
  let mut added = false;
  let mut i = 0;
  let mut j = 0;
  while i < src.len() || j < hyp.len() {
    match (src.get(i), hyp.get(j)) {
      (Some(s), Some(h)) if s == h => {
        i += 1;
        j += 1;
      }
      (Some(s), Some(h)) if s < h => {
        missing = true;
        i += 1;
      }
      (Some(_), Some(_)) => {
        added = true;
        j += 1;
      }
      (Some(_), None) => {
        missing = true;
        i += 1;
      }
      (None, Some(_)) => {
        added = true;
        j += 1;
      }
      (None, None) => break,
    }
  }

  match (missing, added) {
    (false, false) => NumberDiff::Equal,
    (true, false) => NumberDiff::Missing,
    (false, true) => NumberDiff::Added,
    (true, true) => NumberDiff::Both,
  }
}

fn normalize_for_copy(text: &str) -> String {
  text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn alpha_count(text: &str) -> usize {
  text.chars().filter(|c| c.is_alphabetic()).count()
}

fn direction_implies_change(direction: &str) -> bool {
  let mut parts = direction.split(['-', '_', '>', '→']);
  let src = parts.next().unwrap_or_default().trim().to_ascii_lowercase();
  let tgt = parts.next_back().unwrap_or_default().trim().to_ascii_lowercase();
  !src.is_empty() && !tgt.is_empty() && src != tgt
}

fn is_untranslated_copy(direction: &str, source: &str, hypothesis: &str) -> bool {
  let src = normalize_for_copy(source);
  let hyp = normalize_for_copy(hypothesis);
  if src.is_empty() || hyp.is_empty() {
    return false;
  }
  if src != hyp {
    return false;
  }
  if alpha_count(&src) < 3 {
    return false;
  }
  if !direction_implies_change(direction) {
    return false;
  }
  // Only flag when source and hypothesis share non-empty identical alphabetic content.
  let src_alpha: String = src.chars().filter(|c| c.is_alphabetic()).collect();
  let hyp_alpha: String = hyp.chars().filter(|c| c.is_alphabetic()).collect();
  !src_alpha.is_empty() && src_alpha == hyp_alpha
}

fn normalized_words(text: &str) -> Vec<String> {
  text
    .split_whitespace()
    .map(|w| {
      w.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'' || *c == '’')
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
    })
    .filter(|w| !w.is_empty())
    .collect()
}

fn has_repeated_span(hypothesis: &str) -> bool {
  let words = normalized_words(hypothesis);
  if words.len() < 6 {
    return false;
  }
  let max_n = (words.len() / 3).min(8);
  for n in 2..=max_n {
    let mut i = 0;
    while i + n * 3 <= words.len() {
      let span = &words[i..i + n];
      if &words[i + n..i + 2 * n] == span && &words[i + 2 * n..i + 3 * n] == span {
        return true;
      }
      i += 1;
    }
  }
  false
}

fn has_negation(source: &str) -> bool {
  const WORD_TOKENS: &[&str] = &[
    "not",
    "never",
    "no",
    "don't",
    "dont",
    "didn't",
    "didnt",
    "can't",
    "cant",
    "won't",
    "wont",
    "isn't",
    "isnt",
    "aren't",
    "arent",
    "doesn't",
    "doesnt",
    "without",
    "не",
    "нет",
    "никогда",
    "nunca",
    "jamais",
    "nicht",
    "kein",
    "keine",
  ];
  const SUBSTR_TOKENS: &[&str] = &["ない", "ません", "没", "沒有", "没有"];
  let words = normalized_words(source);
  if WORD_TOKENS.iter().any(|t| words.iter().any(|w| w == t)) {
    return true;
  }
  let lower = source.to_lowercase();
  SUBSTR_TOKENS.iter().any(|t| lower.contains(t))
}

/// Lightweight multilingual negation mismatch heuristic.
///
/// This is a review flag, not ground truth: it only checks presence/absence of explicit negation
/// markers and may miss morphology or produce false positives on ambiguous tokens like "no".
fn has_negation_mismatch(source: &str, hypothesis: &str) -> bool {
  let src = has_negation(source);
  let hyp = has_negation(hypothesis);
  src != hyp
}

/// A paired bootstrap confidence interval over work-grouped score differences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapCi {
  /// Mean of the observed per-work differences.
  pub mean: f64,
  /// 2.5th percentile of bootstrap resample means.
  pub low_95: f64,
  /// 97.5th percentile of bootstrap resample means.
  pub high_95: f64,
  /// Number of work groups in the input.
  pub n_works: usize,
}

/// Computes a fixed-seed paired work-group bootstrap CI for per-work score differences.
///
/// `work_diffs` contains one paired difference per work/group (for example candidate minus
/// baseline). Resampling is done over works with replacement using a deterministic SplitMix64
/// generator, so the result is reproducible for the same inputs.
pub fn bootstrap_paired_diff(work_diffs: &[f64], samples: usize, seed: u64) -> BootstrapCi {
  let n_works = work_diffs.len();
  if n_works == 0 || samples == 0 {
    return BootstrapCi { mean: f64::NAN, low_95: f64::NAN, high_95: f64::NAN, n_works };
  }

  let mean = work_diffs.iter().sum::<f64>() / n_works as f64;
  let mut rng = SplitMix64::new(seed);
  let mut means = Vec::with_capacity(samples);

  for _ in 0..samples {
    let mut sum = 0.0f64;
    for _ in 0..n_works {
      let idx = (rng.next_u64() as usize) % n_works;
      sum += work_diffs[idx];
    }
    means.push(sum / n_works as f64);
  }

  means.sort_by(|a, b| a.total_cmp(b));
  let low_95 = percentile_sorted(&means, 0.025);
  let high_95 = percentile_sorted(&means, 0.975);
  BootstrapCi { mean, low_95, high_95, n_works }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
  if sorted.is_empty() {
    return f64::NAN;
  }
  if sorted.len() == 1 {
    return sorted[0];
  }
  let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
  let lo = pos.floor() as usize;
  let hi = pos.ceil() as usize;
  if lo == hi {
    sorted[lo]
  } else {
    let t = pos - lo as f64;
    sorted[lo] * (1.0 - t) + sorted[hi] * t
  }
}

/// Small deterministic RNG for bootstrap resampling (SplitMix64).
#[derive(Debug, Clone)]
struct SplitMix64 {
  state: u64,
}

impl SplitMix64 {
  fn new(seed: u64) -> Self {
    Self { state: seed }
  }

  fn next_u64(&mut self) -> u64 {
    self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = self.state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn tags(source: &str, hypothesis: &str) -> Vec<ErrorTag> {
    tag_translation("id1", "en-ru", "work1", source, hypothesis).tags
  }

  #[test]
  fn empty_output_positive_and_negative() {
    assert_eq!(tags("Hello there", "   "), vec![ErrorTag::EmptyOutput]);
    assert!(tags("Hello there", "Привет").is_empty());
    assert!(tags("", "").is_empty());
  }

  #[test]
  fn prompt_leakage_detects_markers() {
    assert!(tags("Hello", "【Constraints】 keep names").contains(&ErrorTag::PromptLeakage));
    assert!(tags("Hello", "answer <|im_end|>").contains(&ErrorTag::PromptLeakage));
    assert!(tags("Hello", "<think>plan</think> hi").contains(&ErrorTag::PromptLeakage));
    assert!(
      tags("Hello", "Translate the following segment into ru: hi")
        .contains(&ErrorTag::PromptLeakage)
    );
    assert!(!tags("Hello", "Normal answer").contains(&ErrorTag::PromptLeakage));
  }

  #[test]
  fn number_dropped_and_added() {
    let row = tag_translation("n1", "en-ru", "w", "Call me at 12:30 on 5th", "Позвони мне в 12:30");
    assert!(row.tags.contains(&ErrorTag::DroppedNumber));
    assert!(!row.tags.contains(&ErrorTag::AddedNumber));

    let row = tag_translation("n2", "en-ru", "w", "Call me tomorrow", "Позвони мне в 5");
    assert!(row.tags.contains(&ErrorTag::AddedNumber));
    assert!(!row.tags.contains(&ErrorTag::DroppedNumber));

    let row = tag_translation("n3", "en-ru", "w", "Room 5 at 12:30", "Комната 6 в 12:45");
    assert!(row.tags.contains(&ErrorTag::DroppedNumber));
    assert!(row.tags.contains(&ErrorTag::AddedNumber));

    let row = tag_translation("n4", "en-ru", "w", "It costs 3.14", "Это стоит 3.14");
    assert!(!row.tags.contains(&ErrorTag::DroppedNumber));
    assert!(!row.tags.contains(&ErrorTag::AddedNumber));
  }

  #[test]
  fn untranslated_copy_requires_direction_change() {
    let row = tag_translation("u1", "en-ru", "w", "Hello world", "Hello world");
    assert!(row.tags.contains(&ErrorTag::UntranslatedCopy));

    let row = tag_translation("u2", "en-en", "w", "Hello world", "Hello world");
    assert!(!row.tags.contains(&ErrorTag::UntranslatedCopy));

    let row = tag_translation("u3", "en-ru", "w", "Hello world", "Привет мир");
    assert!(!row.tags.contains(&ErrorTag::UntranslatedCopy));

    let row = tag_translation("u4", "en-ru", "w", "42", "42");
    assert!(!row.tags.contains(&ErrorTag::UntranslatedCopy));

    let row = tag_translation("u5", "en→ru", "w", "Hello world", "Hello world");
    assert!(row.tags.contains(&ErrorTag::UntranslatedCopy));

    let row = tag_translation("u6", "en→en", "w", "Hello world", "Hello world");
    assert!(!row.tags.contains(&ErrorTag::UntranslatedCopy));
  }

  #[test]
  fn repeated_span_detects_degeneration() {
    let row =
      tag_translation("r1", "en-ru", "w", "I am fine", "я в порядке я в порядке я в порядке");
    assert!(row.tags.contains(&ErrorTag::RepeatedSpan));

    let row = tag_translation("r2", "en-ru", "w", "I am fine", "я в порядке спасибо");
    assert!(!row.tags.contains(&ErrorTag::RepeatedSpan));
  }

  #[test]
  fn negation_mismatch_is_heuristic_flag() {
    let row = tag_translation("g1", "en-ru", "w", "I do not know", "Я знаю");
    assert!(row.tags.contains(&ErrorTag::NegationMismatch));

    let row = tag_translation("g2", "en-ru", "w", "I know", "Я не знаю");
    assert!(row.tags.contains(&ErrorTag::NegationMismatch));

    let row = tag_translation("g3", "en-ru", "w", "I do not know", "Я не знаю");
    assert!(!row.tags.contains(&ErrorTag::NegationMismatch));

    let row = tag_translation("g4", "en-ru", "w", "I know", "Я знаю");
    assert!(!row.tags.contains(&ErrorTag::NegationMismatch));

    let row = tag_translation(
      "g5",
      "en-ru",
      "w",
      "Next week snow on Monday",
      "Следующая неделя, снег в понедельник",
    );
    assert!(!row.tags.contains(&ErrorTag::NegationMismatch));
  }

  #[test]
  fn tagged_row_is_redacted() {
    let secret_src = "TOP SECRET SOURCE LINE";
    let secret_hyp = "TOP SECRET TARGET LINE";
    let row = tag_translation("row-7", "en-ru", "work-9", secret_src, secret_hyp);
    assert_eq!(row.id, "row-7");
    assert_eq!(row.direction, "en-ru");
    assert_eq!(row.work_id, "work-9");

    let dbg = format!("{row:?}");
    assert!(!dbg.contains(secret_src));
    assert!(!dbg.contains(secret_hyp));
    assert!(!dbg.contains("SECRET"));
  }

  #[test]
  fn bootstrap_is_deterministic_and_grouped() {
    let diffs = vec![0.1, -0.2, 0.05, 0.0, 0.3, -0.1];
    let a = bootstrap_paired_diff(&diffs, 2000, 42);
    let b = bootstrap_paired_diff(&diffs, 2000, 42);
    let c = bootstrap_paired_diff(&diffs, 200, 42);
    let d = bootstrap_paired_diff(&diffs, 200, 99);

    assert_eq!(a, b);
    assert_ne!((c.low_95, c.high_95), (d.low_95, d.high_95)); // different seed moves resamples
    assert_eq!(a.n_works, 6);
    assert!((a.mean - 0.025).abs() < 1e-12);
    assert!(a.low_95 <= a.mean);
    assert!(a.mean <= a.high_95);
  }

  #[test]
  fn bootstrap_handles_empty_input() {
    let ci = bootstrap_paired_diff(&[], 1000, 1);
    assert!(ci.mean.is_nan());
    assert!(ci.low_95.is_nan());
    assert!(ci.high_95.is_nan());
    assert_eq!(ci.n_works, 0);
  }

  #[test]
  fn splitmix64_is_stable() {
    let mut rng = SplitMix64::new(123);
    let a = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
    let mut rng2 = SplitMix64::new(123);
    let b = [rng2.next_u64(), rng2.next_u64(), rng2.next_u64()];
    assert_eq!(a, b);
    assert_ne!(a[0], a[1]);
  }

  #[test]
  fn prompt_leakage_catches_speaker_tags_and_meta_notes() {
    let spk = tag_translation("1", "ru->en", "w", "Привет.", "[S52] Hello.\n[S53] Hi.");
    assert!(spk.tags.contains(&ErrorTag::PromptLeakage));

    let kept = tag_translation("2", "ru->en", "w", "[S01] Привет.", "[S01] Hello.");
    assert!(!kept.tags.contains(&ErrorTag::PromptLeakage));

    let note = tag_translation(
      "3",
      "ru->en",
      "w",
      "Здесь.",
      "Here\n\n[Note: The source text is translated as Here.]",
    );
    assert!(note.tags.contains(&ErrorTag::PromptLeakage));
  }
}
