// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! CLI subtitle translation helpers and pure-Rust corpus chrF evaluator.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use wavo::{Transcript, TranslateOptions, Translator, Utterance};

use crate::lid;
use crate::subtitles::{self, Cue};

const CONTEXT_LINES: usize = 3;
const CHRF_MAX_ORDER: usize = 6;
const CHRF_BETA: f64 = 2.0;

/// Result of translating a transcript per utterance or cue while preserving timings.
pub struct Translated {
  pub text: String,
  pub utterances: Vec<Utterance>,
  pub cues: Vec<Cue>,
}

/// Parses glossary entries from `SRC=DST`, `SRC->DST`, or `SRC→DST` pairs (comma-separated, or
/// `@FILE` with one entry per line).
pub fn parse_glossary(raw: &str, out: &mut Vec<(String, String)>) -> Result<()> {
  let content = match raw.strip_prefix('@') {
    Some(path) => std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?,
    None => raw.replace(',', "\n"),
  };
  for line in content.trim_start_matches('\u{feff}').lines() {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
      continue;
    }
    let pair =
      line.split_once('→').or_else(|| line.split_once("->")).or_else(|| line.split_once('='));
    let Some((src, dst)) = pair else {
      bail!("glossary entry {line:?} must use SRC=DST, SRC->DST, or SRC→DST");
    };
    let (src, dst) = (src.trim(), dst.trim());
    ensure!(!src.is_empty() && !dst.is_empty(), "glossary entry {line:?} has an empty term");
    if let Some(existing) = out.iter_mut().find(|(k, _)| k == src) {
      existing.1 = dst.to_string();
    } else {
      out.push((src.to_string(), dst.to_string()));
    }
  }
  Ok(())
}

/// Translates only non-target utterances or cues in `transcript`, preserving speaker IDs, start/end
/// timestamps, acoustic events (kept on `transcript.events`), and untimed fallback entries without
/// inventing translated word timestamps.
pub fn transcript(
  transcript: &Transcript,
  input_cues: &[Cue],
  translator: &Translator,
  target: &str,
  source_hint: Option<&str>,
  glossary: &[(String, String)],
) -> Result<Translated> {
  if !transcript.utterances.is_empty() {
    let mut out_utts = Vec::with_capacity(transcript.utterances.len());
    let mut history: Vec<String> = Vec::new();
    for u in &transcript.utterances {
      let mut copy = u.clone();
      if let Some(detected) = lid::should_translate(&u.text, target) {
        let mut opts = TranslateOptions::new(target).glossary(glossary.to_vec());
        let src = match (detected, source_hint.filter(|s| !s.eq_ignore_ascii_case(target))) {
          ("und", Some(s)) => Some(s),
          ("und", None) => None,
          (d, _) => Some(d),
        };
        if let Some(s) = src {
          opts = opts.source(s);
        }
        if !history.is_empty() {
          let start = history.len().saturating_sub(CONTEXT_LINES);
          opts = opts.context(history[start..].join("\n"));
        }
        copy.text = translator.translate_with(&u.text, &opts)?;
      }
      if !copy.text.trim().is_empty() {
        history.push(match copy.speaker {
          Some(s) => format!("[S{:02}] {}", s + 1, copy.text.trim()),
          None => copy.text.trim().to_string(),
        });
      }
      out_utts.push(copy);
    }
    let text = out_utts
      .iter()
      .map(|u| u.text.trim())
      .filter(|s| !s.is_empty())
      .collect::<Vec<_>>()
      .join(" ");
    let cues = subtitles::utterance_cues(&out_utts);
    return Ok(Translated { text, utterances: out_utts, cues });
  }

  let mut out_cues = Vec::with_capacity(input_cues.len());
  let mut history: Vec<String> = Vec::new();
  for c in input_cues {
    let mut text = c.text.clone();
    let mut words = c.words.clone();
    if let Some(detected) = lid::should_translate(&c.text, target) {
      let mut opts = TranslateOptions::new(target).glossary(glossary.to_vec());
      let src = match (detected, source_hint.filter(|s| !s.eq_ignore_ascii_case(target))) {
        ("und", Some(s)) => Some(s),
        ("und", None) => None,
        (d, _) => Some(d),
      };
      if let Some(s) = src {
        opts = opts.source(s);
      }
      if !history.is_empty() {
        let start = history.len().saturating_sub(CONTEXT_LINES);
        opts = opts.context(history[start..].join("\n"));
      }
      text = translator.translate_with(&c.text, &opts)?;
      // Never invent word timestamps for translated text.
      words.clear();
    }
    if !text.trim().is_empty() {
      history.push(text.trim().to_string());
    }
    out_cues.push(Cue { start: c.start, end: c.end, text, tokens: c.tokens.clone(), words });
  }
  let text =
    out_cues.iter().map(|c| c.text.trim()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
  Ok(Translated { text, utterances: Vec::new(), cues: out_cues })
}

/// Corpus chrF score over the RU↔EN smoke fixture (orders 1..=6, whitespace excluded, β = 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChrfScore {
  pub ru_en: f64,
  pub en_ru: f64,
  pub combined: f64,
}

/// Validates a tab-separated `id\tru\ten` fixture and returns the row count.
pub fn check_fixture(path: &Path) -> Result<usize> {
  let rows = read_tsv(path)?;
  for (id, (ru, en)) in &rows {
    ensure!(
      !ru.trim().is_empty() && !en.trim().is_empty(),
      "fixture row {id:?}: Russian and English text must be non-empty"
    );
  }
  Ok(rows.len())
}

/// Computes corpus chrF for `predictions_path` against `fixture_path`.
pub fn score_chrf(fixture_path: &Path, predictions_path: &Path) -> Result<ChrfScore> {
  let fixture = read_tsv(fixture_path)?;
  let predictions = read_tsv(predictions_path)?;
  let mut missing: Vec<&str> =
    fixture.keys().filter(|k| !predictions.contains_key(*k)).map(String::as_str).collect();
  let mut unexpected: Vec<&str> =
    predictions.keys().filter(|k| !fixture.contains_key(*k)).map(String::as_str).collect();
  missing.sort_unstable();
  unexpected.sort_unstable();
  if !missing.is_empty() || !unexpected.is_empty() {
    bail!("prediction IDs differ: missing={missing:?}, unexpected={unexpected:?}");
  }

  let mut ru_en = [0u64; 3];
  let mut en_ru = [0u64; 3];
  for (id, (ru_ref, en_ref)) in &fixture {
    let (ru_pred, en_pred) = &predictions[id];
    ensure!(!en_pred.trim().is_empty(), "prediction {id:?} has an empty ru→en value");
    ensure!(!ru_pred.trim().is_empty(), "prediction {id:?} has an empty en→ru value");
    add_counts(&mut ru_en, &normalize_chrf(en_ref), &normalize_chrf(en_pred));
    add_counts(&mut en_ru, &normalize_chrf(ru_ref), &normalize_chrf(ru_pred));
  }
  let combined = [ru_en[0] + en_ru[0], ru_en[1] + en_ru[1], ru_en[2] + en_ru[2]];
  Ok(ChrfScore {
    ru_en: chrf_from_counts(ru_en),
    en_ru: chrf_from_counts(en_ru),
    combined: chrf_from_counts(combined),
  })
}

fn read_tsv(path: &Path) -> Result<HashMap<String, (String, String)>> {
  let text =
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
  let mut lines = text.lines();
  let header = lines.next().context("empty TSV file")?;
  ensure!(header.trim_end_matches('\r') == "id\tru\ten", "expected columns id, ru, en");
  let mut rows = HashMap::new();
  for (idx, line) in lines.enumerate() {
    let line = line.trim_end_matches('\r');
    if line.is_empty() {
      continue;
    }
    let cols: Vec<&str> = line.split('\t').collect();
    if cols.len() != 3 {
      bail!("line {}: expected three tab-separated fields", idx + 2);
    }
    let id = cols[0];
    ensure!(!id.is_empty(), "line {}: missing id", idx + 2);
    ensure!(!rows.contains_key(id), "line {}: duplicate id {id:?}", idx + 2);
    rows.insert(id.to_string(), (cols[1].to_string(), cols[2].to_string()));
  }
  ensure!(!rows.is_empty(), "fixture has no examples");
  Ok(rows)
}

/// Folds common decomposed Cyrillic and Latin combining pairs into NFC without external crates,
/// lowercases, and strips all Unicode whitespace.
fn normalize_chrf(text: &str) -> Vec<char> {
  let src: Vec<char> = text.chars().collect();
  let mut out = Vec::with_capacity(src.len());
  let mut i = 0;
  while i < src.len() {
    let c = src[i];
    let composed = src.get(i + 1).and_then(|&n| compose_pair(c, n));
    let ch = if let Some(comp) = composed {
      i += 2;
      comp
    } else {
      i += 1;
      c
    };
    for lc in ch.to_lowercase() {
      if !lc.is_whitespace() {
        out.push(lc);
      }
    }
  }
  out
}

fn compose_pair(base: char, mark: char) -> Option<char> {
  Some(match (base, mark) {
    ('и', '\u{0306}') => 'й',
    ('И', '\u{0306}') => 'Й',
    ('е', '\u{0308}') => 'ё',
    ('Е', '\u{0308}') => 'Ё',
    ('a', '\u{0301}') => 'á',
    ('A', '\u{0301}') => 'Á',
    ('e', '\u{0301}') => 'é',
    ('E', '\u{0301}') => 'É',
    ('i', '\u{0301}') => 'í',
    ('I', '\u{0301}') => 'Í',
    ('o', '\u{0301}') => 'ó',
    ('O', '\u{0301}') => 'Ó',
    ('u', '\u{0301}') => 'ú',
    ('U', '\u{0301}') => 'Ú',
    ('n', '\u{0303}') => 'ñ',
    ('N', '\u{0303}') => 'Ñ',
    ('a', '\u{0308}') => 'ä',
    ('A', '\u{0308}') => 'Ä',
    ('o', '\u{0308}') => 'ö',
    ('O', '\u{0308}') => 'Ö',
    ('u', '\u{0308}') => 'ü',
    ('U', '\u{0308}') => 'Ü',
    ('c', '\u{0327}') => 'ç',
    ('C', '\u{0327}') => 'Ç',
    _ => return None,
  })
}

fn add_counts(total: &mut [u64; 3], reference: &[char], prediction: &[char]) {
  for order in 1..=CHRF_MAX_ORDER {
    let mut ref_counts: HashMap<&[char], u64> = HashMap::new();
    let mut pred_counts: HashMap<&[char], u64> = HashMap::new();
    if reference.len() >= order {
      for w in reference.windows(order) {
        *ref_counts.entry(w).or_default() += 1;
      }
      total[2] += (reference.len() - order + 1) as u64;
    }
    if prediction.len() >= order {
      for w in prediction.windows(order) {
        *pred_counts.entry(w).or_default() += 1;
      }
      total[1] += (prediction.len() - order + 1) as u64;
    }
    for (gram, p_count) in pred_counts {
      if let Some(&r_count) = ref_counts.get(gram) {
        total[0] += p_count.min(r_count);
      }
    }
  }
}

fn chrf_from_counts(total: [u64; 3]) -> f64 {
  let [matches, pred_ngrams, ref_ngrams] = total;
  let precision = if pred_ngrams > 0 { matches as f64 / pred_ngrams as f64 } else { 0.0 };
  let recall = if ref_ngrams > 0 { matches as f64 / ref_ngrams as f64 } else { 0.0 };
  if precision + recall == 0.0 {
    return 0.0;
  }
  let b2 = CHRF_BETA * CHRF_BETA;
  100.0 * (1.0 + b2) * precision * recall / (b2 * precision + recall)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn glossary_parses_pairs_and_files() {
    let mut terms = Vec::new();
    parse_glossary("Резидентура=Rezidentura, Сокол->Falcon, КГБ→KGB", &mut terms).unwrap();
    assert_eq!(
      terms,
      vec![
        ("Резидентура".into(), "Rezidentura".into()),
        ("Сокол".into(), "Falcon".into()),
        ("КГБ".into(), "KGB".into()),
      ]
    );
    let path = std::env::temp_dir().join(format!("wavo-glossary-{}.txt", std::process::id()));
    std::fs::write(&path, "# comment\nСокол=Hawk\n\nБерлин→Berlin\n").unwrap();
    parse_glossary(&format!("@{}", path.display()), &mut terms).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(terms[1], ("Сокол".into(), "Hawk".into()));
    assert_eq!(terms[3], ("Берлин".into(), "Berlin".into()));
    assert!(parse_glossary("badentry", &mut terms).is_err());
  }

  #[test]
  fn chrf_self_score_and_known_values() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/translation/eval-v1.tsv");
    assert_eq!(check_fixture(&fixture).unwrap(), 12);
    let self_score = score_chrf(&fixture, &fixture).unwrap();
    assert!((self_score.ru_en - 100.0).abs() < 1e-9);
    assert!((self_score.en_ru - 100.0).abs() < 1e-9);
    assert!((self_score.combined - 100.0).abs() < 1e-9);

    // Decomposed Cyrillic matches composed Cyrillic exactly.
    assert_eq!(normalize_chrf("и\u{0306} е\u{0308}"), vec!['й', 'ё']);
  }
}
