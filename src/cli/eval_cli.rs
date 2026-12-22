// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Extended MT scores and subtitle readability for TSV pairs and SRT/VTT cues.

#![allow(dead_code)] // The CLI wires these helpers in as commands are added.

use crate::metrics::{self, ChrfConfig, CueTiming, ReadabilityReport};

/// Corpus MT scores plus the readability of the hypothesis side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalReport {
  /// Corpus chrF over character n-grams.
  pub chrf: f64,
  /// Corpus chrF++: character n-grams plus word orders 1 and 2.
  pub chrf_pp: f64,
  /// Mean of each pair's chrF, rather than chrF over the pooled pairs.
  pub macro_chrf: f64,
  /// Corpus BLEU.
  pub bleu: f64,
  /// The BLEU orders the score averages over.
  pub bleu_orders: usize,
  /// Readability of the hypotheses as untimed cues against their references.
  pub readability: ReadabilityReport,
}

/// Scores `(reference, hypothesis)` pairs, with case-insensitive BLEU n-grams.
///
/// `smooth_bleu` floors zero-match BLEU orders instead of stopping at them. The readability
/// report measures the hypotheses against their references without timings; use
/// [`readability_from_srt`] when the hypothesis side has cue times.
pub fn evaluate_pairs(pairs: &[(&str, &str)], smooth_bleu: bool) -> EvalReport {
  let cfg = ChrfConfig::default();
  let (bleu, bleu_orders) = metrics::corpus_bleu(pairs, false, smooth_bleu);
  let sources: Vec<&str> = pairs.iter().map(|&(reference, _)| reference).collect();
  let cues: Vec<CueTiming<'_>> = pairs
    .iter()
    .map(|&(_, hypothesis)| CueTiming { text: hypothesis, start_ms: None, end_ms: None })
    .collect();
  EvalReport {
    chrf: metrics::corpus_chrf(pairs, cfg),
    chrf_pp: metrics::corpus_chrf(pairs, metrics::chr_fpp()),
    macro_chrf: metrics::macro_chrf(pairs, cfg),
    bleu,
    bleu_orders,
    readability: metrics::readability(&sources, &cues),
  }
}

/// A compact, deterministic, plain-text summary of `r`, one metric per line.
///
/// It has no ANSI styling, so it is safe for stdout, logs and diffs.
pub fn format_report(label: &str, r: &EvalReport) -> String {
  let readability = &r.readability;
  format!(
    concat!(
      "{label}\n",
      "chrF: {chrf:.2}\n",
      "chrF++: {chrf_pp:.2}\n",
      "macro chrF: {macro_chrf:.2}\n",
      "BLEU: {bleu:.2} ({bleu_orders} orders)\n",
      "cues: {total_cues}\n",
      "missing timing: {missing_timing}\n",
      "length ratio: {length_ratio:.2}\n",
      "cps p50: {cps_p50:.2}\n",
      "cps p95: {cps_p95:.2}\n",
      "over 17 cps: {over_17_cps:.2}\n",
      "over 20 cps: {over_20_cps:.2}\n",
      "over 42 cols: {over_42_cols:.2}\n",
      "over 2 lines: {over_2_lines:.2}",
    ),
    label = label,
    chrf = r.chrf,
    chrf_pp = r.chrf_pp,
    macro_chrf = r.macro_chrf,
    bleu = r.bleu,
    bleu_orders = r.bleu_orders,
    total_cues = readability.total_cues,
    missing_timing = readability.missing_timing,
    length_ratio = readability.length_ratio,
    cps_p50 = readability.cps_p50,
    cps_p95 = readability.cps_p95,
    over_17_cps = readability.over_17_cps,
    over_20_cps = readability.over_20_cps,
    over_42_cols = readability.over_42_cols,
    over_2_lines = readability.over_2_lines,
  )
}

/// `(start_ms, end_ms, text)` for each SRT cue, with text lines joined by `\n`.
///
/// Blocks without both timestamps or without text are skipped. The millisecond separator may be
/// `,` or `.` and the hours field may be omitted, so WebVTT cue blocks parse too; a block's timing
/// line is its first line containing `-->`, after any numeric or named cue ID.
pub fn parse_srt_timings(srt: &str) -> Vec<(u32, u32, String)> {
  let mut cues = Vec::new();
  let mut block: Vec<&str> = Vec::new();
  for line in srt.lines().chain(std::iter::once("")) {
    if line.trim().is_empty() {
      if let Some(cue) = parse_block(&block) {
        cues.push(cue);
      }
      block.clear();
    } else {
      block.push(line.trim_end().trim_start_matches('\u{feff}'));
    }
  }
  cues
}

/// One cue block as `(start_ms, end_ms, text)`, if it has a timing line and text.
fn parse_block(block: &[&str]) -> Option<(u32, u32, String)> {
  let timing = block.iter().position(|line| line.contains("-->"))?;
  let (start, end) = block[timing].split_once("-->")?;
  let start = parse_timestamp(start.split_whitespace().last()?)?;
  let end = parse_timestamp(end.split_whitespace().next()?)?;
  let text = block[timing + 1..].join("\n");
  let text = text.trim_end();
  if text.is_empty() {
    return None;
  }
  Some((start, end, text.to_string()))
}

/// `HH:MM:SS,mmm`, `HH:MM:SS.mmm` or `MM:SS.mmm` as milliseconds.
fn parse_timestamp(stamp: &str) -> Option<u32> {
  let parts: Vec<&str> = stamp.trim().split(':').collect();
  let (last, rest) = parts.split_last()?;
  let (seconds, millis) = last.split_once([',', '.'])?;
  if millis.len() != 3 {
    return None;
  }
  let seconds: u64 = seconds.parse().ok()?;
  let millis: u64 = millis.parse().ok()?;
  let (hours, minutes) = match rest {
    [hours, minutes] => (hours.parse::<u64>().ok()?, minutes.parse::<u64>().ok()?),
    [minutes] => (0u64, minutes.parse::<u64>().ok()?),
    _ => return None,
  };
  let total = hours
    .checked_mul(60)?
    .checked_add(minutes)?
    .checked_mul(60)?
    .checked_add(seconds)?
    .checked_mul(1000)?
    .checked_add(millis)?;
  u32::try_from(total).ok()
}

/// Readability of `srt` cues against `sources`, each cue timed by its parsed span.
pub fn readability_from_srt(sources: &[&str], srt: &str) -> ReadabilityReport {
  let parsed = parse_srt_timings(srt);
  let cues: Vec<CueTiming<'_>> = parsed
    .iter()
    .map(|(start, end, text)| CueTiming {
      text: text.as_str(),
      start_ms: Some(*start),
      end_ms: Some(*end),
    })
    .collect();
  metrics::readability(sources, &cues)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-9, "{actual} != {expected}");
  }

  /// Four cues: short, fast and long, three lines, and one wide but slow cue.
  fn sample_srt() -> String {
    format!(
      concat!(
        "1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n",
        "2\n00:00:03,500 --> 00:00:05,000\n",
        "This line is deliberately much longer than it should be\n\n",
        "3\n00:00:06,000 --> 00:00:08,000\nLine one\nLine two\nLine three\n\n",
        "4\n00:00:09,000 --> 00:00:14,000\n{}\n",
      ),
      "a".repeat(43)
    )
  }

  #[test]
  fn identical_pairs_score_one_hundred() {
    let pairs = [("alpha beta gamma delta", "alpha beta gamma delta")];
    let report = evaluate_pairs(&pairs, false);
    close(report.chrf, 100.0);
    close(report.chrf_pp, 100.0);
    close(report.macro_chrf, 100.0);
    close(report.bleu, 100.0);
    assert_eq!(report.bleu_orders, 4);
    assert_eq!(report.readability.total_cues, 1);
    assert_eq!(report.readability.missing_timing, 1);
  }

  #[test]
  fn bleu_smoothing_keeps_zero_match_orders() {
    let pairs = [("alpha beta gamma delta", "w x y z")];
    assert_eq!(evaluate_pairs(&pairs, false).bleu_orders, 0);
    let smoothed = evaluate_pairs(&pairs, true);
    assert_eq!(smoothed.bleu_orders, 4);
    assert!(smoothed.bleu > 0.0 && smoothed.bleu < 100.0);
  }

  #[test]
  fn format_report_is_plain_and_deterministic() {
    let report = evaluate_pairs(&[("alpha beta gamma delta", "alpha beta gamma delta")], false);
    let text = format_report("sample", &report);
    assert_eq!(text, format_report("sample", &report));
    assert!(text.starts_with("sample\n"));
    assert!(text.contains("chrF: 100.00\n"));
    assert!(text.contains("chrF++: 100.00\n"));
    assert!(text.contains("BLEU: 100.00 (4 orders)\n"));
    assert!(text.contains("cues: 1\n"));
    assert!(text.contains("missing timing: 1\n"));
    assert!(text.contains("over 42 cols: 0.00\n"));
    assert!(!text.contains('\u{1b}'));
    assert_eq!(text.lines().count(), 14);
  }

  #[test]
  fn parse_srt_timings_reads_blocks() {
    let cues = parse_srt_timings(&sample_srt());
    assert_eq!(cues.len(), 4);
    assert_eq!(cues[0], (1000, 3000, "Hello world".to_string()));
    assert_eq!(cues[1].0, 3500);
    assert_eq!(cues[1].1, 5000);
    assert_eq!(cues[2], (6000, 8000, "Line one\nLine two\nLine three".to_string()));
    assert_eq!((cues[3].0, cues[3].1, cues[3].2.len()), (9000, 14000, 43));
  }

  #[test]
  fn parse_srt_timings_accepts_crlf_and_vtt() {
    let text = "WEBVTT\r\n\r\n\
                cue-1\r\n00:01.500 --> 00:02.750 align:start\r\nHi there\r\n\r\n\
                00:01:00,000 --> 00:01:02,000\r\nSecond\r\n\r\n\
                00:02:00,000 --> 00:02:01,000\r\n";
    let expected = [(1500, 2750, "Hi there".to_string()), (60000, 62000, "Second".to_string())];
    assert_eq!(parse_srt_timings(text), expected);
  }

  #[test]
  fn readability_from_srt_measures_timed_cues() {
    let report = readability_from_srt(&[], &sample_srt());
    assert_eq!(report.total_cues, 4);
    assert_eq!(report.missing_timing, 0);
    close(report.cps_p50, 10.8);
    close(report.over_17_cps, 0.25);
    close(report.over_42_cols, 0.5);
    close(report.over_2_lines, 0.25);
  }
}
