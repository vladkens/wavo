// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! CLI subtitle translation helpers and pure-Rust corpus chrF evaluator.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use wavo::{Transcript, TranslateOptions, Translator, Utterance};

use crate::lid;
use crate::review_tags::{ErrorTag, tag_translation};
use crate::subtitles::{self, Cue};

const MAX_HISTORY: usize = 4;
const MAX_CONTEXT_CHARS: usize = 600;
const SCENE_GAP_MS: u32 = 10_000;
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

/// The primary subtag of `code`, lowercase (`en-US` -> `en`).
fn normalize_code(code: &str) -> String {
  code.split(['-', '_']).next().unwrap_or(code).to_ascii_lowercase()
}

/// The script `code` is normally written in, as `lid::script_hint` names scripts.
fn target_script(code: &str) -> &'static str {
  match code {
    "ja" => "ja",
    "zh" | "yue" => "zh",
    "ko" => "ko",
    "he" => "he",
    "th" => "th",
    "hi" => "hi",
    "ru" | "uk" | "be" | "bg" | "mk" | "sr" => "cyr",
    "ar" | "fa" | "ur" => "ar",
    _ => "lat",
  }
}

/// Whether `text` is written in a script `target` is not, so short or ambiguous text still needs
/// translating. Han-only text counts as Japanese when the target is Japanese.
fn script_mismatch(text: &str, target: &str) -> bool {
  let cleaned = lid::strip_markup_and_events(text);
  let target = target_script(target);
  match lid::script_hint(&cleaned) {
    Some("zh") => target != "zh" && target != "ja",
    Some(script) => script != target,
    None => cleaned.chars().any(char::is_alphabetic) && target != "lat",
  }
}

/// The source to translate `text` with, or `None` to keep it: the detected language when it differs
/// from `target`, else nothing for text of `target`'s script, else the hinted source.
#[cfg(test)]
fn decide_source(
  text: &str,
  target: &str,
  prev_speaker_lang: Option<&str>,
  source_hint: Option<&str>,
) -> Option<Option<String>> {
  let res = lid::classify_utterance(text, prev_speaker_lang);
  decide_from_lid(&res, text, target, source_hint)
}

/// `decide_source` for an already classified utterance: `None` keeps the text untouched,
/// `Some(None)` translates without a source hint, and `Some(Some(src))` translates from `src`.
fn decide_from_lid(
  res: &lid::LidResult,
  text: &str,
  target: &str,
  source_hint: Option<&str>,
) -> Option<Option<String>> {
  let target_norm = normalize_code(target);
  let hint = source_hint.map(normalize_code).filter(|s| s != &target_norm);
  if let Some(code) = res.code {
    return (code != target_norm.as_str()).then(|| Some(code.to_string()));
  }
  if res.evidence == "no-letters" {
    return None;
  }
  if !script_mismatch(text, &target_norm) {
    // When `classify_utterance` abstained below 0.5 confidence in the target's script:
    // - An explicit differing `--from` hint (`en -> es`) translates it directly.
    // - Without a hint targeting English, keep the line untouched so low-confidence whatlang noise
    //   (e.g. `cym` at 0.002 or `nob` at 0.05 on short colloquial English) never rewrites real
    //   English dialogue. Other Latin targets still fall back to `lid::should_translate`.
    if res.evidence == "latin-ambiguous" {
      if hint.is_some() {
        return Some(hint);
      }
      if target_norm != "en"
        && let Some(src) = lid::should_translate(&lid::strip_markup_and_events(text), &target_norm)
      {
        return Some(Some(src.to_string()));
      }
    }
    return None;
  }
  Some(hint)
}

/// The last confidently classified language of a speaker, never one guessed from the speaker alone.
fn confident_lang(res: &lid::LidResult) -> Option<&'static str> {
  res.code.filter(|_| !res.unknown && res.evidence != "speaker-context")
}

/// Escapes prompt-injection markers in a context line: full-width brackets around instructions and
/// forged chat-template or reasoning delimiters.
///
/// Full-width template brackets become ASCII (`【` -> `[`, `】` -> `]`), and a template-like angle
/// tag (`<|im_end|>`, `</think>`, `<think`, `<reasoning>`) gets a space after its `<`, so it can
/// neither open nor close a chat-template slot. Ordinary text, including math such as `a < b`, is
/// unchanged.
fn escape_delimiters(text: &str) -> String {
  let mut out = String::with_capacity(text.len());
  for (i, c) in text.char_indices() {
    match c {
      '【' => out.push('['),
      '】' => out.push(']'),
      '<' => {
        out.push('<');
        if is_template_tag(&text[i + 1..]) {
          out.push(' ');
        }
      }
      _ => out.push(c),
    }
  }
  out
}

/// Chat-template tag names that must not survive verbatim inside context text.
const TEMPLATE_TAGS: &[&str] = &[
  "analysis",
  "assistant",
  "channel",
  "function",
  "im_end",
  "im_sep",
  "im_start",
  "message",
  "reasoning",
  "scratchpad",
  "system",
  "think",
  "thinking",
  "tool",
  "tool_call",
  "user",
];

/// Whether the text right after a `<` opens a template-like tag.
fn is_template_tag(rest: &str) -> bool {
  let Some(first) = rest.chars().next() else {
    return false;
  };
  if matches!(first, '|' | '/' | '!') {
    return true;
  }
  if !first.is_ascii_alphabetic() {
    return false;
  }
  let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
  let tag = rest[..end].to_ascii_lowercase();
  TEMPLATE_TAGS.contains(&tag.as_str())
}

/// Finds glossary entries in `text`, longest source first and on word boundaries.
///
/// Matching is case-insensitive, a term must not sit inside a longer word (`cat` does not match
/// `category`), and a longer term claims its span before a shorter overlapping one (`Сокол-2`
/// before `Сокол`, `New York City` before `New York`). Each pair is returned at most once, in text
/// order.
fn match_glossary(text: &str, glossary: &[(String, String)]) -> Vec<(String, String)> {
  if text.is_empty() || glossary.is_empty() {
    return Vec::new();
  }
  let chars: Vec<char> = text.chars().collect();
  let mut order: Vec<usize> =
    (0..glossary.len()).filter(|&i| !glossary[i].0.trim().is_empty()).collect();
  order.sort_by(|&a, &b| {
    glossary[b].0.chars().count().cmp(&glossary[a].0.chars().count()).then_with(|| a.cmp(&b))
  });

  let mut claimed = vec![false; chars.len()];
  let mut hits: Vec<(usize, usize)> = Vec::new();
  for gi in order {
    let term: Vec<char> = glossary[gi].0.chars().collect();
    let width = term.len();
    if width > chars.len() {
      continue;
    }
    let mut pos = 0;
    while pos + width <= chars.len() {
      let start = pos;
      let end = start + width;
      let free = !claimed[start..end].iter().any(|&c| c);
      let same = chars[start..end].iter().zip(&term).all(|(&a, &b)| chars_equal(a, b));
      let left = start == 0 || !is_word(chars[start - 1]);
      let right = end == chars.len() || !is_word(chars[end]);
      if free && same && left && right {
        claimed[start..end].fill(true);
        hits.push((start, gi));
        pos = end;
      } else {
        pos += 1;
      }
    }
  }
  hits.sort_by_key(|&(start, gi)| (start, gi));

  let mut out: Vec<(String, String)> = Vec::with_capacity(hits.len());
  for (_, gi) in hits {
    let pair = glossary[gi].clone();
    if !out.contains(&pair) {
      out.push(pair);
    }
  }
  out
}

/// Compares two characters case-insensitively (`ß` and `SS` stay different).
fn chars_equal(a: char, b: char) -> bool {
  a == b || a.to_lowercase().eq(b.to_lowercase())
}

/// Whether `c` is part of a word for boundary checks.
fn is_word(c: char) -> bool {
  c.is_alphanumeric() || c == '_'
}

/// Records `text` as the next context line, with a speaker prefix and injection markers escaped.
fn push_history(history: &mut Vec<String>, speaker: Option<u32>, text: &str) {
  let text = text.trim();
  if text.is_empty() {
    return;
  }
  let line = match speaker {
    Some(s) => format!("[S{:02}] {text}", s + 1),
    None => text.to_string(),
  };
  history.push(escape_delimiters(&line));
}

/// The last `MAX_HISTORY` lines, oldest dropped until the block fits `MAX_CONTEXT_CHARS`.
fn context_block(history: &[String]) -> Option<String> {
  let max_history = MAX_HISTORY.clamp(2, 5);
  let mut chosen: Vec<&str> = Vec::new();
  let mut total = 0;
  for line in history.iter().rev().take(max_history).map(String::as_str) {
    let len = line.chars().count();
    if !chosen.is_empty() && total + len + 1 > MAX_CONTEXT_CHARS {
      break;
    }
    total += len + 1;
    chosen.push(line);
  }
  chosen.reverse();
  let block = chosen.join("\n");
  if block.chars().count() <= MAX_CONTEXT_CHARS {
    return (!block.is_empty()).then_some(block);
  }
  Some(block.chars().take(MAX_CONTEXT_CHARS).collect())
}

/// Builds translation options with matched glossary entries, optional source language, and
/// bounded prior context.
fn build_options(
  text: &str,
  target: &str,
  source: Option<String>,
  glossary: &[(String, String)],
  history: &[String],
) -> TranslateOptions {
  let matched = match_glossary(text, glossary);
  let mut opts = TranslateOptions::new(target).glossary(matched);
  if let Some(source) = source {
    opts = opts.source(source.as_str());
  }
  if let Some(context) = context_block(history) {
    opts = opts.context(context);
  }
  opts
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DedupKey {
  text: String,
  source: Option<String>,
  target: String,
  context: Option<String>,
  glossary: Vec<(String, String)>,
  max_tokens: usize,
}

fn dedup_key(text: &str, opts: &TranslateOptions) -> DedupKey {
  DedupKey {
    text: text.to_string(),
    source: opts.source.clone(),
    target: opts.target.clone(),
    context: opts.context.clone(),
    glossary: opts.glossary.clone(),
    max_tokens: opts.max_tokens,
  }
}

fn retry_options(opts: &TranslateOptions) -> TranslateOptions {
  let mut retry = TranslateOptions::new(opts.target.clone()).glossary(opts.glossary.clone());
  if let Some(source) = &opts.source {
    retry = retry.source(source.clone());
  }
  retry.max_tokens = opts.max_tokens;
  retry
}

/// Whether `c` belongs to a non-Latin writing system that should not leak into Latin-script target
/// subtitles when it came from the source dialogue.
fn non_latin_script(c: char) -> Option<&'static str> {
  match c {
    '\u{0400}'..='\u{04ff}' | '\u{0500}'..='\u{052f}' => Some("cyr"),
    '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}' => Some("kana"),
    '\u{3400}'..='\u{4dbf}'
    | '\u{4e00}'..='\u{9fff}'
    | '\u{f900}'..='\u{faff}'
    | '\u{20000}'..='\u{2ffff}' => Some("han"),
    '\u{ac00}'..='\u{d7af}' | '\u{1100}'..='\u{11ff}' | '\u{3130}'..='\u{318f}' => Some("hangul"),
    '\u{0590}'..='\u{05ff}' => Some("he"),
    '\u{0600}'..='\u{06ff}' | '\u{0750}'..='\u{077f}' => Some("ar"),
    '\u{0e00}'..='\u{0e7f}' => Some("th"),
    '\u{0900}'..='\u{097f}' => Some("hi"),
    _ => None,
  }
}

/// Counts stray non-Latin characters in `hypothesis` that match a non-Latin script present in
/// `source`, excluding exact glossary target terms (longest first, case-insensitive, on word
/// boundaries). Always `0` for non-Latin targets (where Latin brand names and acronyms legitimately
/// stay untranslated).
fn leaked_script_chars(
  source: &str,
  hypothesis: &str,
  target_lang: &str,
  glossary: &[(String, String)],
) -> usize {
  if target_script(&normalize_code(target_lang)) != "lat" {
    return 0;
  }
  let mut src_scripts: Vec<&'static str> = Vec::new();
  for ch in source.chars() {
    if let Some(s) = non_latin_script(ch)
      && !src_scripts.contains(&s)
    {
      src_scripts.push(s);
    }
  }
  if src_scripts.is_empty() {
    return 0;
  }
  let chars: Vec<char> = hypothesis.chars().collect();
  let mut exempted = vec![false; chars.len()];
  let mut terms: Vec<Vec<char>> = glossary
    .iter()
    .map(|(_, dst)| dst.trim())
    .filter(|dst| dst.chars().any(|c| non_latin_script(c).is_some()))
    .map(|dst| dst.chars().collect())
    .collect();
  terms.sort_by_key(|t| std::cmp::Reverse(t.len()));
  for term in &terms {
    let width = term.len();
    if width == 0 || width > chars.len() {
      continue;
    }
    let mut i = 0;
    while i + width <= chars.len() {
      let end = i + width;
      let left = i == 0 || !is_word(chars[i - 1]);
      let right = end == chars.len() || !is_word(chars[end]);
      let same = chars[i..end].iter().zip(term).all(|(&a, &b)| chars_equal(a, b));
      if left && right && same && !exempted[i..end].iter().any(|&e| e) {
        exempted[i..end].fill(true);
        i = end;
      } else {
        i += 1;
      }
    }
  }
  chars
    .iter()
    .enumerate()
    .filter(|&(i, &c)| {
      !exempted[i] && non_latin_script(c).is_some_and(|s| src_scripts.contains(&s))
    })
    .count()
}

fn hard_failures(
  source: &str,
  hypothesis: &str,
  source_lang: Option<&str>,
  target_lang: &str,
) -> Vec<ErrorTag> {
  let direction = format!("{}->{}", source_lang.unwrap_or("unk"), normalize_code(target_lang));
  let row = tag_translation("cue", &direction, "ep", source, hypothesis);
  row
    .tags
    .into_iter()
    .filter(|t| match t {
      ErrorTag::EmptyOutput | ErrorTag::PromptLeakage | ErrorTag::RepeatedSpan => true,
      ErrorTag::UntranslatedCopy => script_mismatch(source, &normalize_code(target_lang)),
      ErrorTag::NegationMismatch | ErrorTag::DroppedNumber | ErrorTag::AddedNumber => false,
    })
    .collect()
}

fn needs_retry(
  source: &str,
  hypothesis: &str,
  source_lang: Option<&str>,
  target_lang: &str,
  glossary: &[(String, String)],
) -> bool {
  !hard_failures(source, hypothesis, source_lang, target_lang).is_empty()
    || leaked_script_chars(source, hypothesis, target_lang, glossary) > 0
}

fn should_adopt_retry(
  source: &str,
  original: &str,
  retry: &str,
  source_lang: Option<&str>,
  target_lang: &str,
  glossary: &[(String, String)],
) -> bool {
  if retry.trim().is_empty() {
    return false;
  }
  let old_hard = hard_failures(source, original, source_lang, target_lang).len();
  let new_hard = hard_failures(source, retry, source_lang, target_lang).len();
  let old_leak = leaked_script_chars(source, original, target_lang, glossary);
  let new_leak = leaked_script_chars(source, retry, target_lang, glossary);
  if new_hard == 0 && new_leak == 0 {
    return true;
  }
  new_hard < old_hard || (new_hard == old_hard && new_leak < old_leak)
}

fn dedup_translate<F>(items: &[(&str, &TranslateOptions)], translate: &mut F) -> Result<Vec<String>>
where
  F: FnMut(&[(&str, &TranslateOptions)]) -> Result<Vec<String>>,
{
  if items.is_empty() {
    return Ok(Vec::new());
  }
  let mut unique: Vec<(&str, &TranslateOptions)> = Vec::new();
  let mut index_by_key: HashMap<DedupKey, usize> = HashMap::with_capacity(items.len());
  let mut map: Vec<usize> = Vec::with_capacity(items.len());
  for &(text, opts) in items {
    let key = dedup_key(text, opts);
    if let Some(&pos) = index_by_key.get(&key) {
      map.push(pos);
    } else {
      let pos = unique.len();
      index_by_key.insert(key, pos);
      map.push(pos);
      unique.push((text, opts));
    }
  }
  let unique_out = translate(&unique)?;
  ensure!(
    unique_out.len() == unique.len(),
    "translator returned {} items for {} inputs",
    unique_out.len(),
    unique.len()
  );
  Ok(map.iter().map(|&i| unique_out[i].clone()).collect())
}

fn translate_pending_with<F>(
  items: &[(&str, &TranslateOptions)],
  translate: &mut F,
) -> Result<Vec<String>>
where
  F: FnMut(&[(&str, &TranslateOptions)]) -> Result<Vec<String>>,
{
  let mut out = dedup_translate(items, translate)?;

  let flagged: Vec<usize> = items
    .iter()
    .zip(out.iter())
    .enumerate()
    .filter_map(|(i, ((text, opts), hyp))| {
      needs_retry(text, hyp, opts.source.as_deref(), &opts.target, &opts.glossary).then_some(i)
    })
    .collect();
  if flagged.is_empty() {
    return Ok(out);
  }

  let retry_opts: Vec<TranslateOptions> =
    flagged.iter().map(|&i| retry_options(items[i].1)).collect();
  let retry_items: Vec<(&str, &TranslateOptions)> =
    flagged.iter().zip(retry_opts.iter()).map(|(&i, opts)| (items[i].0, opts)).collect();
  let retried = dedup_translate(&retry_items, translate)?;
  for (pos, &i) in flagged.iter().enumerate() {
    let retry_hyp = &retried[pos];
    let (src, opts) = items[i];
    if should_adopt_retry(
      src,
      &out[i],
      retry_hyp,
      opts.source.as_deref(),
      &opts.target,
      &opts.glossary,
    ) {
      out[i] = retry_hyp.clone();
    }
  }
  Ok(out)
}

/// Translates only non-target utterances or cues in `transcript`, preserving speaker IDs, start/end
/// timestamps, acoustic events (kept on `transcript.events`), and untimed fallback entries without
/// inventing translated word timestamps. Each utterance's language comes from
/// `lid::classify_utterance`, with the speaker's last confident language as context. Prior dialogue
/// context uses source text so all non-target cues can be batched together on the GPU.
pub fn transcript(
  transcript: &Transcript,
  input_cues: &[Cue],
  translator: &Translator,
  target: &str,
  source_hint: Option<&str>,
  glossary: &[(String, String)],
) -> Result<Translated> {
  let mut prev_speaker_lang: HashMap<Option<u32>, &'static str> = HashMap::new();
  if !transcript.utterances.is_empty() {
    let mut out_utts: Vec<Utterance> = transcript.utterances.to_vec();
    let mut pending: Vec<(usize, TranslateOptions)> = Vec::new();
    let mut history: Vec<String> = Vec::new();
    let mut prev_end_ms: Option<u32> = None;
    for (i, u) in transcript.utterances.iter().enumerate() {
      if let Some(prev_end) = prev_end_ms
        && u.start_ms.saturating_sub(prev_end) > SCENE_GAP_MS
      {
        history.clear();
        prev_speaker_lang.clear();
      }
      prev_end_ms = Some(u.end_ms);
      let prev = prev_speaker_lang.get(&u.speaker).copied();
      let res = lid::classify_utterance(&u.text, prev);
      if let Some(code) = confident_lang(&res) {
        prev_speaker_lang.insert(u.speaker, code);
      }
      if let Some(source) = decide_from_lid(&res, &u.text, target, source_hint) {
        pending.push((i, build_options(&u.text, target, source, glossary, &history)));
      }
      push_history(&mut history, u.speaker, &u.text);
    }
    if !pending.is_empty() {
      let batch: Vec<(&str, &TranslateOptions)> =
        pending.iter().map(|(i, opts)| (transcript.utterances[*i].text.as_str(), opts)).collect();
      let translated =
        translate_pending_with(&batch, &mut |b| Ok(translator.translate_batch_options(b)?))?;
      for ((i, _), text) in pending.into_iter().zip(translated) {
        out_utts[i].text = text;
      }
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

  let mut out_cues: Vec<Cue> = input_cues
    .iter()
    .map(|c| Cue {
      start: c.start,
      end: c.end,
      text: c.text.clone(),
      tokens: c.tokens.clone(),
      words: c.words.clone(),
    })
    .collect();
  let mut pending: Vec<(usize, TranslateOptions)> = Vec::new();
  let mut history: Vec<String> = Vec::new();
  let mut prev_end_ms: Option<u32> = None;
  for (i, c) in input_cues.iter().enumerate() {
    if let Some(prev_end) = prev_end_ms
      && c.start.saturating_sub(prev_end) > SCENE_GAP_MS
    {
      history.clear();
      prev_speaker_lang.clear();
    }
    prev_end_ms = Some(c.end);
    let speaker: Option<u32> = None;
    let prev = prev_speaker_lang.get(&speaker).copied();
    let res = lid::classify_utterance(&c.text, prev);
    if let Some(code) = confident_lang(&res) {
      prev_speaker_lang.insert(speaker, code);
    }
    if let Some(source) = decide_from_lid(&res, &c.text, target, source_hint) {
      pending.push((i, build_options(&c.text, target, source, glossary, &history)));
    }
    push_history(&mut history, None, &c.text);
  }
  if !pending.is_empty() {
    let batch: Vec<(&str, &TranslateOptions)> =
      pending.iter().map(|(i, opts)| (input_cues[*i].text.as_str(), opts)).collect();
    let translated =
      translate_pending_with(&batch, &mut |b| Ok(translator.translate_batch_options(b)?))?;
    for ((i, _), text) in pending.into_iter().zip(translated) {
      out_cues[i].text = text;
      // Never invent word timestamps for translated text.
      out_cues[i].words.clear();
    }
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

  fn decide(
    text: &str,
    target: &str,
    prev: Option<&str>,
    hint: Option<&str>,
  ) -> Option<Option<String>> {
    decide_source(text, target, prev, hint)
  }

  #[test]
  fn classification_decides_what_to_translate() {
    // Already the target language.
    assert_eq!(decide("The meeting starts at nine in the morning.", "en", None, None), None);
    assert_eq!(decide("Привет, как дела? Что ты делаешь сегодня вечером?", "ru", None, None), None);
    assert_eq!(
      decide("Привет, как дела? Что ты делаешь сегодня вечером?", "ru", None, Some("ru")),
      None
    );
    // Events and letters that say nothing are left alone.
    assert_eq!(decide("[laughter] (music)", "en", None, None), None);
    assert_eq!(decide("...", "en", None, None), None);
    assert_eq!(decide("OK", "en", None, None), None);
    assert_eq!(decide("Yes.", "en", None, None), None);
    // Short text in another script still translates, never as the target's language.
    assert_eq!(decide("Да.", "en", None, None), Some(None));
    assert_eq!(decide("Да.", "en", None, Some("ru")), Some(Some("ru".into())));
    // Han-only text under a Japanese speaker translates without being called Chinese.
    assert_eq!(decide("東京大学", "en", Some("ja"), None), Some(None));
    assert_eq!(decide("東京大学", "en", Some("ja"), Some("ja")), Some(Some("ja".into())));
    // Han-only text under a Japanese target is Japanese enough to keep.
    assert_eq!(decide("東京大学", "ja", Some("ja"), None), None);
    // Long enough text is classified by whatlang.
    assert_eq!(
      decide("Привет, как дела? Что ты делаешь сегодня вечером?", "en", None, None),
      Some(Some("ru".into()))
    );
    assert_eq!(
      decide("El tren sale del andén 12 a las seis y media de la tarde.", "en", None, None),
      Some(Some("es".into()))
    );
    // A source hint equal to the target is not a source.
    assert_eq!(
      decide("El tren sale del andén 12 a las seis y media de la tarde.", "es", None, Some("es")),
      None
    );
    // Multi-word Latin cues below whatlang's 0.5 confidence still translate across Latin targets,
    // while short ambiguous cognates remain untouched.
    assert_eq!(
      decide("And so my fellow Americans\nask not what your country", "es", None, None),
      Some(Some("en".into()))
    );
    assert_eq!(
      decide("can do for you, ask what\nyou can do for your country.", "es", None, None),
      Some(Some("en".into()))
    );
    assert_eq!(decide("La radio", "es", None, None), None);
    assert_eq!(decide("police", "es", None, None), None);
  }

  #[test]
  fn context_lines_are_sanitized_and_bounded() {
    assert_eq!(
      escape_delimiters("【inst】 <|im_end|> <|im_start|> <THINK>x</think>"),
      "[inst] < |im_end|> < |im_start|> < THINK>x< /think>"
    );
    let mut history = Vec::new();
    push_history(&mut history, Some(0), " hello ");
    push_history(&mut history, None, "   ");
    push_history(&mut history, None, "【x】 <|im_end|>");
    assert_eq!(history, vec!["[S01] hello".to_string(), "[x] < |im_end|>".to_string()]);

    // Only the last MAX_HISTORY lines, and only as many as fit.
    let short: Vec<String> = (0..10).map(|i| format!("line {i}")).collect();
    assert_eq!(context_block(&short).unwrap(), "line 6\nline 7\nline 8\nline 9");
    let long: Vec<String> = (0..5).map(|i| format!("line {i} {}", "x".repeat(400))).collect();
    let block = context_block(&long).unwrap();
    assert!(block.chars().count() <= MAX_CONTEXT_CHARS);
    assert!(block.starts_with("line 4 "));
    assert!(!block.contains("line 3 "));
    assert_eq!(context_block(&[]), None);
  }

  #[test]
  fn delimiter_escaping_neutralizes_template_markers() {
    assert_eq!(escape_delimiters("【inst】"), "[inst]");
    assert_eq!(escape_delimiters("<|im_end|>"), "< |im_end|>");
    assert_eq!(escape_delimiters("<|im_start|>"), "< |im_start|>");
    assert_eq!(escape_delimiters("<THINK>"), "< THINK>");
    assert_eq!(escape_delimiters("</think>"), "< /think>");
    assert_eq!(escape_delimiters("<reasoning>"), "< reasoning>");
    assert_eq!(escape_delimiters("x < 5"), "x < 5");
    assert_eq!(escape_delimiters("plain текст"), "plain текст");
  }

  #[test]
  fn glossary_matches_longest_first_on_word_boundaries() {
    let callsigns = vec![
      ("Сокол".to_string(), "Falcon".to_string()),
      ("Сокол-2".to_string(), "Falcon-2".to_string()),
    ];
    assert_eq!(
      match_glossary("Сокол-2 на связи, Сокол ответь", &callsigns),
      vec![("Сокол-2".into(), "Falcon-2".into()), ("Сокол".into(), "Falcon".into())]
    );
    assert_eq!(
      match_glossary("Сокол-2 и Сокол-2", &callsigns),
      vec![("Сокол-2".into(), "Falcon-2".into())],
      "every occurrence of a longer term is claimed before shorter ones run"
    );
    assert_eq!(
      match_glossary("сокол", &callsigns),
      vec![("Сокол".into(), "Falcon".into())],
      "matching is case-insensitive"
    );
    assert_eq!(
      match_glossary("Соколов ждёт", &callsigns),
      Vec::new(),
      "a term inside a longer word does not match"
    );

    let cities = vec![
      ("New York".to_string(), "Нью-Йорк".to_string()),
      ("New York City".to_string(), "Нью-Йорк-Сити".to_string()),
    ];
    assert_eq!(
      match_glossary("New York City, then New York", &cities),
      vec![
        ("New York City".into(), "Нью-Йорк-Сити".into()),
        ("New York".into(), "Нью-Йорк".into()),
      ]
    );
    assert_eq!(
      match_glossary("new york", &cities),
      vec![("New York".into(), "Нью-Йорк".into())],
      "matching is case-insensitive"
    );

    let animals = vec![("cat".to_string(), "кот".to_string())];
    assert_eq!(
      match_glossary("a cat, then the category and the cat", &animals),
      vec![("cat".into(), "кот".into())],
      "repeated terms are deduplicated"
    );
    assert_eq!(match_glossary("concatenate", &animals), Vec::new());
    assert_eq!(
      match_glossary("который", &[("кот".to_string(), "cat".to_string())]),
      Vec::new(),
      "Cyrillic boundaries are Unicode-aware"
    );
  }

  #[test]
  fn dedup_batches_identical_requests_once() {
    let opts_a = TranslateOptions::new("en").source("ru");
    let opts_b = TranslateOptions::new("en").source("ru").context("prev");
    let items: Vec<(&str, &TranslateOptions)> =
      vec![("Привет", &opts_a), ("Пока", &opts_b), ("Привет", &opts_a), ("Спасибо", &opts_a)];
    type Call = (String, Option<String>, Option<String>);
    let mut calls: Vec<Vec<Call>> = Vec::new();
    let mut translate = |batch: &[(&str, &TranslateOptions)]| -> Result<Vec<String>> {
      calls.push(
        batch.iter().map(|(t, o)| (t.to_string(), o.source.clone(), o.context.clone())).collect(),
      );
      Ok(
        batch
          .iter()
          .map(|(t, _)| match *t {
            "Привет" => "Hi",
            "Пока" => "Bye",
            "Спасибо" => "Thanks",
            other => other,
          })
          .map(str::to_string)
          .collect(),
      )
    };
    let out = translate_pending_with(&items, &mut translate).unwrap();
    assert_eq!(calls.len(), 1, "only one backend call");
    assert_eq!(calls[0].len(), 3, "deduped to 3 unique items");
    assert_eq!(out, vec!["Hi", "Bye", "Hi", "Thanks"]);
  }

  #[test]
  fn guard_retries_empty_leakage_and_repeat_without_context() {
    let ctx = Some("scene history".to_string());
    let mk = || TranslateOptions::new("en").source("ru").context(ctx.clone().unwrap());
    let opts_clean = mk();
    let opts_empty = mk();
    let opts_leak = mk();
    let opts_repeat = mk();
    let opts_untr = mk();
    let opts_worse = mk();

    let items: Vec<(&str, &TranslateOptions)> = vec![
      ("clean", &opts_clean),
      ("empty", &opts_empty),
      ("leak", &opts_leak),
      ("repeat", &opts_repeat),
      ("Привет мир", &opts_untr),
      ("worse", &opts_worse),
    ];

    type Call = (String, Option<String>, Option<String>, String);
    let mut calls: Vec<Vec<Call>> = Vec::new();
    let mut translate = |batch: &[(&str, &TranslateOptions)]| -> Result<Vec<String>> {
      calls.push(
        batch
          .iter()
          .map(|(t, o)| (t.to_string(), o.source.clone(), o.context.clone(), o.target.clone()))
          .collect(),
      );
      Ok(
        batch
          .iter()
          .map(|(t, o)| {
            if o.context.is_some() {
              match *t {
                "clean" => "Fine".to_string(),
                "empty" => "   ".to_string(),
                "leak" => "【Constraints】 leaked".to_string(),
                "repeat" => "I am fine I am fine I am fine".to_string(),
                "Привет мир" => "Привет мир".to_string(),
                "worse" => "【Constraints】 still bad".to_string(),
                _ => "ok".to_string(),
              }
            } else {
              match *t {
                "empty" => "Hello".to_string(),
                "leak" => "Clean answer".to_string(),
                "repeat" => "I am fine".to_string(),
                "Привет мир" => "Hello world".to_string(),
                "worse" => "   ".to_string(),
                _ => "unexpected".to_string(),
              }
            }
          })
          .collect(),
      )
    };

    let out = translate_pending_with(&items, &mut translate).unwrap();

    assert_eq!(calls.len(), 2, "main batch + one retry batch");
    // first call has all 6 items with context
    assert_eq!(calls[0].len(), 6);
    assert!(calls[0].iter().all(|(_, _, ctx, _)| ctx.as_deref() == Some("scene history")));

    // retry call only flagged items, without context, preserving target/source/glossary
    let retry_texts: Vec<&str> = calls[1].iter().map(|(t, _, _, _)| t.as_str()).collect();
    assert_eq!(retry_texts, vec!["empty", "leak", "repeat", "Привет мир", "worse"]);
    assert!(calls[1].iter().all(|(_, _, ctx, _)| ctx.is_none()), "retry must drop context");
    assert!(calls[1].iter().all(|(_, src, _, tgt)| src.as_deref() == Some("ru") && tgt == "en"));

    assert_eq!(out[0], "Fine", "clean cue never retried/replaced");
    assert_eq!(out[1], "Hello", "empty output retried and adopted");
    assert_eq!(out[2], "Clean answer", "prompt leakage retried and adopted");
    assert_eq!(out[3], "I am fine", "repeated span retried and adopted");
    assert_eq!(out[4], "Hello world", "cross-script untranslated copy retried and adopted");
    assert_eq!(out[5], "【Constraints】 still bad", "worse retry is ignored");
  }

  #[test]
  fn ambiguous_english_lines_stay_untranslated_for_en_target() {
    for line in [
      "Be home for dinner.",
      "We talked about it?",
      "It's me. Forgot my keys.",
      "Let me put it a different way.",
    ] {
      assert_eq!(decide_source(line, "en", None, None), None, "{line}");
      assert_eq!(decide_source(line, "en", None, Some("en")), None, "{line}");
      assert_eq!(decide_source(line, "en", None, Some("fr")), Some(Some("fr".into())), "{line}");
    }
  }

  #[test]
  fn partial_foreign_script_leak_retries_and_respects_glossary() {
    let src = "ВМС модернизировала вин класса Акул.";
    let leaked = "The Navy modernized the Aкул-class submarines.";
    let clean = "The Navy modernized the Akula-class submarines.";
    let less = "The Navy modernized the Aк-class submarines.";
    assert_eq!(leaked_script_chars(src, leaked, "en", &[]), 3);
    assert!(needs_retry(src, leaked, Some("ru"), "en", &[]));
    assert!(should_adopt_retry(src, leaked, clean, Some("ru"), "en", &[]));
    assert!(should_adopt_retry(src, leaked, less, Some("ru"), "en", &[]));
    assert!(!should_adopt_retry(src, leaked, leaked, Some("ru"), "en", &[]));

    // Explicit glossary target preserving source script is exempted only on its exact term span,
    // never across stray occurrences of the same letters elsewhere in the cue.
    let glossary = vec![("Акул".to_string(), "Aкул".to_string())];
    assert_eq!(leaked_script_chars(src, leaked, "en", &glossary), 0);
    assert!(!needs_retry(src, leaked, Some("ru"), "en", &glossary));
    let mixed_stray = "The Aкул-class has a stray лук.";
    assert_eq!(leaked_script_chars(src, mixed_stray, "en", &glossary), 3);
    assert!(needs_retry(src, mixed_stray, Some("ru"), "en", &glossary));

    // Latin names in non-Latin targets stay untouched.
    assert!(!needs_retry("P3 Quattro", "Изучите P3 Quattro.", Some("en"), "ru", &[]));
  }
}
