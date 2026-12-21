// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Causal dialogue routing for subtitle translation.
//!
//! [`route_dialogue`] walks the lines of a dialogue in playback order and keeps a
//! bounded window of already-routed lines as context, so no line is ever translated
//! with its own text or with a later line in the prompt.

#![allow(dead_code)]

use std::collections::VecDeque;

/// Lower bound of a non-zero [`DialogueConfig::max_history`].
const HISTORY_MIN: usize = 2;
/// Upper bound of a non-zero [`DialogueConfig::max_history`].
const HISTORY_MAX: usize = 5;

/// One subtitle line as the router receives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DialogueTurn {
  /// Stable identity of the line, preserved in [`RoutedTurn`].
  pub ordinal: usize,
  /// Scene (or any other hard cut) the line belongs to; a change resets history.
  pub scene_id: u32,
  /// Start time in milliseconds.
  pub start_ms: u32,
  /// End time in milliseconds.
  pub end_ms: u32,
  /// Anonymous speaker identity within the scene, if known.
  pub speaker: Option<u32>,
  /// The line's source text.
  pub text: String,
  /// Detected language code (ISO 639-1 style), if detection produced one.
  pub detected_lang: Option<String>,
  /// The detector flagged the line as unidentifiable.
  pub is_unknown: bool,
  /// The detector saw more than one language in the line.
  pub is_mixed: bool,
}

/// What the router decided for one line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TurnOutcome {
  /// The line is already in the target language (or empty) and stays byte-for-byte.
  PreservedTarget,
  /// The line was translated; `text` is the model output.
  Translated { source_lang: Option<String>, text: String },
  /// The line keeps its source text; `reason` says why.
  RetainedSource { reason: &'static str },
}

/// A routed line: the input's identity and timing plus the chosen text.
///
/// `text` is what should be shown: the original text for preserved and retained
/// lines, the translation for translated ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RoutedTurn {
  /// The input line's [`DialogueTurn::ordinal`].
  pub ordinal: usize,
  /// Start time in milliseconds.
  pub start_ms: u32,
  /// End time in milliseconds.
  pub end_ms: u32,
  /// The input line's [`DialogueTurn::speaker`].
  pub speaker: Option<u32>,
  /// The line's final text.
  pub text: String,
  /// How the text was chosen.
  pub outcome: TurnOutcome,
}

/// Routing and context settings for [`route_dialogue`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DialogueConfig {
  /// Language every line is translated into.
  pub target: String,
  /// Fallback source-language hint for [`TranslationCall::source`].
  pub primary_hint: Option<String>,
  /// Number of preceding lines kept as context (`0` disables history; otherwise
  /// clamped to `2..=5`).
  pub max_history: usize,
  /// Maximum characters in a context string (`0` disables context).
  pub max_context_chars: usize,
  /// Terminology pairs, matched by [`match_glossary`].
  pub glossary: Vec<(String, String)>,
  /// Source languages that may be translated; empty means every language.
  pub supported_sources: Vec<String>,
  /// Return an error instead of retaining a line whose language is unknown, mixed
  /// or unsupported.
  pub strict_unknown: bool,
}

impl Default for DialogueConfig {
  fn default() -> Self {
    Self {
      target: "en".into(),
      primary_hint: None,
      max_history: 4,
      max_context_chars: 600,
      glossary: Vec::new(),
      supported_sources: Vec::new(),
      strict_unknown: false,
    }
  }
}

/// One request to the translation backend, built by [`route_dialogue`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TranslationCall {
  /// The line's [`DialogueTurn::ordinal`].
  pub ordinal: usize,
  /// The source text to translate, unchanged.
  pub text: String,
  /// Detected source language, falling back to [`DialogueConfig::primary_hint`].
  pub source: Option<String>,
  /// Target language.
  pub target: String,
  /// Escaped preceding dialogue for disambiguation only, oldest line first.
  pub context: Option<String>,
  /// Glossary entries found in `text`, in text order.
  pub matched_glossary: Vec<(String, String)>,
}

/// Neutralizes prompt delimiters in untrusted dialogue text.
///
/// Full-width template brackets become ASCII (`【` -> `[`, `】` -> `]`), and a
/// template-like angle tag (`<|im_end|>`, `</think>`, `\u{3c}think`, `<|start|>`)
/// gets a space after its `<`, so it can neither open nor close a chat-template
/// slot. Ordinary text, including math such as `x<y`, is unchanged.
pub(crate) fn escape_delimiters(text: &str) -> String {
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

/// Chat-template tag names that must not survive verbatim inside dialogue text.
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
/// Matching is case-insensitive, a term must not sit inside a longer word (`cat`
/// does not match `category`), and a longer term claims its span before a shorter
/// overlapping one (`Сокол-2` before `Сокол`, `New York City` before `New York`).
/// Each pair is returned at most once, in text order.
pub(crate) fn match_glossary(text: &str, glossary: &[(String, String)]) -> Vec<(String, String)> {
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
    let found = (0..=chars.len() - width).find(|&start| {
      let end = start + width;
      let free = !claimed[start..end].iter().any(|&c| c);
      let same = chars[start..end].iter().zip(&term).all(|(&a, &b)| chars_equal(a, b));
      let left = start == 0 || !is_word(chars[start - 1]);
      let right = end == chars.len() || !is_word(chars[end]);
      free && same && left && right
    });
    if let Some(start) = found {
      claimed[start..start + width].fill(true);
      hits.push((start, gi));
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

/// Routes a dialogue through translation in playback order.
///
/// Lines are processed by `(scene_id, start_ms, end_ms, ordinal)` without touching
/// `turns`, and each output keeps the input's ordinal, timing and speaker. A new
/// scene clears history and speaker labels. A line is preserved when it is empty or
/// already in [`DialogueConfig::target`]; it is retained when its language is
/// unknown, missing, mixed or unsupported; otherwise `translate_fn` is called with
/// at most [`DialogueConfig::max_history`] preceding lines as escaped context,
/// dropping the oldest line first to stay within
/// [`DialogueConfig::max_context_chars`]. History only ever holds lines that were
/// already routed, so a later line cannot leak into an earlier prompt.
///
/// # Errors
///
/// Returns `translate_fn`'s error unchanged, or, with
/// [`DialogueConfig::strict_unknown`], an error naming the first line whose
/// language is unknown, missing, mixed or unsupported.
pub(crate) fn route_dialogue<F>(
  turns: &[DialogueTurn],
  cfg: &DialogueConfig,
  mut translate_fn: F,
) -> Result<Vec<RoutedTurn>, String>
where
  F: FnMut(&TranslationCall) -> Result<String, String>,
{
  let mut order: Vec<usize> = (0..turns.len()).collect();
  order.sort_by_key(|&i| {
    let turn = &turns[i];
    (turn.scene_id, turn.start_ms, turn.end_ms, turn.ordinal, i)
  });

  let keep = if cfg.max_history == 0 { 0 } else { cfg.max_history.clamp(HISTORY_MIN, HISTORY_MAX) };

  let mut out = Vec::with_capacity(turns.len());
  let mut history: VecDeque<HistoryLine> = VecDeque::new();
  let mut speakers: Vec<u32> = Vec::new();
  let mut scene: Option<u32> = None;

  for &idx in &order {
    let turn = &turns[idx];
    if scene != Some(turn.scene_id) {
      scene = Some(turn.scene_id);
      history.clear();
      speakers.clear();
    }

    if turn.text.trim().is_empty() {
      out.push(routed_turn(turn, turn.text.clone(), TurnOutcome::PreservedTarget));
      continue;
    }
    if turn.detected_lang.as_deref().is_some_and(|lang| lang_eq(lang, &cfg.target)) {
      push_history(&mut history, &mut speakers, turn, None, keep);
      out.push(routed_turn(turn, turn.text.clone(), TurnOutcome::PreservedTarget));
      continue;
    }

    let source = turn.detected_lang.clone().or_else(|| cfg.primary_hint.clone());
    let supported = cfg.supported_sources.is_empty()
      || source.as_deref().is_some_and(|s| cfg.supported_sources.iter().any(|x| lang_eq(x, s)));
    let retained = if turn.is_unknown {
      Some("unknown language")
    } else if turn.detected_lang.is_none() {
      Some("missing language")
    } else if turn.is_mixed {
      Some("mixed language")
    } else if !supported {
      Some("unsupported source language")
    } else {
      None
    };

    if let Some(reason) = retained {
      if cfg.strict_unknown {
        return Err(format!("turn {}: {reason}", turn.ordinal));
      }
      push_history(&mut history, &mut speakers, turn, None, keep);
      out.push(routed_turn(turn, turn.text.clone(), TurnOutcome::RetainedSource { reason }));
      continue;
    }

    let call = TranslationCall {
      ordinal: turn.ordinal,
      text: turn.text.clone(),
      source: source.clone(),
      target: cfg.target.clone(),
      context: build_context(&history, cfg),
      matched_glossary: match_glossary(&turn.text, &cfg.glossary),
    };
    let text = translate_fn(&call)?;
    push_history(&mut history, &mut speakers, turn, Some(text.clone()), keep);
    out.push(routed_turn(
      turn,
      text.clone(),
      TurnOutcome::Translated { source_lang: source, text },
    ));
  }

  Ok(out)
}

/// Copies a line's identity, timing and speaker with a new text and outcome.
fn routed_turn(turn: &DialogueTurn, text: String, outcome: TurnOutcome) -> RoutedTurn {
  RoutedTurn {
    ordinal: turn.ordinal,
    start_ms: turn.start_ms,
    end_ms: turn.end_ms,
    speaker: turn.speaker,
    text,
    outcome,
  }
}

/// Compares language codes, ignoring surrounding space and ASCII case.
fn lang_eq(a: &str, b: &str) -> bool {
  a.trim().eq_ignore_ascii_case(b.trim())
}

/// One routed line kept for the context of later lines.
struct HistoryLine {
  label: String,
  source: String,
  target: Option<String>,
}

/// Appends a routed line to the history and drops the oldest lines past `keep`.
fn push_history(
  history: &mut VecDeque<HistoryLine>,
  speakers: &mut Vec<u32>,
  turn: &DialogueTurn,
  translated: Option<String>,
  keep: usize,
) {
  if keep == 0 {
    return;
  }
  history.push_back(HistoryLine {
    label: speaker_label(speakers, turn.speaker),
    source: one_line(&turn.text),
    target: translated.map(|t| one_line(&t)),
  });
  while history.len() > keep {
    history.pop_front();
  }
}

/// Anonymous label of a speaker within the current scene (`[S01]`, `[S?]`).
fn speaker_label(speakers: &mut Vec<u32>, speaker: Option<u32>) -> String {
  let Some(id) = speaker else {
    return "[S?]".into();
  };
  let pos = match speakers.iter().position(|&s| s == id) {
    Some(pos) => pos,
    None => {
      speakers.push(id);
      speakers.len() - 1
    }
  };
  format!("[S{:02}]", pos + 1)
}

/// Flattens a line so one history entry stays on one line.
fn one_line(text: &str) -> String {
  text.replace(['\n', '\r'], " ").trim().to_string()
}

/// Formats the history as escaped context, oldest line first, within the char cap.
fn build_context(history: &VecDeque<HistoryLine>, cfg: &DialogueConfig) -> Option<String> {
  if history.is_empty() || cfg.max_context_chars == 0 {
    return None;
  }
  let mut lines: Vec<String> = history.iter().map(format_history).collect();
  loop {
    let context = lines.join("\n");
    if context.chars().count() <= cfg.max_context_chars {
      return (!context.is_empty()).then_some(context);
    }
    lines.remove(0);
  }
}

/// Formats one history line: `[S01] source => target`, or `[S01] text` alone.
fn format_history(line: &HistoryLine) -> String {
  let mut text = format!("{} {}", line.label, escape_delimiters(&line.source));
  if let Some(target) = &line.target {
    text.push_str(" => ");
    text.push_str(&escape_delimiters(target));
  }
  text
}

#[cfg(test)]
mod tests {
  use super::*;

  fn turn(
    ordinal: usize,
    scene: u32,
    start: u32,
    end: u32,
    speaker: Option<u32>,
    text: &str,
    lang: Option<&str>,
  ) -> DialogueTurn {
    DialogueTurn {
      ordinal,
      scene_id: scene,
      start_ms: start,
      end_ms: end,
      speaker,
      text: text.into(),
      detected_lang: lang.map(str::to_string),
      is_unknown: false,
      is_mixed: false,
    }
  }

  fn echo(
    calls: &mut Vec<TranslationCall>,
  ) -> impl FnMut(&TranslationCall) -> Result<String, String> + '_ {
    move |call| {
      calls.push(call.clone());
      Ok(format!("T({})", call.text))
    }
  }

  #[test]
  fn americans_mixed_languages_keep_speaker_and_playback_order() {
    let turns = vec![
      turn(2, 1, 1_500, 2_500, Some(7), "你好，我是少校。", Some("zh")),
      turn(0, 1, 0, 1_000, Some(7), "Hello, Agent.", Some("en")),
      turn(3, 1, 2_000, 3_000, Some(7), "Back to English.", Some("en")),
      turn(1, 1, 1_000, 2_000, Some(7), "Здравствуйте, агент.", Some("ru")),
    ];
    let before = turns.clone();
    let mut calls = Vec::new();
    let routed = route_dialogue(&turns, &DialogueConfig::default(), echo(&mut calls)).unwrap();

    assert_eq!(turns, before, "the input slice must not be mutated");
    let ordinals: Vec<usize> = routed.iter().map(|t| t.ordinal).collect();
    assert_eq!(ordinals, [0, 1, 2, 3], "overlapping lines sort by start time");
    assert_eq!(routed[0].outcome, TurnOutcome::PreservedTarget);
    assert_eq!(routed[3].outcome, TurnOutcome::PreservedTarget);
    assert_eq!(
      routed[1].outcome,
      TurnOutcome::Translated {
        source_lang: Some("ru".into()),
        text: "T(Здравствуйте, агент.)".into(),
      }
    );
    assert_eq!((routed[1].start_ms, routed[1].end_ms), (1_000, 2_000));
    assert_eq!(routed[1].speaker, Some(7));
    assert_eq!(
      calls.iter().map(|c| c.ordinal).collect::<Vec<_>>(),
      [1, 2],
      "target lines never reach the translator"
    );
    assert_eq!(calls[0].context.as_deref(), Some("[S01] Hello, Agent."));
    let ctx = calls[1].context.as_deref().unwrap();
    assert!(ctx.contains("[S01] Hello, Agent."), "{ctx}");
    assert!(ctx.contains("[S01] Здравствуйте, агент. => T(Здравствуйте, агент.)"), "{ctx}");
    assert!(!ctx.contains("Back to English."), "no future leakage: {ctx}");
    assert!(!ctx.contains("你好"), "no future leakage: {ctx}");
  }

  #[test]
  fn for_all_mankind_scene_change_resets_history() {
    let turns = vec![
      turn(0, 10, 0, 1_000, Some(1), "Houston, we have a problem.", Some("en")),
      turn(1, 10, 1_000, 2_000, Some(2), "Что случилось?", Some("ru")),
      turn(2, 11, 5_000, 6_000, Some(1), "Новая сцена.", Some("ru")),
      turn(3, 11, 6_000, 7_000, Some(1), "Ещё одна строка.", Some("ru")),
    ];
    let mut calls = Vec::new();
    route_dialogue(&turns, &DialogueConfig::default(), echo(&mut calls)).unwrap();

    assert_eq!(calls.len(), 3);
    let scene_10 = calls[0].context.as_deref().unwrap();
    assert!(scene_10.contains("Houston, we have a problem."), "{scene_10}");
    assert_eq!(calls[1].context, None, "a new scene starts with empty history");
    let scene_11 = calls[2].context.as_deref().unwrap();
    assert!(scene_11.contains("[S01] Новая сцена. => T(Новая сцена.)"), "{scene_11}");
    assert!(!scene_11.contains("Houston"), "old scene leaked: {scene_11}");
    assert!(!scene_11.contains("Что случилось?"), "old scene leaked: {scene_11}");
  }

  #[test]
  fn anime_ja_to_en_short_utterances_chain_context() {
    let cfg = DialogueConfig {
      primary_hint: Some("ja".into()),
      supported_sources: vec!["ja".into()],
      ..DialogueConfig::default()
    };
    let turns = vec![
      turn(0, 3, 0, 900, Some(1), "はい。", Some("ja")),
      turn(1, 3, 900, 2_400, Some(2), "そうですね。", Some("ja")),
      turn(2, 3, 2_400, 4_000, Some(1), "行きましょう！", Some("ja")),
    ];
    let mut calls = Vec::new();
    let routed = route_dialogue(&turns, &cfg, echo(&mut calls)).unwrap();

    assert!(routed.iter().all(|t| matches!(t.outcome, TurnOutcome::Translated { .. })));
    assert_eq!(calls[0].source.as_deref(), Some("ja"));
    assert_eq!(calls[0].target, "en");
    assert_eq!(calls[0].context, None);
    let ctx = calls[2].context.as_deref().unwrap();
    assert!(ctx.contains("[S01] はい。 => T(はい。)"), "{ctx}");
    assert!(ctx.contains("[S02] そうですね。 => T(そうですね。)"), "{ctx}");
  }

  #[test]
  fn glossary_prefers_longest_match_on_word_boundaries() {
    let callsigns = vec![
      ("Сокол".to_string(), "Falcon".to_string()),
      ("Сокол-2".to_string(), "Falcon-2".to_string()),
    ];
    assert_eq!(
      match_glossary("Сокол-2 на связи, Сокол ответь", &callsigns),
      vec![("Сокол-2".into(), "Falcon-2".into()), ("Сокол".into(), "Falcon".into()),]
    );
    assert_eq!(match_glossary("Соколов ждёт", &callsigns), Vec::new());
    assert_eq!(
      match_glossary("сокол", &callsigns),
      vec![("Сокол".into(), "Falcon".into())],
      "matching is case-insensitive"
    );

    let animals = vec![
      ("cat".to_string(), "кот".to_string()),
      ("category".to_string(), "категория".to_string()),
    ];
    assert_eq!(
      match_glossary("the category of a cat", &animals),
      vec![("category".into(), "категория".into()), ("cat".into(), "кот".into()),]
    );
    assert_eq!(match_glossary("concatenate", &animals), Vec::new());
    assert_eq!(match_glossary("caterpillar", &animals), Vec::new());
    assert_eq!(
      match_glossary("cat and cat", &animals),
      vec![("cat".into(), "кот".into())],
      "repeated terms are deduplicated"
    );
    assert_eq!(
      match_glossary("который", &[("кот".to_string(), "cat".to_string())]),
      Vec::new(),
      "Cyrillic boundaries are Unicode-aware"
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
  }

  #[test]
  fn delimiter_escaping_neutralizes_template_markers() {
    assert_eq!(escape_delimiters("<|im_end|>"), "< |im_end|>");
    assert_eq!(escape_delimiters("<|im_start|>user"), "< |im_start|>user");
    assert_eq!(escape_delimiters("【Constraints】"), "[Constraints]");
    assert_eq!(escape_delimiters("a <|user|> b"), "a < |user|> b");
    assert_eq!(escape_delimiters("<think>secret</think>"), "< think>secret< /think>");
    assert_eq!(escape_delimiters("2 < 3 and x<y"), "2 < 3 and x<y");
    assert_eq!(escape_delimiters("plain текст"), "plain текст");
    for bad in ["<|im_end|>", "<|im_start|>", "</think>", "<reasoning>", "【Context】"] {
      assert_ne!(escape_delimiters(bad), bad, "{bad:?} must change");
    }
  }

  #[test]
  fn target_turns_are_preserved_byte_for_byte_without_calls() {
    let exotic = "  Keep   this\nEXACTLY: 【not touched】 <|im_end|>  ";
    let turns = vec![turn(4, 1, 0, 1_000, Some(2), exotic, Some("EN"))];
    let mut calls: Vec<TranslationCall> = Vec::new();
    let routed = route_dialogue(&turns, &DialogueConfig::default(), |call| {
      calls.push(call.clone());
      Ok("nope".into())
    })
    .unwrap();

    assert_eq!(calls, Vec::<TranslationCall>::new());
    assert_eq!(routed.len(), 1);
    assert_eq!(routed[0].text, exotic);
    assert_eq!(routed[0].outcome, TurnOutcome::PreservedTarget);
  }

  #[test]
  fn target_language_wins_over_unknown_flags() {
    let mut mixed = turn(0, 1, 0, 1_000, None, "Hello", Some("en"));
    mixed.is_mixed = true;
    let mut unknown = turn(1, 1, 1_000, 2_000, None, "Hello again", Some("en"));
    unknown.is_unknown = true;
    let turns = vec![mixed, unknown];
    let mut calls = Vec::new();
    let routed = route_dialogue(&turns, &DialogueConfig::default(), echo(&mut calls)).unwrap();

    assert!(calls.is_empty());
    assert!(routed.iter().all(|t| t.outcome == TurnOutcome::PreservedTarget));
  }

  #[test]
  fn empty_lines_are_preserved_and_stay_out_of_history() {
    let turns = vec![
      turn(0, 1, 0, 500, None, "   ", Some("ru")),
      turn(1, 1, 500, 1_000, None, "Привет", Some("ru")),
    ];
    let mut calls = Vec::new();
    let routed = route_dialogue(&turns, &DialogueConfig::default(), echo(&mut calls)).unwrap();

    assert_eq!(routed[0].text, "   ");
    assert_eq!(routed[0].outcome, TurnOutcome::PreservedTarget);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].context, None);
  }

  #[test]
  fn context_is_causal_and_drops_oldest_lines() {
    let cfg = DialogueConfig { max_history: 5, max_context_chars: 40, ..DialogueConfig::default() };
    let turns: Vec<DialogueTurn> = ["AAAA", "BBBB", "CCCC", "DDDD"]
      .iter()
      .enumerate()
      .map(|(i, text)| {
        turn(i, 1, i as u32 * 1_000, i as u32 * 1_000 + 900, Some(9), text, Some("ru"))
      })
      .collect();
    let mut calls = Vec::new();
    route_dialogue(&turns, &cfg, |call| {
      calls.push(call.clone());
      Ok(format!("{}!", call.text.to_lowercase()))
    })
    .unwrap();

    // Each history line is `[S01] XXXX => xxxx!` (19 chars); two fit in 40, three do not.
    for (i, call) in calls.iter().enumerate() {
      let ctx = call.context.as_deref().unwrap_or("");
      assert!(ctx.chars().count() <= 40, "context too long: {ctx:?}");
      for line in &turns[i..] {
        assert!(!ctx.contains(line.text.as_str()), "leak of {:?} into {ctx:?}", line.text);
      }
    }
    let last = calls.last().unwrap().context.as_deref().unwrap();
    assert!(last.contains("BBBB") && last.contains("CCCC"), "{last}");
    assert!(!last.contains("AAAA"), "oldest line should be dropped: {last}");
  }

  #[test]
  fn max_history_is_clamped() {
    let turns: Vec<DialogueTurn> = (0..7)
      .map(|i| {
        let text = format!("line{i}");
        turn(i, 1, i as u32 * 100, i as u32 * 100 + 50, None, &text, Some("ru"))
      })
      .collect();
    let count = |max_history: usize| {
      let cfg = DialogueConfig { max_history, ..DialogueConfig::default() };
      let mut calls = Vec::new();
      route_dialogue(&turns, &cfg, |call| {
        calls.push(call.clone());
        Ok("t".into())
      })
      .unwrap();
      calls.last().unwrap().context.as_deref().map_or(0, |ctx| ctx.matches("line").count())
    };

    assert_eq!(count(99), 5, "clamped down to 5");
    assert_eq!(count(1), 2, "clamped up to 2");
    assert_eq!(count(0), 0, "zero disables history");
  }

  #[test]
  fn translation_failure_propagates_without_inventing_text() {
    let turns = vec![
      turn(0, 1, 0, 1_000, Some(1), "first", Some("ru")),
      turn(1, 1, 1_000, 2_000, Some(1), "second", Some("ru")),
      turn(2, 1, 2_000, 3_000, Some(1), "third", Some("ru")),
    ];
    let mut seen = Vec::new();
    let err = route_dialogue(&turns, &DialogueConfig::default(), |call| {
      seen.push(call.clone());
      if call.ordinal == 1 {
        Err("backend exploded".to_string())
      } else {
        Ok(format!("ok({})", call.text))
      }
    })
    .unwrap_err();

    assert_eq!(err, "backend exploded");
    assert_eq!(
      seen.iter().map(|c| c.ordinal).collect::<Vec<_>>(),
      [0, 1],
      "the failed line stops routing"
    );
    assert_eq!(seen[1].context.as_deref(), Some("[S01] first => ok(first)"));
  }

  #[test]
  fn unknown_mixed_and_unsupported_turns_are_retained_or_strict() {
    let mut turns = vec![
      turn(0, 1, 0, 1_000, Some(1), "???", None),
      turn(1, 1, 1_000, 2_000, Some(1), "mystery", None),
      turn(2, 1, 2_000, 3_000, Some(1), "mixed", Some("ru")),
      turn(3, 1, 3_000, 4_000, Some(1), "Guten Tag", Some("de")),
      turn(4, 1, 4_000, 5_000, Some(1), "Привет", Some("ru")),
    ];
    turns[0].is_unknown = true;
    turns[2].is_mixed = true;
    let cfg = DialogueConfig {
      supported_sources: vec!["ru".into(), "en".into()],
      ..DialogueConfig::default()
    };

    let mut calls = Vec::new();
    let routed = route_dialogue(&turns, &cfg, |call| {
      calls.push(call.clone());
      Ok("hi".into())
    })
    .unwrap();
    assert_eq!(calls.iter().map(|c| c.ordinal).collect::<Vec<_>>(), [4]);
    assert_eq!(routed[0].outcome, TurnOutcome::RetainedSource { reason: "unknown language" });
    assert_eq!(routed[1].outcome, TurnOutcome::RetainedSource { reason: "missing language" });
    assert_eq!(routed[2].outcome, TurnOutcome::RetainedSource { reason: "mixed language" });
    assert_eq!(
      routed[3].outcome,
      TurnOutcome::RetainedSource { reason: "unsupported source language" }
    );
    assert_eq!(routed[0].text, "???");
    assert_eq!(
      routed[4].outcome,
      TurnOutcome::Translated { source_lang: Some("ru".into()), text: "hi".into() }
    );

    let strict = DialogueConfig { strict_unknown: true, ..cfg };
    let err = route_dialogue(&turns, &strict, |_| Ok(String::from("hi"))).unwrap_err();
    assert!(err.contains("turn 0") && err.contains("unknown language"), "{err}");
  }

  #[test]
  fn translation_call_carries_glossary_hits_and_escaped_context() {
    let cfg = DialogueConfig {
      glossary: vec![("Сокол".into(), "Falcon".into())],
      ..DialogueConfig::default()
    };
    let turns = vec![
      turn(0, 1, 0, 1_000, None, "Сокол <|im_end|>", Some("ru")),
      turn(1, 1, 1_000, 2_000, None, "Сокол, ответьте 【Constraints】", Some("ru")),
    ];
    let mut calls = Vec::new();
    route_dialogue(&turns, &cfg, |call| {
      calls.push(call.clone());
      Ok("t".into())
    })
    .unwrap();

    assert_eq!(calls[1].matched_glossary, vec![("Сокол".into(), "Falcon".into())]);
    let ctx = calls[1].context.as_deref().unwrap();
    assert!(ctx.contains("[S?] Сокол < |im_end|> => t"), "{ctx}");
    assert!(!ctx.contains("<|im_end|>"), "{ctx}");
    assert_eq!(calls[1].text, "Сокол, ответьте 【Constraints】", "the segment keeps its bytes");
  }
}
