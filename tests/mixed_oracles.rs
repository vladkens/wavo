// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! CI oracles for mixed transcripts: no models, audio or network, only the public types.

use std::ops::Range;

use wavo::{AcousticEvent, Token, Transcript, Utterance};

fn token(id: u32, piece: &str, start_ms: u32) -> Token {
  let mut t = Token::default();
  t.id = id;
  t.piece = piece.into();
  t.start_ms = start_ms;
  t
}

fn utterance(
  speaker: Option<u32>,
  start_ms: u32,
  end_ms: u32,
  text: &str,
  tokens: Range<usize>,
) -> Utterance {
  let mut u = Utterance::default();
  u.speaker = speaker;
  u.start_ms = start_ms;
  u.end_ms = end_ms;
  u.text = text.into();
  u.tokens = tokens;
  u
}

fn event(label: &str, start_ms: u32, end_ms: u32, speaker: Option<u32>) -> AcousticEvent {
  let mut e = AcousticEvent::default();
  e.label = label.into();
  e.start_ms = start_ms;
  e.end_ms = end_ms;
  e.speaker = speaker;
  e
}

fn transcript(
  tokens: Vec<Token>,
  utterances: Vec<Utterance>,
  events: Vec<AcousticEvent>,
) -> Transcript {
  let text = utterances.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
  let mut t = Transcript::default();
  t.text = text;
  t.tokens = tokens;
  t.utterances = utterances;
  t.events = events;
  t
}

#[test]
fn mixed_languages_keep_speakers_times_and_events() {
  let tokens = vec![
    token(0, "▁Hello", 0),
    token(1, ",", 160),
    token(2, "▁world", 320),
    token(3, "▁Привет", 1_000),
    token(4, "▁мир", 1_280),
    token(5, "▁你好", 2_000),
    token(6, "▁世界", 2_240),
    token(7, "▁one", 3_000),
    token(8, "▁two", 3_200),
    token(9, "▁three", 3_400),
  ];
  let utterances = vec![
    utterance(Some(0), 0, 480, "Hello, world", 0..3),
    utterance(Some(1), 1_000, 1_440, "Привет мир", 3..5),
    utterance(Some(2), 2_000, 2_400, "你好 世界", 5..7),
    utterance(Some(3), 3_000, 3_400, "one two", 7..9),
    utterance(Some(4), 3_400, 3_600, "three", 9..10),
  ];
  let events = vec![event("laughter", 1_600, 1_900, None), event("music", 2_600, 2_800, Some(2))];
  let t = transcript(tokens, utterances, events);

  let got = t.utterances(&[]);
  assert_eq!(got, t.utterances);

  // S1 to S5, one speaker each, in the order they talk.
  let speakers: Vec<_> = got.iter().map(|u| u.speaker).collect();
  assert_eq!(speakers, [Some(0), Some(1), Some(2), Some(3), Some(4)]);

  // Monotonic timestamps, with room for the event-only gaps.
  assert_eq!(got.iter().map(|u| u.start_ms).collect::<Vec<_>>(), [0, 1_000, 2_000, 3_000, 3_400]);
  for pair in got.windows(2) {
    assert!(pair[0].end_ms <= pair[1].start_ms, "{:?} then {:?}", pair[0], pair[1]);
  }

  // Text is kept as written, whatever the script.
  let texts: Vec<_> = got.iter().map(|u| u.text.as_str()).collect();
  assert_eq!(texts, ["Hello, world", "Привет мир", "你好 世界", "one two", "three"]);

  // Events keep their own order, sorted by time, apart from the utterances.
  let labels: Vec<_> = t.events.iter().map(|e| e.label.as_str()).collect();
  assert_eq!(labels, ["laughter", "music"]);
  assert!(t.events.windows(2).all(|pair| pair[0].start_ms <= pair[1].start_ms));
  // Each event sits in a gap between utterances, not inside one.
  for e in &t.events {
    assert!(t.utterances.iter().all(|u| u.end_ms <= e.start_ms || u.start_ms >= e.end_ms), "{e:?}");
  }
}

#[test]
fn untimed_fallback_utterance_keeps_its_empty_token_range() {
  let tokens = vec![
    token(0, "▁one", 0),
    token(1, "▁two", 200),
    token(2, "▁three", 400),
    token(3, "▁four", 600),
  ];
  let utterances = vec![
    utterance(Some(0), 0, 200, "one", 0..1),
    // No speaker, no token times: a wide span over k..k says where it was, not when each word was.
    utterance(None, 200, 3_000, "two three", 1..1),
    utterance(Some(1), 600, 800, "four", 3..4),
  ];
  let t = transcript(tokens, utterances, vec![]);

  let got = t.utterances(&[]);
  assert_eq!(got, t.utterances);
  assert_eq!(got.len(), 3);

  let fallback = &got[1];
  assert_eq!(fallback.speaker, None);
  assert_eq!(fallback.tokens, 1..1);
  assert_eq!((fallback.start_ms, fallback.end_ms), (200, 3_000));
  assert_eq!(fallback.text, "two three");
  // Its range names no token, so none gets a time from its wide span.
  assert!(t.tokens[fallback.tokens.clone()].is_empty());

  // Timed utterances keep their own token times, and no text is dropped.
  let timed: Vec<_> = got.iter().filter(|u| u.speaker.is_some()).collect();
  assert_eq!(timed.iter().map(|u| t.tokens[u.tokens.start].start_ms).collect::<Vec<_>>(), [0, 600]);
  let texts: Vec<_> = got.iter().map(|u| u.text.as_str()).collect();
  assert_eq!(texts, ["one", "two three", "four"]);

  // Words come from the tokens only, never from the fallback's span.
  let words = t.words();
  assert_eq!(
    words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
    ["one", "two", "three", "four"]
  );
  assert!(words.iter().all(|w| w.start_ms < 3_000));
}

#[test]
fn silent_and_event_only_transcripts_keep_events() {
  let silent = Transcript::default();
  assert!(silent.utterances(&[]).is_empty());
  assert!(silent.words().is_empty());

  let mut event_only = Transcript::default();
  event_only.events = vec![event("laughter", 0, 400, None)];
  assert!(event_only.text.is_empty());
  assert!(event_only.utterances.is_empty());
  assert!(event_only.utterances(&[]).is_empty());
  assert_eq!(event_only.events, [event("laughter", 0, 400, None)]);
  assert!(event_only.words().is_empty());
}

#[test]
fn overlapping_speakers_keep_their_order_and_ids() {
  let tokens = vec![token(0, "▁first", 0), token(1, "▁second", 0), token(2, "▁third", 500)];
  let utterances = vec![
    utterance(Some(0), 0, 1_000, "first", 0..1),
    utterance(Some(1), 0, 1_000, "second", 1..2),
    utterance(Some(2), 500, 1_500, "third", 2..3),
  ];
  let t = transcript(tokens, utterances, vec![]);

  let got = t.utterances(&[]);
  assert_eq!(got, t.utterances);
  assert_eq!(got.len(), 3);
  assert_eq!(got.iter().map(|u| u.speaker).collect::<Vec<_>>(), [Some(0), Some(1), Some(2)]);
  // Talking at the same time does not merge them.
  assert_eq!(got[0].start_ms, got[1].start_ms);
  assert_ne!(got[0].speaker, got[1].speaker);
}

mod hub_models {
  #![cfg(feature = "hub")]

  use wavo::hub::{MODELS, best_for, lookup};

  const LANGUAGES: [&str; 5] = ["en", "ru", "es", "ja", "zh"];

  #[test]
  fn translation_models_never_win_a_speech_language() {
    assert!(MODELS.iter().any(|m| m.translation()), "the catalog has translation models");
    for language in LANGUAGES {
      let best = best_for(language);
      if let Some(best) = best {
        assert!(!best.translation(), "{language}: {} translates text", best.name);
      }
      for m in MODELS.iter().filter(|m| m.translation()) {
        assert_ne!(best.map(|b| b.name), Some(m.name), "{language}: {}", m.name);
      }
    }
  }

  #[test]
  fn translation_models_run_no_speech_program() {
    for m in MODELS.iter().filter(|m| m.translation()) {
      assert!(!m.neural_engine(), "{}", m.name);
      assert!(!m.diarization(), "{}", m.name);
      assert!(!m.vad(), "{}", m.name);
      assert!(!m.speakers(), "{}", m.name);
    }
  }

  #[test]
  fn moss_transcribes_speakers_without_translating() {
    let moss = lookup("moss-transcribe").unwrap();
    assert!(moss.speakers());
    assert!(!moss.translation());
  }
}
