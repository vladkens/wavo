// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Round-trip contracts of the subtitle renderers: cue provenance, overlap order, reflow and
//! escaping (`WAVO-228`).

use wavo::Utterance;

use crate::subtitles::{Cue, srt, time, utterance_cues, vtt};

/// A parsed cue: its span in milliseconds and its text, lines joined by `\n`.
type Parsed = (u32, u32, String);

/// Cues of one utterance of `text` over `[start, end)`.
fn cue_of(text: &str, start: u32, end: u32) -> Vec<Cue> {
  let mut u = Utterance::default();
  (u.start_ms, u.end_ms, u.text) = (start, end, text.into());
  utterance_cues(&[u])
}

/// Utterances over `spans`, each text prefixed with its source ID (`U0: `, `U1: `...).
fn utterances(spans: &[(u32, u32)]) -> Vec<Utterance> {
  spans
    .iter()
    .enumerate()
    .map(|(i, &(start_ms, end_ms))| {
      let mut u = Utterance::default();
      (u.speaker, u.start_ms, u.end_ms) = (Some((i % 2) as u32), start_ms, end_ms);
      (u.text, u.tokens) = (format!("U{i}: phrase {i}"), i..i + 1);
      u
    })
    .collect()
}

/// SRT cues as spans and text, its lines joined by `\n`.
fn parse_srt(text: &str) -> Vec<Parsed> {
  text
    .split("\n\n")
    .filter(|block| !block.trim().is_empty())
    .map(|block| {
      let mut lines = block.lines();
      let (start, end) = span(lines.nth(1).expect("a cue index and time line"));
      (start, end, lines.collect::<Vec<_>>().join("\n"))
    })
    .collect()
}

/// WebVTT cues as spans and text, its lines joined by `\n` and entity references resolved.
fn parse_vtt(text: &str) -> Vec<Parsed> {
  text
    .strip_prefix("WEBVTT")
    .expect("a WebVTT header")
    .trim_start_matches('\n')
    .split("\n\n")
    .filter(|block| !block.trim().is_empty())
    .map(|block| {
      let mut lines = block.lines();
      let first = lines.next().expect("a cue");
      // A cue may name itself on the line before its times.
      let times = if first.contains(" --> ") { first } else { lines.next().expect("times") };
      let (start, end) = span(times);
      (start, end, lines.map(unescape).collect::<Vec<_>>().join("\n"))
    })
    .collect()
}

/// The start and end of a cue's time line, in milliseconds.
fn span(line: &str) -> (u32, u32) {
  let (start, rest) = line.split_once(" --> ").expect("a cue time line");
  let end = rest.split_whitespace().next().expect("an end time");
  (millis(start), millis(end))
}

/// `hh:mm:ss,msc` or `hh:mm:ss.msc` in milliseconds.
fn millis(stamp: &str) -> u32 {
  let stamp = stamp.replace(',', ".");
  let (clock, msc) = stamp.split_once('.').expect("a time with milliseconds");
  let secs: u32 = clock.split(':').fold(0, |acc, part| acc * 60 + part.parse::<u32>().unwrap());
  secs * 1000 + msc.parse::<u32>().unwrap()
}

/// `text` with WebVTT's `&amp;`, `&lt;` and `&gt;` resolved, left to right so a doubled reference
/// stays one.
fn unescape(text: &str) -> String {
  const KNOWN: [(&str, char); 3] = [("&amp;", '&'), ("&lt;", '<'), ("&gt;", '>')];
  let mut out = String::with_capacity(text.len());
  let mut rest = text;
  while let Some(i) = rest.find('&') {
    out.push_str(&rest[..i]);
    rest = &rest[i..];
    match KNOWN.into_iter().find(|&(entity, _)| rest.starts_with(entity)) {
      Some((entity, c)) => {
        out.push(c);
        rest = &rest[entity.len()..];
      }
      None => {
        out.push('&');
        rest = &rest[1..];
      }
    }
  }
  out.push_str(rest);
  out
}

/// `text` without whitespace: what a reflow may move but never lose.
fn flat(text: &str) -> String {
  text.chars().filter(|c| !c.is_whitespace()).collect()
}

#[test]
fn times_round_trip() {
  for ms in [0, 1, 999, 1000, 59_999, 60_000, 3_599_999, 3_600_000, 86_399_999, u32::MAX] {
    assert_eq!(millis(&time(ms, ',')), ms);
    assert_eq!(millis(&time(ms, '.')), ms);
  }
  assert_eq!(time(0, ','), "00:00:00,000");
  assert_eq!(time(3_600_000, '.'), "01:00:00.000");
}

/// Each cue keeps its source utterance's ID, span and text, and no cue is added or dropped.
#[test]
fn utterance_ids_and_spans_survive_round_trip() {
  let source = utterances(&[(0, 1200), (1200, 2500), (2500, 4100), (4100, 9000)]);
  let cues = utterance_cues(&source);
  assert_eq!(cues.len(), source.len());
  for (cue, u) in cues.iter().zip(&source) {
    assert_eq!((cue.start, cue.end), (u.start_ms, u.end_ms));
    assert_eq!(cue.text, u.text);
    assert_eq!(cue.tokens, u.tokens);
    assert!(cue.words.is_empty());
  }
  for parsed in [parse_srt(&srt(&cues)), parse_vtt(&vtt(&cues))] {
    assert_eq!(parsed.len(), source.len());
    for ((start, end, text), u) in parsed.iter().zip(&source) {
      assert_eq!((*start, *end), (u.start_ms, u.end_ms));
      assert_eq!(text, &u.text);
    }
  }
}

/// Speakers who talk at once (or over each other) keep their own cues, in the original order.
#[test]
fn overlapping_speakers_stay_distinct_in_order() {
  // Speaker 1 talks over speaker 0, and speaker 2 shares speaker 0's exact span.
  let source = utterances(&[(0, 2000), (1000, 3000), (0, 2000)]);
  let cues = utterance_cues(&source);
  for parsed in [parse_srt(&srt(&cues)), parse_vtt(&vtt(&cues))] {
    let spans: Vec<(u32, u32)> = parsed.iter().map(|(s, e, _)| (*s, *e)).collect();
    let texts: Vec<&str> = parsed.iter().map(|(_, _, t)| t.as_str()).collect();
    assert_eq!(spans, [(0, 2000), (1000, 3000), (0, 2000)]);
    assert_eq!(texts, ["U0: phrase 0", "U1: phrase 1", "U2: phrase 2"]);
  }
}

/// Wide letters, combining marks and unbreakable runs reflow without a panic or a lost character.
#[test]
fn reflow_keeps_every_character() {
  let cases = [
    // Wide CJK letters, broken between letters.
    "我们今天讨论的问题非常重要，需要认真对待。".repeat(4),
    // Combining marks stay on their base letter, never at the start of a line.
    "か\u{3099}".repeat(20),
    // Nothing to break at: a long URL and a long name stay whole.
    format!("https://example.com/{}?a=1&b=2", "segment/".repeat(12)),
    "Wolfeschlegelsteinhausenbergerdorff".repeat(2),
  ];
  let parsers: [fn(&str) -> Vec<Parsed>; 2] = [parse_srt, parse_vtt];
  for text in cases {
    let cues = cue_of(&text, 0, 2000);
    for (rendered, parse) in [srt(&cues), vtt(&cues)].into_iter().zip(parsers) {
      let parsed = parse(&rendered);
      assert_eq!(parsed.len(), 1, "{rendered}");
      let (start, end, back) = &parsed[0];
      assert_eq!((*start, *end), (0, 2000));
      assert_eq!(flat(back), flat(&text));
      assert!(back.lines().all(|l| !l.starts_with('\u{3099}')));
    }
  }
}

/// VTT escapes markup and ampersands once and parses back to the same dialogue; SRT writes it
/// as it is.
#[test]
fn vtt_escapes_markup_and_round_trips() {
  let cues = cue_of("<v Speaker>A & B</v>", 0, 1500);
  assert_eq!(
    vtt(&cues),
    "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\n&lt;v Speaker&gt;A &amp; B&lt;/v&gt;\n\n"
  );
  assert_eq!(parse_vtt(&vtt(&cues)), [(0, 1500, "<v Speaker>A & B</v>".to_string())]);
  assert_eq!(srt(&cues), "1\n00:00:00,000 --> 00:00:01,500\n<v Speaker>A & B</v>\n\n");
  assert_eq!(parse_srt(&srt(&cues)), [(0, 1500, "<v Speaker>A & B</v>".to_string())]);
  // A reference already in the text is escaped once and comes back as it was.
  let cues = cue_of("A &amp; B", 0, 1000);
  assert!(vtt(&cues).contains("A &amp;amp; B"));
  assert_eq!(parse_vtt(&vtt(&cues)), [(0, 1000, "A &amp; B".to_string())]);
}

/// Zero-length and backwards spans render as they are (never negative), with no made-up words.
#[test]
fn zero_and_partial_spans_render_without_underflow() {
  let mut zero = Utterance::default();
  (zero.start_ms, zero.end_ms, zero.text) = (1000, 1000, "zero".into());
  let mut partial = Utterance::default();
  (partial.start_ms, partial.end_ms, partial.text) = (2000, 1500, "partial".into());
  let cues = utterance_cues(&[zero, partial]);
  assert!(cues.iter().all(|c| c.words.is_empty()));
  assert_eq!(
    cues.iter().map(|c| (c.start, c.end)).collect::<Vec<_>>(),
    [(1000, 1000), (2000, 2000)]
  );
  let rendered = srt(&cues);
  assert_eq!(rendered, srt(&cues));
  assert_eq!(
    rendered,
    "1\n00:00:01,000 --> 00:00:01,000\nzero\n\n2\n00:00:02,000 --> 00:00:02,000\npartial\n\n"
  );
  for parsed in [parse_srt(&rendered), parse_vtt(&vtt(&cues))] {
    let spans: Vec<(u32, u32)> = parsed.iter().map(|(s, e, _)| (*s, *e)).collect();
    assert_eq!(spans, [(1000, 1000), (2000, 2000)]);
    assert!(parsed.iter().all(|(s, e, _)| e >= s));
  }
}
