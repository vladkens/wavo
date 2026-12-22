// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Regex-free streaming and batch parser for MOSS-Transcribe-Diarize transcripts.
//!
//! Follows OpenMOSS's official `[start][Sxx]text[end]` grammar from
//! `moss_transcribe_diarize/transcript_parser.py` in `OpenMOSS/MOSS-Transcribe-Diarize`
//! (Apache-2.0). Accepts both decimal-second timestamps (`[0.48]`, `[12.26]`) emitted by the
//! official model and colon timestamps (`[00:00:00.320]`, `[01:05.5]`).
//!
//! All times are stored in integer milliseconds from the start of the audio at
//! [`Granularity::Segment`] precision; word-level times are never synthesized. Speaker labels
//! (`[S01]`, `[S02]`, ...) are tentative anonymous indices valid only within one recording.
//! Acoustic event annotations (`[laughter]`, `(applause)`, `<|music|>`, ...) are extracted into
//! [`Segment::events`] separately from spoken [`Segment::text`].

use std::collections::HashMap;

use crate::{AcousticEvent, Token, Transcript, Turn, Utterance};

const MAX_TIMESTAMP_CHARS: usize = 32;
const MAX_SPEAKER_CHARS: usize = 16;

/// Resolution of the timestamps carried by a [`Segment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Granularity {
  /// Only segment start and end times exist; no word-level alignment.
  Segment,
}

/// Tentative anonymous speaker label emitted by MOSS (for example `[S01]` -> `SpeakerId(1)`).
///
/// Relative to a single audio input; not a character name or cross-recording identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SpeakerId(pub u32);

impl SpeakerId {
  /// Parses a label such as `"S01"` or `"S2"` (no surrounding brackets).
  pub fn parse(label: &str) -> Option<Self> {
    let digits = label.strip_prefix('S')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
      return None;
    }
    digits.parse::<u32>().ok().map(Self)
  }
}

/// Delimiter style of an extracted non-speech acoustic event annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventKind {
  /// Square-bracket tag such as `[laughter]` or `[music]`.
  Bracket,
  /// Parenthetical tag such as `(applause)`.
  Paren,
  /// Special control-style tag such as `<|laughter|>`.
  Special,
}

/// Acoustic event annotation separated from spoken dialogue text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Event {
  pub kind: EventKind,
  /// Inner label without delimiters, trimmed.
  pub label: String,
}

/// One completed speaker-attributed transcript segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Segment {
  /// Segment start time in milliseconds from the start of the audio.
  pub start_ms: u32,
  /// Segment end time in milliseconds from the start of the audio (`>= start_ms`).
  pub end_ms: u32,
  /// Tentative anonymous speaker label from `[Sxx]`.
  pub speaker: SpeakerId,
  /// Timestamp granularity (always [`Granularity::Segment`]).
  pub granularity: Granularity,
  /// Spoken dialogue text with acoustic event tags removed.
  pub text: String,
  /// Acoustic event annotations found inside the segment body, in order.
  pub events: Vec<Event>,
}

/// Options controlling [`StreamParser`] and [`parse_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParseOptions {
  /// Trim leading/trailing whitespace from spoken dialogue text.
  pub strip_text: bool,
  /// Drop segments that have neither dialogue text nor acoustic events.
  pub skip_empty: bool,
  /// Upper bound in milliseconds; timestamps above it are rejected.
  pub max_duration_ms: Option<u32>,
  /// Suppress consecutive identical `(speaker, text)` segments after this count and flag a loop.
  pub max_repeats: Option<usize>,
}

impl Default for ParseOptions {
  fn default() -> Self {
    Self { strip_text: true, skip_empty: true, max_duration_ms: None, max_repeats: None }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
  SeekStart,
  ReadStart,
  ExpectSpeakerOpen,
  ReadSpeaker,
  ReadText,
  ReadEnd,
  AfterEnd,
}

/// Maximum consecutive identical `(speaker, text, events)` segments for ordinary spaced speech
/// before flagging a repetition loop.
const MAX_SPOKEN_REPEATS: usize = 8;
/// Maximum duration (ms) of a segment treated as a rapid-fire degenerate repeat.
const RAPID_REPEAT_DUR_MS: u32 = 500;
/// Maximum gap (ms) between consecutive identical segments treated as a rapid-fire loop.
const RAPID_REPEAT_GAP_MS: u32 = 500;

/// True when `text` contains only ellipsis/dot punctuation and whitespace.
pub(crate) fn is_ellipsis_only(text: &str) -> bool {
  let t = text.trim();
  !t.is_empty() && t.chars().all(|c| matches!(c, '.' | '…' | '。' | ' ' | '\t'))
}

/// Streaming character-by-character parser for `[start][Sxx]text[end]` output.
///
/// Mirrors the 7-state machine of OpenMOSS's `TranscriptStreamParser`: a segment is emitted only
/// once its closing `[end]` timestamp is confirmed by the next `[` or by [`StreamParser::close`].
pub(crate) struct StreamParser {
  opts: ParseOptions,
  state: State,
  token: String,
  text: String,
  pending_after_end: String,
  start_ms: Option<u32>,
  end_ms: Option<u32>,
  end_token: String,
  speaker: Option<SpeakerId>,
  last_sig: Option<(SpeakerId, String, Vec<String>)>,
  last_end_ms: Option<u32>,
  repeat_run: usize,
  rapid_run: bool,
  loop_detected: bool,
}

impl StreamParser {
  pub fn new(opts: ParseOptions) -> Self {
    Self {
      opts,
      state: State::SeekStart,
      token: String::new(),
      text: String::new(),
      pending_after_end: String::new(),
      start_ms: None,
      end_ms: None,
      end_token: String::new(),
      speaker: None,
      last_sig: None,
      last_end_ms: None,
      repeat_run: 0,
      rapid_run: false,
      loop_detected: false,
    }
  }

  /// Clears active segment buffers while keeping repetition-tracking history.
  fn reset_segment(&mut self) {
    self.state = State::SeekStart;
    self.token.clear();
    self.text.clear();
    self.pending_after_end.clear();
    self.start_ms = None;
    self.end_ms = None;
    self.end_token.clear();
    self.speaker = None;
  }

  /// Resets the parser completely, including repetition-tracking state.
  #[allow(dead_code)]
  pub fn reset(&mut self) {
    self.reset_segment();
    self.last_sig = None;
    self.last_end_ms = None;
    self.repeat_run = 0;
    self.rapid_run = false;
    self.loop_detected = false;
  }

  /// Returns `true` if [`ParseOptions::max_repeats`] suppressed a repetition loop.
  pub fn loop_detected(&self) -> bool {
    self.loop_detected
  }

  /// Consumes a chunk of text and returns any newly completed segments.
  pub fn feed(&mut self, chunk: &str) -> Vec<Segment> {
    let mut out = Vec::new();
    for ch in chunk.chars() {
      match self.state {
        State::SeekStart => self.seek_start(ch),
        State::ReadStart => self.read_start(ch),
        State::ExpectSpeakerOpen => self.expect_speaker_open(ch),
        State::ReadSpeaker => self.read_speaker(ch),
        State::ReadText => self.read_text(ch),
        State::ReadEnd => self.read_end(ch),
        State::AfterEnd => self.after_end(ch, &mut out),
      }
    }
    out
  }

  /// Finishes the stream, emitting a trailing complete segment if one awaits confirmation.
  pub fn close(&mut self) -> Vec<Segment> {
    let mut out = Vec::new();
    if self.state == State::AfterEnd {
      self.emit_segment(&mut out);
    }
    self.reset_segment();
    out
  }

  fn seek_start(&mut self, ch: char) {
    if ch == '[' {
      self.token.clear();
      self.state = State::ReadStart;
    }
  }

  fn read_start(&mut self, ch: char) {
    if ch == ']' {
      match self.valid_timestamp(&self.token) {
        Some(ms) => {
          self.start_ms = Some(ms);
          self.state = State::ExpectSpeakerOpen;
          self.token.clear();
        }
        None => self.reset_segment(),
      }
      return;
    }
    if is_timestamp_char(ch) && self.token.len() < MAX_TIMESTAMP_CHARS {
      self.token.push(ch);
      return;
    }
    self.reset_segment();
    if ch == '[' {
      self.state = State::ReadStart;
    }
  }

  fn expect_speaker_open(&mut self, ch: char) {
    if ch == '[' {
      self.token.clear();
      self.state = State::ReadSpeaker;
    } else if !ch.is_whitespace() {
      self.reset_segment();
    }
  }

  fn read_speaker(&mut self, ch: char) {
    if ch == ']' {
      match SpeakerId::parse(&self.token) {
        Some(speaker) => {
          self.speaker = Some(speaker);
          self.text.clear();
          self.state = State::ReadText;
          self.token.clear();
        }
        None => self.reset_segment(),
      }
      return;
    }
    if is_speaker_char(ch) && self.token.len() < MAX_SPEAKER_CHARS {
      self.token.push(ch);
      return;
    }
    self.reset_segment();
    if ch == '[' {
      self.state = State::ReadStart;
    }
  }

  fn read_text(&mut self, ch: char) {
    if ch == '[' {
      self.token.clear();
      self.state = State::ReadEnd;
    } else {
      self.text.push(ch);
    }
  }

  fn read_end(&mut self, ch: char) {
    if ch == ']' {
      let valid = self
        .valid_timestamp(&self.token)
        .filter(|&end| self.start_ms.is_some_and(|start| end >= start));
      if let Some(end) = valid {
        self.end_ms = Some(end);
        self.end_token.clear();
        self.end_token.push_str(&self.token);
        self.pending_after_end.clear();
        self.state = State::AfterEnd;
      } else {
        self.text.push('[');
        self.text.push_str(&self.token);
        self.text.push(']');
        self.state = State::ReadText;
      }
      self.token.clear();
      return;
    }
    if is_timestamp_char(ch) && self.token.len() < MAX_TIMESTAMP_CHARS {
      self.token.push(ch);
      return;
    }
    if ch == '[' {
      self.text.push('[');
      self.text.push_str(&self.token);
      self.token.clear();
      return;
    }
    self.text.push('[');
    self.text.push_str(&self.token);
    self.text.push(ch);
    self.token.clear();
    self.state = State::ReadText;
  }

  fn after_end(&mut self, ch: char, out: &mut Vec<Segment>) {
    if ch == '[' {
      self.emit_segment(out);
      self.token.clear();
      self.state = State::ReadStart;
      return;
    }
    if ch.is_whitespace() {
      self.pending_after_end.push(ch);
      return;
    }
    self.text.push('[');
    self.text.push_str(&self.end_token);
    self.text.push(']');
    self.text.push_str(&self.pending_after_end);
    self.text.push(ch);
    self.pending_after_end.clear();
    self.end_ms = None;
    self.end_token.clear();
    self.state = State::ReadText;
  }

  fn valid_timestamp(&self, raw: &str) -> Option<u32> {
    let ms = parse_timestamp_ms(raw)?;
    if self.opts.max_duration_ms.is_some_and(|max| ms > max) {
      return None;
    }
    Some(ms)
  }

  fn emit_segment(&mut self, out: &mut Vec<Segment>) {
    let (Some(start_ms), Some(end_ms), Some(speaker)) = (self.start_ms, self.end_ms, self.speaker)
    else {
      self.reset_segment();
      return;
    };
    let (mut text, events) = split_events(&self.text, self.opts.strip_text);
    if self.opts.strip_text {
      text = text.trim().to_string();
    }
    self.reset_segment();
    if text.is_empty() && events.is_empty() && self.opts.skip_empty {
      return;
    }
    if let Some(limit) = self.opts.max_repeats {
      let sig = (speaker, text.clone(), events.iter().map(|e| e.label.clone()).collect());
      let degenerate = is_ellipsis_only(&text) || text.is_empty();
      let dur = end_ms.saturating_sub(start_ms);
      if self.last_sig.as_ref() == Some(&sig) {
        let gap = self.last_end_ms.map_or(u32::MAX, |prev| start_ms.saturating_sub(prev));
        let rapid_step = dur <= RAPID_REPEAT_DUR_MS && gap <= RAPID_REPEAT_GAP_MS;
        self.rapid_run = self.rapid_run && rapid_step;
        self.repeat_run += 1;
        self.last_end_ms = Some(end_ms);
        let effective_limit =
          if degenerate || self.rapid_run { limit } else { limit.max(MAX_SPOKEN_REPEATS) };
        if self.repeat_run > effective_limit {
          self.loop_detected = true;
          return;
        }
      } else {
        self.last_sig = Some(sig);
        self.repeat_run = 1;
        self.rapid_run = dur <= RAPID_REPEAT_DUR_MS;
        self.last_end_ms = Some(end_ms);
      }
    }
    out.push(Segment {
      start_ms,
      end_ms,
      speaker,
      granularity: Granularity::Segment,
      text,
      events,
    });
  }
}

/// Parses a complete MOSS transcript using [`ParseOptions::default`].
#[allow(dead_code)]
pub(crate) fn parse(text: &str) -> Vec<Segment> {
  parse_with(text, ParseOptions::default())
}

/// Parses a complete MOSS transcript using `opts`.
#[allow(dead_code)]
pub(crate) fn parse_with(text: &str, opts: ParseOptions) -> Vec<Segment> {
  let mut parser = StreamParser::new(opts);
  let mut out = parser.feed(text);
  out.extend(parser.close());
  out
}

/// Maps parsed speaker IDs to 0-based indices (`S01` -> `0`, `S02` -> `1`, or dense first-seen
/// indices when `S00` appears).
fn resolve_speaker(speaker: SpeakerId, has_zero: bool, map: &mut HashMap<SpeakerId, u32>) -> u32 {
  if has_zero {
    let next = map.len() as u32;
    *map.entry(speaker).or_insert(next)
  } else {
    speaker.0 - 1
  }
}

/// Converts parsed segments into Wavo's 0-based [`Turn`]s.
///
/// Segments with zero length (`start_ms == end_ms`) are skipped. When all speakers are 1-based
/// (`S01`, `S02`, ...), `S01` maps to `0`, `S02` to `1`, and so on; if `S00` appears, speakers are
/// assigned dense 0-based indices in order of first appearance so `S00` and `S01` do not collide.
#[allow(dead_code)]
pub(crate) fn to_turns(segments: &[Segment]) -> Vec<Turn> {
  let has_zero = segments.iter().any(|s| s.speaker.0 == 0);
  let mut map: HashMap<SpeakerId, u32> = HashMap::new();
  let mut out = Vec::new();
  for seg in segments {
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let speaker = resolve_speaker(seg.speaker, has_zero, &mut map);
    out.push(Turn { speaker, start_ms: seg.start_ms, end_ms: seg.end_ms });
  }
  out
}

/// Converts parsed segments into a [`Transcript`] using segment-level tokens, native
/// [`Utterance`]s, and separated [`AcousticEvent`]s.
///
/// Spoken dialogue text is joined with spaces while acoustic events stay out of
/// [`Transcript::text`] and are returned in [`Transcript::events`]. Each non-empty dialogue
/// segment becomes one [`Token`] (at segment `start_ms`, with a leading space after the first
/// segment so [`Transcript::words`] preserves segment boundaries) and one [`Utterance`] carrying
/// the segment's exact `[start_ms, end_ms]` and 0-based speaker index; word-level timestamps are
/// never invented.
///
/// When `renumber_first_seen` is `true`, speakers are assigned dense 0-based indices in order of
/// first appearance (single-window output). Pass `false` when speaker IDs have already been
/// reconciled across windows.
pub(crate) fn to_transcript_with(
  segments: &[Segment],
  language: Option<String>,
  renumber_first_seen: bool,
) -> Transcript {
  let sorted_buf: Vec<Segment>;
  let segments =
    if segments.windows(2).any(|w| (w[0].start_ms, w[0].end_ms) > (w[1].start_ms, w[1].end_ms)) {
      let mut v = segments.to_vec();
      v.sort_by_key(|s| (s.start_ms, s.end_ms));
      sorted_buf = v;
      &sorted_buf
    } else {
      segments
    };
  let has_zero = renumber_first_seen || segments.iter().any(|s| s.speaker.0 == 0);
  let mut map: HashMap<SpeakerId, u32> = HashMap::new();
  let mut text = String::new();
  let mut tokens = Vec::new();
  let mut utterances = Vec::new();
  let mut events = Vec::new();
  for seg in segments {
    let speaker = Some(resolve_speaker(seg.speaker, has_zero, &mut map));
    for ev in &seg.events {
      events.push(AcousticEvent {
        start_ms: seg.start_ms,
        end_ms: seg.end_ms,
        speaker,
        label: ev.label.clone(),
      });
    }
    if seg.text.is_empty() {
      continue;
    }
    let piece = if text.is_empty() {
      seg.text.clone()
    } else {
      text.push(' ');
      format!(" {}", seg.text)
    };
    text.push_str(&seg.text);
    let idx = tokens.len();
    tokens.push(Token { id: 0, piece, start_ms: seg.start_ms });
    utterances.push(Utterance {
      speaker,
      start_ms: seg.start_ms,
      end_ms: seg.end_ms,
      text: seg.text.clone(),
      tokens: idx..idx + 1,
    });
  }
  Transcript { text, tokens, language, utterances, events }
}

/// Converts parsed segments into a [`Transcript`], keeping reconciled 1-based global speaker IDs
/// (`S01` -> `0`, `S02` -> `1`, or dense first-seen indices when `S00` appears).
pub(crate) fn to_transcript(segments: &[Segment], language: Option<String>) -> Transcript {
  to_transcript_with(segments, language, false)
}

fn is_timestamp_char(ch: char) -> bool {
  ch.is_ascii_digit() || ch == '.' || ch == ':'
}

fn is_speaker_char(ch: char) -> bool {
  ch == 'S' || ch.is_ascii_digit()
}

/// Parses a decimal-second timestamp (`"0.48"`, `"12"`) or colon timestamp (`"01:02.345"`,
/// `"00:01:02.345"`) into exact integer milliseconds, rounding the 4th fractional digit half up.
fn parse_timestamp_ms(raw: &str) -> Option<u32> {
  if raw.is_empty() || raw.len() > MAX_TIMESTAMP_CHARS {
    return None;
  }
  let (whole_part, frac_part) = match raw.split_once('.') {
    Some((w, f)) => {
      if f.contains('.') || !f.bytes().all(|b| b.is_ascii_digit()) {
        return None;
      }
      (w, f)
    }
    None => (raw, ""),
  };
  if whole_part.is_empty() && frac_part.is_empty() {
    return None;
  }
  let total_secs: u64 = if whole_part.contains(':') {
    let mut parts = whole_part.split(':');
    let a = parse_digits(parts.next()?)?;
    let b = parse_digits(parts.next()?)?;
    match (parts.next(), parts.next()) {
      (None, _) => {
        if b >= 60 {
          return None;
        }
        a.checked_mul(60)?.checked_add(b)?
      }
      (Some(c_str), None) => {
        let c = parse_digits(c_str)?;
        if b >= 60 || c >= 60 {
          return None;
        }
        a.checked_mul(3600)?.checked_add(b.checked_mul(60)?)?.checked_add(c)?
      }
      (Some(_), Some(_)) => return None,
    }
  } else if whole_part.is_empty() {
    0
  } else {
    parse_digits(whole_part)?
  };
  let ms_frac = parse_frac_ms(frac_part);
  let total_ms = total_secs.checked_mul(1000)?.checked_add(ms_frac)?;
  u32::try_from(total_ms).ok()
}

fn parse_digits(s: &str) -> Option<u64> {
  if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
    return None;
  }
  s.parse::<u64>().ok()
}

fn parse_frac_ms(frac: &str) -> u64 {
  let b = frac.as_bytes();
  let mut ms = 0u64;
  for i in 0..3 {
    ms = ms * 10 + b.get(i).map_or(0, |&d| (d - b'0') as u64);
  }
  if b.get(3).is_some_and(|&d| d >= b'5') {
    ms += 1;
  }
  ms
}

/// Extracts `[...]`, `(...)`, and `<|...|>` acoustic event annotations from a segment body.
///
/// Unclosed delimiters remain in the dialogue text. Square-bracket tokens without letters (such
/// as a rejected numeric timestamp `[2.0]`) and speaker labels (`[S01]`) are left as text.
fn split_events(raw: &str, collapse_ws: bool) -> (String, Vec<Event>) {
  let mut text = String::with_capacity(raw.len());
  let mut events = Vec::new();
  let chars: Vec<(usize, char)> = raw.char_indices().collect();
  let mut i = 0;

  while i < chars.len() {
    let (byte_pos, ch) = chars[i];
    if ch == '<' && chars.get(i + 1).is_some_and(|&(_, c)| c == '|') {
      if let Some((end_idx, label)) = find_special_tag(&chars, i) {
        let label = label.trim();
        if !label.is_empty() {
          events.push(Event { kind: EventKind::Special, label: label.to_string() });
          if collapse_ws {
            push_separator(&mut text);
          }
          i = end_idx + 1;
          continue;
        }
      }
    } else if ch == '[' || ch == '(' {
      let (close, kind) =
        if ch == '[' { (']', EventKind::Bracket) } else { (')', EventKind::Paren) };
      if let Some(end_idx) = find_closing(&chars, i + 1, close) {
        let inner = &raw[byte_pos + 1..chars[end_idx].0];
        let trimmed = inner.trim();
        if is_event_label(kind, trimmed) {
          events.push(Event { kind, label: trimmed.to_string() });
          if collapse_ws {
            push_separator(&mut text);
          }
          i = end_idx + 1;
          continue;
        }
      }
    }

    if collapse_ws && ch.is_whitespace() {
      push_separator(&mut text);
    } else {
      text.push(ch);
    }
    i += 1;
  }

  if collapse_ws {
    cleanup_spacing(&mut text);
  }
  (text, events)
}

fn find_closing(chars: &[(usize, char)], start: usize, close: char) -> Option<usize> {
  let open = if close == ']' { '[' } else { '(' };
  for (idx, &(_, ch)) in chars.iter().enumerate().skip(start) {
    if ch == close {
      return Some(idx);
    }
    if ch == open || ch == '\n' {
      return None;
    }
  }
  None
}

fn find_special_tag(chars: &[(usize, char)], start: usize) -> Option<(usize, String)> {
  let mut label = String::new();
  let mut i = start + 2;
  while i + 1 < chars.len() {
    let ch = chars[i].1;
    if ch == '|' && chars[i + 1].1 == '>' {
      return Some((i + 1, label));
    }
    if ch == '<' || ch == '\n' {
      return None;
    }
    label.push(ch);
    i += 1;
  }
  None
}

fn is_event_label(kind: EventKind, label: &str) -> bool {
  if label.is_empty() {
    return false;
  }
  if kind == EventKind::Bracket && SpeakerId::parse(label).is_some() {
    return false;
  }
  label.chars().any(char::is_alphabetic)
}

fn push_separator(out: &mut String) {
  if !out.is_empty() && !out.ends_with(' ') {
    out.push(' ');
  }
}

fn cleanup_spacing(text: &mut String) {
  let trimmed = text.trim();
  let mut out = String::with_capacity(trimmed.len());
  for ch in trimmed.chars() {
    if matches!(ch, ',' | '.' | '!' | '?' | ';' | ':') && out.ends_with(' ') {
      out.pop();
    }
    out.push(ch);
  }
  *text = out;
}

#[cfg(test)]
mod tests {
  use super::*;

  fn seg(start_ms: u32, end_ms: u32, speaker: u32, text: &str) -> Segment {
    Segment {
      start_ms,
      end_ms,
      speaker: SpeakerId(speaker),
      granularity: Granularity::Segment,
      text: text.to_string(),
      events: Vec::new(),
    }
  }

  #[test]
  fn valid_single_and_multi_speaker_formats() {
    let hhmmss = "[00:00:00.320][S01]Hello world.[00:00:02.220]";
    assert_eq!(parse(hhmmss), [seg(320, 2220, 1, "Hello world.")]);

    let decimal = "[0.48][S01]Welcome everyone[1.66]\
      [12.26][S02]The new transcription pipeline is ready[13.81]\
      [14.36][S01]Great, include the diarization results[18.76]";
    let got = parse(decimal);
    assert_eq!(
      got,
      [
        seg(480, 1660, 1, "Welcome everyone"),
        seg(12_260, 13_810, 2, "The new transcription pipeline is ready"),
        seg(14_360, 18_760, 1, "Great, include the diarization results"),
      ]
    );
    assert!(got.iter().all(|s| s.granularity == Granularity::Segment));

    let mmss = "[01:05.5][S03]Minute second format[01:07.25]";
    assert_eq!(parse(mmss), [seg(65_500, 67_250, 3, "Minute second format")]);

    let spaced = "[0.10]  [S01]Spaced opener[0.90]   \n";
    assert_eq!(parse(spaced), [seg(100, 900, 1, "Spaced opener")]);

    // Fractional rounding avoids float drift and rounds half up at the 4th digit.
    assert_eq!(parse_timestamp_ms("0.1235"), Some(124));
    assert_eq!(parse_timestamp_ms("1.9999"), Some(2000));
  }

  #[test]
  fn overlapping_and_non_monotonic_starts_are_preserved() {
    let input = "[0.00][S01]I was saying[3.50][1.20][S02]Sorry to interrupt[2.40]\
      [00:00:02.000][S01]No worries[00:00:04.100]";
    let got = parse(input);
    assert_eq!(
      got,
      [
        seg(0, 3500, 1, "I was saying"),
        seg(1200, 2400, 2, "Sorry to interrupt"),
        seg(2000, 4100, 1, "No worries"),
      ]
    );
    let turns = to_turns(&got);
    assert_eq!(
      turns,
      [
        Turn { speaker: 0, start_ms: 0, end_ms: 3500 },
        Turn { speaker: 1, start_ms: 1200, end_ms: 2400 },
        Turn { speaker: 0, start_ms: 2000, end_ms: 4100 },
      ]
    );
  }

  #[test]
  fn malformed_and_unfinished_markers() {
    // Truncated end timestamp.
    assert!(parse("[0.5][S01]Hello[1.2").is_empty());
    // Bad speaker labels.
    assert!(parse("[0.5][Alice]Hello[1.2]").is_empty());
    assert!(parse("[0.5][S]Hello[1.2]").is_empty());
    assert!(parse("[0.5][S1a]Hello[1.2]").is_empty());
    // Unclosed '[' inside body does not swallow the closing timestamp.
    assert_eq!(parse("[0.5][S01]Hello [unclosed[1.2]"), [seg(500, 1200, 1, "Hello [unclosed")]);
    // Unclosed '[' before valid segment restarts cleanly.
    assert_eq!(parse("[0.5[1.0][S02]Recovered[2.0]"), [seg(1000, 2000, 2, "Recovered")]);
    // Trailing non-whitespace text after end timestamp reopens the segment body.
    assert!(parse("[0.5][S01]Hello[1.2] trailing garbage").is_empty());
    // Later end timestamp still closes a segment that had non-whitespace after a false end.
    assert_eq!(parse("[0.5][S01]Hello[1.2] more[2.5]"), [seg(500, 2500, 1, "Hello[1.2] more")]);
    // End earlier than start is rejected as an end marker and folded back into text.
    assert_eq!(parse("[5.0][S01]Oops[2.0][6.0]"), [seg(5000, 6000, 1, "Oops[2.0]")]);
    // Bare dot, multiple dots, and invalid colon fields are rejected.
    assert_eq!(parse_timestamp_ms("."), None);
    assert_eq!(parse_timestamp_ms("1.2.3"), None);
    assert_eq!(parse_timestamp_ms("00:60:00"), None);
    assert_eq!(parse_timestamp_ms("00:00:60"), None);
    assert_eq!(parse_timestamp_ms("1:2:3:4"), None);
    assert_eq!(parse_timestamp_ms("-1.0"), None);
  }

  #[test]
  fn repetition_loops_are_bounded_when_enabled() {
    let looped = "[1.0][S01]yes[1.5][1.5][S01]yes[2.0][2.0][S01]yes[2.5][2.5][S01]yes[3.0]\
      [3.0][S02]no[3.5]";
    // Default keeps every emitted segment.
    assert_eq!(parse(looped).len(), 5);

    let opts = ParseOptions { max_repeats: Some(2), ..Default::default() };
    let mut parser = StreamParser::new(opts);
    let mut got = parser.feed(looped);
    got.extend(parser.close());
    assert!(parser.loop_detected());
    assert_eq!(
      got,
      [seg(1000, 1500, 1, "yes"), seg(1500, 2000, 1, "yes"), seg(3000, 3500, 2, "no")]
    );
  }

  #[test]
  fn out_of_range_timestamps_are_rejected() {
    assert_eq!(parse_timestamp_ms("5000000"), None);
    assert_eq!(parse_timestamp_ms("999999:00:00"), None);

    let opts = ParseOptions { max_duration_ms: Some(10_000), ..Default::default() };
    // Start past max duration is discarded.
    assert!(parse_with("[11.0][S01]Late[12.0]", opts).is_empty());
    // End past max duration cannot close the segment.
    assert!(parse_with("[1.0][S01]Overrun[15.0]", opts).is_empty());
    // Valid range passes through unchanged.
    assert_eq!(parse_with("[1.0][S01]In bounds[9.999]", opts), [seg(1000, 9999, 1, "In bounds")]);
  }

  #[test]
  fn acoustic_events_stay_separate_from_dialogue() {
    let input = "[0.0][S01]Hello [laughter] world (applause), <|music|> thanks![3.5]\
      [4.0][S02][cough][5.0]\
      [5.5][S01]Quoted [S02] stays[6.5]";
    let got = parse(input);
    assert_eq!(
      got,
      [
        Segment {
          start_ms: 0,
          end_ms: 3500,
          speaker: SpeakerId(1),
          granularity: Granularity::Segment,
          text: "Hello world, thanks!".to_string(),
          events: vec![
            Event { kind: EventKind::Bracket, label: "laughter".into() },
            Event { kind: EventKind::Paren, label: "applause".into() },
            Event { kind: EventKind::Special, label: "music".into() },
          ],
        },
        Segment {
          start_ms: 4000,
          end_ms: 5000,
          speaker: SpeakerId(2),
          granularity: Granularity::Segment,
          text: String::new(),
          events: vec![Event { kind: EventKind::Bracket, label: "cough".into() }],
        },
        seg(5500, 6500, 1, "Quoted [S02] stays"),
      ]
    );

    // Transcript conversion excludes acoustic events from text, exposes them in `events`, and
    // preserves speaker-attributed segment utterances with exact `[start_ms, end_ms]`.
    let tr = to_transcript(&got, Some("en".into()));
    assert_eq!(tr.text, "Hello world, thanks! Quoted [S02] stays");
    assert_eq!(tr.language.as_deref(), Some("en"));
    assert_eq!(
      tr.tokens,
      [
        Token { id: 0, piece: "Hello world, thanks!".into(), start_ms: 0 },
        Token { id: 0, piece: " Quoted [S02] stays".into(), start_ms: 5500 },
      ]
    );
    assert_eq!(
      tr.utterances,
      [
        Utterance {
          speaker: Some(0),
          start_ms: 0,
          end_ms: 3500,
          text: "Hello world, thanks!".into(),
          tokens: 0..1,
        },
        Utterance {
          speaker: Some(0),
          start_ms: 5500,
          end_ms: 6500,
          text: "Quoted [S02] stays".into(),
          tokens: 1..2,
        },
      ]
    );
    assert_eq!(
      tr.events,
      [
        AcousticEvent { start_ms: 0, end_ms: 3500, speaker: Some(0), label: "laughter".into() },
        AcousticEvent { start_ms: 0, end_ms: 3500, speaker: Some(0), label: "applause".into() },
        AcousticEvent { start_ms: 0, end_ms: 3500, speaker: Some(0), label: "music".into() },
        AcousticEvent { start_ms: 4000, end_ms: 5000, speaker: Some(1), label: "cough".into() },
      ]
    );
  }

  #[test]
  fn utf8_multilingual_text() {
    let input = "[0.0][S01]你好，欢迎光临！[笑声][1.8]\
      [2.0][S02]Привет, мир![3.5]\
      [4.0][S03]Café, résumé, naïve, Über.[5.2]";
    let got = parse(input);
    assert_eq!(got.len(), 3);
    assert_eq!(got[0].text, "你好，欢迎光临！");
    assert_eq!(got[0].events, [Event { kind: EventKind::Bracket, label: "笑声".into() }]);
    assert_eq!(got[1].text, "Привет, мир!");
    assert_eq!(got[2].text, "Café, résumé, naïve, Über.");
  }

  #[test]
  fn empty_and_whitespace_output() {
    assert!(parse("").is_empty());
    assert!(parse("   \n\t  ").is_empty());
    assert!(parse("[0.0][S01]   \t [1.0]").is_empty());

    let keep_empty = ParseOptions { skip_empty: false, ..Default::default() };
    assert_eq!(parse_with("[0.0][S01]   [1.0]", keep_empty), [seg(0, 1000, 1, "")]);
  }

  #[test]
  fn s00_does_not_collide_with_s01_in_turns() {
    let segs = [seg(0, 1000, 0, "a"), seg(1000, 2000, 1, "b"), seg(2000, 3000, 0, "c")];
    assert_eq!(
      to_turns(&segs),
      [
        Turn { speaker: 0, start_ms: 0, end_ms: 1000 },
        Turn { speaker: 1, start_ms: 1000, end_ms: 2000 },
        Turn { speaker: 0, start_ms: 2000, end_ms: 3000 },
      ]
    );
  }

  #[test]
  fn streaming_chunk_invariance_across_every_char_boundary() {
    let sample = "[00:00:00.320][S01]你好 [laughter] Café[00:00:01.660]\
      [2.0][S02]Привет (applause) world[3.5]\
      [3.8][S01]Unclosed [oops[4.2][4.5][S02]End <|music|>[5.0]";
    let expected = parse(sample);
    assert_eq!(expected.len(), 4);

    let boundaries: Vec<usize> =
      sample.char_indices().map(|(i, _)| i).chain([sample.len()]).collect();
    // Every single-point split across every character boundary.
    for &split in &boundaries {
      let mut parser = StreamParser::new(ParseOptions::default());
      let mut got = parser.feed(&sample[..split]);
      got.extend(parser.feed(&sample[split..]));
      got.extend(parser.close());
      assert_eq!(got, expected, "mismatch splitting at byte {split}");
    }

    // One character at a time.
    let mut parser = StreamParser::new(ParseOptions::default());
    let mut got = Vec::new();
    for ch in sample.chars() {
      let mut buf = [0u8; 4];
      got.extend(parser.feed(ch.encode_utf8(&mut buf)));
    }
    got.extend(parser.close());
    assert_eq!(got, expected);

    // Every fixed chunk width from 1 to 17 characters.
    let chars: Vec<char> = sample.chars().collect();
    for width in 1..=17 {
      let mut parser = StreamParser::new(ParseOptions::default());
      let mut got = Vec::new();
      for chunk in chars.chunks(width) {
        let s: String = chunk.iter().collect();
        got.extend(parser.feed(&s));
      }
      got.extend(parser.close());
      assert_eq!(got, expected, "mismatch with char chunk width {width}");
    }
  }

  #[test]
  fn transcript_preserves_separators_and_first_seen_order() {
    let segs = parse("[0.0][S02]Hello[0.4][0.5][S01]world[0.9]");
    let ordered = to_transcript_with(&segs, None, true);
    assert_eq!(ordered.text, "Hello world");
    assert_eq!(ordered.tokens[0].piece, "Hello");
    assert_eq!(ordered.tokens[1].piece, " world");
    assert_eq!(ordered.utterances[0].speaker, Some(0));
    assert_eq!(ordered.utterances[1].speaker, Some(1));
    assert_eq!(
      ordered.words().into_iter().map(|w| w.text).collect::<Vec<_>>(),
      vec!["Hello", "world"]
    );

    // Reconciled global IDs stay unchanged when `renumber_first_seen` is false.
    let global = to_transcript(&segs, None);
    assert_eq!(global.utterances[0].speaker, Some(1));
    assert_eq!(global.utterances[1].speaker, Some(0));
  }

  #[test]
  fn distinct_events_do_not_trigger_repetition_limit() {
    let raw = "[0.0][S01][music][0.5][0.6][S01][laughter][1.0]\
               [1.1][S01][applause][1.5][1.6][S01][cough][2.0]\
               [2.1][S01]Still speaking.[3.0]";
    let mut parser = StreamParser::new(ParseOptions { max_repeats: Some(3), ..Default::default() });
    let mut segs = parser.feed(raw);
    segs.extend(parser.close());
    assert!(!parser.loop_detected());
    assert_eq!(segs.len(), 5);
    assert_eq!(segs[4].text, "Still speaking.");

    // Identical repeated events still trigger the repetition guard.
    let loop_raw = "[0.0][S01][laughter][0.2][0.3][S01][laughter][0.5]\
                    [0.6][S01][laughter][0.8][0.9][S01][laughter][1.1]";
    let mut lp = StreamParser::new(ParseOptions { max_repeats: Some(3), ..Default::default() });
    let mut lsegs = lp.feed(loop_raw);
    lsegs.extend(lp.close());
    assert!(lp.loop_detected());
    assert_eq!(lsegs.len(), 3);

    // Four genuine spaced "Yes." utterances followed by novel speech must all be kept.
    let natural = "[0.0][S01]Yes.[0.4][3.0][S01]Yes.[3.4][6.0][S01]Yes.[6.4]\
                   [9.0][S01]Yes.[9.4][12.0][S01]Okay let us move on.[13.5]";
    let mut np = StreamParser::new(ParseOptions { max_repeats: Some(3), ..Default::default() });
    let mut nsegs = np.feed(natural);
    nsegs.extend(np.close());
    assert!(!np.loop_detected());
    assert_eq!(nsegs.len(), 5);
    assert_eq!(nsegs[4].text, "Okay let us move on.");
  }

  #[test]
  fn to_transcript_sorts_out_of_order_segments() {
    let segs = [
      seg(5_000, 6_000, 1, "Second."),
      seg(1_000, 2_500, 2, "First."),
      seg(1_000, 2_000, 1, "Earlier end."),
    ];
    let tr = to_transcript_with(&segs, Some("en".into()), true);
    let spans: Vec<(u32, u32)> = tr.utterances.iter().map(|u| (u.start_ms, u.end_ms)).collect();
    assert_eq!(spans, [(1_000, 2_000), (1_000, 2_500), (5_000, 6_000)]);
    assert_eq!(tr.text, "Earlier end. First. Second.");
    assert_eq!(
      tr.tokens.iter().map(|t| t.piece.as_str()).collect::<Vec<_>>(),
      ["Earlier end.", " First.", " Second.",]
    );
    assert_eq!(tr.tokens.iter().map(|t| t.start_ms).collect::<Vec<_>>(), [1_000, 1_000, 5_000]);
  }
}
