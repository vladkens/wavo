// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Transcripts must match the reference fixtures (`make fixtures`) exactly: text, every token piece
//! and its start time (for Whisper every segment's text and start); a diarization model's turns,
//! its speaker segments; the voice activity detector's speech segments. Every GGUF must list the
//! languages `hub::MODELS` gives its model. Missing models or samples fail the test. A sample
//! `<clip>+lang=<code>` is `<clip>` transcribed with `Options::language` set to `<code>`, and
//! `<clip>+hotwords=<list>` with `Options::hotwords` from `tests/fixtures/hotwords/<list>.txt`, a
//! term per line, and `<clip>+clean` with `Options::clean`. On macOS
//! the Neural Engine runs the Parakeet and GigaAM models too, in agreement with the fixtures rather
//! than exactly (`check_ane`).
//!
//! The tests need the `hub` feature, for `hub::MODELS`: the default features have it.
#![cfg(feature = "hub")]

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

/// One model at a time: they share the GPU anyway, and several large ones at once overrun the
/// memory of an 8 GB card.
static GPU: Mutex<()> = Mutex::new(());

/// The GGUF of `name` in the Hugging Face cache (`make models`): the revision `hub::MODELS` pins,
/// as `wavo` finds it.
fn model_path(name: &str) -> PathBuf {
  let hub = wavo::hub::Hub::new();
  let path = hub.find(name);
  path.unwrap_or_else(|| panic!("{name} is not in {hub}, run `make models MODELS={name}`"))
}

/// A test clip: `3rd/samples/` has the ones transcribe.cpp's `samples/` lacks (`make samples-he`).
fn read_sample(sample: &str) -> Vec<f32> {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("3rd");
  let mut path = root.join(format!("samples/{sample}.wav"));
  if !path.exists() {
    path = root.join(format!("transcribe.cpp/samples/{sample}.wav"));
  }
  read_wav(&path)
}

fn read_wav(path: &Path) -> Vec<f32> {
  let mut wav = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
  assert_eq!((wav.spec().channels, wav.spec().sample_rate), (1, 16000), "{path:?}");
  match wav.spec().sample_format {
    hound::SampleFormat::Float => wav.samples::<f32>().map(Result::unwrap).collect(),
    hound::SampleFormat::Int => wav.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect(),
  }
}

/// Text and `(piece, start ms)` tokens from the block `## <sample>` of `tests/fixtures/<name>.txt`,
/// its lines up to the next header: `text: ...`, `tokens: N`, then lines like
/// `  [   0.96 ->    1.00] p=0.000 ▁В`, or only `text: (empty)`. Pieces come with `▁` as a space,
/// as the reference prints some of them. Whisper fixtures have `segments: N` and lines
/// `  [   0.00 ->   10.40] text` instead: then the pairs are segment texts and starts. A block with
/// only a non-empty `text: ...` checks the text alone and that the pieces make it.
fn read_fixture(name: &str, sample: &str) -> (String, Option<Vec<(String, u32)>>, bool) {
  let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.txt"));
  let fixture = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
  let header = format!("## {sample}");
  let mut lines = fixture.lines().skip_while(|l| *l != header);
  assert!(lines.next().is_some(), "{path:?}: no {header}");
  let mut lines = lines.take_while(|l| !l.starts_with("## ")).filter(|l| !l.is_empty());
  let text = lines.next().and_then(|l| l.strip_prefix("text: ")).expect("text line");
  if text == "(empty)" {
    assert!(lines.next().is_none(), "{path:?}: tokens after an empty text");
    return (String::new(), Some(Vec::new()), false);
  }
  let Some(head) = lines.next() else { return (text.to_string(), None, false) };
  let (count, segments) = match head.strip_prefix("segments: ") {
    Some(count) => (count, true),
    None => (head.strip_prefix("tokens: ").expect("tokens line"), false),
  };
  let count: usize = count.parse().unwrap();
  let tokens: Vec<(String, u32)> = lines
    .map(|line| {
      let (times, rest) = line.trim_start().strip_prefix('[').unwrap().split_once(']').unwrap();
      let start: f64 = times.split("->").next().unwrap().trim().parse().unwrap();
      let piece = if segments { rest.trim() } else { rest.trim_start().split_once(' ').unwrap().1 };
      (piece.replace('▁', " "), (start * 1000.0).round() as u32)
    })
    .collect();
  assert_eq!(tokens.len(), count, "{path:?}: token count");
  (text.to_string(), Some(tokens), segments)
}

/// The GGUF's `general.languages` holds every language the model's `langs` in `hub::MODELS` is
/// meant for, and the model takes its first code exactly when `takes_language` says so.
fn check_languages(name: &str, model: &wavo::Model) {
  let (langs, codes) = (wavo::hub::lookup(name).unwrap().langs, model.languages());
  assert!(langs.iter().all(|c| codes.iter().any(|x| x == c)), "{name}: languages {codes:?}");
  let mut options = wavo::Options::default();
  options.language = model.languages().first().cloned();
  let takes = model.transcribe_with(&[], &options).is_ok();
  assert_eq!(model.takes_language(), takes, "{name}: takes_language");
  // `detect_language`: a ranking for multilingual Whisper, the sole language of a model of one,
  // nothing for Parakeet v3, Cohere Transcribe and Qwen3-ASR, which can be told one but don't rank
  // the ones they hear (Qwen3-ASR names it with speech); the transcript of nothing names the same.
  let ranked = model.detect_language(&[]).unwrap();
  let language = model.transcribe(&[]).unwrap().language;
  let cohere = matches!(wavo::hub::lookup(name).unwrap().family, "Cohere" | "Qwen3-ASR" | "MOSS");
  match codes {
    [only] => {
      assert_eq!(ranked.len(), 1, "{name}: detect_language");
      assert_eq!((ranked[0].code.as_str(), ranked[0].probability), (only.as_str(), 1.0));
      assert_eq!(language.as_deref(), Some(only.as_str()), "{name}: language");
    }
    _ if model.takes_language() && !cohere => {
      let sum: f32 = ranked.iter().map(|l| l.probability).sum();
      assert!(ranked.len() == codes.len() && (sum - 1.0).abs() < 1e-3, "{name}: sum {sum}");
    }
    _ => assert!(ranked.is_empty() && language.is_none(), "{name}: {ranked:?}, {language:?}"),
  }
}

/// The language `detect_language` ranks first on each sample is the expected one, and the one
/// the transcript is in.
fn detect(name: &str, expected: &[(&str, &str)]) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), wavo::Backend::Gpu).unwrap();
  for &(sample, code) in expected {
    let pcm = read_sample(sample);
    let ranked = model.detect_language(&pcm).unwrap();
    assert_eq!(ranked.len(), model.languages().len(), "{name} {sample}");
    assert_eq!(ranked[0].code, code, "{name} {sample}: {:?}", &ranked[..2]);
    let language = model.transcribe(&pcm).unwrap().language;
    assert_eq!(language.as_deref(), Some(code), "{name} {sample}: transcript");
  }
}

/// The clip of a sample and its options: `<clip>+lang=<code>`, `<clip>+hotwords=<list>` or
/// `<clip>+clean`.
fn options(sample: &str) -> (&str, wavo::Options) {
  let mut options = wavo::Options::default();
  let Some((clip, option)) = sample.split_once('+') else { return (sample, options) };
  match option.split_once('=') {
    Some(("lang", code)) => options.language = Some(code.to_string()),
    Some(("hotwords", list)) => {
      let path = format!("{}/tests/fixtures/hotwords/{list}.txt", env!("CARGO_MANIFEST_DIR"));
      let terms = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
      let terms = terms.lines().map(str::trim).filter(|t| !t.is_empty()).map(String::from);
      options.hotwords = terms.collect();
    }
    None if option == "clean" => options.clean = true,
    _ => panic!("{sample}: an option other than lang=, hotwords= and clean"),
  }

  (clip, options)
}

/// Kernels round differently, so a token's start may land one encoder frame away; text may not.
const START_SLACK_MS: u32 = 80;

fn check(name: &str, samples: &[&str]) {
  check_on(name, wavo::Backend::Gpu, samples);
}

/// `check` on `backend`.
fn check_on(name: &str, backend: wavo::Backend, samples: &[&str]) {
  let m = wavo::hub::lookup(name).unwrap();
  if m.diarization() {
    return check_turns(name, backend, samples);
  }

  if m.vad() {
    return check_speech(name, backend, samples);
  }

  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), backend).unwrap();
  check_languages(name, &model);

  for sample in samples {
    let (clip, options) = options(sample);
    let pcm = read_sample(clip);
    let (text, tokens, segments) = read_fixture(name, sample);
    let got = model.transcribe_with(&pcm, &options).unwrap();
    assert_eq!(got.text, text, "{name} {sample}: text");

    let Some(tokens) = tokens else {
      // Text only (Moonshine): the pieces make the text, but for one leading space.
      let joined: String = got.tokens.iter().map(|t| t.piece.replace('▁', " ")).collect();
      assert_eq!(joined.strip_prefix(' ').unwrap_or(&joined), text, "{name} {sample}: pieces");
      continue;
    };

    let mut got: Vec<(String, u32)> =
      got.tokens.into_iter().map(|t| (t.piece.replace('▁', " "), t.start_ms)).collect();
    if segments {
      // The tokens of a segment share its start; their pieces make its text.
      let mut joined: Vec<(String, u32)> = Vec::new();
      for (piece, start) in got {
        match joined.last_mut() {
          Some(s) if s.1 == start => s.0 += &piece,
          _ => joined.push((piece, start)),
        }
      }

      let trim = |s: String| s.trim_matches([' ', '\t', '\n', '\r']).to_string();
      got = joined.into_iter().map(|(text, start)| (trim(text), start)).collect();
    }

    let close =
      |(a, b): (&(String, u32), &(String, u32))| a.0 == b.0 && a.1.abs_diff(b.1) <= START_SLACK_MS;
    let same = got.len() == tokens.len() && got.iter().zip(&tokens).all(close);
    assert!(same, "{name} {sample}: tokens\n got {got:?}\nwant {tokens:?}");
  }
}

/// Each sample's turns are within 1% of the speech frames of its block, frames where one says a
/// speaker talks and the other doesn't: arithmetic tips probabilities near 0.5, and on long clips
/// the speaker cache's choice between near-equal frames. A block is in parakeet.cpp's format,
/// `speaker segments: N`, then lines `  [   0.32 ->    2.40] S1`.
fn check_turns(name: &str, backend: wavo::Backend, samples: &[&str]) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let diarizer = wavo::Diarizer::load_with(model_path(name), backend).unwrap();
  // Per speaker the 10 ms frames it talks in.
  let frames = |turns: &[(u32, u32, u32)]| -> std::collections::BTreeSet<(u32, u32)> {
    turns.iter().flat_map(|&(s, start, end)| (start / 10..end / 10).map(move |f| (s, f))).collect()
  };
  for sample in samples {
    let (got, want) = (turns(&diarizer, sample), read_turns(name, sample));
    let (a, b) = (frames(&got), frames(&want));
    let apart = a.symmetric_difference(&b).count();
    println!("{name} {sample}: {apart} of {} speech frames apart", b.len());
    assert!(
      apart * 100 <= b.len(),
      "{name} {sample}: {apart} frames apart\n got {got:?}\nwant {want:?}"
    );
  }
}

/// `(speaker from 1, start ms, end ms)` sorted, as the fixtures list them.
fn turns(diarizer: &wavo::Diarizer, sample: &str) -> Vec<(u32, u32, u32)> {
  let turns = diarizer.diarize(&read_sample(sample)).unwrap();
  let mut got: Vec<_> = turns.iter().map(|t| (t.speaker + 1, t.start_ms, t.end_ms)).collect();
  got.sort();
  got
}

fn read_turns(name: &str, sample: &str) -> Vec<(u32, u32, u32)> {
  let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.txt"));
  let fixture = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
  let header = format!("## {sample}");
  let mut lines = fixture.lines().skip_while(|l| *l != header);
  assert!(lines.next().is_some(), "{path:?}: no {header}");
  let mut lines = lines.take_while(|l| !l.starts_with("## ")).filter(|l| !l.is_empty());
  let count = lines.next().and_then(|l| l.strip_prefix("speaker segments: ")).expect("count");
  let want: Vec<(u32, u32, u32)> = lines
    .map(|line| {
      let (times, speaker) =
        line.trim_start().strip_prefix('[').unwrap().split_once("] S").unwrap();
      let (start, end) = times.split_once("->").unwrap();
      let ms = |s: &str| (s.trim().parse::<f64>().unwrap() * 1000.0).round() as u32;
      (speaker.parse().unwrap(), ms(start), ms(end))
    })
    .collect();
  assert_eq!(want.len(), count.parse::<usize>().unwrap(), "{path:?}: {sample}: count");
  want
}

/// Each sample's speech segments at a limit of 25 s have the bounds of its block within one frame
/// (40 ms): arithmetic tips probabilities near the thresholds. The blocks are GigaAM's own
/// `segment_audio_file` (salute-developers/GigaAM at e9bbf2e, torch on the CPU), written by
/// `scripts/fixtures-gigaam-vad.py`: `segments: N`, then lines `  [   0.120 ->    2.400]` in
/// seconds.
fn check_speech(name: &str, backend: wavo::Backend, samples: &[&str]) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let vad = wavo::Vad::load_with(model_path(name), backend).unwrap();
  let ms = |r: &std::ops::Range<usize>| ((r.start / 16) as u32, (r.end / 16) as u32);
  for sample in samples {
    let got: Vec<(u32, u32)> =
      vad.speech(&read_sample(sample), 25_000).unwrap().iter().map(ms).collect();
    let want = read_segments(name, sample);
    let close =
      |(a, b): (&(u32, u32), &(u32, u32))| a.0.abs_diff(b.0) <= 40 && a.1.abs_diff(b.1) <= 40;
    let same = got.len() == want.len() && got.iter().zip(&want).all(close);
    assert!(same, "{name} {sample}: segments\n got {got:?}\nwant {want:?}");
  }
}

/// `(start ms, end ms)` of a block of speech segments.
fn read_segments(name: &str, sample: &str) -> Vec<(u32, u32)> {
  let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.txt"));
  let fixture = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
  let header = format!("## {sample}");
  let mut lines = fixture.lines().skip_while(|l| *l != header);
  assert!(lines.next().is_some(), "{path:?}: no {header}");
  let mut lines = lines.take_while(|l| !l.starts_with("## ")).filter(|l| !l.is_empty());
  let count = lines.next().and_then(|l| l.strip_prefix("segments: ")).expect("count");
  let ms = |s: &str| (s.trim().parse::<f64>().unwrap() * 1000.0).round() as u32;
  let want: Vec<(u32, u32)> = lines
    .map(|line| {
      let times = line.trim().strip_prefix('[').and_then(|l| l.strip_suffix(']')).unwrap();
      let (start, end) = times.split_once("->").unwrap();
      (ms(start), ms(end))
    })
    .collect();
  assert_eq!(want.len(), count.parse::<usize>().unwrap(), "{path:?}: {sample}: count");
  want
}

/// A clip played twice, past 1.5 times the model's `max_audio_ms`, fails with `AudioTooLong`.
fn too_long(name: &str, sample: &str) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), wavo::Backend::Gpu).unwrap();
  let pcm = read_sample(sample).repeat(2);
  let got = model.transcribe(&pcm);
  assert!(matches!(got, Err(wavo::Error::AudioTooLong { .. })), "{name} {sample}: {got:?}");
}

/// Digital silence of 0.3–5 s gives no text: GigaAM v4 wrote "Ohh." in 0.3 s and "They are the
/// first time." in 1 s while the decoder lowered blank up to the first token, however late.
fn silence(name: &str) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), wavo::Backend::Gpu).unwrap();
  for ms in [300, 1_000, 5_000] {
    let got = model.transcribe(&vec![0.0; ms * 16]).unwrap().text;
    assert!(got.is_empty(), "{name}: {ms} ms of silence: {got:?}");
  }
}

/// `transcribe_long` on a clip repeated past 40 s, in pieces of up to 15 s: the callback gets
/// each piece in order, with its start and the transcript `transcribe` gives its audio, shifted
/// there; the pieces make the transcript, the tokens' pieces spelling its words: with a character
/// vocabulary (`chars`) the first token of each piece after the first starts with the space
/// between the texts; and `Break` cancels after the first piece.
fn long(name: &str, sample: &str, chars: bool) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), wavo::Backend::Gpu).unwrap();
  let clip = read_sample(sample);
  let pcm = clip.repeat(16_000 * 40 / clip.len() + 1);
  let mut options = wavo::Options::default();
  options.window_ms = Some(15_000);
  let mut pieces = Vec::new();
  let got = model.transcribe_long(&pcm, &options, |p| {
    pieces.push((p.index, p.count, p.start_ms, p.transcript.clone()));
    ControlFlow::Continue(())
  });
  let got = got.unwrap();

  let ranges = wavo::split(&pcm, 15_000);
  let n = ranges.len();
  assert!(n >= 3, "{name} {sample}: {n} pieces");
  assert_eq!(pieces.len(), n, "{name} {sample}: pieces");
  let (mut text, mut tokens) = (Vec::new(), Vec::new());
  for (i, ((index, count, start_ms, piece), r)) in pieces.into_iter().zip(ranges).enumerate() {
    let start = (r.start / 16) as u32;
    assert_eq!((index, count, start_ms), (i, n, start), "{name} {sample}: {i}");
    let mut alone = model.transcribe(&pcm[r]).unwrap();
    alone.tokens.iter_mut().for_each(|t| t.start_ms += start);
    assert_eq!(piece, alone, "{name} {sample}: piece {i}");
    let mut piece_tokens = piece.tokens;
    if chars
      && !text.is_empty()
      && !piece.text.is_empty()
      && let Some(first) = piece_tokens.first_mut()
      && !first.piece.starts_with(' ')
    {
      first.piece.insert(0, ' ');
    }

    text.extend((!piece.text.is_empty()).then_some(piece.text));
    tokens.extend(piece_tokens);
  }

  let spelled: String = got.tokens.iter().map(|t| t.piece.replace('▁', " ")).collect();
  let words: Vec<&str> = spelled.split_whitespace().collect();
  assert_eq!(words, got.text.split_whitespace().collect::<Vec<_>>(), "{name} {sample}: spelled");
  assert_eq!((got.text, got.tokens), (text.join(" "), tokens), "{name} {sample}: joined");
  let mut calls = 0;
  let cancelled = model.transcribe_long(&pcm, &options, |_| {
    calls += 1;
    ControlFlow::Break(())
  });
  assert!(matches!(cancelled, Err(wavo::Error::Cancelled)), "{name} {sample}: {cancelled:?}");
  assert_eq!(calls, 1, "{name} {sample}: calls after Break");
}

/// `transcribe_long` with the voice activity detector, on a clip three times between silence and
/// noise, in pieces of up to 20 s: the pieces are the detector's speech at that limit, a segment
/// each for GigaAM (`joined` false), else consecutive segments across short pauses (`<= 1.5 s`)
/// joined up to it while longer gaps stay split; each is the transcript `transcribe` gives its
/// audio, with token times in its segments of the whole; the pieces make the transcript; and
/// silence and noise give no pieces.
fn long_vad(name: &str, sample: &str, joined: bool) {
  type Ranges = Vec<std::ops::Range<usize>>;

  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), wavo::Backend::Gpu).unwrap();
  let vad = wavo::Vad::load_with(model_path("gigaam-vad"), wavo::Backend::Gpu).unwrap();
  let (clip, noise, silence) = (read_sample(sample), read_sample("noise"), vec![0.0; 16_000 * 3]);
  // 1.1 s pause: past VAD's 0.7 s merge gap, within pack_bounded's 1.5 s join cap.
  let pause = vec![0.0; 16_000 * 11 / 10];
  let pcm = [&silence[..], &clip, &pause, &clip, &noise, &clip, &silence].concat();
  let speech = vad.speech(&pcm, 20_000).unwrap();
  let mut options = wavo::Options::default();
  (options.window_ms, options.vad) = (Some(20_000), Some(Arc::new(vad)));

  let mut want: Vec<Ranges> = Vec::new();
  let len = |p: &Ranges| p.iter().map(|r| r.len()).sum::<usize>();
  let gap = |p: &Ranges, r: &std::ops::Range<usize>| r.start.saturating_sub(p.last().unwrap().end);
  for r in speech {
    match want.last_mut() {
      Some(p) if joined && len(p) + r.len() <= 16 * 20_000 && gap(p, &r) <= 16 * 1_500 => p.push(r),
      _ => want.push(vec![r]),
    }
  }

  let n = want.len();
  assert!(n >= 2, "{name} {sample}: {n} pieces");
  let mut pieces = Vec::new();
  let got = model.transcribe_long(&pcm, &options, |p| {
    pieces.push((p.index, p.count, p.start_ms, p.transcript.clone()));
    ControlFlow::Continue(())
  });
  let got = got.unwrap();
  assert_eq!(pieces.len(), n, "{name} {sample}: pieces");
  let mut text = Vec::new();
  let tokens = |t: &wavo::Transcript| t.tokens.iter().map(|t| t.piece.clone()).collect::<Vec<_>>();
  for (i, ((index, count, start_ms, piece), ranges)) in pieces.into_iter().zip(&want).enumerate() {
    let at = format!("{name} {sample}: piece {i}");
    assert_eq!((index, count, start_ms), (i, n, (ranges[0].start / 16) as u32), "{at}");
    let audio: Vec<f32> = ranges.iter().flat_map(|r| &pcm[r.clone()]).copied().collect();
    let alone = model.transcribe(&audio).unwrap();
    assert_eq!((&piece.text, tokens(&piece)), (&alone.text, tokens(&alone)), "{at}");
    // A token past the end of its segment's audio counts in it, as in the last one.
    let ms = |r: &std::ops::Range<usize>| r.start / 16..=r.end / 16 + START_SLACK_MS as usize;
    let within = |t: &wavo::Token| ranges.iter().any(|r| ms(r).contains(&(t.start_ms as usize)));
    assert!(piece.tokens.iter().all(within), "{at}: token times");
    text.extend((!piece.text.is_empty()).then_some(piece.text));
  }

  assert_eq!(got.text, text.join(" "), "{name} {sample}: joined");
  let quiet = [&silence[..], &noise, &silence].concat();
  let none = model.transcribe_long(&quiet, &options, |_| panic!("{name}: a piece of silence"));
  assert!(none.unwrap().text.is_empty(), "{name}: silence and noise");
}

/// Neural Engine agreement. F16 activations, 8-bit weights and arithmetic that differs between
/// chip generations change a word now and then, drop a comma or move a token by a frame or two,
/// so per clip, against the fixture when it fits the 15 s window, else against the GPU's
/// transcript of the same pieces (the cuts change punctuation at them):
/// - the words, case and punctuation aside, are within max(1, 2%) word edits of the expected ones;
///   a word split in two or two merged into one (equal once the space is removed) is no edit;
/// - at most one aligned word differs in punctuation or case alone (each printed);
/// - of the word tokens that align with the expected ones, at least 95% start within two encoder
///   frames of them.
///
/// And on silence and faint noise of 0.3–15 s, padded to the window, no more words than the GPU
/// says (GigaAM v4 hears "Okay." in 0.3 s of noise on both).
///
/// Prepares the model first (15–40 s the first time), and fails on a Mac without a Neural
/// Engine. The corpus check that goes with it is `scripts/wer.py run --backend ane` (AGENTS.md).
#[cfg(target_os = "macos")]
fn check_ane(name: &str, frame_ms: u32, samples: &[&str]) {
  use wavo::{Backend, DeviceKind, Model};
  type Tokens = Vec<(String, u32)>;

  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let path = model_path(name);
  let prepared = Model::prepare(&path, |_| ControlFlow::Continue(())).unwrap();
  assert!(prepared, "{name}: this Mac has no Neural Engine");
  let ane = Model::load_with(&path, Backend::NeuralEngine).unwrap();
  assert_eq!(ane.device().kind, DeviceKind::NeuralEngine);
  let window = ane.max_audio_ms().unwrap();
  let gpu = Model::load_with(&path, Backend::Gpu).unwrap();
  let tokens = |t: &wavo::Transcript| -> Tokens {
    t.tokens.iter().map(|t| (t.piece.replace('▁', " "), t.start_ms)).collect()
  };
  let bare = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
  // Words with letters or digits: (bare, as written).
  let words = |t: &str| -> Vec<(String, String)> {
    t.split_whitespace().map(|w| (bare(w), w.to_string())).filter(|w| !w.0.is_empty()).collect()
  };
  // Tokens with letters or digits, lowercased.
  let word_tokens = |v: &Tokens| -> Tokens {
    v.iter().filter(|t| !bare(&t.0).is_empty()).map(|t| (t.0.to_lowercase(), t.1)).collect()
  };
  let mut seed = 1u32;
  for ms in [300, 1_000, 5_000, 15_000] {
    for amplitude in [0.0, 0.003] {
      let pcm: Vec<f32> = (0..ms * 16)
        .map(|_| {
          seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
          amplitude * (seed as f32 / u32::MAX as f32 * 2.0 - 1.0)
        })
        .collect();
      let (got, want) = (ane.transcribe(&pcm).unwrap().text, gpu.transcribe(&pcm).unwrap().text);
      let at = format!("{name}: {ms} ms of noise at {amplitude}");
      assert!(words(&got).len() <= words(&want).len(), "{at}: {got:?}, on the GPU {want:?}");
    }
  }

  for sample in samples {
    let at = format!("{name} {sample}");
    let pcm = read_sample(sample);
    let pieces: Vec<(String, Tokens, wavo::Transcript)> = if pcm.len() / 16 <= window as usize {
      let (text, want, _) = read_fixture(name, sample);
      // Fixtures without token times (Cohere): the GPU's tokens, which match them.
      let want = want.unwrap_or_else(|| tokens(&gpu.transcribe(&pcm).unwrap()));
      vec![(text, want, ane.transcribe(&pcm).unwrap())]
    } else {
      // `transcribe_long`'s pieces stay within the window even when asked for longer ones.
      let mut options = wavo::Options::default();
      options.window_ms = Some(u32::MAX);
      let mut got = Vec::new();
      let long = ane.transcribe_long(&pcm, &options, |p| {
        got.push((p.start_ms, p.transcript.clone()));
        ControlFlow::Continue(())
      });
      long.unwrap();

      let ranges = wavo::split(&pcm, window);
      let starts: Vec<u32> = got.iter().map(|g| g.0).collect();
      let want: Vec<u32> = ranges.iter().map(|r| (r.start / 16) as u32).collect();
      assert_eq!(starts, want, "{at}: piece starts");
      (ranges.into_iter().zip(got))
        .map(|(r, (start, got))| {
          let want = gpu.transcribe(&pcm[r]).unwrap();
          let shifted = tokens(&want).into_iter().map(|(p, ms)| (p, ms + start)).collect();
          (want.text.clone(), shifted, got)
        })
        .collect()
    };

    let (mut expected, mut actual, mut offsets) = (Vec::new(), Vec::new(), Vec::new());
    for (text, want, got) in &pieces {
      expected.extend(words(text));
      actual.extend(words(&got.text));
      let (got, want) = (word_tokens(&tokens(got)), word_tokens(want));
      let pieces = |v: &Tokens| v.iter().map(|t| t.0.clone()).collect::<Vec<_>>();
      let pairs = align(&pieces(&got), &pieces(&want));
      offsets.extend(pairs.into_iter().map(|(g, w)| got[g].1.abs_diff(want[w].1)));
    }

    let bare_words = |v: &[(String, String)]| v.iter().map(|w| w.0.clone()).collect::<Vec<_>>();
    let (e, a) = (bare_words(&expected), bare_words(&actual));
    let edits = word_edits(&e, &a);
    let allowed = (e.len() * 2 / 100).max(1);
    let (want, got): (Vec<_>, Vec<_>) =
      pieces.iter().map(|(text, _, got)| (text.as_str(), got.text.as_str())).unzip();
    let (want, got) = (want.join(" / "), got.join(" / "));
    println!("{at}: {edits} word edits of {} words", e.len());
    assert!(edits <= allowed, "{at}: {edits} word edits\n{got}\n{want}");

    let restyled: Vec<_> = (align(&a, &e).into_iter())
      .filter(|&(i, j)| actual[i].1 != expected[j].1)
      .map(|(i, j)| (&actual[i].1, &expected[j].1))
      .collect();
    for (got, want) in &restyled {
      println!("{at}: {got:?} instead of {want:?}");
    }

    assert!(restyled.len() <= 1, "{at}: {} words differ in punctuation or case", restyled.len());
    let close = offsets.iter().filter(|&&d| d <= 2 * frame_ms).count();
    let worst = offsets.iter().max().copied().unwrap_or(0);
    let moved = offsets.iter().filter(|&&d| d > 0).count();
    println!("{at}: {moved}/{} aligned tokens moved, at most {worst} ms", offsets.len());
    assert!(close * 100 >= offsets.len() * 95, "{at}: offsets {offsets:?}");
  }
}

/// Index pairs of a longest common subsequence of `a` and `b`, in order.
#[cfg(target_os = "macos")]
fn align<T: PartialEq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
  let (n, m) = (a.len(), b.len());
  // `l[i][j]`: the longest common subsequence of `a[i..]` and `b[j..]`.
  let mut l = vec![vec![0usize; m + 1]; n + 1];
  for i in (0..n).rev() {
    for j in (0..m).rev() {
      l[i][j] = if a[i] == b[j] { l[i + 1][j + 1] + 1 } else { l[i + 1][j].max(l[i][j + 1]) };
    }
  }

  let (mut i, mut j, mut out) = (0, 0, Vec::new());
  while i < n && j < m {
    if a[i] == b[j] {
      out.push((i, j));
      (i, j) = (i + 1, j + 1);
    } else if l[i + 1][j] >= l[i][j + 1] {
      i += 1;
    } else {
      j += 1;
    }
  }

  out
}

/// Word edits (substitutions, insertions, deletions) from `a` to `b`, where a word of one split
/// into two of the other, or two merged into one, costs nothing.
#[cfg(target_os = "macos")]
fn word_edits(a: &[String], b: &[String]) -> usize {
  let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
  for i in 0..=a.len() {
    for j in 0..=b.len() {
      if i == 0 || j == 0 {
        d[i][j] = i + j;
        continue;
      }

      let mut best = (d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]))
        .min(d[i - 1][j] + 1)
        .min(d[i][j - 1] + 1);
      if j >= 2 && a[i - 1] == format!("{}{}", b[j - 2], b[j - 1]) {
        best = best.min(d[i - 1][j - 2]);
      }

      if i >= 2 && b[j - 1] == format!("{}{}", a[i - 2], a[i - 1]) {
        best = best.min(d[i - 2][j - 1]);
      }

      d[i][j] = best;
    }
  }

  d[a.len()][b.len()]
}

// ru-long (34 s) is past GigaAM's 25 s window but within the 37.5 s it takes.
const GIGAAM: &[&str] = &["ru", "ru-short", "ru-long"];

#[test]
fn gigaam_v3_e2e_rnnt() {
  check("gigaam-v3-e2e-rnnt", GIGAAM);
  too_long("gigaam-v3-e2e-rnnt", "ru-long");
  long("gigaam-v3-e2e-rnnt", "ru", false);
  long_vad("gigaam-v3-e2e-rnnt", "ru-short", false);
}

// Hotwords: GigaAM writes "Wildcart" without them (transcribe.cpp ignores them for GigaAM, so the
// block with them is wavo's own). ru-wild-card comes from make samples-he.
#[test]
fn gigaam_v3_e2e_rnnt_hotwords() {
  let samples = &["ru-wild-card", "ru-wild-card+hotwords=fleurs-ru"];
  check_on("gigaam-v3-e2e-rnnt", wavo::Backend::Gpu, samples);
  check_on("gigaam-v3-e2e-rnnt", wavo::Backend::Cpu, samples);
}

#[test]
fn gigaam_v3_e2e_ctc() {
  check("gigaam-v3-e2e-ctc", GIGAAM);
  too_long("gigaam-v3-e2e-ctc", "ru-long");
}

#[test]
fn gigaam_v3_rnnt() {
  check("gigaam-v3-rnnt", GIGAAM);
  too_long("gigaam-v3-rnnt", "ru-long");
}

#[test]
fn gigaam_v3_ctc() {
  check("gigaam-v3-ctc", GIGAAM);
  too_long("gigaam-v3-ctc", "ru-long");
}

#[test]
fn gigaam_multilingual_large_ctc() {
  check("gigaam-multilingual-large-ctc", &["ru", "ru-short", "ru-long", "jfk"]);
  too_long("gigaam-multilingual-large-ctc", "ru-long");
  long("gigaam-multilingual-large-ctc", "ru", true);
}

// GigaAM's Zapformer models: v4 knows English too, Multilingual-v2 20 more languages.
const GIGAAM_V4: &[&str] = &["jfk", "ru", "ru-short", "ru-long"];
const GIGAAM_ML2: &[&str] = &["german", "jfk", "ru", "ru-short", "ru-long"];

#[test]
fn gigaam_v4_e2e_rnnt() {
  check("gigaam-v4-e2e-rnnt", GIGAAM_V4);
  too_long("gigaam-v4-e2e-rnnt", "ru-long");
  long("gigaam-v4-e2e-rnnt", "ru", false);
  silence("gigaam-v4-e2e-rnnt");
}

#[test]
fn gigaam_multilingual_v2_e2e_rnnt() {
  check("gigaam-multilingual-v2-e2e-rnnt", GIGAAM_ML2);
  too_long("gigaam-multilingual-v2-e2e-rnnt", "ru-long");
  long("gigaam-multilingual-v2-e2e-rnnt", "ru", true);
}

// The CPU computes in f32 as the GPU does, in another order: the fixtures hold all the same.
#[test]
fn gigaam_v3_e2e_rnnt_cpu() {
  check_on("gigaam-v3-e2e-rnnt", wavo::Backend::Cpu, GIGAAM);
}

#[test]
fn gigaam_v3_e2e_ctc_cpu() {
  check_on("gigaam-v3-e2e-ctc", wavo::Backend::Cpu, GIGAAM);
}

#[test]
fn gigaam_v3_rnnt_cpu() {
  check_on("gigaam-v3-rnnt", wavo::Backend::Cpu, GIGAAM);
}

#[test]
fn gigaam_v3_ctc_cpu() {
  check_on("gigaam-v3-ctc", wavo::Backend::Cpu, GIGAAM);
}

#[test]
fn gigaam_v4_e2e_rnnt_cpu() {
  check_on("gigaam-v4-e2e-rnnt", wavo::Backend::Cpu, GIGAAM_V4);
}

#[test]
fn gigaam_multilingual_v2_e2e_rnnt_cpu() {
  check_on("gigaam-multilingual-v2-e2e-rnnt", wavo::Backend::Cpu, GIGAAM_ML2);
}

#[test]
fn gigaam_multilingual_large_ctc_cpu() {
  let samples = &["ru", "ru-short", "ru-long", "jfk"];
  check_on("gigaam-multilingual-large-ctc", wavo::Backend::Cpu, samples);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_v3_e2e_rnnt_ane() {
  check_ane("gigaam-v3-e2e-rnnt", 40, GIGAAM);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_v3_e2e_ctc_ane() {
  check_ane("gigaam-v3-e2e-ctc", 40, GIGAAM);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_v3_rnnt_ane() {
  check_ane("gigaam-v3-rnnt", 40, GIGAAM);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_v3_ctc_ane() {
  check_ane("gigaam-v3-ctc", 40, GIGAAM);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_multilingual_large_ctc_ane() {
  check_ane("gigaam-multilingual-large-ctc", 40, &["ru", "ru-short", "ru-long", "jfk"]);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_v4_e2e_rnnt_ane() {
  check_ane("gigaam-v4-e2e-rnnt", 40, GIGAAM_V4);
}

#[cfg(target_os = "macos")]
#[test]
fn gigaam_multilingual_v2_e2e_rnnt_ane() {
  check_ane("gigaam-multilingual-v2-e2e-rnnt", 40, GIGAAM_ML2);
}

// The `+hotwords=` blocks stay off the Neural Engine, which is held to its own tolerances.
const PARAKEET_V2: &[&str] =
  &["jfk", "dots", "jobs-silence", "jobs-silence+hotwords=product-names"];
const PARAKEET_V3: &[&str] = &["jfk", "ru-short", "uk-short", "uk-short+hotwords=fleurs-uk"];
const ULTRA: &[&str] = &[
  "jfk",
  "ru-short",
  "uk-long",
  "jobs-silence",
  "uk-long+hotwords=fleurs-uk",
  "jobs-silence+hotwords=product-names",
];

#[test]
fn parakeet_tdt_v2() {
  check("parakeet-tdt-0.6b-v2", PARAKEET_V2);
}

#[test]
fn parakeet_tdt_v3() {
  check("parakeet-tdt-0.6b-v3", PARAKEET_V3);
  long("parakeet-tdt-0.6b-v3", "jfk", false);
  long_vad("parakeet-tdt-0.6b-v3", "jfk", true);
}

// uk-long (29 s) is within the 30 s that transcribe.cpp takes in one pass; past them its VAD head
// splits the audio, which wavo doesn't.
#[test]
fn parakeet_ultra() {
  check("parakeet-ultra", ULTRA);
}

#[test]
fn parakeet_tdt_v2_cpu() {
  check_on("parakeet-tdt-0.6b-v2", wavo::Backend::Cpu, PARAKEET_V2);
}

#[test]
fn parakeet_tdt_v3_cpu() {
  check_on("parakeet-tdt-0.6b-v3", wavo::Backend::Cpu, PARAKEET_V3);
}

#[test]
fn parakeet_ultra_cpu() {
  check_on("parakeet-ultra", wavo::Backend::Cpu, ULTRA);
}

#[cfg(target_os = "macos")]
#[test]
fn parakeet_tdt_v2_ane() {
  check_ane("parakeet-tdt-0.6b-v2", 80, ENGLISH);
}

#[cfg(target_os = "macos")]
#[test]
fn parakeet_tdt_v3_ane() {
  check_ane("parakeet-tdt-0.6b-v3", 80, &["jfk", "ru-short", "uk-short"]);
}

#[cfg(target_os = "macos")]
#[test]
fn parakeet_ultra_ane() {
  check_ane("parakeet-ultra", 80, &["jfk", "ru-short", "uk-long", "jobs-silence"]);
}

#[test]
fn parakeet_tdt_v3_he() {
  check("parakeet-tdt-0.6b-v3-he", &["he-short", "he-long"]);
}

#[test]
fn parakeet_tdt_v3_uk() {
  check("parakeet-tdt-0.6b-v3-uk", &["uk-short", "uk-long", "jfk"]);
}

#[test]
fn parakeet_tdt_v3_he_cpu() {
  check_on("parakeet-tdt-0.6b-v3-he", wavo::Backend::Cpu, &["he-short", "he-long"]);
}

#[test]
fn parakeet_tdt_v3_uk_cpu() {
  check_on("parakeet-tdt-0.6b-v3-uk", wavo::Backend::Cpu, &["uk-short", "uk-long", "jfk"]);
}

#[cfg(target_os = "macos")]
#[test]
fn parakeet_tdt_v3_uk_ane() {
  check_ane("parakeet-tdt-0.6b-v3-uk", 80, &["uk-short", "uk-long", "jfk"]);
}

const WHISPER: &[&str] = &["jfk", "zh-short", "ru-long", "jobs-silence"];
const ENGLISH: &[&str] = &["jfk", "dots", "jobs-silence"];
// The last two with the language set: whisper-tiny takes uk-short for Russian, and ru-long is told
// the wrong one across two windows.
const WHISPER_TINY: &[&str] =
  &["jfk", "zh-short", "ru-long", "jobs-silence", "uk-short+lang=uk", "ru-long+lang=uk"];

#[test]
fn whisper_large_v3_turbo() {
  check("whisper-large-v3-turbo", WHISPER);
}

#[test]
fn ivrit_whisper_large_v3_turbo() {
  check("ivrit-whisper-large-v3-turbo", &["he-short", "he-long"]);
}

#[test]
fn whisper_tiny() {
  check("whisper-tiny", WHISPER_TINY);
  // ru-long is past 30 s: two windows.
  detect(
    "whisper-tiny",
    &[("jfk", "en"), ("zh-short", "zh"), ("ru-long", "ru"), ("uk-short", "ru")],
  );
}

#[test]
fn whisper_base() {
  check("whisper-base", &["jfk", "zh-short", "uk-short", "dots"]);
}

#[test]
fn whisper_small() {
  check("whisper-small", &["jfk", "zh-short", "ru-long", "uk-short"]);
}

#[test]
fn whisper_medium() {
  check("whisper-medium", WHISPER);
}

#[test]
fn whisper_large_v3() {
  check("whisper-large-v3", WHISPER);
}

#[test]
fn whisper_tiny_en() {
  check("whisper-tiny.en", ENGLISH);
}

#[test]
fn whisper_base_en() {
  check("whisper-base.en", ENGLISH);
}

#[test]
fn whisper_small_en() {
  check("whisper-small.en", ENGLISH);
}

#[test]
fn whisper_medium_en() {
  check("whisper-medium.en", ENGLISH);
}

#[test]
fn whisper_large() {
  check("whisper-large", &["jfk", "zh-short", "ru-long", "uk-short"]);
}

#[test]
fn whisper_large_v2() {
  check("whisper-large-v2", WHISPER);
}

#[test]
fn breeze_asr_25() {
  check("Breeze-ASR-25", &["jfk", "zh-short", "zh-long", "jobs-silence"]);
}

#[test]
fn moonshine_tiny() {
  check("moonshine-tiny", ENGLISH);
  too_long("moonshine-tiny", "dots");
}

#[test]
fn moonshine_base() {
  check("moonshine-base", ENGLISH);
  too_long("moonshine-base", "dots");
}

// English, a clip past 35 s cut in two, Chinese told, silence.
const COHERE: &[&str] = &[
  "jfk",
  "dots",
  "zh-short+lang=zh",
  "jobs-silence",
  "turn-uncertain-en",
  "turn-uncertain-en+clean",
];

#[test]
fn cohere_transcribe_2_nano() {
  check("cohere-transcribe-2.0-nano", COHERE);
}

#[test]
fn cohere_transcribe_2() {
  check("cohere-transcribe-2.0", COHERE);
}

// English, Chinese heard and told, Cantonese, a clip past 30 s, hotwords, then silence without
// them: the prompt's prefix changes twice.
const QWEN3_ASR: &[&str] = &[
  "jfk",
  "zh-short",
  "zh-short+lang=zh",
  "yue",
  "dots",
  "product-names+hotwords=product-names",
  "jobs-silence",
];

#[test]
fn qwen3_asr_0_6b() {
  check("Qwen3-ASR-0.6B", QWEN3_ASR);
  heard("Qwen3-ASR-0.6B", &[("jfk", "en"), ("zh-short", "zh"), ("yue", "yue")]);
}

#[test]
fn qwen3_asr_1_7b() {
  check("Qwen3-ASR-1.7B", QWEN3_ASR);
  heard("Qwen3-ASR-1.7B", &[("jfk", "en"), ("zh-short", "zh"), ("yue", "yue")]);
}

const MOSS: &[&str] =
  &["jfk", "dots", "jobs-silence", "sortformer-2spk-mix", "multitalker-2spk-mix"];

#[test]
fn moss_transcribe_cpu() {
  check_on("moss-transcribe", wavo::Backend::Cpu, &["jfk", "jobs-silence", "sortformer-2spk-mix"]);
}

#[test]
fn moss_transcribe() {
  check("moss-transcribe", MOSS);
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path("moss-transcribe"), wavo::Backend::Gpu).unwrap();
  assert!(model.has_speakers());
  assert_eq!(model.max_audio_ms(), Some(120_000));

  // Pure silence yields an empty transcript (no assistant refusal leakage).
  let silent = model.transcribe(&vec![0.0f32; 16_000 * 10]).unwrap();
  assert!(silent.text.is_empty() && silent.utterances.is_empty() && silent.events.is_empty());

  // Prompt hints (language + hotwords) execute cleanly and produce structured utterances.
  let jfk = read_sample("jfk");
  let mut opts = wavo::Options::default();
  opts.language = Some("en".into());
  opts.hotwords = vec!["Americans".into(), "country".into()];
  let hinted = model.transcribe_with(&jfk, &opts).unwrap();
  assert_eq!(hinted.language.as_deref(), Some("en"));
  assert!(!hinted.text.is_empty() && !hinted.utterances.is_empty());

  // Multi-window overlapping inference with cross-window speaker stitching and cancellation.
  let multi = read_sample("nemotron3-diar-8spk-mix-trunc");
  let mut long_opts = wavo::Options::default();
  long_opts.window_ms = Some(45_000);
  let mut pieces = 0usize;
  let stitched = model
    .transcribe_long(&multi, &long_opts, |p| {
      pieces += 1;
      assert!(p.count >= 2);
      ControlFlow::Continue(())
    })
    .unwrap();
  assert!(pieces >= 2);
  assert!(!stitched.text.is_empty());
  assert!(stitched.utterances.len() >= 10);
  // Utterances carry multiple distinct speakers across windows.
  let speakers: std::collections::BTreeSet<u32> =
    stitched.utterances.iter().filter_map(|u| u.speaker).collect();
  assert!(speakers.len() >= 4, "expected >=4 stitched speakers, got {speakers:?}");

  // Cancellation stops cleanly after the first window.
  let mut seen = 0usize;
  let cancelled = model.transcribe_long(&multi, &long_opts, |_| {
    seen += 1;
    ControlFlow::Break(())
  });
  assert!(matches!(cancelled, Err(wavo::Error::Cancelled)) && seen == 1);

  // Drop the GPU model before spawning `wavo serve moss-transcribe` so 8 GiB VRAM stays clear.
  drop(model);
  #[cfg(feature = "cli")]
  {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    struct KillOnDrop(std::process::Child);
    impl Drop for KillOnDrop {
      fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
      }
    }

    let mut child = KillOnDrop(
      Command::new(env!("CARGO_BIN_EXE_wavo"))
        .args(["serve", "moss-transcribe", "--backend", "gpu", "--port", "0"])
        .stderr(Stdio::piped())
        .spawn()
        .unwrap(),
    );
    let stderr = child.0.stderr.take().unwrap();
    let mut lines = BufReader::new(stderr).lines();
    let url = lines
      .by_ref()
      .map(Result::unwrap)
      .find_map(|l| l.strip_prefix("listening on ").map(str::to_string))
      .expect("wavo serve moss-transcribe exited before listening");
    std::thread::spawn(move || lines.for_each(drop));

    let jfk_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("3rd/transcribe.cpp/samples/jfk.wav");
    let prod_path =
      Path::new(env!("CARGO_MANIFEST_DIR")).join("3rd/transcribe.cpp/samples/product-names.wav");
    let curl = |path: &str, fields: &[&str]| {
      let mut cmd = Command::new("curl");
      cmd.args(["-sS", "--fail-with-body"]).args(fields.iter().flat_map(|f| ["-F", f]));
      let out = cmd.arg(format!("{url}{path}")).output().unwrap();
      assert!(out.status.success(), "{}: {}", path, String::from_utf8_lossy(&out.stderr));
      String::from_utf8(out.stdout).unwrap()
    };

    let jfk_f = format!("file=@{}", jfk_path.display());
    let prod_f = format!("file=@{}", prod_path.display());
    let diar = curl(
      "/v1/audio/transcriptions",
      &[&jfk_f, "model=moss-transcribe", "response_format=diarized_json", "window_ms=0"],
    );
    assert!(diar.contains("\"speaker\": \"A\"") && diar.contains("\"start\": 0.28"), "{diar}");

    let hinted_http = curl(
      "/v1/audio/transcriptions",
      &[
        &prod_f,
        "model=moss-transcribe",
        "language=en",
        "hotwords=QuirkQuid,P3-Quattro",
        "diarize=true",
        "response_format=text",
      ],
    );
    assert!(
      hinted_http.contains("Speaker 1:") && hinted_http.contains("QuirkQuid"),
      "{hinted_http}"
    );

    let asr_diar = curl(
      "/asr?model=moss-transcribe&language=en&output=diarized_json&vad=false",
      &[&format!("audio_file=@{}", jfk_path.display())],
    );
    assert!(asr_diar.contains("\"speaker\": \"A\""), "{asr_diar}");

    drop(child);
  }
}

/// The language the transcript of each sample names, untold, is the expected one.
fn heard(name: &str, expected: &[(&str, &str)]) {
  let _gpu = GPU.lock().unwrap_or_else(PoisonError::into_inner);
  let model = wavo::Model::load_with(model_path(name), wavo::Backend::Gpu).unwrap();
  for &(sample, code) in expected {
    let language = model.transcribe(&read_sample(sample)).unwrap().language;
    assert_eq!(language.as_deref(), Some(code), "{name} {sample}");
  }
}

#[cfg(target_os = "macos")]
#[test]
fn cohere_transcribe_2_nano_ane() {
  check_ane("cohere-transcribe-2.0-nano", 80, &["jfk", "dots", "jobs-silence"]);
}

// The blocks are wavo's own turns on the M5's GPU, not parakeet.cpp's: wavo chunks the audio as the
// model card's offline config does (30.4 s ahead), parakeet.cpp as the GGUF does (21.12 s, nothing
// ahead), which lowers AMI's DER and puts dots-full 214 to 218 of its 21585 speech frames from
// parakeet.cpp's turns across kernel tiers and the CPU, at the edge of the 1% (approved by the
// person on 2026-11-15).
const DIARIZATION: &[&str] =
  &["sortformer-2spk-mix", "multitalker-2spk-mix", "jfk", "dots", "dots-full", "noise"];

#[test]
fn nemotron_diarization() {
  check("Nemotron-3-Diarization", DIARIZATION);
}

// As the GPU, the CPU computes in f32 and keeps the decoder caches in f16.
#[test]
fn whisper_large_v3_turbo_cpu() {
  check_on("whisper-large-v3-turbo", wavo::Backend::Cpu, WHISPER);
}

#[test]
fn ivrit_whisper_large_v3_turbo_cpu() {
  check_on("ivrit-whisper-large-v3-turbo", wavo::Backend::Cpu, &["he-short", "he-long"]);
}

#[test]
fn whisper_tiny_cpu() {
  check_on("whisper-tiny", wavo::Backend::Cpu, WHISPER_TINY);
}

#[test]
fn whisper_base_cpu() {
  check_on("whisper-base", wavo::Backend::Cpu, &["jfk", "zh-short", "uk-short", "dots"]);
}

#[test]
fn whisper_small_cpu() {
  check_on("whisper-small", wavo::Backend::Cpu, &["jfk", "zh-short", "ru-long", "uk-short"]);
}

#[test]
fn whisper_medium_cpu() {
  check_on("whisper-medium", wavo::Backend::Cpu, WHISPER);
}

#[test]
fn whisper_large_v3_cpu() {
  check_on("whisper-large-v3", wavo::Backend::Cpu, WHISPER);
}

#[test]
fn whisper_tiny_en_cpu() {
  check_on("whisper-tiny.en", wavo::Backend::Cpu, ENGLISH);
}

#[test]
fn whisper_base_en_cpu() {
  check_on("whisper-base.en", wavo::Backend::Cpu, ENGLISH);
}

#[test]
fn whisper_small_en_cpu() {
  check_on("whisper-small.en", wavo::Backend::Cpu, ENGLISH);
}

#[test]
fn whisper_medium_en_cpu() {
  check_on("whisper-medium.en", wavo::Backend::Cpu, ENGLISH);
}

#[test]
fn whisper_large_cpu() {
  check_on("whisper-large", wavo::Backend::Cpu, &["jfk", "zh-short", "ru-long", "uk-short"]);
}

#[test]
fn whisper_large_v2_cpu() {
  check_on("whisper-large-v2", wavo::Backend::Cpu, WHISPER);
}

#[test]
fn breeze_asr_25_cpu() {
  check_on("Breeze-ASR-25", wavo::Backend::Cpu, &["jfk", "zh-short", "zh-long", "jobs-silence"]);
}

#[test]
fn moonshine_tiny_cpu() {
  check_on("moonshine-tiny", wavo::Backend::Cpu, ENGLISH);
}

#[test]
fn moonshine_base_cpu() {
  check_on("moonshine-base", wavo::Backend::Cpu, ENGLISH);
}

#[test]
fn cohere_transcribe_2_nano_cpu() {
  check_on("cohere-transcribe-2.0-nano", wavo::Backend::Cpu, COHERE);
}

#[test]
fn cohere_transcribe_2_cpu() {
  check_on("cohere-transcribe-2.0", wavo::Backend::Cpu, COHERE);
}

#[test]
fn qwen3_asr_0_6b_cpu() {
  check_on("Qwen3-ASR-0.6B", wavo::Backend::Cpu, QWEN3_ASR);
}

#[test]
fn qwen3_asr_1_7b_cpu() {
  check_on("Qwen3-ASR-1.7B", wavo::Backend::Cpu, QWEN3_ASR);
}

// Speech in silence, noise, a clip past the limit and minutes of talk.
const VAD: &[&str] = &["jfk", "jobs-silence", "noise", "ru-long", "german", "dots-full"];

#[test]
fn gigaam_vad() {
  check("gigaam-vad", VAD);
}

#[test]
fn gigaam_vad_cpu() {
  check_on("gigaam-vad", wavo::Backend::Cpu, VAD);
}

#[test]
fn nemotron_diarization_cpu() {
  check_on("Nemotron-3-Diarization", wavo::Backend::Cpu, DIARIZATION);
}
