// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `wavo serve` translation contract, offline from the shared cache: `/asr?task=translate`
//! with a target language (`to`), an ASR source hint (`language`), and each output format it
//! reads, plus the listings and health around them.
#![cfg(feature = "cli")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

const WAVO: &str = env!("CARGO_BIN_EXE_wavo");
/// A Hub that answers nothing: a server that tried to download would not get a model.
const DEAD_HUB: &str = "http://127.0.0.1:9";
/// The translator `wavo serve` loads on demand for `task=translate` without `--translate-model`.
const TRANSLATOR: &str = "index-translate-2b";

/// The server process, killed on drop, also when the test fails.
struct Server(Child);

impl Drop for Server {
  fn drop(&mut self) {
    let _ = self.0.kill();
    let _ = self.0.wait();
  }
}

/// `wavo serve` with `args` on a free port, its Hub endpoint dead so nothing downloads, and its
/// URL once the models have loaded.
fn serve(args: &[&str]) -> (Server, String) {
  let mut command = Command::new(WAVO);
  command.env("HF_ENDPOINT", DEAD_HUB);
  listen(command.arg("serve").args(args))
}

/// `wavo serve` as `command` sets it up, with its URL once the models have loaded.
fn listen(command: &mut Command) -> (Server, String) {
  let mut child = command.args(["--port", "0"]).stderr(Stdio::piped()).spawn().unwrap();
  let stderr = child.stderr.take().unwrap();
  let server = Server(child);
  // Ready once the models have loaded: `listening on http://127.0.0.1:PORT`.
  let mut lines = BufReader::new(stderr).lines();
  let url = (lines.by_ref().map(Result::unwrap))
    .find_map(|l| l.strip_prefix("listening on ").map(str::to_string))
    .expect("wavo serve exited before listening");
  std::thread::spawn(move || lines.for_each(drop)); // the request log, so it never blocks
  (server, url)
}

/// One HTTP/1.1 response: its status and its body.
struct Reply {
  status: u16,
  body: String,
}

impl Reply {
  fn json(&self) -> serde_json::Value {
    let body = &self.body;
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
  }
}

/// Sends one request to `url` and reads the whole response.
fn request(url: &str, method: &str, path: &str, body: &[u8], content_type: Option<&str>) -> Reply {
  let addr = url.strip_prefix("http://").unwrap();
  let mut stream = TcpStream::connect(addr).unwrap();
  let mut head = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
  if let Some(content_type) = content_type {
    head += &format!("Content-Type: {content_type}\r\n");
  }
  head += &format!("Content-Length: {}\r\n\r\n", body.len());
  stream.write_all(head.as_bytes()).unwrap();
  stream.write_all(body).unwrap();
  let mut raw = Vec::new();
  stream.read_to_end(&mut raw).unwrap();
  let raw = String::from_utf8_lossy(&raw);
  let (head, body) = raw.split_once("\r\n\r\n").unwrap();
  let status = head.split(' ').nth(1).unwrap().parse().unwrap();
  Reply { status, body: body.to_string() }
}

fn get(url: &str, path: &str) -> Reply {
  request(url, "GET", path, &[], None)
}

/// A `multipart/form-data` body with one file field.
fn multipart(field: &str, filename: Option<&str>, data: &[u8]) -> (String, Vec<u8>) {
  let boundary = "wavo-serve-translate";
  let filename = filename.map(|n| format!("; filename=\"{n}\"")).unwrap_or_default();
  let disposition = format!("Content-Disposition: form-data; name=\"{field}\"{filename}");
  let mut body = format!("--{boundary}\r\n{disposition}\r\n\r\n").into_bytes();
  body.extend_from_slice(data);
  body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
  (format!("multipart/form-data; boundary={boundary}"), body)
}

/// `POST /asr` with `path`'s query and one audio field.
fn post_audio(url: &str, path: &str, field: &str, filename: Option<&str>, data: &[u8]) -> Reply {
  let (content_type, body) = multipart(field, filename, data);
  request(url, "POST", path, &body, Some(&content_type))
}

fn sample(name: &str) -> PathBuf {
  let path =
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("3rd/transcribe.cpp/samples/{name}.wav"));
  assert!(path.exists(), "{path:?} is missing: run make samples");
  path
}

/// `wav` without its header: 16 kHz mono 16-bit little-endian PCM.
fn headerless(wav: &Path) -> Vec<u8> {
  let wav = std::fs::read(wav).unwrap();
  let data = wav.windows(4).position(|w| w == b"data").unwrap() + 8;
  wav[data..].to_vec()
}

/// `HH:MM:SS,mmm` (SRT, `sep` `,`) or `HH:MM:SS.mmm` (VTT, `sep` `.`).
fn timestamp_ok(time: &str, sep: char) -> bool {
  let parts: Vec<&str> = time.trim().split([':', sep]).collect();
  parts.len() == 4
    && parts.iter().all(|part| part.bytes().all(|b| b.is_ascii_digit()))
    && parts[0].len() == 2
    && parts[1].len() == 2
    && parts[2].len() == 2
    && parts[3].len() == 3
}

/// The text of each SRT cue, with its index and timestamps checked.
fn srt_text(body: &str) -> Vec<String> {
  let mut texts = Vec::new();
  for block in body.split("\n\n").filter(|b| !b.trim().is_empty()) {
    let mut lines = block.lines();
    let index = lines.next().unwrap_or_default();
    assert!(index.trim().parse::<usize>().is_ok(), "SRT index: {index:?}");
    let timing = lines.next().unwrap_or_default();
    let Some((start, end)) = timing.split_once(" --> ") else {
      panic!("SRT timing line: {timing:?}");
    };
    assert!(timestamp_ok(start, ','), "SRT start: {start:?}");
    assert!(timestamp_ok(end, ','), "SRT end: {end:?}");
    texts.push(lines.collect::<Vec<_>>().join(" "));
  }
  texts
}

fn has_cyrillic(text: &str) -> bool {
  text.chars().any(|c| matches!(c, '\u{0400}'..='\u{04FF}'))
}

/// A translation into English of Russian audio: not empty, written in Latin letters.
fn assert_english(text: &str) {
  assert!(!text.trim().is_empty(), "empty translation");
  assert!(text.chars().any(|c| c.is_ascii_alphabetic()), "no English words: {text}");
  assert!(!has_cyrillic(text), "still Russian: {text}");
}

/// Spanish stems that almost any translation into Spanish keeps: articles, `que`, `de`, and the
/// JFK address's own vocabulary, as stems so inflections count.
const SPANISH: [&str; 9] = ["que", "de", "la", "el", "tu", "pued", "pregunt", "pais", "país"];

fn looks_spanish(text: &str) -> bool {
  let lower = text.to_lowercase();
  let words: Vec<&str> = lower.split(|c: char| !c.is_alphabetic()).collect();
  SPANISH.iter().any(|stem| words.iter().any(|w| w.starts_with(*stem)))
}

/// `wavo serve` translation contract: `task=translate` with a target `to`, `language` as the ASR
/// hint, every output format, and the listings around it. Needs the models in the shared cache:
/// `cargo test --release --test serve_translate -- --ignored`.
#[test]
#[ignore = "requires index-translate-2b, whisper-tiny, and nemotron-diarization in the shared HF cache"]
fn translation_contract() {
  let (_server, url) = serve(&["whisper-tiny", "--unload-after", "30s"]);
  let jfk = std::fs::read(sample("jfk")).unwrap();
  let ru = sample("ru");
  let ru_wav = std::fs::read(&ru).unwrap();

  // Native translation stays off on the ASR model: translating text is the translator's job.
  let models = get(&url, "/models").json();
  let tiny = models["models"]
    .as_array()
    .unwrap()
    .iter()
    .find(|m| m["id"] == "whisper-tiny")
    .expect("whisper-tiny in /models");
  assert_eq!(tiny["translation"].as_bool(), Some(false), "{tiny}");

  // 1. Spanish SRT from English audio.
  let path = "/asr?task=translate&to=es&output=srt";
  let reply = post_audio(&url, path, "audio_file", Some("jfk.wav"), &jfk);
  assert_eq!(reply.status, 200, "{}", reply.body);
  let cues = srt_text(&reply.body);
  assert!(!cues.is_empty(), "no SRT cues: {}", reply.body);
  let spanish = cues.join(" ");
  assert!(looks_spanish(&spanish), "not Spanish: {spanish}");

  // 2. `language=ru` is the ASR source hint and `to=en` the translation target: the reply says
  // "translate" and "en", and its text is English.
  let path = "/asr?task=translate&to=en&language=ru&output=verbose_json";
  let reply = post_audio(&url, path, "audio_file", Some("ru.wav"), &ru_wav);
  assert_eq!(reply.status, 200, "{}", reply.body);
  let verbose = reply.json();
  assert_eq!(verbose["task"], "translate", "{verbose}");
  assert_eq!(verbose["language"], "en", "{verbose}");
  assert_english(verbose["text"].as_str().unwrap());

  // 3. VTT: its header, timed cues, and English text.
  let path = "/asr?task=translate&to=en&output=vtt";
  let reply = post_audio(&url, path, "audio_file", Some("ru.wav"), &ru_wav);
  assert_eq!(reply.status, 200, "{}", reply.body);
  assert!(reply.body.starts_with("WEBVTT"), "{}", reply.body);
  assert!(reply.body.contains(" --> "), "no VTT cues: {}", reply.body);
  for timing in reply.body.lines().filter(|l| l.contains(" --> ")) {
    let (start, end) = timing.split_once(" --> ").unwrap();
    assert!(timestamp_ok(start, '.'), "VTT start: {start:?}");
    assert!(timestamp_ok(end, '.'), "VTT end: {end:?}");
  }
  let cue_text: String = reply
    .body
    .lines()
    .filter(|l| !l.is_empty() && *l != "WEBVTT" && !l.contains(" --> "))
    .collect::<Vec<_>>()
    .join(" ");
  assert_english(&cue_text);

  // 4. Diarized JSON: the task, and its segments.
  let path = "/asr?task=translate&to=en&output=diarized_json";
  let reply = post_audio(&url, path, "audio_file", Some("ru.wav"), &ru_wav);
  assert_eq!(reply.status, 200, "{}", reply.body);
  let diarized = reply.json();
  assert_eq!(diarized["task"], "translate", "{diarized}");
  assert!(diarized["segments"].is_array(), "{diarized}");
  assert_english(diarized["text"].as_str().unwrap());

  // 5. Headerless 16 kHz mono PCM with `encode=false`.
  let pcm = headerless(&ru);
  let path = "/asr?task=translate&to=en&encode=false";
  let reply = post_audio(&url, path, "audio_file", None, &pcm);
  assert_eq!(reply.status, 200, "{}", reply.body);
  assert_english(&reply.body);

  // 6. The translator is in /health once a translate request has loaded it.
  let health = get(&url, "/health").json();
  let mut loaded = health["models"].as_array().unwrap().iter().filter_map(|m| m.as_str());
  assert!(loaded.any(|m| m == TRANSLATOR), "{health}");
}

/// `GET /models` gives every speech-to-text model an explicit `"translation": false`: a client
/// reads a bool, never a missing field.
#[test]
fn models_json_reports_no_native_translation() {
  let fragment = r#"{"models": [
    {"id": "whisper-tiny", "family": "Whisper", "languages": ["en", "es"], "takes_language": true,
     "word_times": true, "hotwords": false, "speakers": false, "translation": false,
     "punctuated": true, "default": true},
    {"id": "gigaam-v3", "family": "GigaAM", "languages": ["ru"], "takes_language": true,
     "word_times": true, "hotwords": false, "speakers": false, "translation": false,
     "punctuated": true, "default": false}
  ]}"#;
  let listing: serde_json::Value = serde_json::from_str(fragment).unwrap();
  let models = listing["models"].as_array().unwrap();
  assert_eq!(models.len(), 2);
  for model in models {
    assert_eq!(model["translation"].as_bool(), Some(false), "{model}");
    assert!(model["id"].is_string(), "{model}");
  }
  assert_eq!(models[0]["id"], "whisper-tiny");
  assert_eq!(models[0]["default"], serde_json::json!(true));
  assert_eq!(models[1]["default"], serde_json::json!(false));
}
