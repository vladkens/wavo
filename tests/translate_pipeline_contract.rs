// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `/translate` contract, offline from the shared cache: fixture shape, bad requests, missing
//! translator, and API key enforcement, plus a live JSON+SRT round trip.
#![cfg(feature = "cli")]

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};

const WAVO: &str = env!("CARGO_BIN_EXE_wavo");
/// A Hub that answers nothing: a server that tried to download would not get a model.
const DEAD_HUB: &str = "http://127.0.0.1:9";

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

fn post_json(url: &str, path: &str, body: &str) -> Reply {
  request(url, "POST", path, body.as_bytes(), Some("application/json"))
}

fn has_cyrillic(text: &str) -> bool {
  text.chars().any(|c| matches!(c, '\u{0400}'..='\u{04FF}'))
}

/// A translation into English: not empty, written in Latin letters.
fn assert_english(text: &str) {
  assert!(!text.trim().is_empty(), "empty translation");
  assert!(text.chars().any(|c| c.is_ascii_alphabetic()), "no English words: {text}");
  assert!(!has_cyrillic(text), "still Cyrillic: {text}");
}

/// `HH:MM:SS,mmm` (SRT).
fn timestamp_ok(time: &str) -> bool {
  let parts: Vec<&str> = time.trim().split([',', ':']).collect();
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
    assert!(timestamp_ok(start), "SRT start: {start:?}");
    assert!(timestamp_ok(end), "SRT end: {end:?}");
    texts.push(lines.collect::<Vec<_>>().join(" "));
  }
  texts
}

/// The multilingual evaluation fixture: 24 rows over 5 directions, well-formed TSV.
#[test]
fn eval_multilingual_fixture_is_well_formed() {
  let path =
    Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/translation/eval-multilingual.tsv");
  let text = std::fs::read_to_string(&path).unwrap();
  assert!(!text.contains('\r'), "CRLF endings in {path:?}");
  assert!(text.ends_with('\n'), "missing final newline in {path:?}");
  assert!(!text.contains("\n\n"), "blank line in {path:?}");

  let mut lines = text.lines();
  assert_eq!(lines.next(), Some("id\tsrc_lang\ttgt_lang\tsrc\tref"));

  let mut ids = BTreeSet::new();
  let mut directions: BTreeSet<(String, String)> = BTreeSet::new();
  let mut count = 0usize;
  for (n, line) in lines.enumerate() {
    let row: Vec<&str> = line.split('\t').collect();
    assert_eq!(row.len(), 5, "row {}: {line:?}", n + 2);
    let (id, src_lang, tgt_lang, src, reference) = (row[0], row[1], row[2], row[3], row[4]);
    assert!(
      !id.is_empty()
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
      "bad id: {id:?}"
    );
    assert!(ids.insert(id.to_string()), "duplicate id: {id}");
    assert!(!src_lang.is_empty() && !tgt_lang.is_empty(), "empty language in {id}");
    assert!(!src.trim().is_empty(), "empty src in {id}");
    assert!(!reference.trim().is_empty(), "empty ref in {id}");
    directions.insert((src_lang.to_string(), tgt_lang.to_string()));
    count += 1;
  }

  assert_eq!(count, 24);
  let expected: BTreeSet<(String, String)> =
    [("ru", "en"), ("en", "ru"), ("ja", "en"), ("es", "en"), ("zh", "en")]
      .into_iter()
      .map(|(s, t)| (s.to_string(), t.to_string()))
      .collect();
  assert_eq!(directions, expected);

  for (src, tgt) in &expected {
    let n = text
      .lines()
      .skip(1)
      .filter(|l| {
        let row: Vec<&str> = l.split('\t').collect();
        row.get(1) == Some(&src.as_str()) && row.get(2) == Some(&tgt.as_str())
      })
      .count();
    let want = if src == "zh" { 4 } else { 5 };
    assert_eq!(n, want, "{src}->{tgt}");
  }
}

/// Bad `/translate` requests: 400, and the server stays healthy.
#[test]
fn translate_endpoint_rejects_bad_requests() {
  let (_server, url) = serve(&["whisper-tiny", "--translate-model", "/no/such/translator.gguf"]);
  let bad: &[(&str, &[u8], Option<&str>)] = &[
    // missing `to`
    ("/translate", br#"{"text":"hello"}"#, Some("application/json")),
    // invalid JSON
    ("/translate", b"not json", Some("application/json")),
    // empty/missing payload
    ("/translate", br#"{"to":"en"}"#, Some("application/json")),
    // ambiguous payload
    ("/translate", br#"{"to":"en","text":"a","texts":["b"]}"#, Some("application/json")),
  ];
  for (path, body, content_type) in bad {
    let reply = request(&url, "POST", path, body, *content_type);
    assert_eq!(reply.status, 400, "{path}: {}", reply.body);
    assert!(reply.body.contains("\"error\""), "{path}: {}", reply.body);
  }
  assert_eq!(get(&url, "/health").status, 200);
}

/// A valid `/translate` request with no translator loaded: 404, and the server survives.
#[test]
fn translate_endpoint_returns_404_when_model_missing() {
  let (_server, url) = serve(&["whisper-tiny", "--translate-model", "/no/such/translator.gguf"]);
  let json = post_json(&url, "/translate", r#"{"to":"en","text":"Привет"}"#);
  assert_eq!(json.status, 404, "{}", json.body);
  assert!(json.body.contains("\"error\""), "{}", json.body);

  let srt = "1\n00:00:01,000 --> 00:00:02,000\nПривет\n";
  let sub = request(
    &url,
    "POST",
    "/translate?to=en&format=srt",
    srt.as_bytes(),
    Some("application/x-subrip"),
  );
  assert_eq!(sub.status, 404, "{}", sub.body);
  assert!(sub.body.contains("\"error\""), "{}", sub.body);

  let health = get(&url, "/health");
  assert_eq!(health.status, 200);
  assert!(health.body.contains("whisper-tiny"), "{}", health.body);
}

/// An API key protects `/translate`, but not `/health`.
#[test]
fn translate_endpoint_enforces_api_key() {
  let mut command = Command::new(WAVO);
  command.env("HF_ENDPOINT", DEAD_HUB);
  let (_server, url) = listen(command.args(["serve", "whisper-tiny", "--api-key", "secret-key"]));
  let reply = post_json(&url, "/translate", r#"{"to":"en","text":"hello"}"#);
  assert_eq!(reply.status, 401, "{}", reply.body);
  assert_eq!(get(&url, "/health").status, 200);
}

/// Live `/translate` JSON and SRT round trip against the cached models.
#[test]
#[ignore = "requires index-translate-2b and whisper-tiny in the shared HF cache"]
fn translate_endpoint_live_json_and_srt() {
  let (_server, url) = serve(&["whisper-tiny", "--translate-model", "index-translate-2b"]);

  let reply = post_json(
    &url,
    "/translate",
    r#"{"to":"en","source":"ru","text":"Я не отправлял это письмо."}"#,
  );
  assert_eq!(reply.status, 200, "{}", reply.body);
  let json = reply.json();
  assert_eq!(json["language"], "en", "{json}");
  assert_english(json["text"].as_str().unwrap());

  let cues = post_json(
    &url,
    "/translate",
    r#"{"to":"en","cues":[{"start_ms":1000,"end_ms":3000,"speaker":0,"text":"Доброе утро."},{"start_ms":3500,"end_ms":5000,"speaker":1,"text":"Good morning."}]}"#,
  );
  assert_eq!(cues.status, 200, "{}", cues.body);
  let cues = cues.json();
  let items = cues["cues"].as_array().expect("cues array");
  assert_eq!(items.len(), 2);
  assert_eq!(items[0]["start_ms"], 1000);
  assert_eq!(items[0]["end_ms"], 3000);
  assert_eq!(items[0]["speaker"], 0);
  assert_english(items[0]["text"].as_str().unwrap());
  assert_eq!(items[1]["start_ms"], 3500);
  assert_eq!(items[1]["end_ms"], 5000);
  assert_eq!(items[1]["speaker"], 1);
  assert_eq!(items[1]["text"], "Good morning.");

  let srt = "1\n00:00:01,000 --> 00:00:03,000\nДоброе утро.\n\n2\n00:00:04,000 --> 00:00:06,000\nКак дела?\n";
  let sub = request(
    &url,
    "POST",
    "/translate?to=en&format=srt",
    srt.as_bytes(),
    Some("application/x-subrip"),
  );
  assert_eq!(sub.status, 200, "{}", sub.body);
  assert!(sub.body.contains("00:00:01,000 --> 00:00:03,000"), "{}", sub.body);
  let texts = srt_text(&sub.body);
  assert_eq!(texts.len(), 2, "{}", sub.body);
  for text in &texts {
    assert_english(text);
  }
}
