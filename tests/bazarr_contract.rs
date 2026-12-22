// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Bazarr's contract with `wavo serve`, offline from the shared cache: the listings and health it
//! reads, the `/asr` parameters it sends, and the errors it must get instead of a crash.
#![cfg(feature = "cli")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

const WAVO: &str = env!("CARGO_BIN_EXE_wavo");
/// A Hub that answers nothing: a server that tried to download would not get a model.
const DEAD_HUB: &str = "http://127.0.0.1:9";
/// The text `whisper-tiny` writes for `jfk`.
const JFK: &str = "And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.";
/// The text translation models of `hub::MODELS`: not speech-to-text, so never served or listed.
const TRANSLATORS: [&str; 3] = ["index-translate-2b", "hy-mt3-1.8b", "qwen3-4b-translate"];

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
  let boundary = "wavo-bazarr-contract";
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

/// `wav` without its header: 16 kHz mono 16-bit little-endian PCM, as Bazarr sends it.
fn headerless(wav: &Path) -> Vec<u8> {
  let wav = std::fs::read(wav).unwrap();
  let data = wav.windows(4).position(|w| w == b"data").unwrap() + 8;
  wav[data..].to_vec()
}

/// `GET /status`, `/health`, `/v1/models` and `/models`: what Bazarr reads to pick a model, with
/// no translation model loaded at start and none listed.
#[test]
fn listings_leave_out_translation_models() {
  let (_server, url) = serve(&["whisper-tiny", "--unload-after", "30s"]);

  let status = get(&url, "/status");
  assert_eq!(status.status, 200);
  assert_eq!(status.body, format!("{{\"version\": \"wavo {}\"}}\n", env!("CARGO_PKG_VERSION")));

  let health = get(&url, "/health").json();
  assert_eq!(health["status"], "ok");
  assert_eq!(health["models"], serde_json::json!(["whisper-tiny"]));
  assert_eq!(health["max_concurrency"], 1);

  let openai = get(&url, "/v1/models").json();
  let ids: Vec<&str> =
    openai["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
  assert!(ids.contains(&"whisper-tiny"), "{ids:?}");
  for translator in TRANSLATORS {
    assert!(!ids.contains(&translator), "{translator} in {ids:?}");
  }

  let native = get(&url, "/models").json();
  let models = native["models"].as_array().unwrap();
  assert!(models.iter().any(|m| m["id"] == "whisper-tiny"), "{native}");
  for model in models {
    assert!(!model["translation"].as_bool().unwrap(), "{model}");
  }
}

/// `POST /asr` with a task, output, glossary or VAD/window combination that makes no sense: 400,
/// not a panic or a loaded model.
#[test]
fn asr_rejects_bad_parameters() {
  let (_server, url) = serve(&["whisper-tiny", "--unload-after", "30s"]);
  for path in [
    "/asr?task=bogus",
    "/asr?task=translate&vad=true&window_ms=0",
    "/asr?task=translate&glossary=badentry",
    "/asr?task=translate&output=bogus",
  ] {
    let reply = request(&url, "POST", path, &[], None);
    assert_eq!(reply.status, 400, "{path}: {}", reply.body);
    assert!(reply.body.contains("\"error\""), "{path}: {}", reply.body);
  }
}

/// A translator that isn't there: `/asr?task=translate` is 404 without touching the network, and
/// the server still answers.
#[test]
fn a_missing_translator_is_404() {
  let missing = "/no/such/translator.gguf";
  let args = ["whisper-tiny", "--translate-model", missing, "--unload-after", "30s"];
  let (_server, url) = serve(&args);
  let wav = std::fs::read(sample("jfk")).unwrap();
  let reply = post_audio(&url, "/asr?task=translate", "audio_file", Some("jfk.wav"), &wav);
  assert_eq!(reply.status, 404, "{}", reply.body);
  assert!(reply.body.contains("not downloaded"), "{}", reply.body);

  // The failed request didn't take the server, or whisper-tiny, down.
  let health = get(&url, "/health");
  assert_eq!(health.status, 200);
  assert!(health.body.contains("whisper-tiny"), "{}", health.body);
}

/// Bazarr's main call: headerless 16 kHz PCM with `encode=false` gives the exact `whisper-tiny`
/// text of the clip, not just something close.
#[test]
fn transcribes_headerless_pcm() {
  let (_server, url) = serve(&["whisper-tiny", "--unload-after", "30s"]);
  let pcm = headerless(&sample("jfk"));
  let reply = post_audio(&url, "/asr?task=transcribe&encode=false", "audio_file", None, &pcm);
  assert_eq!(reply.status, 200, "{}", reply.body);
  assert_eq!(reply.body.trim_end(), JFK);
}

/// `task=translate` with bytes that aren't audio: a clean 415 or 400, and the server lives on.
#[test]
fn translate_rejects_non_audio() {
  let (_server, url) = serve(&["whisper-tiny", "--unload-after", "30s"]);
  let reply =
    post_audio(&url, "/asr?task=translate", "audio_file", Some("noise.bin"), b"not audio");
  assert!([400, 415].contains(&reply.status), "{}: {}", reply.status, reply.body);
  assert!(reply.body.contains("\"error\""), "{}", reply.body);
  assert_eq!(get(&url, "/health").status, 200);
}
