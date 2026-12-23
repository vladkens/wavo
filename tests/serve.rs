// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `wavo serve` end to end: started on a free port with a smoke model (`make models`), it must
//! answer curl's uploads with the text `wavo run` prints, for the model it was started with and
//! for one it loads on demand, and Bazarr's `POST /asr` with its subtitles, `POST /detect-language`
//! and `GET /status`; with `--unload-after 0` it frees its model and an on-demand one after their
//! requests, and loads its model again for `/asr`, `/detect-language` and transcriptions. Its
//! `--hotwords` go to each request without a `hotwords` field, as `wavo run --hotwords` takes them.
#![cfg(feature = "cli")]

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const WAVO: &str = env!("CARGO_BIN_EXE_wavo");

/// The server process, killed on drop, also when the test fails.
struct Server(Child);

impl Drop for Server {
  fn drop(&mut self) {
    let _ = self.0.kill();
    let _ = self.0.wait();
  }
}

fn output(command: &mut Command) -> String {
  let out = command.output().unwrap();
  let err = String::from_utf8_lossy(&out.stderr);
  assert!(out.status.success(), "{command:?}: {err}");
  String::from_utf8(out.stdout).unwrap()
}

fn sample(name: &str) -> PathBuf {
  let path =
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("3rd/transcribe.cpp/samples/{name}.wav"));
  assert!(path.exists(), "{path:?} is missing: run make samples");
  path
}

/// The samples of `wav` without its header, as Bazarr sends them, in a temporary file.
fn headerless(wav: &Path) -> PathBuf {
  let name = wav.file_stem().unwrap().to_str().unwrap();
  let pcm = std::env::temp_dir().join(format!("wavo-serve-{name}-{}.pcm", std::process::id()));
  let wav = std::fs::read(wav).unwrap();
  let data = wav.windows(4).position(|w| w == b"data").unwrap() + 8;
  std::fs::write(&pcm, &wav[data..]).unwrap();
  pcm
}

/// `wavo serve` with `args` on a free port, and its URL once the models have loaded.
fn serve(args: &[&str]) -> (Server, String) {
  listen(Command::new(WAVO).arg("serve").args(args))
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

/// A Hub of one repository, `o/r`, whose tag `v1` is commit `1…1` with `a.gguf`, the bytes
/// `file` of SHA-256 `sha`; its default branch is unknown. Returns its URL and the requests.
fn mock_hub(file: Vec<u8>, sha: String) -> (String, Arc<Mutex<Vec<String>>>) {
  let listener = TcpListener::bind("127.0.0.1:0").unwrap();
  let url = format!("http://{}", listener.local_addr().unwrap());
  let (log, base, file) = (Arc::new(Mutex::new(Vec::new())), url.clone(), Arc::new(file));
  let seen = log.clone();
  std::thread::spawn(move || {
    for stream in listener.incoming() {
      let (seen, base, file, sha) = (seen.clone(), base.clone(), file.clone(), sha.clone());
      std::thread::spawn(move || answer(stream.unwrap(), &seen, &base, &file, &sha));
    }
  });
  (url, log)
}

/// One request to `mock_hub`: the API's listing at `v1`, the HEAD of the file at its commit, which
/// redirects to `/cdn`, and the file there, whole or a range of it.
fn answer(mut stream: TcpStream, log: &Mutex<Vec<String>>, base: &str, file: &[u8], sha: &str) {
  let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map_while(Result::ok);
  let first = lines.next().unwrap_or_default();
  let headers: Vec<String> = lines.take_while(|l| !l.is_empty()).collect();
  let range =
    headers.iter().find_map(|l| l.to_lowercase().strip_prefix("range: bytes=").map(String::from));
  let mut words = first.split(' ');
  let (method, path) = (words.next().unwrap_or_default(), words.next().unwrap_or_default());
  log.lock().unwrap().push(format!("{method} {path}"));

  let (commit, len) = ("1".repeat(40), file.len());
  let (status, headers, body) = match path.split('?').next().unwrap() {
    "/api/models/o/r/revision/v1" => {
      let lfs = format!(r#""lfs": {{"sha256": "{sha}", "size": {len}}}"#);
      let a = format!(r#"{{"rfilename": "a.gguf", "size": {len}, {lfs}}}"#);
      let json = format!(r#"{{"id": "o/r", "sha": "{commit}", "siblings": [{a}]}}"#);
      ("200 OK", String::new(), json.into_bytes())
    }
    p if p == format!("/o/r/resolve/{commit}/a.gguf") => {
      let headers = format!(
        "X-Repo-Commit: {commit}\r\nX-Linked-Etag: \"{sha}\"\r\nX-Linked-Size: {len}\r\n\
         Location: {base}/cdn\r\n"
      );
      ("302 Found", headers, Vec::new())
    }
    "/cdn" => match range.as_deref().and_then(|r| r.split_once('-')) {
      Some((from, to)) => {
        let from: usize = from.parse().unwrap();
        let to = to.parse::<usize>().map_or(len, |t| (t + 1).min(len));
        let headers = format!("Content-Range: bytes {from}-{}/{len}\r\n", to - 1);
        ("206 Partial Content", headers, file[from..to].to_vec())
      }
      None => ("200 OK", String::new(), file.to_vec()),
    },
    _ => ("404 Not Found", String::new(), br#"{"error": "Invalid rev id: main"}"#.to_vec()),
  };
  let length = if method == "HEAD" { 0 } else { body.len() };
  let head =
    format!("HTTP/1.1 {status}\r\n{headers}Content-Length: {length}\r\nConnection: close\r\n\r\n");
  let _ = stream.write_all(head.as_bytes());
  if method != "HEAD" {
    let _ = stream.write_all(&body);
  }
}

/// A startup model given as a link to a tag is read from the Hub once and served at that tag's
/// commit, not looked up again by name on the default branch.
#[test]
fn serves_a_link_at_its_revision() {
  let path = wavo::hub::Hub::new().find("whisper-tiny").expect("whisper-tiny: run make models");
  let blob = std::fs::canonicalize(&path).unwrap();
  let sha = blob.file_name().unwrap().to_str().unwrap().to_string();
  assert_eq!(sha.len(), 64, "{blob:?} is no blob of the Hugging Face cache");
  let (hub, log) = mock_hub(std::fs::read(&path).unwrap(), sha);
  let home = std::env::temp_dir().join(format!("wavo-serve-hub-{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&home);

  let mut command = Command::new(WAVO);
  command.env("HF_HOME", &home).env("HF_ENDPOINT", &hub).env_remove("HF_HUB_CACHE");
  let link = "https://huggingface.co/o/r/blob/v1/a.gguf";
  let (server, url) = listen(command.env_remove("HF_TOKEN").args(["serve", "-y", link]));
  let models = output(Command::new("curl").args(["-sS", &format!("{url}/v1/models")]));
  drop(server);
  assert!(models.contains(r#""id": "o/r/a.gguf""#), "{models}");
  let snapshot = home.join("hub/models--o--r/snapshots").join("1".repeat(40));
  assert!(snapshot.join("a.gguf").is_file());
  let api = log.lock().unwrap().iter().filter(|l| l.contains("/api/")).cloned().collect::<Vec<_>>();
  assert_eq!(api, ["GET /api/models/o/r/revision/v1?blobs=true"]);
  std::fs::remove_dir_all(&home).unwrap();
}

/// A tag's file already in the cache as a copy, as where symlinks are off, beside a newer revision
/// of it: its pull prints that file, which runs, and a server started from the tag loads it once
/// for a request by its commit's link.
#[test]
fn pulls_and_serves_a_cached_tag() {
  let cache = wavo::hub::Hub::new();
  let path = cache.find("whisper-tiny").expect("whisper-tiny: run make models");
  let blob = std::fs::canonicalize(&path).unwrap();
  let sha = blob.file_name().unwrap().to_str().unwrap().to_string();
  let (hub, _) = mock_hub(std::fs::read(&path).unwrap(), sha);
  let home = std::env::temp_dir().join(format!("wavo-serve-copies-{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&home);
  let snapshots = home.join("hub/models--o--r/snapshots");
  let newer = cache.find("moonshine-tiny").expect("moonshine-tiny: run make models");
  for (commit, model) in [('1', &path), ('2', &newer)] {
    let snapshot = snapshots.join(commit.to_string().repeat(40));
    std::fs::create_dir_all(&snapshot).unwrap();
    std::thread::sleep(Duration::from_millis(20)); // the second is the newer
    std::fs::copy(model, snapshot.join("a.gguf")).unwrap();
  }

  let wavo = || {
    let mut command = Command::new(WAVO);
    command.env("HF_HOME", &home).env("HF_ENDPOINT", &hub).env_remove("HF_HUB_CACHE");
    command.env_remove("HF_TOKEN");
    command
  };
  let tag = "https://huggingface.co/o/r/blob/v1/a.gguf";
  let file = output(wavo().args(["pull", tag]));
  let file = std::fs::canonicalize(file.trim_end()).unwrap();
  let tagged = snapshots.join("1".repeat(40)).join("a.gguf");
  assert_eq!(file, std::fs::canonicalize(&tagged).unwrap());
  let jfk = sample("jfk");
  let text = output(Command::new(WAVO).args(["run", "whisper-tiny", "--backend", "gpu"]).arg(&jfk));
  let run = output(wavo().arg("run").arg(&file).args(["--backend", "gpu"]).arg(&jfk));
  assert_eq!(run, text);

  let (_server, url) = listen(wavo().args(["serve", "-y", tag, "--backend", "gpu"]));
  let link = format!("https://huggingface.co/o/r/blob/{}/a.gguf", "1".repeat(40));
  let mut curl = Command::new("curl");
  let form = [format!("file=@{}", jfk.display()), format!("model={link}")];
  curl.args(["-sS", "--fail-with-body", "-F", &form[0], "-F", &form[1]]);
  let reply = output(curl.arg(format!("{url}/v1/audio/transcriptions")));
  assert_eq!(reply, format!("{{\"text\": \"{}\"}}\n", text.trim_end()));
  let health = output(Command::new("curl").args(["-sS", &format!("{url}/health")]));
  assert_eq!(health.matches("\"o/r/a.gguf\"").count(), 1, "{health}");
  std::fs::remove_dir_all(&home).unwrap();
}

/// A custom model given as the link of a commit is served from that commit's file, loaded again
/// from it after being freed, also for a request by the id it is listed under, and loaded from it
/// when a request names it, while the cache holds a newer revision of the file: another model's
/// file here.
#[cfg(unix)]
#[test]
fn serves_a_commit_of_a_custom_model() {
  let cache = wavo::hub::Hub::new();
  let blob = |name| std::fs::canonicalize(cache.find(name).expect("run make models")).unwrap();
  let home = std::env::temp_dir().join(format!("wavo-serve-commits-{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&home);
  let link = |commit: char| {
    format!("https://huggingface.co/o/r/blob/{}/a.gguf", commit.to_string().repeat(40))
  };
  for (commit, model) in [('1', "whisper-tiny"), ('2', "gigaam-v3-e2e-rnnt")] {
    let snapshot = home.join("hub/models--o--r/snapshots").join(commit.to_string().repeat(40));
    std::fs::create_dir_all(&snapshot).unwrap();
    std::thread::sleep(Duration::from_millis(20)); // the second is the newer
    std::os::unix::fs::symlink(blob(model), snapshot.join("a.gguf")).unwrap();
  }

  // No Hub to reach, and no terminal to ask on: all from the cache.
  let serve = |commit: char, args: &[&str]| {
    let mut command = Command::new(WAVO);
    command.env("HF_HOME", &home).env("HF_ENDPOINT", "http://127.0.0.1:9");
    let link = link(commit);
    let args = [&["serve", &link, "--backend", "gpu"], args].concat();
    listen(command.env_remove("HF_HUB_CACHE").args(args))
  };
  let jfk = sample("jfk");
  let text = output(Command::new(WAVO).args(["run", "whisper-tiny"]).arg(&jfk));
  let text = format!("{{\"text\": \"{}\"}}\n", text.trim_end());
  let file = format!("file=@{}", jfk.display());
  let post = |url: &str, model: &str| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "--fail-with-body", "-F", &file, "-F", &format!("model={model}")]);
    output(curl.arg(format!("{url}/v1/audio/transcriptions")))
  };

  let (server, url) = serve('1', &["--unload-after", "0"]);
  let health = || output(Command::new("curl").args(["-sS", &format!("{url}/health")]));
  let freed = || {
    (0..50).any(|_| {
      std::thread::sleep(Duration::from_millis(100));
      health().contains("\"models\": []")
    })
  };
  assert_eq!(post(&url, ""), text, "loaded at startup");
  assert!(freed(), "still loaded 5 s after the request: {}", health());
  assert_eq!(post(&url, ""), text, "loaded again");
  assert_eq!(post(&url, "o/r/a.gguf"), text, "by its id");
  drop(server);

  // Asked for by a request, beside the newer revision given at startup.
  let (_server, url) = serve('2', &[]);
  assert_eq!(post(&url, &link('1')), text, "loaded on demand");
  std::fs::remove_dir_all(&home).unwrap();
}

#[test]
fn transcribes_like_run() {
  let jfk = sample("jfk");
  let (_server, url) = serve(&["whisper-tiny", "--api-key", "k"]);

  let send = |path: &str, fields: &[&str]| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "--fail-with-body", "-H", "Authorization: Bearer k"]);
    curl.args(fields.iter().flat_map(|f| ["-F", f]));
    output(curl.arg(format!("{url}{path}")))
  };
  let post = |fields: &[&str]| send("/v1/audio/transcriptions", fields);
  let file = format!("file=@{}", jfk.display());
  for model in ["whisper-tiny", "moonshine-tiny"] {
    let run = output(Command::new(WAVO).args(["run", model]).arg(&jfk));
    let served = post(&[&file, &format!("model={model}"), "response_format=text"]);
    assert_eq!(served, run, "{model}");
  }

  let json = post(&[&file, "model=whisper-1"]);
  let text = output(Command::new(WAVO).args(["run", "whisper-tiny"]).arg(&jfk));
  assert_eq!(json, format!("{{\"text\": \"{}\"}}\n", text.trim_end()), "the default model");

  let pcm = headerless(&jfk);
  let query = "task=transcribe&language=en&output=srt&encode=false&video_file=%2Fa.mkv";
  let audio_file = format!("audio_file=@{}", pcm.display());
  let srt = send(&format!("/asr?{query}"), &[&audio_file]);
  let detected = send("/detect-language?encode=false&video_file=%2Fa.mkv", &[&audio_file]);
  std::fs::remove_file(&pcm).unwrap();

  let english = "{\"detected_language\": \"english\", \"language_code\": \"en\", \"confidence\": ";
  assert!(detected.starts_with(english), "/detect-language: {detected}");
  let run =
    output(Command::new(WAVO).args(["run", "whisper-tiny", "--srt", "--language", "en"]).arg(&jfk));
  assert_eq!(srt, run, "/asr");

  let mut curl = Command::new("curl");
  let status =
    output(curl.args(["-sS", "-H", "Authorization: Bearer k", &format!("{url}/status")]));
  assert_eq!(status, format!("{{\"version\": \"wavo {}\"}}\n", env!("CARGO_PKG_VERSION")));
}

/// Bazarr's translation call, as its Whisper provider sends it: a multipart `audio_file` of raw
/// 16 kHz mono PCM with `encode=false`, `task=translate`, a source `language` and a target `to`.
/// With no translation model the server answers 404 before reading the upload, and keeps
/// serving; the successful translation, also with `encode=false`, is in `serve_translate`.
#[test]
fn bazarr_translate_raw_audio() {
  let missing = "/no/such/translator.gguf";
  let (_server, url) = serve(&["whisper-tiny", "--translate-model", missing]);
  let pcm = headerless(&sample("jfk"));
  let audio_file = format!("audio_file=@{}", pcm.display());
  let query = "task=translate&to=en&language=en&output=srt&encode=false&video_file=%2Fa.mkv";
  let mut curl = Command::new("curl");
  curl.args(["-sS", "-w", "\n%{http_code}", "-F", &audio_file]);
  let out = output(curl.arg(format!("{url}/asr?{query}")));
  std::fs::remove_file(&pcm).unwrap();
  let (body, code) = out.rsplit_once('\n').unwrap();
  assert_eq!(code, "404", "{body}");
  assert!(body.contains("not downloaded"), "{body}");
  let health = output(Command::new("curl").args(["-sS", &format!("{url}/health")]));
  assert!(health.contains("whisper-tiny"), "the server must keep serving: {health}");
}

#[test]
fn frees_idle_models() {
  let (_server, url) = serve(&["whisper-tiny", "--unload-after", "0"]);
  let post = |path: &str, fields: &[&str]| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "--fail-with-body"]).args(fields.iter().flat_map(|f| ["-F", f]));
    output(curl.arg(format!("{url}{path}")))
  };
  let health = || output(Command::new("curl").args(["-sS", &format!("{url}/health")]));
  let freed = || {
    (0..50).any(|_| {
      std::thread::sleep(Duration::from_millis(100));
      health().contains("\"models\": []")
    })
  };
  let (file, audio_file) = (
    format!("file=@{}", sample("jfk").display()),
    format!("audio_file=@{}", sample("jfk").display()),
  );

  let first = post("/v1/audio/transcriptions", &[&file]);
  assert!(freed(), "still loaded 5 s after the request: {}", health());
  let asr = post("/asr?output=txt", &[&audio_file]);
  assert_eq!(first, format!("{{\"text\": \"{}\"}}\n", asr.trim_end()), "/asr loaded it again");
  assert!(freed(), "still loaded 5 s after /asr: {}", health());
  let detected = post("/detect-language", &[&audio_file]);
  assert!(detected.contains("\"language_code\": \"en\""), "{detected}");
  assert!(freed(), "still loaded 5 s after /detect-language: {}", health());
  let moonshine = post("/v1/audio/transcriptions", &[&file, "model=moonshine-tiny"]);
  assert!(moonshine.contains("country"), "{moonshine}");
  assert!(freed(), "moonshine-tiny still loaded 5 s after its request: {}", health());
  assert_eq!(post("/v1/audio/transcriptions", &[&file]), first, "loaded again");
}

/// A request without a `hotwords` field gets the server's, one with the field its own, and an
/// empty one none: each as `wavo run` writes it.
#[test]
fn hotwords() {
  let (clip, terms) = (sample("uk-short"), "Маріанських Островів");
  let run = |hotwords: &[&str]| {
    output(Command::new(WAVO).args(["run", "parakeet-v3"]).arg(&clip).args(hotwords))
  };
  let (plain, boosted) = (run(&[]), run(&["--hotwords", terms]));
  assert_ne!(plain, boosted, "the hotwords change nothing");

  let (_server, url) = serve(&["parakeet-v3", "--hotwords", terms]);
  let post = |fields: &[&str]| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "--fail-with-body", "-F", &format!("file=@{}", clip.display())]);
    curl.args(["-F", "response_format=text"]).args(fields.iter().flat_map(|f| ["-F", f]));
    output(curl.arg(format!("{url}/v1/audio/transcriptions")))
  };
  assert_eq!(post(&[]), boosted, "the server's hotwords");
  assert_eq!(post(&["hotwords="]), plain, "an empty field");
  assert_eq!(post(&["hotwords=QuirkQuid,\nP3-Quattro"]), plain, "the request's own");
  assert_eq!(post(&[&format!("hotwords=QuirkQuid,{terms}")]), boosted, "the request's own");

  // Bazarr's /asr names a language, which Parakeet v3 can't be told: without it, the server's
  // hotwords stay.
  let pcm = headerless(&clip);
  let mut curl = Command::new("curl");
  curl.args(["-sS", "--fail-with-body", "-F", &format!("audio_file=@{}", pcm.display())]);
  let asr = output(curl.arg(format!("{url}/asr?language=uk&output=txt&encode=false")));
  std::fs::remove_file(&pcm).unwrap();
  assert_eq!(asr.trim_end(), boosted.trim_end(), "/asr");
}

#[test]
fn capabilities_and_language_hints() {
  // Isolate the Hub cache to the smoke models on Unix so ambient large models don't slow or skew
  // routing assertions.
  let mut command = Command::new(WAVO);
  command.args(["serve", "parakeet-v3", "--api-key", "k"]);
  #[cfg(unix)]
  let home = {
    let home = std::env::temp_dir().join(format!("wavo-serve-caps-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let hub = home.join("hub");
    std::fs::create_dir_all(&hub).unwrap();
    let cache = wavo::hub::Hub::new();
    for name in ["parakeet-v3", "whisper-tiny", "moonshine-tiny", "gigaam-v3"] {
      let path = cache.find(name).unwrap_or_else(|| panic!("{name}: run make models"));
      let repo = path.ancestors().find(|p| p.parent() == Some(cache.root())).unwrap();
      std::os::unix::fs::symlink(repo, hub.join(repo.file_name().unwrap())).unwrap();
    }
    command.env("HF_HOME", &home).env_remove("HF_HUB_CACHE");
    home
  };
  let (server, url) = listen(&mut command);

  let get = |path: &str, auth: bool| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "-w", "\n%{http_code}"]);
    if auth {
      curl.args(["-H", "Authorization: Bearer k"]);
    }
    let out = output(curl.arg(format!("{url}{path}")));
    let (body, code) = out.rsplit_once('\n').unwrap();
    (code.parse::<u16>().unwrap(), serde_json::from_str::<serde_json::Value>(body).unwrap())
  };

  // GET /models requires the API key; GET /health stays unauthenticated.
  assert_eq!(get("/models", false).0, 401);
  assert_eq!(get("/v1/models", false).0, 401);
  assert_eq!(get("/health", false).0, 200);

  // GET /v1/models stays strictly OpenAI-shaped.
  let (status, openai) = get("/v1/models", true);
  assert_eq!(status, 200, "{openai}");
  assert_eq!(openai["object"], "list");
  let data = openai["data"].as_array().unwrap();
  assert_eq!(data[0]["id"], "parakeet-v3");
  for item in data {
    let mut keys: Vec<&str> = item.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["created", "id", "object", "owned_by"], "{item}");
  }

  // GET /models exposes wavo's static capability metadata.
  let (status, native) = get("/models", true);
  assert_eq!(status, 200, "{native}");
  let models = native["models"].as_array().unwrap();
  assert_eq!(models[0]["id"], "parakeet-v3");
  let entry =
    |id: &str| models.iter().find(|m| m["id"] == id).unwrap_or_else(|| panic!("{id} missing"));

  let parakeet = entry("parakeet-v3");
  assert_eq!(parakeet["family"], "Parakeet");
  assert_eq!(parakeet["takes_language"], false);
  assert_eq!(parakeet["word_times"], true);
  assert_eq!(parakeet["hotwords"], true);
  assert_eq!(parakeet["speakers"], false);
  assert_eq!(parakeet["punctuated"], true);
  assert_eq!(parakeet["default"], true);
  let langs = parakeet["languages"].as_array().unwrap();
  assert!(langs.iter().any(|l| l == "en"));
  assert!(!langs.iter().any(|l| l == "ja"));

  let whisper = entry("whisper-tiny");
  assert_eq!(whisper["family"], "Whisper");
  assert_eq!(whisper["takes_language"], true);
  assert_eq!(whisper["word_times"], false);
  assert_eq!(whisper["hotwords"], false);
  assert_eq!(whisper["default"], false);
  assert!(whisper["languages"].as_array().unwrap().iter().any(|l| l == "ja"));

  let moonshine = entry("moonshine-tiny");
  assert_eq!(moonshine["family"], "Moonshine");
  assert_eq!(moonshine["takes_language"], true);
  assert_eq!(moonshine["word_times"], false);
  assert_eq!(moonshine["default"], false);

  let gigaam = entry("gigaam-v3");
  assert_eq!(gigaam["family"], "GigaAM");
  assert_eq!(gigaam["takes_language"], true);
  assert_eq!(gigaam["word_times"], true);
  assert_eq!(gigaam["hotwords"], true);
  assert_eq!(gigaam["default"], false);

  // Listing capabilities must not load other models onto the GPU.
  let (_, health) = get("/health", false);
  assert_eq!(health["status"], "ok");
  assert!(health["device"].is_string());
  assert_eq!(health["models"], serde_json::json!(["parakeet-v3"]));
  assert!(health["warnings"].is_array());

  let jfk = sample("jfk");
  let file = format!("file=@{}", jfk.display());
  let post = |path: &str, fields: &[&str]| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "-w", "\n%{http_code}", "-H", "Authorization: Bearer k"]);
    curl.args(fields.iter().flat_map(|f| ["-F", f]));
    let out = output(curl.arg(format!("{url}{path}")));
    let (body, code) = out.rsplit_once('\n').unwrap();
    (code.parse::<u16>().unwrap(), serde_json::from_str::<serde_json::Value>(body).unwrap())
  };

  // Explicit auto-detecting model accepts a supported language and rejects an unsupported one.
  let (status, ok) = post(
    "/v1/audio/transcriptions",
    &[&file, "model=parakeet-v3", "language=en", "response_format=verbose_json"],
  );
  assert_eq!(status, 200, "{ok}");
  assert!(ok["text"].as_str().is_some_and(|t| !t.is_empty()), "{ok}");
  assert_eq!(ok["language"], "en", "{ok}");

  let (status, err) =
    post("/v1/audio/transcriptions", &[&file, "model=parakeet-v3", "language=ja"]);
  assert_eq!(status, 400, "{err}");
  let msg = err["error"]["message"].as_str().unwrap();
  assert!(msg.contains("parakeet-v3") && msg.contains("ja") && msg.contains("en"), "{msg}");

  // Explicit model with language tokens receives the hint and rejects unknown codes.
  let (status, ok) = post(
    "/v1/audio/transcriptions",
    &[&file, "model=whisper-tiny", "language=en", "response_format=verbose_json"],
  );
  assert_eq!(status, 200, "{ok}");
  assert!(ok["text"].as_str().is_some_and(|t| !t.is_empty()), "{ok}");
  assert_eq!(ok["language"], "en", "{ok}");

  let (status, err) =
    post("/v1/audio/transcriptions", &[&file, "model=whisper-tiny", "language=xx"]);
  assert_eq!(status, 400, "{err}");
  let msg = err["error"]["message"].as_str().unwrap();
  assert!(msg.contains("whisper-tiny") && msg.contains("xx"), "{msg}");

  // Omitted model or alias (whisper-1) with language routes to a downloaded model supporting it.
  let (status, ok) = post(
    "/v1/audio/transcriptions",
    &[&file, "model=whisper-1", "language=ja", "response_format=verbose_json"],
  );
  assert_eq!(status, 200, "{ok}");
  assert_eq!(ok["language"], "ja", "{ok}");
  #[cfg(unix)]
  {
    let (_, health) = get("/health", false);
    assert!(health["models"].as_array().unwrap().iter().any(|m| m == "whisper-tiny"), "{health}");
  }

  // model=auto with language=ru picks lowest-WER gigaam-v3 over parakeet-v3.
  let (status, ok) = post(
    "/v1/audio/transcriptions",
    &[&file, "model=auto", "language=ru", "response_format=verbose_json"],
  );
  assert_eq!(status, 200, "{ok}");
  #[cfg(unix)]
  {
    let (_, health) = get("/health", false);
    assert!(health["models"].as_array().unwrap().iter().any(|m| m == "gigaam-v3"), "{health}");
  }

  // Unknown language returns 400; known language without a downloaded model returns 404.
  let (status, err) = post("/v1/audio/transcriptions", &[&file, "model=auto", "language=xx"]);
  assert_eq!(status, 400, "{err}");
  assert!(err["error"]["message"].as_str().unwrap().contains("xx"), "{err}");
  #[cfg(unix)]
  {
    let (status, err) = post("/v1/audio/transcriptions", &[&file, "model=auto", "language=yue"]);
    assert_eq!(status, 404, "{err}");
    let msg = err["error"]["message"].as_str().unwrap();
    assert!(msg.contains("yue") && msg.contains("wavo pull"), "{msg}");
  }

  // POST /asr also routes unsupported-by-default languages and rejects unknown ones.
  let pcm = headerless(&jfk);
  let audio_file = format!("audio_file=@{}", pcm.display());
  let (status, ok) = post("/asr?language=ja&output=json&encode=false", &[&audio_file]);
  assert_eq!(status, 200, "{ok}");
  assert_eq!(ok["language"], "ja", "{ok}");
  let (status, err) = post("/asr?language=xx&output=json&encode=false", &[&audio_file]);
  assert_eq!(status, 400, "{err}");
  std::fs::remove_file(&pcm).unwrap();

  drop(server);
  #[cfg(unix)]
  let _ = std::fs::remove_dir_all(&home);
}

/// Request-scoped HTTP controls: `diarize`, `vad`, `window_ms`/`segment`, `model`, `hotwords`,
/// and `diarized_json` on both `/v1/audio/transcriptions` and `/asr`.
#[test]
fn http_request_options() {
  let jfk = sample("jfk");
  let (_server, url) = serve(&["whisper-tiny"]);
  let file = format!("file=@{}", jfk.display());
  let audio_file = format!("audio_file=@{}", jfk.display());

  let post = |path: &str, fields: &[&str]| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "--fail-with-body"]).args(fields.iter().flat_map(|f| ["-F", f]));
    output(curl.arg(format!("{url}{path}")))
  };
  let status = |path: &str, fields: &[&str]| {
    let mut curl = Command::new("curl");
    curl.args(["-sS", "-o", "/dev/null", "-w", "%{http_code}"]);
    curl.args(fields.iter().flat_map(|f| ["-F", f]));
    output(curl.arg(format!("{url}{path}")))
  };

  // Single-pass `window_ms=0` + `vad=false` succeeds; `window_ms=0` + `vad=true` is rejected.
  let single = post("/v1/audio/transcriptions", &[&file, "window_ms=0", "vad=false"]);
  assert!(single.contains("country"), "{single}");
  assert_eq!(status("/v1/audio/transcriptions", &[&file, "window_ms=0", "vad=true"]), "400");
  assert_eq!(status("/v1/audio/transcriptions", &[&file, "vad=maybe"]), "400");
  assert_eq!(status("/v1/audio/transcriptions", &[&file, "segment=abc"]), "400");

  // `diarize=true` with `response_format=text` and `json` returns speaker-attributed output.
  let by_spk = post(
    "/v1/audio/transcriptions",
    &[&file, "diarize=true", "response_format=text", "segment=15"],
  );
  assert!(by_spk.contains("Speaker 1:"), "{by_spk}");
  let json_diar =
    post("/v1/audio/transcriptions", &[&file, "diarize=true", "response_format=json"]);
  assert!(json_diar.contains("\"utterances\":"), "{json_diar}");

  // `/asr` accepts `model`, `output=diarized_json`, `vad=false`, and `window_ms=0`.
  let asr_diar = post(
    "/asr?model=whisper-tiny&language=en&output=diarized_json&vad=false&window_ms=0",
    &[&audio_file],
  );
  assert!(asr_diar.contains("\"speaker\": \"A\""), "{asr_diar}");
}
