// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `wavo serve`: OpenAI's transcription API over HTTP, on `std::net` with a thread per
//! connection. The models given on the command line stay loaded, the first one answering model
//! names wavo doesn't know (OpenAI's `whisper-1`); another downloaded model loads on first use,
//! one at a time. Requests share each model, and their calls take turns on the GPU. `POST /asr`,
//! `POST /detect-language` and `GET /status` answer as whisper-asr-webservice does, for Bazarr's
//! subtitles. `response_format=diarized_json` or `diarize=true` tells who speaks with the
//! diarization model (or native speakers on MOSS), given on the command line or loaded from the
//! cache on first use. With `--unload-after`, a model idle that long is freed, and its next
//! request loads it again from the cache. Every model runs on the device `--backend` and `--device`
//! chose at start. `--hotwords`, `--clean` and `--vad` set defaults for requests that omit
//! `hotwords`, `clean` or `vad`; `window_ms` (or `segment` in seconds; `0` for one pass) overrides
//! the window length. `POST /asr` also accepts `output=verbose_json|diarized_json` and query
//! params `model`, `hotwords`, `clean`, `vad`, `diarize`, `window_ms` and `segment`.

use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use wavo::Backend;
use wavo::hub::{self, Hub, ModelInfo};

use crate::http::{self, Head, Part, Res, fail};
use crate::output::{self, quote};
use crate::{Download, audio, lid, models, split, subtitles};

const USAGE: &str = "usage: wavo serve [MODEL...] [--host ADDR] [--port PORT] [--api-key KEY] \
                     [--hotwords TERMS|@FILE] [--clean] [--vad] [--backend B] [--device D] \
                     [--unload-after DURATION] [-y]";
/// The form field of a request's hotwords.
pub const HOTWORDS_FIELD: &str = "hotwords";
/// The longest hotwords field, in bytes: thousands of terms.
const MAX_HOTWORDS: usize = 64 << 10;
/// Connections served at once; as many more get 503, and past that they are dropped.
const MAX_CONNECTIONS: usize = 16;
/// The largest request body: some 4.5 hours of 16 kHz 16-bit WAV.
const MAX_BODY: usize = 512 << 20;
/// The longest audio, in seconds, whatever its compression.
const MAX_AUDIO: usize = 3 * 3600;
/// How long one read from or write to a client may wait, and the request head may take.
const TIMEOUT: Duration = Duration::from_secs(30);
/// How long a whole request may take to arrive: 512 MB at some 300 KB/s.
const MAX_UPLOAD: Duration = Duration::from_secs(1800);
/// How long a response may take to send: the `verbose_json` of 3 hours, some 10 MB, at 35 KB/s.
const MAX_SEND: Duration = Duration::from_secs(300);
/// The longest form field other than the file, such as `model`, in bytes.
const MAX_FIELD: usize = 256;
/// How long the part of a request nobody reads is drained after the response; also the timeout
/// for a request answered with 503.
const LINGER: Duration = Duration::from_secs(1);
const FORMATS: &[&str] = &["json", "text", "srt", "vtt", "verbose_json", "diarized_json"];
/// whisper-asr-webservice's `output` formats, and the `FORMATS` that render them: its JSON, the
/// result of Whisper's `transcribe`, has the text, segments and language as `verbose_json` does.
const ASR_FORMATS: &[(&str, &str)] = &[
  ("txt", "text"),
  ("srt", "srt"),
  ("vtt", "vtt"),
  ("json", "verbose_json"),
  ("verbose_json", "verbose_json"),
  ("diarized_json", "diarized_json"),
];
const JSON: &str = "application/json";
const TEXT: &str = "text/plain; charset=utf-8";

struct Loaded {
  info: &'static ModelInfo,
  model: wavo::Model,
  /// Whether it times tokens, not segments only: see `models::timed`.
  timed: bool,
  /// When a request last took it, or `free` last saw one using it.
  used: Mutex<Instant>,
}

/// The diarization model of `diarized_json`.
struct Speakers {
  diarizer: wavo::Diarizer,
  /// As `Loaded::used`.
  used: Mutex<Instant>,
}

/// A loaded model that `free` frees when idle.
trait Idle {
  fn name(&self) -> &'static str;
  /// When a request last took it, or `free` last saw one using it.
  fn used(&self) -> &Mutex<Instant>;

  /// Marks the model used now.
  fn touch(&self) {
    *self.used().lock().unwrap_or_else(PoisonError::into_inner) = Instant::now();
  }
}

impl Idle for Loaded {
  fn name(&self) -> &'static str {
    self.info.name
  }

  fn used(&self) -> &Mutex<Instant> {
    &self.used
  }
}

impl Idle for Speakers {
  fn name(&self) -> &'static str {
    crate::DIARIZER
  }

  fn used(&self) -> &Mutex<Instant> {
    &self.used
  }
}

/// The voice activity detector of `--vad`.
struct Detector {
  vad: Arc<wavo::Vad>,
  /// As `Loaded::used`.
  used: Mutex<Instant>,
}

impl Idle for Detector {
  fn name(&self) -> &'static str {
    crate::DETECTOR
  }

  fn used(&self) -> &Mutex<Instant> {
    &self.used
  }
}

/// A model given on the command line, its file, which it loads from again after being freed, and
/// the model, `None` while freed.
type Given = (&'static ModelInfo, PathBuf, Mutex<Option<Arc<Loaded>>>);

struct Server {
  /// The models given on the command line; the first is the default.
  models: Vec<Given>,
  /// The other models requests asked for; locked while one loads.
  extra: Mutex<Extra<Loaded>>,
  /// The diarization model, `None` until a request needs it and while freed.
  speakers: Mutex<Option<Arc<Speakers>>>,
  /// The voice activity detector, loaded at start with `--vad` or on demand for `vad=true`.
  detector: Mutex<Option<Arc<Detector>>>,
  /// `--vad`: default VAD setting for requests without a `vad` field.
  vad_default: bool,
  /// Where every model runs.
  backend: Backend,
  /// The first model's device, for `/health` also while it is freed.
  device: wavo::Device,
  /// `--hotwords`: those of a request without its own.
  hotwords: Vec<String>,
  /// `--clean`: for a request without a `clean` field.
  clean: bool,
  key: Option<String>,
  /// Open connections.
  open: AtomicUsize,
}

/// A successful response, and a note for the log.
struct Reply {
  content_type: &'static str,
  body: String,
  note: String,
}

pub fn serve(args: &[&str]) -> Result<()> {
  let (mut host, mut port, mut key, mut download) = ("127.0.0.1", 8000, None, Download::Ask);
  let (mut on, mut gpu, mut unload) = (Backend::Auto, None, None);
  let (mut given, mut hotwords, mut vad, mut clean) = (Vec::new(), Vec::new(), false, false);

  let mut args = args.iter().copied();
  while let Some(arg) = args.next() {
    match arg {
      crate::HOTWORDS => crate::hotwords(args.next().as_ref(), &mut hotwords)?,
      "--host" => host = args.next().context("--host takes an address, such as 0.0.0.0")?,
      "--port" => port = args.next().and_then(|p| p.parse().ok()).context("--port takes a port")?,
      "--api-key" => key = Some(args.next().context("--api-key takes a key")?.to_string()),
      "--backend" => on = crate::backend(args.next().as_ref())?,
      "--device" => gpu = Some(crate::device(args.next().as_ref())?),
      "--unload-after" => {
        let after = args.next().and_then(duration);
        unload = Some(after.context("--unload-after takes a duration such as 30s, 10m or 1h")?);
      }
      "-y" | "--yes" => download = Download::Yes,
      "--vad" => vad = true,
      "--clean" => clean = true,
      _ if arg.starts_with('-') => bail!("unknown option {arg}\n{USAGE}"),
      _ => given.push(arg),
    }
  }

  // A link not downloaded yet is read from the Hub when it may be downloaded.
  let hub = Hub::new();
  let read = download == Download::Yes || download == Download::Ask && crate::interactive();
  let mut names = Vec::new();
  for arg in given {
    names.push(crate::named(arg, read.then_some(&hub))?);
  }

  if let Some((m, _)) = names.iter().find(|(m, _)| m.vad()) {
    bail!("{} is a voice activity detector, used by --vad: wavo serve --vad", m.name);
  }

  // The diarization model given loads with the others, for `diarized_json`.
  let diarize = names.iter().any(|(m, _)| m.diarization());
  names.retain(|(m, _)| !m.diarization());
  let on = crate::target(on, gpu)?;
  let key = key.or_else(|| std::env::var("WAVO_API_KEY").ok()).filter(|k| !k.is_empty());
  if names.is_empty() {
    names.push((hub::lookup(models::DEFAULT)?, models::DEFAULT.into()));
  }

  let mut seen = HashSet::new();
  names.retain(|(m, _)| seen.insert(m.name));
  // Before the models load: a port in use fails at once.
  let listener =
    TcpListener::bind((host, port)).with_context(|| format!("listening on {host}:{port}"))?;
  // By the key `named` gave: a link's custom model at the commit read, without reading it again.
  let hub = crate::hub_for(on);
  let paths = names.iter().map(|(m, key)| crate::model_file(&hub, m, key, download));
  let paths = paths.collect::<Result<Vec<_>>>()?;
  // As a request's name finds them: without symlinks the cache doesn't know the hash of a file
  // read from the Hub.
  let infos = names.iter().map(|(m, key)| hub.lookup(key).unwrap_or(m));
  let models = infos.zip(&paths).map(|(m, path)| load(m, path, on));
  let models = models.collect::<Result<Vec<_>>>()?;
  let speakers = match diarize {
    true => Some(speakers(&crate::model_path(crate::DIARIZER, download, Backend::Gpu)?, on)?),
    false => None,
  };
  let detector = match vad {
    true => Some(detector(&crate::model_path(crate::DETECTOR, download, Backend::Gpu)?, on)?),
    false => None,
  };
  let device = models[0].model.device().clone();
  if let Some(warning) = device.warning() {
    eprintln!("warning: {warning}");
  }

  let addr = listener.local_addr()?;
  if !addr.ip().is_loopback() && key.is_none() {
    eprintln!("warning: no --api-key: anyone who reaches {addr} can use it");
  }

  let mut names: Vec<&str> = models.iter().map(|m| m.info.name).collect();
  names.extend(speakers.as_ref().map(|s| s.name()));
  names.extend(detector.as_ref().map(|d| d.name()));
  eprintln!("{} on {device}\nlistening on http://{addr}", names.join(", "));

  let models = models.into_iter().zip(paths).map(|(m, path)| (m.info, path, Mutex::new(Some(m))));
  let models = models.collect();
  let (extra, speakers) =
    (Mutex::new(Extra { last: None, used: Vec::new() }), Mutex::new(speakers));
  let (open, detector) = (AtomicUsize::new(0), Mutex::new(detector));
  let server = Server {
    models,
    extra,
    speakers,
    detector,
    vad_default: vad,
    backend: on,
    device,
    hotwords,
    clean,
    key,
    open,
  };

  std::thread::scope(|s| {
    if let Some(after) = unload {
      let server = &server;
      s.spawn(move || {
        loop {
          std::thread::sleep(Duration::from_secs(1));
          for (_, _, m) in &server.models {
            free(&mut m.lock().unwrap_or_else(PoisonError::into_inner), after);
          }

          free(&mut server.extra.lock().unwrap_or_else(PoisonError::into_inner).last, after);
          free(&mut server.speakers.lock().unwrap_or_else(PoisonError::into_inner), after);
          free(&mut server.detector.lock().unwrap_or_else(PoisonError::into_inner), after);
        }
      });
    }

    for stream in listener.incoming() {
      let Ok(stream) = stream else {
        std::thread::sleep(Duration::from_millis(100)); // out of file handles: let some close
        continue;
      };
      let (open, slot) = (server.open.fetch_add(1, Ordering::Relaxed), Slot(&server.open));
      if open >= 2 * MAX_CONNECTIONS {
        continue;
      }

      let server = &server;
      let thread = std::thread::Builder::new();
      if let Err(e) = thread.spawn_scoped(s, move || server.connection(stream, open, slot)) {
        eprintln!("starting a thread: {e}");
      }
    }
  });
  Ok(())
}

fn load(info: &'static ModelInfo, path: &Path, on: Backend) -> Result<Arc<Loaded>> {
  let (model, timed) = (crate::load(path, on)?, models::timed(path));
  Ok(Arc::new(Loaded { info, model, timed, used: Mutex::new(Instant::now()) }))
}

/// The diarization model at `path`, on the GPU `on` names also when the speech models run on the
/// Neural Engine, as in `wavo run --diarize`.
fn speakers(path: &Path, on: Backend) -> Result<Arc<Speakers>> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  let diarizer =
    wavo::Diarizer::load_with(path, on).with_context(|| format!("loading {}", path.display()))?;
  Ok(Arc::new(Speakers { diarizer, used: Mutex::new(Instant::now()) }))
}

/// The voice activity detector at `path`, on the GPU as the diarization model.
fn detector(path: &Path, on: Backend) -> Result<Arc<Detector>> {
  let vad = Arc::new(crate::load_vad(path, on)?);
  Ok(Arc::new(Detector { vad, used: Mutex::new(Instant::now()) }))
}

/// Frees the model in `slot` when no request holds it and none used it for `after`.
fn free<T: Idle>(slot: &mut Option<Arc<T>>, after: Duration) {
  let Some(m) = slot.as_ref() else { return };
  if Arc::strong_count(m) > 1 {
    return m.touch(); // a request uses it
  }

  let idle = m.used().lock().unwrap_or_else(PoisonError::into_inner).elapsed();
  if idle >= after {
    eprintln!("freed {}: no requests for {} s", m.name(), idle.as_secs());
    *slot = None;
  }
}

/// A client's socket whose reads and writes wait up to `TIMEOUT` each and fail past `until`, also
/// when the client sends or reads a byte at a time.
struct Timed<'a> {
  stream: &'a TcpStream,
  until: Instant,
}

impl Timed<'_> {
  /// The time a read or write may wait.
  fn left(&self) -> io::Result<Option<Duration>> {
    let left = self.until.saturating_duration_since(Instant::now()).min(TIMEOUT);
    if left.is_zero() { Err(io::ErrorKind::TimedOut.into()) } else { Ok(Some(left)) }
  }
}

impl Read for Timed<'_> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.stream.set_read_timeout(self.left()?)?;
    let mut stream = self.stream;
    stream.read(buf)
  }
}

impl Write for Timed<'_> {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    self.stream.set_write_timeout(self.left()?)?;
    let mut stream = self.stream;
    stream.write(buf)
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

/// An open connection, counted until dropped.
struct Slot<'a>(&'a AtomicUsize);

impl Drop for Slot<'_> {
  fn drop(&mut self) {
    self.0.fetch_sub(1, Ordering::Relaxed);
  }
}

impl Server {
  /// Serves one request, with `open` others open (503 from `MAX_CONNECTIONS` on), and logs it:
  /// method, path, status, time and a note or the error. Then drains what the client still sends
  /// for a while, so that closing the socket doesn't reset the connection before the client
  /// reads the response.
  fn connection(&self, stream: TcpStream, open: usize, _slot: Slot) {
    let (t, busy) = (Instant::now(), open >= MAX_CONNECTIONS);
    let limit = if busy { LINGER } else { TIMEOUT };
    // The head must come within `limit`, the body within `MAX_UPLOAD`.
    let mut r = BufReader::with_capacity(64 << 10, Timed { stream: &stream, until: t + limit });
    let (method, path, reply) = match http::head(&mut r) {
      Ok(None) => return,
      Ok(Some(head)) if busy => {
        let busy = format!("busy with {MAX_CONNECTIONS} requests; retry later");
        (head.method, head.path, Err(fail(503, busy)))
      }
      Ok(Some(head)) => {
        r.get_mut().until = t + MAX_UPLOAD;
        let mut w = Timed { stream: &stream, until: t + MAX_UPLOAD }; // for 100 Continue
        let route = AssertUnwindSafe(|| self.route(&head, &mut r, &mut w));
        let reply = catch_unwind(route).unwrap_or_else(|_| Err(fail(500, "wavo panicked")));
        (head.method, head.path, reply)
      }
      Err(e) => ("-".into(), "-".into(), Err(e)),
    };
    let (status, note) = match &reply {
      Ok(reply) => (200, reply.note.clone()),
      Err(e) => (e.status, e.message.clone()),
    };
    let until = Instant::now() + if busy { LINGER } else { MAX_SEND };
    let _ = send(Timed { stream: &stream, until }, reply); // fails when the client is gone
    let sep = if note.is_empty() { "" } else { ": " };
    eprintln!("{method} {path} {status} {} ms{sep}{note}", t.elapsed().as_millis());
    let _ = stream.shutdown(Shutdown::Write);
    r.get_mut().until = Instant::now() + LINGER;
    let _ = io::copy(&mut r, &mut io::sink());
  }

  fn route(&self, head: &Head, r: &mut impl BufRead, w: &mut impl Write) -> Res<Reply> {
    if head.path != "/health" && !authorized(self.key.as_deref(), head.header("authorization")) {
      return Err(fail(401, "a missing or wrong API key: send Authorization: Bearer KEY"));
    }

    match (head.method.as_str(), head.path.as_str()) {
      ("GET", "/health") => Ok(self.health()),
      ("GET", "/status") => Ok(status()),
      ("GET", "/v1/models") => Ok(self.list()),
      ("POST", "/v1/audio/transcriptions") => self.transcribe(head, r, w),
      ("POST", "/asr") => self.asr(head, r, w),
      ("POST", "/detect-language") => self.detect(head, r, w),
      (method, path) => Err(fail(404, format!("no such endpoint: {method} {path}"))),
    }
  }

  /// The GPU, the loaded models (not one still loading) and any warning about the GPU.
  fn health(&self) -> Reply {
    let device = &self.device;
    let given = self.models.iter().filter_map(|(_, _, m)| m.try_lock().ok()?.clone());
    let extra = self.extra.try_lock().map(|x| x.used.iter().filter_map(Weak::upgrade).collect());
    let extra: Vec<_> = extra.unwrap_or_default();
    let speakers = self.speakers.try_lock().ok().and_then(|s| s.as_ref().map(|s| s.name()));
    let detector = self.detector.try_lock().ok().and_then(|d| d.as_ref().map(|d| d.name()));
    let names = given.chain(extra).map(|m| m.info.name).chain(speakers).chain(detector);
    let names: Vec<String> = names.map(quote).collect();
    let warning = device.warning().map(|w| quote(&w)).unwrap_or_default();
    let (device, names) = (quote(&device.to_string()), names.join(", "));
    let fields = format!("\"device\": {device}, \"models\": [{names}], \"warnings\": [{warning}]");
    let body = format!("{{\"status\": \"ok\", {fields}}}\n");
    Reply { content_type: JSON, body, note: String::new() }
  }

  /// The downloaded models in OpenAI's list format, the ones given on the command line first.
  fn list(&self) -> Reply {
    let found = Hub::new().downloaded().into_iter().map(|(m, _)| m);
    let mut found: Vec<_> = found.filter(|m| !m.diarization() && !m.vad()).collect();
    let given = |m: &ModelInfo| self.models.iter().position(|x| x.0.name == m.name);
    found.sort_by_key(|m| given(m).unwrap_or(usize::MAX));
    let model = |m: &ModelInfo| {
      let (id, owner) = (quote(m.name), quote(m.owner));
      format!("{{\"id\": {id}, \"object\": \"model\", \"created\": 0, \"owned_by\": {owner}}}")
    };
    let data: Vec<String> = found.into_iter().map(model).collect();
    let body = format!("{{\"object\": \"list\", \"data\": [{}]}}\n", data.join(", "));
    Reply { content_type: JSON, body, note: String::new() }
  }

  /// `POST /v1/audio/transcriptions` with OpenAI's form: `file`, `model`, `language`,
  /// `response_format`, and wavo's `hotwords`, which replace `--hotwords`, `clean`, `vad`,
  /// `diarize`, and `window_ms` (or `segment` in seconds; `0` runs one pass). The rest is ignored,
  /// `prompt` too: free text for Whisper, split into terms it would boost arbitrary words.
  fn transcribe(&self, head: &Head, r: &mut impl BufRead, w: &mut impl Write) -> Res<Reply> {
    let body = http::body(r, w, head, MAX_BODY)?;
    let parts = http::multipart(head.header("content-type").unwrap_or_default(), &body)?;
    let field = |name| field(&body, &parts, name);
    if field("stream")?.is_some_and(|s| s == "true") {
      return Err(fail(400, "stream=true is not supported: the response holds the whole text"));
    }

    let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
    if !FORMATS.contains(&format.as_str()) {
      let formats = FORMATS.join(", ");
      return Err(fail(400, format!("response_format {format:?} is not one of {formats}")));
    }

    let mut options = wavo::Options::default();
    options.language = field("language")?.filter(|l| !l.is_empty());
    options.hotwords = match text(&body, &parts, HOTWORDS_FIELD, MAX_HOTWORDS)? {
      Some(terms) => {
        let mut list = Vec::new();
        crate::add_terms(&mut list, &terms.replace(',', "\n"));
        list
      }
      None => self.hotwords.clone(),
    };
    options.clean = parse_bool("clean", field("clean")?.as_deref())?.unwrap_or(self.clean);
    let use_vad = parse_bool("vad", field("vad")?.as_deref())?.unwrap_or(self.vad_default);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    if use_vad && segment_ms == Some(0) {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }
    let diarize_flag = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false);
    let diarize = diarize_flag || format == "diarized_json";

    let name = field("model")?.unwrap_or_default();
    // Before a model loads: Moonshine's tokens have no times to give words their speakers.
    let info = wanted(&name).unwrap_or(self.models[0].0);
    if diarize && matches!(info.family, "Moonshine" | "Cohere" | "Qwen3-ASR") {
      let name = info.name;
      let e = format!("diarization needs the time of each word, which {name} doesn't give");
      return Err(fail(400, e + ": use Parakeet, GigaAM, Whisper or MOSS"));
    }

    let model = self.pick(&name)?;
    let speakers =
      if diarize && !model.model.has_speakers() { Some(self.speakers()?) } else { None };
    let _detector = self.vad(use_vad, &mut options)?;
    let pcm = decode(body, &parts, "file", false)?;
    let turns = match speakers {
      Some(s) => Some(s.diarizer.diarize(&pcm).map_err(|e| fail(500, format!("diarizing: {e}")))?),
      None => None,
    };
    reply(&model, &pcm, &options, segment_ms, &format, diarize, turns.as_deref(), false)
  }

  /// `POST /asr` of whisper-asr-webservice, as Bazarr calls it: the form field `audio_file`, and
  /// in the query `language`, `output` (txt, srt, vtt, json, verbose_json or diarized_json),
  /// `encode` (`false` for raw 16 kHz mono 16-bit PCM), and optional wavo params (`model`,
  /// `hotwords`, `clean`, `vad`, `diarize`, `window_ms`, `segment`). `task=translate` fails.
  fn asr(&self, head: &Head, r: &mut impl BufRead, w: &mut impl Write) -> Res<Reply> {
    let raw_query = |key| http::query(&head.query, key).map(unescape_query);
    let query = |key| raw_query(key).filter(|v| !v.is_empty());
    if query("task").is_some_and(|t| t != "transcribe") {
      return Err(fail(400, "only task=transcribe is supported: wavo doesn't translate"));
    }

    let output = query("output").unwrap_or_else(|| "txt".to_string());
    let Some(&(_, format)) = ASR_FORMATS.iter().find(|f| f.0 == output) else {
      return Err(fail(
        400,
        format!("output {output:?} is not one of txt, srt, vtt, json, verbose_json, diarized_json"),
      ));
    };
    let use_vad = parse_bool("vad", query("vad").as_deref())?.unwrap_or(self.vad_default);
    let segment_ms = parse_window(query("window_ms").as_deref(), query("segment").as_deref())?;
    if use_vad && segment_ms == Some(0) {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }
    let diarize = parse_bool("diarize", query("diarize").as_deref())?.unwrap_or(false)
      || format == "diarized_json";

    let model_name = query("model").unwrap_or_default();
    let info = wanted(&model_name).unwrap_or(self.models[0].0);
    if diarize && matches!(info.family, "Moonshine" | "Cohere" | "Qwen3-ASR") {
      let name = info.name;
      let e = format!("diarization needs the time of each word, which {name} doesn't give");
      return Err(fail(400, e + ": use Parakeet, GigaAM, Whisper or MOSS"));
    }

    let model = if model_name.is_empty() { self.given(0)? } else { self.pick(&model_name)? };
    let listed = |c: &str| model.model.languages().iter().any(|l| l == c);
    if let Some(code) = query("language").filter(|c| !listed(c)) {
      let name = model.info.name;
      return Err(fail(
        400,
        format!("{name} doesn't transcribe {code:?}: serve a model that does"),
      ));
    }

    let mut options = wavo::Options::default();
    options.language = query("language");
    options.hotwords = match raw_query(HOTWORDS_FIELD) {
      Some(terms) => {
        let mut list = Vec::new();
        crate::add_terms(&mut list, &terms.replace(',', "\n"));
        list
      }
      None => self.hotwords.clone(),
    };
    options.clean = parse_bool("clean", query("clean").as_deref())?.unwrap_or(self.clean);
    let speakers =
      if diarize && !model.model.has_speakers() { Some(self.speakers()?) } else { None };
    let _detector = self.vad(use_vad, &mut options)?;
    let body = http::body(r, w, head, MAX_BODY)?;
    let parts = http::multipart(head.header("content-type").unwrap_or_default(), &body)?;
    let pcm = decode(body, &parts, "audio_file", query("encode").as_deref() == Some("false"))?;
    let turns = match speakers {
      Some(s) => Some(s.diarizer.diarize(&pcm).map_err(|e| fail(500, format!("diarizing: {e}")))?),
      None => None,
    };
    reply(&model, &pcm, &options, segment_ms, format, diarize, turns.as_deref(), true)
  }

  /// `POST /detect-language` of whisper-asr-webservice, as Bazarr calls it: the form field
  /// `audio_file`, and `encode=false` in the query for raw 16 kHz mono 16-bit PCM. The first
  /// model answers: multilingual Whisper from up to 5 windows spread over the audio, a model of
  /// one language with it. Parakeet v3 and ultra, which don't say their language, answer with the
  /// language of their text on up to 5 pieces spread over the audio, `und` when that text has no
  /// letters: on their languages it beats whisper-tiny's and whisper-base's detection at every
  /// length. Whisper, as in whisper-asr-webservice, names a language even for silence.
  fn detect(&self, head: &Head, r: &mut impl BufRead, w: &mut impl Write) -> Res<Reply> {
    let raw = http::query(&head.query, "encode") == Some("false");
    let body = http::body(r, w, head, MAX_BODY)?;
    let parts = http::multipart(head.header("content-type").unwrap_or_default(), &body)?;
    let pcm = decode(body, &parts, "audio_file", raw)?;
    let failed = |e: wavo::Error| fail(500, format!("detecting the language: {e}"));
    let detect = |m: &Loaded| m.model.detect_language(&pcm);
    let by = &self.given(0)?;
    let ranked = detect(by).map_err(failed)?;
    let (code, confidence) = match ranked.first() {
      Some(top) => (top.code.clone(), top.probability as f64),
      None => {
        // The text of up to 5 pieces spread over the audio.
        let ranges = wavo::split(&pcm, 30_000);
        let n = ranges.len();
        let mut text = String::new();
        for i in 0..n.min(5) {
          let r = ranges[if n <= 5 { i } else { i * (n - 1) / 4 }].clone();
          text += &by.model.transcribe(&pcm[r]).map_err(failed)?.text;
          text += " ";
        }

        let found = lid::language(&text, by.model.languages());
        found.map_or(("und".into(), 0.0), |(code, c)| (code.to_string(), c))
      }
    };

    let name = if code == "und" { String::new() } else { lid::name(&code) };
    let body = format!(
      "{{\"detected_language\": {}, \"language_code\": {}, \"confidence\": {confidence:.3}}}\n",
      quote(&name),
      quote(&code)
    );
    let note = format!("{}: {code} {confidence:.2}", by.info.name);
    Ok(Reply { content_type: JSON, body, note })
  }

  /// The model a request's `model` names: one given on the command line, else another loaded
  /// one, else a downloaded one, loaded. 404 for a model not downloaded.
  fn pick(&self, name: &str) -> Res<Arc<Loaded>> {
    let Some(m) = wanted(name) else { return self.given(0) };
    // The model itself, a custom one at its commit as a link may name another revision of its
    // file, or the one listed under that id.
    if let Some(i) = self.models.iter().position(|x| x.0 == m || x.0.name == name) {
      return self.given(i);
    }

    let mut extra = self.extra.lock().unwrap_or_else(PoisonError::into_inner);
    let loaded = extra.get(|x| x.info == m, || self.fetch(m, name))?;
    loaded.touch();
    Ok(loaded)
  }

  /// The `i`th model given on the command line, loaded again from its file when it was freed.
  fn given(&self, i: usize) -> Res<Arc<Loaded>> {
    let (info, path, slot) = &self.models[i];
    let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(m) = &*slot {
      m.touch();
      return Ok(m.clone());
    }

    let name = info.name;
    if !path.is_file() {
      return Err(fail(404, format!("{name} is not downloaded; run: wavo pull {name}")));
    }
    let loaded = load(info, path, self.backend).map_err(|e| fail(500, format!("{e:#}")))?;
    Ok(slot.insert(loaded).clone())
  }

  /// The diarization model, loaded again from the cache when it isn't; 404 when it is not
  /// downloaded.
  fn speakers(&self) -> Res<Arc<Speakers>> {
    let mut slot = self.speakers.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(s) = &*slot {
      s.touch();
      return Ok(s.clone());
    }

    let name = crate::DIARIZER;
    let not_found = || fail(404, format!("{name} is not downloaded; run: wavo pull {name}"));
    let path = Hub::new().find(name).ok_or_else(not_found)?;
    let loaded = speakers(&path, self.backend).map_err(|e| fail(500, format!("{e:#}")))?;
    Ok(slot.insert(loaded).clone())
  }

  /// When `enabled`, puts the voice activity detector in `options`, loaded from the cache on
  /// demand; 404 when it is not downloaded. Hold the result while `options` is used.
  fn vad(&self, enabled: bool, options: &mut wavo::Options) -> Res<Option<Arc<Detector>>> {
    if !enabled {
      return Ok(None);
    }
    let mut slot = self.detector.lock().unwrap_or_else(PoisonError::into_inner);
    let d = match &*slot {
      Some(d) => d.clone(),
      None => {
        let name = crate::DETECTOR;
        let not_found = || fail(404, format!("{name} is not downloaded; run: wavo pull {name}"));
        let path = Hub::new().find(name).ok_or_else(not_found)?;
        let loaded = detector(&path, self.backend).map_err(|e| fail(500, format!("{e:#}")))?;
        slot.insert(loaded).clone()
      }
    };

    d.touch();
    options.vad = Some(d.vad.clone());
    Ok(Some(d))
  }

  /// Loads a downloaded model from the cache by the `name` a request gave, which `Hub::find` takes
  /// to the file of `m`, a link's at its commit; 404 for one not downloaded.
  fn fetch(&self, m: &'static ModelInfo, name: &str) -> Res<Arc<Loaded>> {
    let not_found = || fail(404, format!("{name} is not downloaded; run: wavo pull {name}"));
    let path = Hub::new().find(name).ok_or_else(not_found)?;
    load(m, &path, self.backend).map_err(|e| fail(500, format!("{e:#}")))
  }
}

/// The models loaded on request: the last one asked for stays loaded (with `--unload-after`, until
/// it is idle that long), the others only while requests use them.
struct Extra<T> {
  last: Option<Arc<T>>,
  used: Vec<Weak<T>>,
}

impl<T> Extra<T> {
  /// The model `is` picks among the loaded ones, else the one `load` loads, which becomes the
  /// last; the previous last one's memory goes once its requests finish.
  fn get(&mut self, is: impl Fn(&T) -> bool, load: impl FnOnce() -> Res<Arc<T>>) -> Res<Arc<T>> {
    self.used.retain(|x| x.strong_count() > 0);
    let loaded = match self.used.iter().filter_map(Weak::upgrade).find(|x| is(x)) {
      Some(loaded) => loaded,
      None => {
        self.last = None;
        let loaded = load()?;
        self.used.push(Arc::downgrade(&loaded));
        loaded
      }
    };
    self.last = Some(loaded.clone());
    Ok(loaded)
  }
}

/// A duration such as `30s`, `10m` or `1h`; a plain number is seconds.
fn duration(s: &str) -> Option<Duration> {
  let mut units = [("s", 1), ("m", 60), ("h", 3600)].into_iter();
  let (n, secs) = units.find_map(|(u, secs)| Some((s.strip_suffix(u)?, secs))).unwrap_or((s, 1));
  n.parse::<u64>().ok()?.checked_mul(secs).map(Duration::from_secs)
}

/// The wavo model a request's `model` names exactly, by its short or full name, or a custom
/// model's in the cache; `None` for the default: an empty or unknown name, such as OpenAI's
/// `whisper-1`, or the diarization model's or the voice activity detector's.
fn wanted(name: &str) -> Option<&'static ModelInfo> {
  let m = match hub::lookup(name) {
    Ok(m) => m,
    Err(_) if name.contains('/') => Hub::new().lookup(name).ok()?,
    Err(_) => return None,
  };
  (!m.diarization() && !m.vad()).then_some(m)
}

/// The audio of the form field `name`: a file, or with `raw` 16 kHz mono 16-bit PCM. Takes the
/// body to decode it without a copy.
fn decode(mut body: Vec<u8>, parts: &[Part], name: &str, raw: bool) -> Res<Vec<f32>> {
  let file = parts.iter().find(|p| p.name == name);
  let file = file.ok_or_else(|| fail(400, format!("send the audio in the form field {name}")))?;
  if raw {
    let (pcm, _) = body[file.data.clone()].as_chunks::<2>();
    if pcm.len() > MAX_AUDIO * 16_000 {
      return Err(fail(400, format!("the audio is over {} hours", MAX_AUDIO / 3600)));
    }

    return Ok(pcm.iter().map(|&s| i16::from_le_bytes(s) as f32 / 32768.0).collect());
  }

  let name = file.filename.as_deref().map(Path::new);
  let ext = name.and_then(Path::extension).and_then(|e| e.to_str()).map(str::to_string);
  body.truncate(file.data.end);
  body.drain(..file.data.start);
  audio::decode_bytes(body, ext.as_deref(), MAX_AUDIO).map_err(|e| {
    match e.is::<audio::Unsupported>() {
      true => fail(415, "the audio is not wav, mp3, m4a, flac or ogg (Vorbis): convert it first"),
      false => fail(400, format!("decoding the audio: {e:#}")),
    }
  })
}

/// Parses an optional boolean field (`"true"` or `"false"`); empty counts as omitted.
fn parse_bool(name: &str, value: Option<&str>) -> Res<Option<bool>> {
  match value {
    None | Some("") => Ok(None),
    Some("true") => Ok(Some(true)),
    Some("false") => Ok(Some(false)),
    Some(v) => Err(fail(400, format!("{name} {v:?} is not true or false"))),
  }
}

/// Parses optional `window_ms` (milliseconds) or `segment` (seconds); `0` selects single-pass.
fn parse_window(window_ms: Option<&str>, segment: Option<&str>) -> Res<Option<u32>> {
  if let Some(raw) = window_ms.filter(|s| !s.is_empty()) {
    let ms: u32 = raw
      .parse()
      .map_err(|_| fail(400, format!("window_ms {raw:?} is not a non-negative integer")))?;
    return Ok(Some(ms));
  }
  if let Some(raw) = segment.filter(|s| !s.is_empty()) {
    let secs: u32 = raw
      .parse()
      .map_err(|_| fail(400, format!("segment {raw:?} is not a non-negative integer")))?;
    return Ok(Some(secs.saturating_mul(1000)));
  }
  Ok(None)
}

/// Transcribes `pcm` with `m` into `format`, one of `FORMATS`; `diarized_json` (or `diarize`) by
/// the speakers of `turns` (or native speakers on MOSS). With `lenient`, a language the model
/// lists but can't be told (Parakeet v3 detects its own) is left to it: Bazarr names every audio
/// track's language.
#[allow(clippy::too_many_arguments)]
fn reply(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  segment_ms: Option<u32>,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  lenient: bool,
) -> Res<Reply> {
  let run = |o: &wavo::Options| split::transcribe(&m.model, pcm, segment_ms, o, |_, _| ());
  let transcript = match run(o) {
    Err(wavo::Error::Language(_)) if lenient => {
      let mut o = o.clone();
      o.language = None;
      run(&o)
    }
    transcript => transcript,
  };
  let (t, starts) = transcript.map_err(|e| match e {
    wavo::Error::Language(_) | wavo::Error::AudioTooLong { .. } => fail(400, e.to_string()),
    e => fail(500, format!("transcribing: {e}")),
  })?;

  let ms = (pcm.len() / 16) as u32;
  let speaker_utterances = || {
    let mut utterances = t.utterances(turns.unwrap_or_default());
    if !m.timed && !m.model.has_speakers() {
      output::stretch(&mut utterances, ms);
    }
    utterances
  };
  let cues = || {
    if m.model.has_speakers() && !t.utterances.is_empty() {
      subtitles::utterance_cues(&t.utterances)
    } else if diarize {
      let utterances = speaker_utterances();
      subtitles::speaker_cues(&t.tokens, &starts, &utterances, ms, m.timed)
    } else {
      subtitles::cues(&t.tokens, &starts, ms, m.timed)
    }
  };
  let (content_type, body) = match format {
    "json" if diarize => {
      let utterances = speaker_utterances();
      (JSON, output::json(&t, Some(&utterances)) + "\n")
    }
    "json" => (JSON, format!("{{\"text\": {}}}\n", quote(&t.text))),
    "text" if diarize => {
      let utterances = speaker_utterances();
      let body = if utterances.is_empty() {
        format!("{}\n", t.text)
      } else {
        output::by_speaker(&utterances)
      };
      (TEXT, body)
    }
    "text" => (TEXT, format!("{}\n", t.text)),
    "srt" => (TEXT, subtitles::srt(&cues())),
    "vtt" => ("text/vtt; charset=utf-8", subtitles::vtt(&cues())),
    "diarized_json" => {
      let utterances = speaker_utterances();
      (JSON, output::diarized_json(&t.text, &utterances, &t.events, ms) + "\n")
    }
    _ => {
      // The language the model wrote in, else the one asked for (Parakeet v3 doesn't say).
      let language = t.language.as_deref().or(o.language.as_deref());
      (JSON, output::verbose_json(&t, &cues(), language.unwrap_or_default(), ms) + "\n")
    }
  };
  let note = format!("{}, {:.1} s of audio", m.info.name, ms as f64 / 1000.0);
  Ok(Reply { content_type, body, note })
}

/// Decodes a form-encoded query value: `+` becomes a space, `%XX` becomes a byte.
fn unescape_query(raw: &str) -> String {
  let bytes = raw.as_bytes();
  let mut out = Vec::with_capacity(bytes.len());
  let mut i = 0;
  while i < bytes.len() {
    match (bytes[i], bytes.get(i + 1..i + 3)) {
      (b'+', _) => out.push(b' '),
      (b'%', Some(hex)) => match u8::from_str_radix(std::str::from_utf8(hex).unwrap_or(""), 16) {
        Ok(b) => {
          out.push(b);
          i += 2;
        }
        Err(_) => out.push(b'%'),
      },
      (b, _) => out.push(b),
    }
    i += 1;
  }
  String::from_utf8_lossy(&out).into_owned()
}

/// wavo's version, for Bazarr's Test Connection (whisper-asr-webservice's `GET /status`).
fn status() -> Reply {
  let body = format!("{{\"version\": \"wavo {}\"}}\n", env!("CARGO_PKG_VERSION"));
  Reply { content_type: JSON, body, note: String::new() }
}

/// The text of the form field `name`, trimmed; 400 when it is over `MAX_FIELD` bytes.
fn field(body: &[u8], parts: &[Part], name: &str) -> Res<Option<String>> {
  text(body, parts, name, MAX_FIELD)
}

/// The text of the form field `name`, trimmed; 400 when it is over `max` bytes.
fn text(body: &[u8], parts: &[Part], name: &str, max: usize) -> Res<Option<String>> {
  let Some(part) = parts.iter().find(|p| p.name == name) else { return Ok(None) };
  if part.data.len() > max {
    return Err(fail(400, format!("the form field {name} is over {max} bytes")));
  }

  Ok(Some(String::from_utf8_lossy(&body[part.data.clone()]).trim().to_string()))
}

/// Whether the `Authorization` header holds `key` as a Bearer token; without a key, any request
/// is. The comparison takes as long wherever the first difference is.
fn authorized(key: Option<&str>, header: Option<&str>) -> bool {
  let Some(key) = key else { return true };
  let token = header.and_then(|h| h.trim().split_once(' '));
  let token = token.filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"));
  let token = token.map_or("", |(_, token)| token.trim());
  let diff = token.bytes().zip(key.bytes()).fold(0, |acc, (a, b)| acc | (a ^ b));
  token.len() == key.len() && diff == 0
}

/// Writes `reply`, or the error in OpenAI's format: `{"error": {"message", "type"}}`.
fn send(mut w: impl Write, reply: Res<Reply>) -> io::Result<()> {
  let e = match reply {
    Ok(reply) => return http::respond(&mut w, 200, reply.content_type, reply.body.as_bytes()),
    Err(e) => e,
  };
  let kind = if e.status >= 500 { "server_error" } else { "invalid_request_error" };
  let message = quote(&e.message);
  let body = format!("{{\"error\": {{\"message\": {message}, \"type\": \"{kind}\"}}}}\n");
  http::respond(&mut w, e.status, JSON, body.as_bytes())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn model_names() {
    for name in ["", "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "Whisper-Tiny"] {
      assert_eq!(wanted(name), None, "{name}");
    }
    assert_eq!(wanted("gigaam-v3").unwrap().name, "gigaam-v3");
    assert_eq!(wanted("gigaam-v3-e2e-rnnt").unwrap().name, "gigaam-v3", "a full name");
    assert_eq!(wanted("whisper-tiny").unwrap().name, "whisper-tiny");
    assert_eq!(wanted("whisper-tin"), None, "no typo suggestions");
    assert_eq!(wanted("gigaam-vad"), None, "not a speech-to-text model");
  }

  #[test]
  fn form_fields() {
    let body = format!("whisper-1{}", "x".repeat(257));
    let parts = |len: usize| [Part { name: "model".into(), filename: None, data: 0..len }];
    assert_eq!(field(body.as_bytes(), &parts(9), "model"), Ok(Some("whisper-1".into())));
    assert_eq!(field(body.as_bytes(), &parts(9), "language"), Ok(None));
    assert!(field(body.as_bytes(), &parts(256), "model").is_ok());
    let e = fail(400, "the form field model is over 256 bytes");
    assert_eq!(field(body.as_bytes(), &parts(257), "model"), Err(e));
    assert!(text(body.as_bytes(), &parts(266), "model", MAX_HOTWORDS).is_ok());
  }

  /// Bazarr's `encode=false` audio: 16 kHz mono 16-bit little-endian PCM, without a header.
  #[test]
  fn raw_pcm() {
    let body = b"xx\x00\x80\xff\x7f\x01\x00\x07--".to_vec();
    let parts = [Part { name: "audio_file".into(), filename: None, data: 2..9 }];
    let pcm = vec![-1.0, 32767.0 / 32768.0, 1.0 / 32768.0];
    assert_eq!(decode(body.clone(), &parts, "audio_file", true), Ok(pcm), "an odd byte dropped");
    let e = fail(400, "send the audio in the form field file");
    assert_eq!(decode(body, &parts, "file", true), Err(e));
    assert!(ASR_FORMATS.iter().all(|f| FORMATS.contains(&f.1)));
    assert_eq!(parse_bool("vad", None), Ok(None));
    assert_eq!(parse_bool("vad", Some("")), Ok(None));
    assert_eq!(parse_bool("vad", Some("true")), Ok(Some(true)));
    assert_eq!(parse_bool("vad", Some("false")), Ok(Some(false)));
    assert!(parse_bool("vad", Some("yes")).is_err());
    assert_eq!(parse_window(None, None), Ok(None));
    assert_eq!(parse_window(Some("0"), None), Ok(Some(0)));
    assert_eq!(parse_window(Some("45000"), Some("10")), Ok(Some(45_000)));
    assert_eq!(parse_window(None, Some("60")), Ok(Some(60_000)));
    assert!(parse_window(Some("-5"), None).is_err());
    assert!(parse_window(None, Some("abc")).is_err());
  }

  /// A, B and A again while the first A is still in use share that A.
  #[test]
  fn models_in_use_are_shared() {
    let mut extra = Extra { last: None, used: Vec::new() };
    let mut loads = 0;
    let mut get = |extra: &mut Extra<&'static str>, name: &'static str| {
      let load = || {
        loads += 1;
        Ok(Arc::new(name))
      };
      extra.get(|&x| x == name, load).unwrap()
    };
    let a = get(&mut extra, "a");
    let b = get(&mut extra, "b");
    assert!(Arc::ptr_eq(&a, &get(&mut extra, "a")), "a still in use");
    assert!(Arc::ptr_eq(&a, &get(&mut extra, "a")), "the last one");
    drop((a, b));
    assert_eq!(Arc::strong_count(&get(&mut extra, "a")), 2, "kept as the last");
    get(&mut extra, "b");
    assert_eq!(extra.used.len(), 2);
    get(&mut extra, "c");
    assert_eq!((extra.used.len(), loads), (2, 4), "a was freed; a, b, b and c loaded");
  }

  #[test]
  fn durations() {
    for (s, secs) in [("0", 0), ("90", 90), ("30s", 30), ("10m", 600), ("2h", 7200)] {
      assert_eq!(duration(s), Some(Duration::from_secs(secs)), "{s}");
    }

    for bad in ["", "m", "-1", "1.5m", "5 m", "5min", "1d", "99999999999999999999h"] {
      assert_eq!(duration(bad), None, "{bad}");
    }
  }

  /// A client that reads a little at a time can't keep a response going past its deadline.
  #[test]
  fn writes_stop_at_the_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reading = done.clone();
    let reader = std::thread::spawn(move || {
      let mut buf = [0; 4096];
      while !reading.load(Ordering::Relaxed) && client.read(&mut buf).is_ok_and(|n| n > 0) {
        std::thread::sleep(Duration::from_millis(10));
      }
    });
    let (stream, t) = (listener.accept().unwrap().0, Instant::now());
    let mut w = Timed { stream: &stream, until: t + Duration::from_millis(300) };
    let e = w.write_all(&vec![0; 64 << 20]).unwrap_err();
    assert!(matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock), "{e}");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    done.store(true, Ordering::Relaxed);
    reader.join().unwrap();
  }

  #[test]
  fn api_keys() {
    assert!(authorized(None, None));
    assert!(authorized(None, Some("Bearer anything")));
    assert!(authorized(Some("k3y"), Some("Bearer k3y")));
    assert!(authorized(Some("k3y"), Some("bearer  k3y ")));
    for header in [None, Some(""), Some("Bearer"), Some("Bearer k3"), Some("Bearer k3yy")] {
      assert!(!authorized(Some("k3y"), header), "{header:?}");
    }
    assert!(!authorized(Some("k3y"), Some("Basic k3y")));
    assert!(!authorized(Some("k3y"), Some("k3y")));
  }

  #[test]
  fn unescapes_form_encoded_query_values() {
    assert_eq!(unescape_query("mjc%2Fmodel.gguf"), "mjc/model.gguf");
    assert_eq!(unescape_query("New+York,Quirk%20Quid"), "New York,Quirk Quid");
    assert_eq!(unescape_query("100%+ok%ZZ"), "100% ok%ZZ");
  }
}
