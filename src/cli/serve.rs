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
//! `WAVO_BATCH_SHORT` lets short requests that queue behind a running one run as one batch;
//! without it they run one at a time.

use std::collections::{HashSet, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use symphonia::core::io::MediaSource;
use wavo::Backend;
use wavo::hub::{self, Hub, ModelInfo};

use crate::http::{self, Fail, Head, Res, fail};
use crate::output::{self, quote};
use crate::{Download, audio, lid, models, split, subtitles, translate};

const USAGE: &str = "usage: wavo serve [MODEL...] [--host ADDR] [--port PORT] [--api-key KEY] \
                     [--hotwords TERMS|@FILE] [--clean] [--vad] [--translate-model MODEL] \
                     [--backend B] [--device D] [--unload-after DURATION] [-y]";
/// The form field of a request's hotwords.
pub const HOTWORDS_FIELD: &str = "hotwords";
/// The longest hotwords field, in bytes: thousands of terms.
const MAX_HOTWORDS: usize = 64 << 10;
/// Connections served at once; as many more get 503, and past that they are dropped.
const MAX_CONNECTIONS: usize = 16;
/// Inference requests executed at once per GPU/model until GPU batching lands.
const MAX_CONCURRENCY: usize = 1;
/// The most short requests one batch runs.
const SHORT_BATCH: usize = 4;
/// The longest audio, in samples at 16 kHz, that batches: longer clips hold the lane too long.
const SHORT_MAX: usize = 30 * 16_000;
/// How far apart, in samples at 16 kHz, two requests' lengths may be to batch: 2 s.
const SHORT_SPREAD: usize = 2 * 16_000;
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
}

/// A loaded model and when a request last took it (or `free_entry` last saw one using it).
struct Entry<T> {
  item: Arc<T>,
  used: Instant,
}

impl<T> Entry<T> {
  fn new(item: Arc<T>) -> Self {
    Self { item, used: Instant::now() }
  }

  fn touch(&mut self) {
    self.used = Instant::now();
  }
}

/// An idle-evictable slot holding at most one loaded model instance.
struct Slot<T> {
  name: &'static str,
  inner: Mutex<Option<Entry<T>>>,
}

impl<T> Slot<T> {
  fn new(name: &'static str, item: Option<Arc<T>>) -> Self {
    Self { name, inner: Mutex::new(item.map(Entry::new)) }
  }

  fn get_or_load(&self, load: impl FnOnce() -> Res<Arc<T>>) -> Res<Arc<T>> {
    let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(entry) = &mut *guard {
      entry.touch();
      return Ok(entry.item.clone());
    }

    let item = load()?;
    guard.replace(Entry::new(item.clone()));
    Ok(item)
  }

  fn free_idle(&self, after: Duration) {
    let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
    free_entry(&mut guard, self.name, after);
  }

  fn loaded_name(&self) -> Option<&'static str> {
    self.inner.try_lock().ok()?.as_ref().map(|_| self.name)
  }
}

/// A request's work in a [`ShortBatcher`]: it runs in the batch numbered by its argument.
type Task = Box<dyn FnOnce(usize) -> Res<Reply> + Send>;

/// Options that must match for two queued short clips to run in one GPU batch.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BatchKey {
  language: Option<String>,
  hotwords: Vec<String>,
}

/// A single-window clip eligible for multi-input GPU batching (`_transcribe_batch`).
struct ClipJob {
  model: Arc<Loaded>,
  pcm: Vec<f32>,
  options: wavo::Options,
  format: String,
  diarize: bool,
}

/// Work queued inside a [`ShortBatcher`]: a generic request closure, or a batchable short clip.
enum JobWork {
  Task(Task),
  Clip(Box<ClipJob>),
}

/// A request waiting in a [`ShortBatcher`]'s lane.
struct ShortJob {
  /// The model it runs, which batching groups by: its whole identity, not just its name.
  model: &'static ModelInfo,
  /// Compatibility key for multi-input GPU batching (`None` for single-request tasks).
  key: Option<BatchKey>,
  /// Its audio length in samples, which batching groups by.
  samples: usize,
  work: JobWork,
  /// Where its reply goes.
  done: mpsc::SyncSender<Res<Reply>>,
}

/// The lane of a [`ShortBatcher`].
#[derive(Default)]
struct Lane {
  /// Whether a request or the worker holds the lane.
  running: bool,
  /// The requests waiting, oldest first.
  queue: VecDeque<ShortJob>,
}

/// Opt-in short-clip batching (`WAVO_BATCH_SHORT`): groups queued requests of the same model,
/// similar length, and compatible options. A request that finds the lane free runs at once, so a
/// lone clip never waits for a partner; queued requests are grouped by a worker thread, never on
/// the thread whose reply is already due. Compatible short MOSS clips run together in one GPU wave
/// via `_transcribe_batch`; other models still run one at a time on the lane thread.
struct ShortBatcher {
  enabled: bool,
  lane: Mutex<Lane>,
  /// The number of batches run, given to each request's task.
  batches: AtomicUsize,
}

impl ShortBatcher {
  fn new(enabled: bool) -> Self {
    Self { enabled, lane: Mutex::new(Lane::default()), batches: AtomicUsize::new(0) }
  }

  /// Runs `task` at once when the lane is free, else queues it and waits for the batch that
  /// takes it. Off, or for audio past `SHORT_MAX`, it runs on the caller's thread, as before.
  fn run(
    self: &Arc<Self>,
    model: &'static ModelInfo,
    samples: usize,
    task: impl FnOnce(usize) -> Res<Reply> + Send + 'static,
  ) -> Res<Reply> {
    if !self.enabled || samples > SHORT_MAX {
      let id = self.batches.fetch_add(1, Ordering::Relaxed);
      return call(task, id);
    }
    self.enqueue_or_run(model, None, samples, JobWork::Task(Box::new(task)))
  }

  /// Runs a batchable single-window clip immediately when the lane is free, else queues it so
  /// compatible clips run together in one `_transcribe_batch` call.
  fn run_clip(self: &Arc<Self>, clip: ClipJob) -> Res<Reply> {
    let samples = clip.pcm.len();
    if !self.enabled || samples > SHORT_MAX {
      let _id = self.batches.fetch_add(1, Ordering::Relaxed);
      return run_single_clip(clip);
    }
    let model = clip.model.info;
    let key = Some(BatchKey {
      language: clip.options.language.clone(),
      hotwords: clip.options.hotwords.clone(),
    });
    self.enqueue_or_run(model, key, samples, JobWork::Clip(Box::new(clip)))
  }

  fn enqueue_or_run(
    self: &Arc<Self>,
    model: &'static ModelInfo,
    key: Option<BatchKey>,
    samples: usize,
    work: JobWork,
  ) -> Res<Reply> {
    let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
    if !lane.running && lane.queue.is_empty() {
      lane.running = true;
      drop(lane);
      let id = self.batches.fetch_add(1, Ordering::Relaxed);
      let reply = match work {
        JobWork::Task(task) => call(task, id),
        JobWork::Clip(clip) => run_single_clip(*clip),
      };
      self.finish(); // hands the queue to the worker, never runs it here
      return reply;
    }

    let (done, reply) = mpsc::sync_channel(1);
    lane.queue.push_back(ShortJob { model, key, samples, work, done });
    drop(lane);
    reply.recv().unwrap_or_else(|_| Err(fail(500, "the batch running it is gone")))
  }

  /// Frees the lane and starts the worker for the requests that queued behind it.
  fn finish(self: &Arc<Self>) {
    let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
    if lane.queue.is_empty() {
      lane.running = false;
      return;
    }
    drop(lane);
    let batcher = Arc::clone(self);
    let thread = std::thread::Builder::new().name("wavo-batch".into());
    if let Err(e) = thread.spawn(move || batcher.work()) {
      let msg = format!("starting the batch worker: {e}");
      self.fail_queued(503, &msg);
    }
  }

  /// Releases the lane and wakes every queued request with an error.
  fn fail_queued(&self, status: u16, msg: &str) {
    let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
    let pending = std::mem::take(&mut lane.queue);
    lane.running = false;
    drop(lane);
    for job in pending {
      let _ = job.done.send(Err(fail(status, msg.to_string())));
    }
  }

  /// Runs the queued requests, one batch at a time, until none are left.
  fn work(self: Arc<Self>) {
    let mut guard = WorkerGuard { batcher: &self, active: true };
    loop {
      let batch = {
        let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
        let batch = take_batch(&mut lane.queue);
        if batch.is_empty() {
          lane.running = false;
          guard.active = false;
          return;
        }
        lane.running = true;
        batch
      };
      let id = self.batches.fetch_add(1, Ordering::Relaxed);
      if batch.iter().all(|job| matches!(job.work, JobWork::Clip(_))) {
        let clips = batch
          .into_iter()
          .map(|job| match job.work {
            JobWork::Clip(clip) => (*clip, job.done),
            JobWork::Task(_) => unreachable!("checked all clips"),
          })
          .collect();
        run_group(clips, run_single_clip, run_batch_clips);
      } else {
        for ShortJob { work, done, .. } in batch {
          let reply = match work {
            JobWork::Task(task) => call(task, id),
            JobWork::Clip(clip) => run_single_clip(*clip),
          };
          let _ = done.send(reply); // the request may be gone
        }
      }
    }
  }
}

/// Releases the lane and fails queued callers if the batch worker unwinds unexpectedly.
struct WorkerGuard<'a> {
  batcher: &'a ShortBatcher,
  active: bool,
}

impl Drop for WorkerGuard<'_> {
  fn drop(&mut self) {
    if self.active {
      self.batcher.fail_queued(500, "the batch worker panicked");
    }
  }
}

/// Dispatches a homogeneous group: one item uses `run_single`, two or more call `run_batch` once
/// and deliver each reply to its sender.
fn run_group<T>(
  mut group: Vec<(T, mpsc::SyncSender<Res<Reply>>)>,
  run_single: impl FnOnce(T) -> Res<Reply>,
  run_batch: impl FnOnce(&[T]) -> Vec<Res<Reply>>,
) {
  if group.len() == 1 {
    let (item, done) = group.pop().expect("len is 1");
    let _ = done.send(run_single(item));
    return;
  }
  let (items, senders): (Vec<T>, Vec<_>) = group.into_iter().unzip();
  let replies = run_batch(&items);
  for (done, reply) in senders.into_iter().zip(replies) {
    let _ = done.send(reply); // the request may be gone
  }
}

fn run_single_clip(clip: ClipJob) -> Res<Reply> {
  run_single_clip_ref(&clip)
}

fn run_single_clip_ref(clip: &ClipJob) -> Res<Reply> {
  catch_unwind(AssertUnwindSafe(|| {
    reply(&clip.model, &clip.pcm, &clip.options, None, &clip.format, clip.diarize, None, None)
  }))
  .unwrap_or_else(|_| Err(fail(500, "wavo panicked")))
}

/// Runs a batch of compatible clips in one `_transcribe_batch` call. Silent clips and per-clip
/// preparation errors stay isolated in the returned `Vec<Result<Transcript>>`; each reply
/// formatter is guarded against panics independently.
fn run_batch_clips(batch: &[ClipJob]) -> Vec<Res<Reply>> {
  let Some(first) = batch.first() else { return Vec::new() };
  let clips: Vec<&[f32]> = batch.iter().map(|c| c.pcm.as_slice()).collect();
  let transcripts =
    catch_unwind(AssertUnwindSafe(|| first.model.model._transcribe_batch(&clips, &first.options)));
  match transcripts {
    Ok(Ok(list)) if list.len() == batch.len() => batch
      .iter()
      .zip(list)
      .map(|(job, res)| {
        let t = res.map_err(transcribe_error)?;
        catch_unwind(AssertUnwindSafe(|| {
          reply_transcript(
            &job.model,
            &t,
            &[0],
            (job.pcm.len() / 16) as u32,
            &job.format,
            job.diarize,
            None,
            &job.options,
          )
        }))
        .map_err(|_| fail(500, "wavo panicked"))
      })
      .collect(),
    Ok(Ok(list)) => {
      let msg = format!("batch returned {} transcripts for {} clips", list.len(), batch.len());
      (0..batch.len()).map(|_| Err(fail(500, msg.clone()))).collect()
    }
    Ok(Err(e)) => {
      let err = transcribe_error(e);
      if err.status == 400 {
        batch.iter().map(run_single_clip_ref).collect()
      } else {
        (0..batch.len())
          .map(|_| Err(Fail { status: err.status, message: err.message.clone() }))
          .collect()
      }
    }
    Err(_) => (0..batch.len()).map(|_| Err(fail(500, "wavo panicked"))).collect(),
  }
}

/// Runs a request's `task` for batch `id`, turning a panic into a 500 as the connection does.
fn call(task: impl FnOnce(usize) -> Res<Reply>, id: usize) -> Res<Reply> {
  catch_unwind(AssertUnwindSafe(|| task(id))).unwrap_or_else(|_| Err(fail(500, "wavo panicked")))
}

/// Whether `WAVO_BATCH_SHORT`'s value turns batching on: only `1`, `true` or `yes`, any case.
fn batch_short(value: Option<&str>) -> bool {
  let Some(value) = value else { return false };
  matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
}

/// Takes the oldest queued request and the ones after it of the same model and a similar length,
/// up to `SHORT_BATCH`; long audio runs alone.
fn take_batch(queue: &mut VecDeque<ShortJob>) -> Vec<ShortJob> {
  let Some(first) = queue.pop_front() else { return Vec::new() };
  let mut batch = vec![first];
  if batch[0].samples > SHORT_MAX {
    return batch;
  }
  let model = batch[0].model;
  let (mut min_samples, mut max_samples) = (batch[0].samples, batch[0].samples);
  let mut i = 0;
  while i < queue.len() && batch.len() < SHORT_BATCH {
    let job = &queue[i];
    let next_min = min_samples.min(job.samples);
    let next_max = max_samples.max(job.samples);
    let fits = job.model == model
      && job.key == batch[0].key
      && job.samples <= SHORT_MAX
      && next_max - next_min <= SHORT_SPREAD;
    if fits {
      min_samples = next_min;
      max_samples = next_max;
      batch.push(queue.remove(i).expect("i is in the queue"));
    } else {
      i += 1;
    }
  }
  batch
}

/// A model given on the command line, its file, its GGUF's `general.languages`, and its slot.
struct Given {
  info: &'static ModelInfo,
  path: PathBuf,
  langs: Vec<String>,
  slot: Slot<Loaded>,
}

struct Server {
  /// The models given on the command line; the first is the default.
  models: Vec<Given>,
  /// The other models requests asked for; locked while one loads.
  extra: Mutex<Extra<Loaded>>,
  /// The diarization model, `None` until a request needs it and while freed.
  speakers: Slot<wavo::Diarizer>,
  /// The voice activity detector, loaded at start with `--vad` or on demand for `vad=true`.
  detector: Slot<wavo::Vad>,
  /// The speaker-embedding model for `--cluster-speakers` (CPU only, zero GPU VRAM).
  clusterer: Slot<wavo::SpeakerEmbedder>,
  /// The translation model, loaded on demand for `POST /asr?task=translate`.
  translator: Slot<wavo::Translator>,
  /// Model name or `.gguf` path for `translator`.
  translate_model: String,
  /// `--vad`: default VAD setting for requests without a `vad` field.
  vad_default: bool,
  /// `--cluster-speakers`: merge returning speaker IDs across scenes on diarized requests.
  cluster_default: bool,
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
  /// Active transcription uploads/requests (capped so concurrent uploads cannot pile up huge
  /// staging buffers behind the single GPU and reset on client timeout).
  uploads: AtomicUsize,
  /// The short-clip batching of `WAVO_BATCH_SHORT`, always off unless asked for.
  batch: Arc<ShortBatcher>,
}

/// A successful response, and a note for the log.
struct Reply {
  content_type: &'static str,
  body: String,
  note: String,
}

/// What a rolling transcription was started with, to reject trailing form fields that would
/// change it.
struct Used {
  model_name: String,
  language: Option<String>,
  /// The raw `hotwords` field, `None` when it wasn't sent.
  hotwords: Option<String>,
  segment_ms: Option<u32>,
  clean: bool,
  diarize: bool,
}

/// A transcription computed while its upload streamed.
struct Rolled {
  model: Arc<Loaded>,
  transcript: wavo::Transcript,
  starts: Vec<usize>,
  total: usize,
  used: Used,
}

/// The model and options a rolling transcription starts with.
struct StreamStart {
  model: Arc<Loaded>,
  options: wavo::Options,
  used: Used,
}

pub fn serve(args: &[&str]) -> Result<()> {
  wavo::cli_user_initiated_qos();
  let (mut host, mut port, mut key, mut download) = ("127.0.0.1", 8000, None, Download::Ask);
  let (mut on, mut gpu, mut unload) = (Backend::Auto, None, None);
  let (mut given, mut hotwords, mut vad, mut cluster_speakers, mut clean) =
    (Vec::new(), Vec::new(), false, false, false);
  let mut translate_model = models::DEFAULT_TRANSLATOR.to_string();

  let mut args = args.iter().copied();
  while let Some(arg) = args.next() {
    match arg {
      crate::HOTWORDS => crate::hotwords(args.next().as_ref(), &mut hotwords)?,
      "--translate-model" => {
        translate_model =
          args.next().context("--translate-model takes a model name or .gguf path")?.to_string();
      }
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
      "--cluster-speakers" => cluster_speakers = true,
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
  if let Some((m, _)) = names.iter().find(|(m, _)| m.speaker_embedding()) {
    bail!(
      "{} is a speaker embedding model, used by --cluster-speakers: wavo serve --cluster-speakers",
      m.name
    );
  }
  if let Some((m, _)) = names.iter().find(|(m, _)| m.translation()) {
    bail!("{} is a text translation model: pass it with --translate-model {}", m.name, m.name);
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
    true => Some(Arc::new(load_diarizer(
      &crate::model_path(crate::DIARIZER, download, Backend::Gpu)?,
      on,
    )?)),
    false => None,
  };
  let detector = match vad {
    true => Some(Arc::new(crate::load_vad(
      &crate::model_path(crate::DETECTOR, download, Backend::Gpu)?,
      on,
    )?)),
    false => None,
  };
  let clusterer = match cluster_speakers {
    true => Some(Arc::new(crate::load_clusterer(&crate::model_path(
      crate::CLUSTERER,
      download,
      Backend::Cpu,
    )?)?)),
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
  if speakers.is_some() {
    names.push(crate::DIARIZER);
  }
  if detector.is_some() {
    names.push(crate::DETECTOR);
  }
  if clusterer.is_some() {
    names.push(crate::CLUSTERER);
  }
  eprintln!("{} on {device}\nlistening on http://{addr}", names.join(", "));

  let models = models.into_iter().zip(paths).map(|(m, path)| {
    let info = m.info;
    let langs = m.model.languages().to_vec();
    Given { info, path, langs, slot: Slot::new(info.name, Some(m)) }
  });
  let models = models.collect();
  let extra = Mutex::new(Extra { last: None, used: Vec::new() });
  let speakers = Slot::new(crate::DIARIZER, speakers);
  let detector = Slot::new(crate::DETECTOR, detector);
  let clusterer = Slot::new(crate::CLUSTERER, clusterer);
  let tr_name: &'static str = match hub::lookup(&translate_model) {
    Ok(m) => m.name,
    Err(_) => Box::leak(translate_model.clone().into_boxed_str()),
  };
  let translator = Slot::new(tr_name, None);
  let open = AtomicUsize::new(0);
  let uploads = AtomicUsize::new(0);
  // Opt-in and internal until the batched kernels land: an environment variable keeps it out of
  // `wavo --help`.
  let batching = batch_short(std::env::var("WAVO_BATCH_SHORT").ok().as_deref());
  let batch = Arc::new(ShortBatcher::new(batching));
  let server = Server {
    models,
    extra,
    speakers,
    detector,
    clusterer,
    translator,
    translate_model,
    vad_default: vad,
    cluster_default: cluster_speakers,
    backend: on,
    device,
    hotwords,
    clean,
    key,
    open,
    uploads,
    batch,
  };

  std::thread::scope(|s| {
    if let Some(after) = unload {
      let server = &server;
      s.spawn(move || {
        loop {
          std::thread::sleep(Duration::from_secs(1));
          for g in &server.models {
            g.slot.free_idle(after);
          }

          let mut extra = server.extra.lock().unwrap_or_else(PoisonError::into_inner);
          if let Some(name) = extra.last.as_ref().map(|e| e.item.info.name) {
            free_entry(&mut extra.last, name, after);
          }
          drop(extra);
          server.speakers.free_idle(after);
          server.detector.free_idle(after);
          server.clusterer.free_idle(after);
          server.translator.free_idle(after);
        }
      });
    }

    for stream in listener.incoming() {
      let Ok(stream) = stream else {
        std::thread::sleep(Duration::from_millis(100)); // out of file handles: let some close
        continue;
      };
      let (open, conn) = (server.open.fetch_add(1, Ordering::Relaxed), Conn(&server.open));
      if open >= 2 * MAX_CONNECTIONS {
        continue;
      }

      let server = &server;
      let thread = std::thread::Builder::new();
      if let Err(e) = thread.spawn_scoped(s, move || server.connection(stream, open, conn)) {
        eprintln!("starting a thread: {e}");
      }
    }
  });
  Ok(())
}

fn load(info: &'static ModelInfo, path: &Path, on: Backend) -> Result<Arc<Loaded>> {
  let (model, timed) = (crate::load(path, on)?, models::timed(path));
  Ok(Arc::new(Loaded { info, model, timed }))
}

/// The diarization model at `path`, on the GPU `on` names also when the speech models run on the
/// Neural Engine, as in `wavo run --diarize`.
fn load_diarizer(path: &Path, on: Backend) -> Result<wavo::Diarizer> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  wavo::Diarizer::load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

fn load_cached<T>(name: &str, load: impl FnOnce(&Path) -> Result<T>) -> Res<Arc<T>> {
  let not_found = || fail(404, format!("{name} is not downloaded; run: wavo pull {name}"));
  let path = Hub::new().find(name).ok_or_else(not_found)?;
  load(&path).map(Arc::new).map_err(|e| fail(500, format!("{e:#}")))
}

/// Frees the model in `slot` when no request holds it and none used it for `after`.
fn free_entry<T>(slot: &mut Option<Entry<T>>, name: &'static str, after: Duration) {
  let Some(entry) = slot.as_mut() else { return };
  if Arc::strong_count(&entry.item) > 1 {
    return entry.touch(); // a request uses it
  }

  let idle = entry.used.elapsed();
  if idle >= after {
    eprintln!("freed {name}: no requests for {} s", idle.as_secs());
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
struct Conn<'a>(&'a AtomicUsize);

impl Drop for Conn<'_> {
  fn drop(&mut self) {
    self.0.fetch_sub(1, Ordering::Relaxed);
  }
}

/// Atomically takes one slot below `limit`, releasing it when the returned guard drops.
fn try_acquire_slot(counter: &AtomicUsize, limit: usize) -> Option<Conn<'_>> {
  counter.try_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < limit).then_some(n + 1)).ok()?;
  Some(Conn(counter))
}

/// Appends `samples` to `buf`, growing geometrically up to `limit` (when set) so a rolling
/// staging buffer does not double to 2× `limit` right before handing off to `Stream`.
fn extend_capped(buf: &mut Vec<f32>, samples: &[f32], limit: Option<usize>) {
  if let Some(limit) = limit {
    let need = buf.len().saturating_add(samples.len());
    if need > buf.capacity() {
      let grow = buf.capacity().max(65_536).saturating_mul(2).min(limit).max(need);
      buf.reserve_exact(grow - buf.len());
    }
  }
  buf.extend_from_slice(samples);
}

impl Server {
  /// Serves one request, with `open` others open (503 from `MAX_CONNECTIONS` on), and logs it:
  /// method, path, status, time and a note or the error. Then drains what the client still sends
  /// for a while, so that closing the socket doesn't reset the connection before the client
  /// reads the response.
  fn connection(&self, stream: TcpStream, open: usize, _conn: Conn) {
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

  fn route(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    if head.path != "/health" && !authorized(self.key.as_deref(), head.header("authorization")) {
      return Err(fail(401, "a missing or wrong API key: send Authorization: Bearer KEY"));
    }

    match (head.method.as_str(), head.path.as_str()) {
      ("GET", "/health") => Ok(self.health()),
      ("GET", "/status") => Ok(status()),
      ("GET", "/models") => Ok(self.models()),
      ("GET", "/v1/models") => Ok(self.list()),
      ("POST", "/v1/audio/transcriptions") => self.transcribe(head, r, w),
      ("POST", "/asr") => self.asr(head, r, w),
      ("POST", "/detect-language") => self.detect(head, r, w),
      ("POST", "/translate") => self.translate_http(head, r, w),
      (method, path) => Err(fail(404, format!("no such endpoint: {method} {path}"))),
    }
  }

  /// The GPU, the loaded models (not one still loading), any warning about the GPU, and the
  /// inference concurrency limit.
  fn health(&self) -> Reply {
    let device = &self.device;
    let given = self.models.iter().filter_map(|g| g.slot.loaded_name());
    let extra = self.extra.try_lock().map(|x| x.used.iter().filter_map(Weak::upgrade).collect());
    let extra: Vec<_> = extra.unwrap_or_default();
    let extra_names = extra.iter().map(|m| m.info.name);
    let speakers = self.speakers.loaded_name();
    let detector = self.detector.loaded_name();
    let clusterer = self.clusterer.loaded_name();
    let translator = self.translator.loaded_name();
    let names: Vec<&str> = given
      .chain(extra_names)
      .chain(speakers)
      .chain(detector)
      .chain(clusterer)
      .chain(translator)
      .collect();
    let warning = device.warning();
    health(&device.to_string(), &names, warning.as_deref())
  }

  /// Whether `m` runs on the backend served.
  fn fits(&self, m: &ModelInfo) -> bool {
    self.backend != Backend::NeuralEngine || m.neural_engine()
  }

  /// The downloaded speech-to-text models, the ones given on the command line first (using each
  /// CLI-given model's pinned `ModelInfo` when it shares a name with a newer cache revision).
  fn downloaded(&self) -> Vec<&'static ModelInfo> {
    let found = Hub::new().downloaded().into_iter().map(|(m, _)| m);
    let mut found: Vec<_> = found
      .filter(|m| !m.diarization() && !m.vad() && !m.translation())
      .map(|m| self.models.iter().find(|x| x.info.name == m.name).map_or(m, |x| x.info))
      .collect();
    let given = |m: &ModelInfo| self.models.iter().position(|x| x.info.name == m.name);
    found.sort_by_key(|m| given(m).unwrap_or(usize::MAX));
    found
  }

  /// The downloaded models in OpenAI's list format, the ones given on the command line first.
  fn list(&self) -> Reply {
    Reply { content_type: JSON, body: openai_models_json(&self.downloaded()), note: String::new() }
  }

  /// The downloaded models with wavo's static capability metadata, the ones given on the command
  /// line first, and the translation pipeline's model when it is available. Loads no models.
  fn models(&self) -> Reply {
    let default = self.models.first().map(|m| m.info.name);
    let available = Hub::new().resolve(&self.translate_model).is_ok();
    let translate = available.then_some(translate_name(self.translator.name));
    Reply {
      content_type: JSON,
      body: wavo_models_json(&self.downloaded(), default, translate),
      note: String::new(),
    }
  }

  /// Admits one active transcription upload/request (1 running + 1 uploading/prefetching by
  /// default, or a full short batch + 1 when `WAVO_BATCH_SHORT` is enabled).
  fn acquire_upload(&self) -> Res<Conn<'_>> {
    let limit = if self.batch.enabled { SHORT_BATCH + 1 } else { MAX_CONCURRENCY + 1 };
    try_acquire_slot(&self.uploads, limit)
      .ok_or_else(|| fail(503, format!("busy with {limit} transcriptions; retry later")))
  }

  /// `POST /v1/audio/transcriptions` with OpenAI's form: `file`, `model`, `language`,
  /// `response_format`, and wavo's `hotwords`, which replace `--hotwords`, `clean`, `vad`,
  /// `diarize`, `window_ms` (or `segment` in seconds; `0` runs one pass), and optional `channel`
  /// (`mix|center|auto-center`, via query param or form field). The rest is ignored,
  /// `prompt` too: free text for Whisper, split into terms it would boost arbitrary words.
  fn transcribe(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    let _upload = self.acquire_upload()?;
    let query_channel = http::query(&head.query, "channel").filter(|v| !v.is_empty());
    let channel = parse_channel(query_channel)?;
    let mut fields = Vec::new();

    // What streaming the file decided while the upload arrived.
    let mut buffered: Option<Vec<f32>> = None;
    let mut rolled: Option<Rolled> = None;
    let mut failure: Option<Fail> = None;

    let found = http::multipart_stream_with(
      r,
      w,
      head,
      MAX_BODY,
      "file",
      &mut fields,
      |filename, reader, seen| {
        let ext = extension(filename);
        if channel != audio::ChannelMode::Mix {
          // Channel selection needs the whole interleaved track.
          let mut pcm = Vec::new();
          stream_audio(reader, ext, false, channel, &mut pcm)?;
          buffered = Some(pcm);
          return Ok(());
        }

        let cap = self.buffer_cap(seen)?;
        let mut pending: Vec<f32> = Vec::new();
        let mut rolling_model: Option<Arc<Loaded>> = None;
        let mut rolling: Option<wavo::Stream> = None;
        let mut used: Option<Used> = None;
        let mut give_up = cap.is_none();

        stream_audio_into(reader, ext, false, channel, &mut |samples| {
          if let Some(st) = rolling.as_mut() {
            if let Err(e) = st.push(&rolling_model.as_ref().unwrap().model, samples) {
              failure = Some(transcribe_error(e));
              return ControlFlow::Break(());
            }
            return ControlFlow::Continue(());
          }
          let Some(limit) = cap else {
            pending.extend_from_slice(samples);
            return ControlFlow::Continue(());
          };
          if give_up || pending.len().saturating_add(samples.len()) <= limit {
            extend_capped(&mut pending, samples, (!give_up).then_some(limit));
            return ControlFlow::Continue(());
          }

          // Past two windows: hand `pending` off before appending `samples` so the staging
          // buffer stays within `limit` instead of doubling to 2x `limit`.
          match self.stream_start(seen) {
            Ok(Some(start)) => {
              rolling_model = Some(start.model);
              let model = &rolling_model.as_ref().unwrap().model;
              let mut stream = match model._stream(&start.options) {
                Ok(stream) => stream,
                Err(e) => {
                  failure = Some(transcribe_error(e));
                  return ControlFlow::Break(());
                }
              };
              if let Err(e) = stream.push_owned(model, std::mem::take(&mut pending)) {
                failure = Some(transcribe_error(e));
                return ControlFlow::Break(());
              }
              if let Err(e) = stream.push(model, samples) {
                failure = Some(transcribe_error(e));
                return ControlFlow::Break(());
              }
              rolling = Some(stream);
              used = Some(start.used);
            }
            Ok(None) => {
              give_up = true;
              pending.extend_from_slice(samples);
            }
            Err(e) => {
              failure = Some(e);
              return ControlFlow::Break(());
            }
          }
          ControlFlow::Continue(())
        })?;

        if failure.is_some() {
          return Ok(());
        }
        match rolling.take() {
          Some(stream) => {
            let model = rolling_model.take().expect("a started stream has its model");
            let total = stream.total_samples();
            match stream.finish(&model.model) {
              Ok((transcript, starts)) => {
                rolled = Some(Rolled {
                  model,
                  transcript,
                  starts,
                  total,
                  used: used.expect("a started stream has its settings"),
                });
              }
              Err(e) => failure = Some(transcribe_error(e)),
            }
          }
          None => buffered = Some(pending),
        }
        Ok(())
      },
    )?;
    if found.is_none() {
      return Err(fail(400, "send the audio in the form field file"));
    }
    if let Some(e) = failure {
      return Err(e);
    }

    let field = |name| form_field(&fields, name);
    let form_channel = field("channel")?;
    if channel != parse_channel(query_channel.or(form_channel.as_deref()))? {
      let e = "channel must be in the query when the audio is streamed";
      return Err(fail(400, e));
    }
    if field("stream")?.is_some_and(|s| s == "true") {
      return Err(fail(400, "stream=true is not supported: the response holds the whole text"));
    }

    let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
    if !FORMATS.contains(&format.as_str()) {
      let formats = FORMATS.join(", ");
      return Err(fail(400, format!("response_format {format:?} is not one of {formats}")));
    }
    let diarize_flag = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false);
    let diarize = diarize_flag || format == "diarized_json";

    // The audio streamed through: only the fields after the file still wait to be applied.
    if let Some(rolled) = rolled {
      let speakers = rolled.model.model.has_speakers();
      let takes_language = rolled.model.model.takes_language();
      let langs = rolled.model.model.languages();
      self.check_streamed(
        &rolled.used,
        rolled.model.info,
        speakers,
        takes_language,
        langs,
        &fields,
        diarize,
      )?;
      let mut options = wavo::Options::default();
      options.language = field("language")?.filter(|l| !l.is_empty());
      return Ok(reply_transcript(
        &rolled.model,
        &rolled.transcript,
        &rolled.starts,
        (rolled.total / 16) as u32,
        &format,
        diarize,
        None,
        &options,
      ));
    }

    let pcm = buffered.unwrap_or_default();
    let mut options = wavo::Options::default();
    options.language = field("language")?.filter(|l| !l.is_empty());
    options.hotwords = match form_text(&fields, HOTWORDS_FIELD, MAX_HOTWORDS)? {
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

    let name = field("model")?.unwrap_or_default();
    let model = self.select(&name, options.language.as_deref(), diarize)?;
    let speakers =
      if diarize && !model.model.has_speakers() { Some(self.speakers()?) } else { None };
    // Holding `Arc<Vad>` inside `options.vad` keeps it alive against `--unload-after` eviction.
    options.vad = self.vad(use_vad)?;
    let turns = match speakers {
      Some(s) => Some(s.diarize(&pcm).map_err(|e| fail(500, format!("diarizing: {e}")))?),
      None => None,
    };
    let clusterer = if diarize && self.cluster_default { Some(self.clusterer()?) } else { None };
    self.run_short(model, pcm, options, segment_ms, &format, diarize, turns, clusterer)
  }

  #[allow(clippy::too_many_arguments)]
  fn run_short(
    &self,
    model: Arc<Loaded>,
    pcm: Vec<f32>,
    options: wavo::Options,
    segment_ms: Option<u32>,
    format: &str,
    diarize: bool,
    turns: Option<Vec<wavo::Turn>>,
    clusterer: Option<Arc<wavo::SpeakerEmbedder>>,
  ) -> Res<Reply> {
    let samples = pcm.len();
    let single_window =
      segment_ms.is_none_or(|ms| ms == 0 || (ms as usize).saturating_mul(16) >= samples);
    if self.batch.enabled
      && samples <= SHORT_MAX
      && model.model._supports_batch()
      && options.vad.is_none()
      && turns.is_none()
      && clusterer.is_none()
      && single_window
    {
      return self.batch.run_clip(ClipJob {
        model,
        pcm,
        options,
        format: format.to_string(),
        diarize,
      });
    }
    let format = format.to_string();
    self.batch.run(model.info, samples, move |_| {
      reply(
        &model,
        &pcm,
        &options,
        segment_ms,
        &format,
        diarize,
        turns.as_deref(),
        clusterer.as_deref(),
      )
    })
  }

  /// `POST /asr` of whisper-asr-webservice, as Bazarr calls it: the form field `audio_file`, and
  /// in the query `task` (`transcribe` or `translate`), `language` (ASR source hint), `to`
  /// (translation target, default `en`), `output` (txt, srt, vtt, json, verbose_json or
  /// diarized_json), `encode` (`false` for raw 16 kHz mono 16-bit PCM), and optional `channel`,
  /// `model`, `hotwords`, `clean`, `vad`, `diarize`, `glossary`, `window_ms`, `segment`.
  fn asr(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    let _upload = self.acquire_upload()?;
    let raw_query = |key| http::query(&head.query, key).map(unescape_query);
    let query = |key| raw_query(key).filter(|v| !v.is_empty());
    let task = query("task").unwrap_or_else(|| "transcribe".to_string());
    if !matches!(task.as_str(), "transcribe" | "translate") {
      return Err(fail(400, format!("task {task:?} is not transcribe or translate")));
    }
    let translate_to = (task == "translate").then(|| query("to").unwrap_or_else(|| "en".into()));
    let mut glossary = Vec::new();
    if let Some(raw) = query("glossary") {
      translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
    }

    let output = query("output").unwrap_or_else(|| "txt".to_string());
    let Some(&(_, format)) = ASR_FORMATS.iter().find(|f| f.0 == output) else {
      return Err(fail(
        400,
        format!("output {output:?} is not one of txt, srt, vtt, json, verbose_json, diarized_json"),
      ));
    };
    let channel = channel_mode(head)?;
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
    let model = self.select(&model_name, query("language").as_deref(), diarize)?;
    // Fail before reading the upload when the translation model isn't there.
    if translate_to.is_some() {
      let name = &self.translate_model;
      let missing = format!("{name} is not downloaded; run: wavo pull {name}");
      Hub::new().resolve(name).map_err(|_| fail(404, missing))?;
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
    let raw = query("encode").as_deref() == Some("false");
    let mut fields = Vec::new();

    // Everything here is known before the body: stream the pieces as they arrive, keeping only a
    // rolling window of audio.
    let streamable = channel == audio::ChannelMode::Mix
      && !use_vad
      && (!diarize || (model.model.has_speakers() && !self.cluster_default))
      && !matches!(segment_ms, Some(0 | u32::MAX));
    if streamable {
      let stream_opts = stream_options(&model, &options, segment_ms);
      let t_asr = Instant::now();
      let mut stream = model.model._stream(&stream_opts).map_err(transcribe_error)?;
      let mut failure = None;
      stream_form_audio_into(r, w, head, "audio_file", raw, channel, &mut fields, |samples| {
        match stream.push(&model.model, samples) {
          Ok(()) => ControlFlow::Continue(()),
          Err(e) => {
            failure = Some(e);
            ControlFlow::Break(())
          }
        }
      })?;
      if let Some(e) = failure {
        return Err(transcribe_error(e));
      }
      let ms = (stream.total_samples() / 16) as u32;
      let (t, starts) = stream.finish(&model.model).map_err(transcribe_error)?;
      let asr_ms = t_asr.elapsed().as_millis();
      return match translate_to.as_deref() {
        Some(target) => reply_translate_transcript(
          &model,
          t,
          &starts,
          ms,
          format,
          diarize,
          None,
          &options,
          || self.translator(),
          target,
          &glossary,
          asr_ms,
        ),
        None => Ok(reply_transcript(&model, &t, &starts, ms, format, diarize, None, &options)),
      };
    }

    let pcm = stream_form_audio(r, w, head, "audio_file", raw, channel, &mut fields)?;
    options.vad = self.vad(use_vad)?;
    let turns = match speakers {
      Some(s) => Some(s.diarize(&pcm).map_err(|e| fail(500, format!("diarizing: {e}")))?),
      None => None,
    };
    let clusterer = if diarize && self.cluster_default { Some(self.clusterer()?) } else { None };
    match translate_to.as_deref() {
      Some(target) => reply_translate(
        &model,
        pcm,
        &options,
        segment_ms,
        format,
        diarize,
        turns.as_deref(),
        clusterer.as_deref(),
        || self.translator(),
        target,
        &glossary,
      ),
      None => self.run_short(model, pcm, options, segment_ms, format, diarize, turns, clusterer),
    }
  }

  /// `POST /translate`: translate plain text, JSON cue arrays, or raw SRT/VTT subtitle files with
  /// the server's lazy `--translate-model`. JSON mode is selected by `application/json` or a body
  /// starting with `{` when no subtitle/text format is requested; subtitle/plain-text mode is
  /// selected by `?format=` or a text/subtitle content type. Bad requests fail before loading the
  /// translator.
  fn translate_http(&self, head: &Head, r: &mut impl BufRead, w: &mut impl Write) -> Res<Reply> {
    let body = http::body(r, w, head, MAX_BODY)?;
    let content_type = head.header("content-type").unwrap_or_default();
    let format = http::query(&head.query, "format").map(unescape_query).filter(|v| !v.is_empty());
    let mode = translate_mode(content_type, format.as_deref(), &body);
    match mode {
      TranslateHttpMode::Json => self.translate_json(head, &body),
      TranslateHttpMode::Text => self.translate_plain(head, &body, "txt"),
      TranslateHttpMode::Srt => self.translate_plain(head, &body, "srt"),
      TranslateHttpMode::Vtt => self.translate_plain(head, &body, "vtt"),
    }
  }

  fn translate_json(&self, head: &Head, body: &[u8]) -> Res<Reply> {
    let req = parse_translate_json(body, &head.query)?;
    let translator = self.translator()?;
    let to = req.to.clone();
    match req.payload {
      TranslatePayload::Text(text) => {
        let mut opts = wavo::TranslateOptions::new(&to).glossary(req.glossary);
        if let Some(source) = req.source.as_deref() {
          opts = opts.source(source);
        }
        if let Some(context) = req.context.as_deref() {
          opts = opts.context(context);
        }
        let t = Instant::now();
        let translated = translator
          .translate_with(&text, &opts)
          .map_err(|e| fail(500, format!("translating: {e}")))?;
        let body = serde_json::json!({"language": to, "text": translated}).to_string() + "\n";
        let note = format!("{to}, 1 text: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type: JSON, body, note })
      }
      TranslatePayload::Texts(texts) => {
        let mut opts = wavo::TranslateOptions::new(&to).glossary(req.glossary);
        if let Some(source) = req.source.as_deref() {
          opts = opts.source(source);
        }
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let t = Instant::now();
        let translated = translator
          .translate_batch_with(&refs, &opts)
          .map_err(|e| fail(500, format!("translating: {e}")))?;
        let body = serde_json::json!({"language": to, "texts": translated}).to_string() + "\n";
        let note = format!("{to}, {} texts: {} ms", texts.len(), t.elapsed().as_millis());
        Ok(Reply { content_type: JSON, body, note })
      }
      TranslatePayload::Cues(cues) => {
        let mut tr = wavo::Transcript::default();
        tr.utterances = cues
          .iter()
          .map(|c| {
            let mut u = wavo::Utterance::default();
            u.start_ms = c.start_ms;
            u.end_ms = c.end_ms;
            u.speaker = c.speaker;
            u.text = c.text.clone();
            u
          })
          .collect();
        let cue_count = tr.utterances.len();
        let t = Instant::now();
        let out =
          translate::transcript(&tr, &[], &translator, &to, req.source.as_deref(), &req.glossary)
            .map_err(|e| fail(500, format!("translating: {e:#}")))?;
        let cues_json: Vec<serde_json::Value> = out
          .utterances
          .iter()
          .map(|u| {
            serde_json::json!({
              "start_ms": u.start_ms,
              "end_ms": u.end_ms,
              "speaker": u.speaker,
              "text": u.text,
            })
          })
          .collect();
        let body = serde_json::json!({"language": to, "text": out.text, "cues": cues_json})
          .to_string()
          + "\n";
        let note = format!("{to}, {cue_count} cues: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type: JSON, body, note })
      }
    }
  }

  fn translate_plain(&self, head: &Head, body: &[u8], format: &str) -> Res<Reply> {
    let to = query_value(&head.query, "to").filter(|v| !v.is_empty());
    let Some(to) = to else {
      return Err(fail(400, "POST /translate needs ?to=<language>"));
    };
    let source = query_value(&head.query, "source").filter(|v| !v.is_empty());
    let mut glossary = Vec::new();
    if let Some(raw) = query_value(&head.query, "glossary").filter(|v| !v.is_empty()) {
      translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
    }
    let body_str = String::from_utf8_lossy(body).into_owned();
    let translator = self.translator()?;

    match format {
      "srt" | "vtt" => {
        let cues = crate::eval_cli::parse_srt_timings(&body_str);
        let mut tr = wavo::Transcript::default();
        tr.utterances = cues
          .into_iter()
          .map(|(start_ms, end_ms, text)| {
            let mut u = wavo::Utterance::default();
            u.start_ms = start_ms;
            u.end_ms = end_ms;
            u.speaker = None;
            u.text = text;
            u
          })
          .collect();
        let cue_count = tr.utterances.len();
        let t = Instant::now();
        let out = translate::transcript(&tr, &[], &translator, &to, source.as_deref(), &glossary)
          .map_err(|e| fail(500, format!("translating: {e:#}")))?;
        let (content_type, body) = if format == "vtt" {
          ("text/vtt; charset=utf-8", subtitles::vtt(&out.cues))
        } else {
          (TEXT, subtitles::srt(&out.cues))
        };
        let note = format!("{to}, {cue_count} cues: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type, body, note })
      }
      _ => {
        let mut opts = wavo::TranslateOptions::new(&to).glossary(glossary);
        if let Some(source) = source.as_deref() {
          opts = opts.source(source);
        }
        let t = Instant::now();
        let translated = translator
          .translate_with(&body_str, &opts)
          .map_err(|e| fail(500, format!("translating: {e}")))?;
        let note = format!("{to}, 1 text: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type: TEXT, body: translated, note })
      }
    }
  }

  /// `POST /detect-language` of whisper-asr-webservice, as Bazarr calls it: the form field
  /// `audio_file`, and `encode=false` in the query for raw 16 kHz mono 16-bit PCM. The first
  /// model answers: multilingual Whisper from up to 5 windows spread over the audio, a model of
  /// one language with it. Parakeet v3 and ultra, which don't say their language, answer with the
  /// language of their text on up to 5 pieces spread over the audio, `und` when that text has no
  /// letters: on their languages it beats whisper-tiny's and whisper-base's detection at every
  /// length. Whisper, as in whisper-asr-webservice, names a language even for silence.
  fn detect(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    let raw = http::query(&head.query, "encode") == Some("false");
    let by = self.given(0)?;
    let failed = |e: wavo::Error| fail(500, format!("detecting the language: {e}"));
    let mut fields = Vec::new();

    // A model of one language names it without the audio: read and drop the form.
    if by.model.languages().len() == 1 {
      let file = |_: Option<&str>, _: &mut http::FileReader<'_, '_, _>| -> Res<()> { Ok(()) };
      let audio = http::multipart_stream(r, w, head, MAX_BODY, "audio_file", &mut fields, file)?;
      if audio.is_none() {
        return Err(fail(400, "send the audio in the form field audio_file"));
      }
      let ranked = by.model.detect_language(&[]).map_err(failed)?;
      let top = ranked.first().map(|t| (t.code.as_str(), t.probability as f64));
      return Ok(detected(&by, top));
    }

    if by.info.family == "Whisper" {
      let pcm =
        stream_form_audio(r, w, head, "audio_file", raw, audio::ChannelMode::Mix, &mut fields)?;
      let ranked = by.model.detect_language(&pcm).map_err(failed)?;
      let top = ranked.first().map(|t| (t.code.as_str(), t.probability as f64));
      return Ok(detected(&by, top));
    }

    // A model that doesn't name its language: probe the text of 15 s windows, up to 5, stopping
    // once it is sure. Only the window being probed is kept; once done, `multipart_stream` drains
    // the rest of the upload without decoding it.
    let mut detector = Detector::new(&by);
    let audio = http::multipart_stream(
      r,
      w,
      head,
      MAX_BODY,
      "audio_file",
      &mut fields,
      |filename, reader| {
        stream_audio_into(reader, extension(filename), raw, audio::ChannelMode::Mix, &mut |s| {
          detector.push(s)
        })
      },
    )?;
    if audio.is_none() {
      return Err(fail(400, "send the audio in the form field audio_file"));
    }
    detector.finish()
  }

  /// Picks and validates the model for `name`, optional `language`, and `diarize`.
  ///
  /// An explicit known wavo model (`wanted(name)`) is used directly (404 if not downloaded) and
  /// checked against its GGUF `languages()`. Otherwise (`""`, `"auto"`, or an OpenAI alias such as
  /// `"whisper-1"`): without `language`, uses the first CLI-given model; with `language` and
  /// `name == "auto"`, picks the lowest-WER downloaded model for it; with `language` and any other
  /// default/alias, prefers the first CLI-given model that lists it, then falls back to the
  /// lowest-WER downloaded model (or a CLI-given fine-tune whose GGUF carries `language`).
  fn select(&self, name: &str, language: Option<&str>, diarize: bool) -> Res<Arc<Loaded>> {
    if let Some(m) = wanted(name) {
      let info =
        self.models.iter().find(|x| x.info == m || x.info.name == name).map_or(m, |x| x.info);
      check_diarize(info, diarize)?;
      let model = self.pick_info(info, name)?;
      check_language(model.info.name, model.model.languages(), language)?;
      return Ok(model);
    }

    let Some(code) = language else {
      check_diarize(self.models[0].info, diarize)?;
      return self.given(0);
    };

    let given: Vec<&'static ModelInfo> = self.models.iter().map(|x| x.info).collect();
    let downloaded: Vec<&'static ModelInfo> =
      self.downloaded().into_iter().filter(|m| self.fits(m)).collect();
    let prefer_given = name != "auto";
    if let Some(m) = choose_by_language(&given, &downloaded, code, diarize, prefer_given) {
      let model = self.pick_info(m, m.name)?;
      check_language(model.info.name, model.model.languages(), Some(code))?;
      return Ok(model);
    }

    // Fine-tunes such as whisper-turbo-he list only their target language in `ModelInfo::langs`,
    // while their GGUF carries all base-model languages (cached at startup in `Given`).
    if let Some(i) = self
      .models
      .iter()
      .position(|g| (!diarize || supports_diarize(g.info)) && g.langs.iter().any(|l| l == code))
    {
      return self.given(i);
    }

    if diarize {
      if let Some(m) = choose_by_language(&given, &downloaded, code, false, prefer_given) {
        check_diarize(m, true)?;
      }
      if let Some(g) = self.models.iter().find(|g| g.langs.iter().any(|l| l == code)) {
        check_diarize(g.info, true)?;
      }
    }

    let catalog: Vec<&'static ModelInfo> = hub::MODELS.iter().filter(|m| self.fits(m)).collect();
    match choose_by_language(&[], &catalog, code, diarize, false) {
      Some(m) => {
        Err(fail(404, format!("no downloaded model transcribes {code}; run: wavo pull {}", m.name)))
      }
      None => Err(fail(400, format!("no model transcribes {code:?}"))),
    }
  }

  /// Picks the [`ModelInfo`] for `(name, language, diarize)` without loading a model when the
  /// request names an alias or `auto`, returning `Ok(None)` if the request routes to a model
  /// outside the loaded set (so `select` handles the 404/400).
  fn choose_model_info(
    &self,
    name: &str,
    language: Option<&str>,
    diarize: bool,
  ) -> Option<&'static ModelInfo> {
    if let Some(m) = wanted(name) {
      return Some(
        self.models.iter().find(|x| x.info == m || x.info.name == name).map_or(m, |x| x.info),
      );
    }
    let Some(code) = language else {
      return Some(self.models[0].info);
    };
    let given: Vec<&'static ModelInfo> = self.models.iter().map(|x| x.info).collect();
    let downloaded: Vec<&'static ModelInfo> =
      self.downloaded().into_iter().filter(|m| self.fits(m)).collect();
    let prefer_given = name != "auto";
    if let Some(m) = choose_by_language(&given, &downloaded, code, diarize, prefer_given) {
      return Some(m);
    }
    self
      .models
      .iter()
      .find(|g| (!diarize || supports_diarize(g.info)) && g.langs.iter().any(|l| l == code))
      .map(|g| g.info)
  }

  /// How much audio the file callback buffers before it starts transcribing as it streams: two
  /// windows of the requested model (without loading model 0 when another model is named), or
  /// `None` when the request asks for one pass.
  fn buffer_cap(&self, seen: &[(String, Vec<u8>)]) -> Res<Option<usize>> {
    let field = |name| form_field(seen, name);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    let window = match segment_ms {
      Some(0 | u32::MAX) => return Ok(None),
      Some(ms) => ms,
      None => {
        let name = field("model")?.unwrap_or_default();
        let lang = field("language")?.filter(|l| !l.is_empty());
        let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
        let diarize = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false)
          || format == "diarized_json";
        match self.choose_model_info(&name, lang.as_deref(), diarize) {
          Some(info) => self
            .pick_info(info, if name.is_empty() { info.name } else { &name })?
            .model
            .max_audio_ms()
            .unwrap_or(60_000),
          None => 60_000,
        }
      }
    };
    Ok(Some(2 * (window as usize).saturating_mul(16)))
  }

  /// Rejects trailing form fields whose effective options (using the same precedence as the
  /// buffered path) differ from what the started stream already used.
  #[allow(clippy::too_many_arguments)]
  fn check_streamed(
    &self,
    used: &Used,
    model: &ModelInfo,
    speakers: bool,
    takes_language: bool,
    languages: &[String],
    fields: &[(String, Vec<u8>)],
    diarize: bool,
  ) -> Res<()> {
    let field = |name| form_field(fields, name);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    let use_vad = parse_bool("vad", field("vad")?.as_deref())?.unwrap_or(self.vad_default);
    let clean = parse_bool("clean", field("clean")?.as_deref())?.unwrap_or(self.clean);
    let language = field("language")?.filter(|l| !l.is_empty());
    let hotwords = form_text(fields, HOTWORDS_FIELD, MAX_HOTWORDS)?;
    let name = field("model")?.unwrap_or_default();
    let routed = if name == used.model_name && language == used.language && diarize == used.diarize
    {
      Some(model)
    } else {
      self.choose_model_info(&name, language.as_deref(), diarize)
    };
    check_streamed_effective(
      used,
      model,
      speakers,
      takes_language,
      languages,
      use_vad,
      segment_ms,
      clean,
      language.as_deref(),
      hotwords.as_deref(),
      routed,
      &name,
      diarize,
    )
  }

  /// The model and options to transcribe the file as it streams with, from the fields sent
  /// before it; `None` when this request needs the whole audio (a VAD, another channel, or
  /// diarization by a model without native speakers).
  fn stream_start(&self, seen: &[(String, Vec<u8>)]) -> Res<Option<StreamStart>> {
    let field = |name| form_field(seen, name);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    if matches!(segment_ms, Some(0 | u32::MAX)) {
      return Ok(None);
    }
    let use_vad = parse_bool("vad", field("vad")?.as_deref())?.unwrap_or(self.vad_default);
    if use_vad {
      return Ok(None);
    }
    if parse_channel(field("channel")?.as_deref())? != audio::ChannelMode::Mix {
      return Ok(None);
    }

    let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
    let diarize = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false)
      || format == "diarized_json";
    if diarize && self.cluster_default {
      return Ok(None);
    }

    let mut options = wavo::Options::default();
    options.language = field("language")?.filter(|l| !l.is_empty());
    let hotwords = form_text(seen, HOTWORDS_FIELD, MAX_HOTWORDS)?;
    options.hotwords = match &hotwords {
      Some(terms) => {
        let mut list = Vec::new();
        crate::add_terms(&mut list, &terms.replace(',', "\n"));
        list
      }
      None => self.hotwords.clone(),
    };
    options.clean = parse_bool("clean", field("clean")?.as_deref())?.unwrap_or(self.clean);
    options.window_ms = segment_ms;

    let name = field("model")?.unwrap_or_default();
    let model = self.select(&name, options.language.as_deref(), diarize)?;
    if diarize && !model.model.has_speakers() {
      return Ok(None);
    }

    let used = Used {
      model_name: name,
      language: options.language.clone(),
      hotwords,
      segment_ms,
      clean: options.clean,
      diarize,
    };
    let options = stream_options(&model, &options, segment_ms);
    Ok(Some(StreamStart { model, options, used }))
  }

  /// Loads `m`, using a CLI-given slot when present, else the on-demand cache. 404 when not
  /// downloaded.
  fn pick_info(&self, m: &'static ModelInfo, name: &str) -> Res<Arc<Loaded>> {
    // The model itself, a custom one at its commit as a link may name another revision of its
    // file, or the one listed under that id.
    if let Some(i) = self.models.iter().position(|x| x.info == m || x.info.name == name) {
      return self.given(i);
    }

    let mut extra = self.extra.lock().unwrap_or_else(PoisonError::into_inner);
    extra.get(|x| x.info == m, || self.fetch(m, name))
  }

  /// The `i`th model given on the command line, loaded again from its file when it was freed.
  fn given(&self, i: usize) -> Res<Arc<Loaded>> {
    let g = &self.models[i];
    g.slot.get_or_load(|| {
      let name = g.info.name;
      if !g.path.is_file() {
        return Err(fail(404, format!("{name} is not downloaded; run: wavo pull {name}")));
      }
      load(g.info, &g.path, self.backend).map_err(|e| fail(500, format!("{e:#}")))
    })
  }

  /// The diarization model, loaded again from the cache when it isn't; 404 when it is not
  /// downloaded.
  fn speakers(&self) -> Res<Arc<wavo::Diarizer>> {
    self.speakers.get_or_load(|| load_cached(crate::DIARIZER, |p| load_diarizer(p, self.backend)))
  }

  /// When `enabled`, loads the voice activity detector from the cache on demand; 404 when it is
  /// not downloaded.
  fn vad(&self, enabled: bool) -> Res<Option<Arc<wavo::Vad>>> {
    if !enabled {
      return Ok(None);
    }
    self
      .detector
      .get_or_load(|| load_cached(crate::DETECTOR, |p| crate::load_vad(p, self.backend)))
      .map(Some)
  }

  /// The speaker-embedding model, loaded from the cache when freed; 404 when not downloaded.
  fn clusterer(&self) -> Res<Arc<wavo::SpeakerEmbedder>> {
    self.clusterer.get_or_load(|| load_cached(crate::CLUSTERER, crate::load_clusterer))
  }

  /// Loads the translation model on demand; 404 when it is not downloaded.
  fn translator(&self) -> Res<Arc<wavo::Translator>> {
    let name = &self.translate_model;
    self.translator.get_or_load(|| {
      let path = match Hub::new().resolve(name) {
        Ok(p) => p,
        Err(_) => {
          return Err(fail(404, format!("{name} is not downloaded; run: wavo pull {name}")));
        }
      };
      crate::load_translator(&path, self.backend)
        .map(Arc::new)
        .map_err(|e| fail(500, format!("{e:#}")))
    })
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
  last: Option<Entry<T>>,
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
    self.last = Some(Entry::new(loaded.clone()));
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
  (!m.diarization() && !m.vad() && !m.translation()).then_some(m)
}

/// Whether a request's `model` name is no different from the model `used` a stream already
/// started with: an explicit model of the same name, or a default/alias whose routing is decided
/// by the language the stream also checks.
fn same_model(used: &ModelInfo, name: &str) -> bool {
  wanted(name).is_none_or(|m| m == used)
}

/// Compares the effective options parsed from all form fields (pre- and post-`file`) against
/// what a started stream already used, returning 400 when any effective choice changed.
#[allow(clippy::too_many_arguments)]
fn check_streamed_effective(
  used: &Used,
  model: &ModelInfo,
  speakers: bool,
  takes_language: bool,
  languages: &[String],
  use_vad: bool,
  segment_ms: Option<u32>,
  clean: bool,
  language: Option<&str>,
  hotwords: Option<&str>,
  routed: Option<&ModelInfo>,
  model_name: &str,
  diarize: bool,
) -> Res<()> {
  let change = |what: &str| {
    fail(
      400,
      format!(
        "{what} came after the audio: send form fields before file, or use POST /asr query params"
      ),
    )
  };
  if use_vad {
    return Err(change("vad=true"));
  }
  if segment_ms != used.segment_ms {
    return Err(change("window_ms/segment"));
  }
  if clean != used.clean {
    return Err(change("clean"));
  }
  if let Some(routed) = routed {
    if routed != model {
      return Err(change("model"));
    }
  } else if !model_name.is_empty() && !same_model(model, model_name) {
    return Err(change("model"));
  }
  if language != used.language.as_deref() {
    if takes_language {
      return Err(change("language"));
    }
    check_language(model.name, languages, language)?;
  }
  if hotwords != used.hotwords.as_deref() {
    return Err(change("hotwords"));
  }
  if diarize && !speakers {
    return Err(change("diarize"));
  }
  Ok(())
}

/// Clones `options` for rolling streaming inference, clearing `language` when the model detects
/// language itself (matching `transcribe_pcm`, while leaving `options.language` for the reply).
fn stream_options(
  model: &Loaded,
  options: &wavo::Options,
  segment_ms: Option<u32>,
) -> wavo::Options {
  let mut o = options.clone();
  o.window_ms = segment_ms;
  if o.language.is_some() && !model.model.takes_language() {
    o.language = None;
  }
  o
}

/// Parses the optional `channel` query parameter (`mix`, `center`, or `auto-center`).
fn channel_mode(head: &Head) -> Res<audio::ChannelMode> {
  parse_channel(http::query(&head.query, "channel"))
}

/// Parses an optional `channel` value (`mix`, `center`, or `auto-center`).
fn parse_channel(value: Option<&str>) -> Res<audio::ChannelMode> {
  match value.filter(|v| !v.is_empty()) {
    None | Some("mix") => Ok(audio::ChannelMode::Mix),
    Some("center") => Ok(audio::ChannelMode::Center),
    Some("auto-center") => Ok(audio::ChannelMode::AutoCenter),
    Some(other) => {
      Err(fail(400, format!("channel {other:?} is not one of mix, center, auto-center")))
    }
  }
}

/// The extension of a form file's name, a hint at its format.
fn extension(filename: Option<&str>) -> Option<&str> {
  filename.map(Path::new).and_then(Path::extension).and_then(|e| e.to_str())
}

/// Streaming language detector for models without native `detect_language`: probes up to 5
/// consecutive 15 s windows, stopping early once language identification is confident.
struct Detector<'a> {
  model: &'a Loaded,
  window: Vec<f32>,
  text: String,
  found: Option<(String, f64)>,
  probes: usize,
  failure: Option<Fail>,
}

impl<'a> Detector<'a> {
  const PROBE_SAMPLES: usize = 15 * 16_000;
  const MAX_PROBES: usize = 5;

  fn new(model: &'a Loaded) -> Self {
    Self { model, window: Vec::new(), text: String::new(), found: None, probes: 0, failure: None }
  }

  fn push(&mut self, samples: &[f32]) -> ControlFlow<()> {
    if self.failure.is_some() || self.probes >= Self::MAX_PROBES {
      return ControlFlow::Break(());
    }
    self.window.extend_from_slice(samples);
    while self.window.len() >= Self::PROBE_SAMPLES && self.probes < Self::MAX_PROBES {
      if self.probe_window(Self::PROBE_SAMPLES).is_break() {
        return ControlFlow::Break(());
      }
    }
    if self.probes >= Self::MAX_PROBES { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
  }

  fn probe_window(&mut self, len: usize) -> ControlFlow<()> {
    let result = self.model.model.probe_language_window(&self.window[..len]);
    self.window.drain(..len);
    match result {
      Ok(t) => self.text.push_str(&t.text),
      Err(e) => {
        self.failure = Some(fail(500, format!("detecting the language: {e}")));
        return ControlFlow::Break(());
      }
    }
    self.text.push(' ');
    self.probes += 1;
    if let Some((code, c)) = lid::language(&self.text, self.model.model.languages()) {
      self.found = Some((code.to_string(), c));
      if c >= 0.90 && self.text.chars().filter(|ch| ch.is_alphabetic()).count() >= 40 {
        return ControlFlow::Break(());
      }
    }
    if self.probes >= Self::MAX_PROBES { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
  }

  fn finish(mut self) -> Res<Reply> {
    if self.probes == 0 && !self.window.is_empty() && self.failure.is_none() {
      let len = self.window.len();
      let _ = self.probe_window(len);
    }
    if let Some(e) = self.failure {
      return Err(e);
    }
    let top = self.found.as_ref().map(|(code, c)| (code.as_str(), *c));
    Ok(detected(self.model, top))
  }
}

/// The reply of `POST /detect-language` for the top language `top`, if any.
fn detected(by: &Loaded, top: Option<(&str, f64)>) -> Reply {
  let (code, confidence) = top.unwrap_or(("und", 0.0));
  let name = if code == "und" { String::new() } else { lid::name(code) };
  let body = format!(
    "{{\"detected_language\": {}, \"language_code\": {}, \"confidence\": {confidence:.3}}}\n",
    quote(&name),
    quote(code)
  );
  let note = format!("{}: {code} {confidence:.2}", by.info.name);
  Reply { content_type: JSON, body, note }
}

/// The first value of the streamed form field `name`, trimmed; 400 when it is over `MAX_FIELD`
/// bytes.
fn form_field(fields: &[(String, Vec<u8>)], name: &str) -> Res<Option<String>> {
  form_text(fields, name, MAX_FIELD)
}

/// The first value of the streamed form field `name`, trimmed; 400 when it is over `max` bytes.
fn form_text(fields: &[(String, Vec<u8>)], name: &str, max: usize) -> Res<Option<String>> {
  let Some((_, value)) = fields.iter().find(|(n, _)| n == name) else { return Ok(None) };
  if value.len() > max {
    return Err(fail(400, format!("the form field {name} is over {max} bytes")));
  }

  Ok(Some(String::from_utf8_lossy(value).trim().to_string()))
}

/// A decode error as an HTTP failure: a format wavo doesn't read is 415, anything else 400.
fn decode_error(e: anyhow::Error) -> Fail {
  match e.is::<audio::Unsupported>() {
    true => fail(415, "the audio is not wav, mp3, m4a, flac or ogg (Vorbis): convert it first"),
    false => fail(400, format!("decoding the audio: {e:#}")),
  }
}

/// A request's audio part as a `MediaSource`: read as it arrives, and never seekable.
struct StreamSource<'a, 'p, 'm, R: BufRead> {
  reader: &'a mut http::FileReader<'p, 'm, R>,
}

impl<R: BufRead> Read for StreamSource<'_, '_, '_, R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.reader.read(buf)
  }
}

impl<R: BufRead> Seek for StreamSource<'_, '_, '_, R> {
  fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "the request's audio can't seek"))
  }
}

impl<R: BufRead + Send + Sync> MediaSource for StreamSource<'_, '_, '_, R> {
  fn is_seekable(&self) -> bool {
    false
  }

  fn byte_len(&self) -> Option<u64> {
    None
  }
}

/// Appends the little-endian 16-bit samples of `bytes` to `out`, keeping an odd last byte for
/// the next chunk.
fn pcm16(bytes: &[u8], carry: &mut Option<u8>, out: &mut Vec<f32>) {
  let mut bytes = bytes;
  if let Some(odd) = carry.take() {
    let Some((&first, rest)) = bytes.split_first() else {
      *carry = Some(odd);
      return;
    };
    out.push(i16::from_le_bytes([odd, first]) as f32 / 32768.0);
    bytes = rest;
  }
  let (pairs, rest) = bytes.as_chunks::<2>();
  out.extend(pairs.iter().map(|&s| i16::from_le_bytes(s) as f32 / 32768.0));
  if let Some(&last) = rest.first() {
    *carry = Some(last);
  }
}

/// Streams the multipart form's audio field `field` into 16 kHz mono PCM, collecting small fields.
fn stream_form_audio<R: BufRead + Send + Sync>(
  r: &mut R,
  w: &mut impl Write,
  head: &Head,
  field: &str,
  raw: bool,
  channel: audio::ChannelMode,
  fields: &mut Vec<(String, Vec<u8>)>,
) -> Res<Vec<f32>> {
  let mut pcm = Vec::new();
  let found = http::multipart_stream(r, w, head, MAX_BODY, field, fields, |filename, reader| {
    stream_audio(reader, extension(filename), raw, channel, &mut pcm)
  })?;
  if found.is_none() {
    return Err(fail(400, format!("send the audio in the form field {field}")));
  }
  Ok(pcm)
}

/// Streams the multipart form's audio field `field` into `out` as it decodes, collecting small
/// fields; `out` returning [`ControlFlow::Break`] stops decoding and drains the rest.
#[allow(clippy::too_many_arguments)]
fn stream_form_audio_into<R: BufRead + Send + Sync>(
  r: &mut R,
  w: &mut impl Write,
  head: &Head,
  field: &str,
  raw: bool,
  channel: audio::ChannelMode,
  fields: &mut Vec<(String, Vec<u8>)>,
  mut out: impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Res<()> {
  let found = http::multipart_stream(r, w, head, MAX_BODY, field, fields, |filename, reader| {
    stream_audio_into(reader, extension(filename), raw, channel, &mut out)
  })?;
  if found.is_none() {
    return Err(fail(400, format!("send the audio in the form field {field}")));
  }
  Ok(())
}

/// Reads a request's audio part into `pcm`, streaming it: `raw` 16 kHz mono 16-bit PCM, or a
/// file `ext` names the format of.
fn stream_audio<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  pcm: &mut Vec<f32>,
) -> Res<()> {
  stream_audio_into(reader, ext, raw, channel, &mut |samples| {
    pcm.extend_from_slice(samples);
    ControlFlow::Continue(())
  })
}

/// Reads a request's audio part, handing 16 kHz mono chunks to `out` as they decode. Returning
/// `ControlFlow::Break(())` stops decoding early; `multipart_stream` drains the remaining bytes.
fn stream_audio_into<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Res<()> {
  if raw {
    let (mut carry, mut total, mut buf, mut samples) = (None, 0usize, [0u8; 8192], Vec::new());
    loop {
      let n = reader.read(&mut buf).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
      if n == 0 {
        return Ok(());
      }
      samples.clear();
      pcm16(&buf[..n], &mut carry, &mut samples);
      total = total.saturating_add(samples.len());
      if total > MAX_AUDIO * 16_000 {
        return Err(fail(400, format!("the audio is over {} hours", MAX_AUDIO / 3600)));
      }
      if out(&samples).is_break() {
        return Ok(());
      }
    }
  }

  if channel != audio::ChannelMode::Mix {
    // Channel selection needs the whole interleaved track: hold the upload, not a temp file.
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
    let selected =
      audio::decode_bytes_channel(bytes, ext, MAX_AUDIO, channel).map_err(decode_error)?;
    // Internal only: the retry counts of auto-center go to the request log, not the response.
    if let Some(note) = selected.selection.fallback_note() {
      eprintln!("channel {note}");
    }
    let _ = out(&selected.pcm);
    return Ok(());
  }

  let source = StreamSource { reader };
  audio::decode_stream(Box::new(source), ext, MAX_AUDIO, out).map_err(decode_error)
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
/// the speakers of `turns` (or native speakers on MOSS). Callers validate `o.language` with
/// [`check_language`] first; for a model that detects among several languages itself (Parakeet v3
/// and ultra), the hint is cleared before calling `split::transcribe` so VAD and hotword setup run
/// only once.
fn cluster_transcript<'a>(
  t: &mut wavo::Transcript,
  pcm: &[f32],
  turns: Option<&'a [wavo::Turn]>,
  clusterer: Option<&wavo::SpeakerEmbedder>,
) -> Res<Option<&'a [wavo::Turn]>> {
  let Some(c) = clusterer else { return Ok(turns) };
  let mut utterances = t.utterances(turns.unwrap_or_default());
  if utterances.is_empty() {
    return Ok(turns);
  }
  c.relink_slice(pcm, &mut utterances, &mut t.events)
    .map_err(|e| fail(500, format!("clustering speakers: {e}")))?;
  t.utterances = utterances;
  Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn reply(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  segment_ms: Option<u32>,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  clusterer: Option<&wavo::SpeakerEmbedder>,
) -> Res<Reply> {
  let (mut t, starts) = transcribe_pcm(m, pcm, o, segment_ms)?;
  let turns = cluster_transcript(&mut t, pcm, turns, clusterer)?;
  Ok(reply_transcript(m, &t, &starts, (pcm.len() / 16) as u32, format, diarize, turns, o))
}

/// `pcm` through [`split::transcribe`], with `segment_ms` as the piece length.
fn transcribe_pcm(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  segment_ms: Option<u32>,
) -> Res<(wavo::Transcript, Vec<usize>)> {
  let transcript = if o.language.is_some() && !m.model.takes_language() {
    let mut o = o.clone();
    o.language = None;
    split::transcribe(&m.model, pcm, segment_ms, &o, |_, _| ())
  } else {
    split::transcribe(&m.model, pcm, segment_ms, o, |_, _| ())
  };
  transcript.map_err(transcribe_error)
}

/// A transcription error as an HTTP failure: 400 for a bad request, else 500.
fn transcribe_error(e: wavo::Error) -> Fail {
  match e {
    wavo::Error::Language(_) | wavo::Error::AudioTooLong { .. } => fail(400, e.to_string()),
    e => fail(500, format!("transcribing: {e}")),
  }
}

#[allow(clippy::too_many_arguments)]
fn reply_transcript(
  m: &Loaded,
  t: &wavo::Transcript,
  starts: &[usize],
  ms: u32,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  o: &wavo::Options,
) -> Reply {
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
      subtitles::speaker_cues(&t.tokens, starts, &utterances, ms, m.timed)
    } else {
      subtitles::cues(&t.tokens, starts, ms, m.timed)
    }
  };
  let (content_type, body) = match format {
    "json" if diarize => {
      let utterances = speaker_utterances();
      (JSON, output::json(t, Some(&utterances)) + "\n")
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
      (JSON, output::verbose_json(t, &cues(), language.unwrap_or_default(), ms) + "\n")
    }
  };
  let note = format!("{}, {:.1} s of audio", m.info.name, ms as f64 / 1000.0);
  Reply { content_type, body, note }
}

#[allow(clippy::too_many_arguments)]
fn reply_translate(
  m: &Loaded,
  pcm: Vec<f32>,
  o: &wavo::Options,
  segment_ms: Option<u32>,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  clusterer: Option<&wavo::SpeakerEmbedder>,
  load: impl FnOnce() -> Res<Arc<wavo::Translator>>,
  target: &str,
  glossary: &[(String, String)],
) -> Res<Reply> {
  let t_asr = Instant::now();
  let (mut t, starts) = transcribe_pcm(m, &pcm, o, segment_ms)?;
  let asr_ms = t_asr.elapsed().as_millis();
  let turns = cluster_transcript(&mut t, &pcm, turns, clusterer)?;
  let ms = (pcm.len() / 16) as u32;
  // The audio is no longer needed: free it before the translation model loads.
  drop(pcm);
  reply_translate_transcript(
    m, t, &starts, ms, format, diarize, turns, o, load, target, glossary, asr_ms,
  )
}

/// The translation of an already transcribed `t`, with `starts` and `ms` as in [`reply`].
#[allow(clippy::too_many_arguments)]
fn reply_translate_transcript(
  m: &Loaded,
  t: wavo::Transcript,
  starts: &[usize],
  ms: u32,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  o: &wavo::Options,
  load: impl FnOnce() -> Res<Arc<wavo::Translator>>,
  target: &str,
  glossary: &[(String, String)],
  asr_ms: u128,
) -> Res<Reply> {
  let translator = load()?;
  let mut t_in = t.clone();
  if t_in.utterances.is_empty() && diarize {
    let mut utterances = t.utterances(turns.unwrap_or_default());
    if !m.timed && !m.model.has_speakers() {
      output::stretch(&mut utterances, ms);
    }
    t_in.utterances = utterances;
  }
  let input_cues = if !t_in.utterances.is_empty() {
    Vec::new()
  } else {
    subtitles::cues(&t.tokens, starts, ms, m.timed)
  };
  let cue_count =
    if !t_in.utterances.is_empty() { t_in.utterances.len() } else { input_cues.len() };
  let t_tr = Instant::now();
  let translated =
    translate::transcript(&t_in, &input_cues, &translator, target, o.language.as_deref(), glossary)
      .map_err(|e| fail(500, format!("translating: {e:#}")))?;
  let tr_ms = t_tr.elapsed().as_millis();

  let mut t_out = t.clone();
  t_out.text = translated.text.clone();
  t_out.utterances = translated.utterances.clone();
  let (content_type, body) = match format {
    "text" if diarize && !translated.utterances.is_empty() => {
      (TEXT, output::by_speaker(&translated.utterances))
    }
    "text" => (TEXT, format!("{}\n", translated.text)),
    "srt" => (TEXT, subtitles::srt(&translated.cues)),
    "vtt" => ("text/vtt; charset=utf-8", subtitles::vtt(&translated.cues)),
    "diarized_json" => (
      JSON,
      output::diarized_json_task(
        &translated.text,
        &translated.utterances,
        &t.events,
        ms,
        "translate",
      ) + "\n",
    ),
    _ => {
      (JSON, output::verbose_json_task(&t_out, &translated.cues, target, ms, "translate") + "\n")
    }
  };
  let note = format!(
    "{} -> {target}, {:.1} s of audio ({cue_count} cues: asr {asr_ms} ms, translate {tr_ms} ms)",
    m.info.name,
    ms as f64 / 1000.0
  );
  Ok(Reply { content_type, body, note })
}

/// Serializes `found` into OpenAI's strict `/v1/models` list JSON (`id`, `object`, `created`,
/// `owned_by` only).
fn openai_models_json(found: &[&ModelInfo]) -> String {
  let model = |m: &&ModelInfo| {
    let (id, owner) = (quote(m.name), quote(m.owner));
    format!("{{\"id\": {id}, \"object\": \"model\", \"created\": 0, \"owned_by\": {owner}}}")
  };
  let data: Vec<String> = found.iter().map(model).collect();
  format!("{{\"object\": \"list\", \"data\": [{}]}}\n", data.join(", "))
}

/// Serializes `found` into wavo's native `GET /models` JSON with static `ModelInfo` capabilities,
/// marking `default` as the first CLI-served model. `translate` names the translation model of the
/// pipeline, `None` when it is unavailable. Speech models keep `"translation": false`: they don't
/// translate natively, the pipeline does.
fn wavo_models_json(
  found: &[&ModelInfo],
  default: Option<&str>,
  translate: Option<&str>,
) -> String {
  let model = |m: &&ModelInfo| {
    let (id, family) = (quote(m.name), quote(m.family));
    let langs: Vec<String> = m.langs.iter().map(|l| quote(l)).collect();
    let langs = langs.join(", ");
    let takes_lang = takes_language(m);
    let word_times = m.word_times();
    let hotwords = m.hotwords();
    let speakers = m.speakers();
    let punctuated = m.punctuated;
    let is_default = default == Some(m.name);
    format!(
      "{{\"id\": {id}, \"family\": {family}, \"languages\": [{langs}], \
       \"takes_language\": {takes_lang}, \"word_times\": {word_times}, \
       \"hotwords\": {hotwords}, \"speakers\": {speakers}, \
       \"translation\": false, \"punctuated\": {punctuated}, \"default\": {is_default}}}"
    )
  };
  let models: Vec<String> = found.iter().map(model).collect();
  let pipeline = match translate {
    Some(name) => format!("true, \"translate_model\": {}", quote(name)),
    None => "false, \"translate_model\": null".to_string(),
  };
  format!("{{\"models\": [{}], \"translate_pipeline\": {pipeline}}}\n", models.join(", "))
}

/// The translation model's name in `GET /models`: a custom model file by its file name, never the
/// server's path to it.
fn translate_name(name: &str) -> &str {
  let path = Path::new(name);
  let ext = path.extension().and_then(|e| e.to_str());
  match ext.is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
    true => path.file_name().and_then(|n| n.to_str()).unwrap_or(name),
    false => name,
  }
}

/// Whether `wavo::Model::takes_language` is true for `m`: models with language tokens or prompt
/// hints (multilingual Whisper, Cohere Transcribe, Qwen3-ASR, MOSS) and single-language models.
fn takes_language(m: &ModelInfo) -> bool {
  let tokens = match m.family {
    "Whisper" => !m.variant().ends_with(".en"),
    "Cohere" | "Qwen3-ASR" | "MOSS" => true,
    _ => false,
  };
  tokens || m.langs.len() == 1
}

/// Whether `m` provides word or segment timings usable for `diarized_json`.
fn supports_diarize(m: &ModelInfo) -> bool {
  models::Timing::of_family(m.family) != models::Timing::None
}

/// Rejects `diarized_json` / `diarize=true` before loading models whose tokens have no timings.
fn check_diarize(m: &ModelInfo, diarize: bool) -> Res<()> {
  if diarize && !supports_diarize(m) {
    let name = m.name;
    let e = format!("diarization needs the time of each word, which {name} doesn't give");
    return Err(fail(400, e + ": use Parakeet, GigaAM, Whisper or MOSS"));
  }
  Ok(())
}

/// Picks a speech-to-text model supporting `code` from CLI-given and downloaded models. When
/// `prefer_given` is true, the first CLI-given model listing `code` wins; otherwise (`model=auto`),
/// the lowest-WER candidate wins, breaking ties in favor of CLI-given models and then catalog
/// order.
fn choose_by_language(
  given: &[&'static ModelInfo],
  downloaded: &[&'static ModelInfo],
  code: &str,
  diarize: bool,
  prefer_given: bool,
) -> Option<&'static ModelInfo> {
  let ok = |m: &&&ModelInfo| {
    !m.diarization()
      && !m.vad()
      && !m.translation()
      && (!diarize || supports_diarize(m))
      && m.langs.contains(&code)
  };
  if prefer_given && let Some(&m) = given.iter().find(ok) {
    return Some(m);
  }

  let mut pool: Vec<&'static ModelInfo> = given.to_vec();
  for &m in downloaded {
    if !pool.iter().any(|g| g.name == m.name) {
      pool.push(m);
    }
  }
  pool
    .into_iter()
    .enumerate()
    .filter(|(_, m)| ok(&m))
    .min_by(|(i, a), (j, b)| {
      let wa = a.wer(code).unwrap_or(f32::INFINITY);
      let wb = b.wer(code).unwrap_or(f32::INFINITY);
      let a_extra = !given.iter().any(|g| g.name == a.name);
      let b_extra = !given.iter().any(|g| g.name == b.name);
      wa.total_cmp(&wb).then_with(|| a_extra.cmp(&b_extra)).then_with(|| i.cmp(j))
    })
    .map(|(_, m)| m)
}

/// Rejects a requested `language` that the model does not list in `languages`.
fn check_language(name: &str, languages: &[String], code: Option<&str>) -> Res<()> {
  let Some(code) = code.filter(|c| !languages.iter().any(|l| l == c)) else { return Ok(()) };
  let msg = match languages.len() {
    0 => format!("{name} doesn't transcribe {code:?}: the model lists no languages"),
    _ => format!(
      "{name} doesn't transcribe {code:?}: supported languages are {}",
      languages.join(", ")
    ),
  };
  Err(fail(400, msg))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TranslateHttpMode {
  Json,
  Text,
  Srt,
  Vtt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TranslatePayload {
  Text(String),
  Texts(Vec<String>),
  Cues(Vec<TranslateCue>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TranslateCue {
  start_ms: u32,
  end_ms: u32,
  speaker: Option<u32>,
  text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TranslateJsonRequest {
  to: String,
  source: Option<String>,
  context: Option<String>,
  glossary: Vec<(String, String)>,
  payload: TranslatePayload,
}

fn query_value(query: &str, key: &str) -> Option<String> {
  http::query(query, key).map(unescape_query)
}

fn translate_mode(content_type: &str, format: Option<&str>, body: &[u8]) -> TranslateHttpMode {
  if let Some(format) = format {
    return match format.to_ascii_lowercase().as_str() {
      "srt" => TranslateHttpMode::Srt,
      "vtt" => TranslateHttpMode::Vtt,
      "txt" | "text" => TranslateHttpMode::Text,
      _ => TranslateHttpMode::Json,
    };
  }
  let ct = content_type.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
  match ct.as_str() {
    "text/vtt" => return TranslateHttpMode::Vtt,
    "application/x-subrip" => return TranslateHttpMode::Srt,
    "text/plain" => return TranslateHttpMode::Text,
    _ => {}
  }
  if ct.starts_with("application/json") {
    return TranslateHttpMode::Json;
  }
  let trimmed = body.iter().copied().find(|b| !b.is_ascii_whitespace());
  if trimmed == Some(b'{') {
    return TranslateHttpMode::Json;
  }
  if body.starts_with(b"WEBVTT") {
    return TranslateHttpMode::Vtt;
  }
  // Fallback: JSON is the default for /translate when ambiguous.
  TranslateHttpMode::Json
}

fn parse_translate_json(body: &[u8], query: &str) -> Res<TranslateJsonRequest> {
  let value: serde_json::Value =
    serde_json::from_slice(body).map_err(|e| fail(400, format!("invalid JSON body: {e}")))?;
  let obj =
    value.as_object().ok_or_else(|| fail(400, "POST /translate JSON body must be an object"))?;

  let to = json_string(obj, "to")
    .or_else(|| query_value(query, "to"))
    .filter(|v| !v.is_empty())
    .ok_or_else(|| fail(400, "POST /translate needs a non-empty \"to\" language"))?;
  let source =
    json_string(obj, "source").or_else(|| query_value(query, "source")).filter(|v| !v.is_empty());
  let context = json_string(obj, "context").filter(|v| !v.is_empty());

  let mut glossary = Vec::new();
  if let Some(value) = obj.get("glossary") {
    parse_json_glossary(value, &mut glossary)?;
  } else if let Some(raw) = query_value(query, "glossary").filter(|v| !v.is_empty()) {
    translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
  }

  let has_text = obj.contains_key("text");
  let has_texts = obj.contains_key("texts");
  let has_cues = obj.contains_key("cues");
  let count = usize::from(has_text) + usize::from(has_texts) + usize::from(has_cues);
  if count == 0 {
    return Err(fail(400, "POST /translate needs one of \"text\", \"texts\", or \"cues\""));
  }
  if count > 1 {
    return Err(fail(400, "POST /translate takes only one of \"text\", \"texts\", or \"cues\""));
  }

  let payload = if has_text {
    let text = obj
      .get("text")
      .and_then(serde_json::Value::as_str)
      .ok_or_else(|| fail(400, "\"text\" must be a string"))?;
    TranslatePayload::Text(text.to_string())
  } else if has_texts {
    let arr = obj
      .get("texts")
      .and_then(serde_json::Value::as_array)
      .ok_or_else(|| fail(400, "\"texts\" must be an array of strings"))?;
    let mut texts = Vec::with_capacity(arr.len());
    for (i, value) in arr.iter().enumerate() {
      let text =
        value.as_str().ok_or_else(|| fail(400, format!("\"texts[{i}]\" must be a string")))?;
      texts.push(text.to_string());
    }
    TranslatePayload::Texts(texts)
  } else {
    let arr = obj
      .get("cues")
      .and_then(serde_json::Value::as_array)
      .ok_or_else(|| fail(400, "\"cues\" must be an array of cue objects"))?;
    let mut cues = Vec::with_capacity(arr.len());
    for (i, value) in arr.iter().enumerate() {
      cues.push(parse_translate_cue(value, i)?);
    }
    TranslatePayload::Cues(cues)
  };

  Ok(TranslateJsonRequest { to, source, context, glossary, payload })
}

fn json_string(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<String> {
  obj.get(key).and_then(serde_json::Value::as_str).map(str::to_string)
}

fn parse_json_glossary(value: &serde_json::Value, out: &mut Vec<(String, String)>) -> Res<()> {
  let arr = value.as_array().ok_or_else(|| {
    fail(400, "\"glossary\" must be an array of \"SRC=DST\" strings or [src, dst] pairs")
  })?;
  for (i, item) in arr.iter().enumerate() {
    if let Some(s) = item.as_str() {
      translate::parse_glossary(s, out).map_err(|e| fail(400, format!("glossary[{i}]: {e:#}")))?;
      continue;
    }
    let pair = item.as_array().ok_or_else(|| {
      fail(400, format!("glossary[{i}] must be a \"SRC=DST\" string or a [src, dst] pair"))
    })?;
    if pair.len() != 2 {
      return Err(fail(400, format!("glossary[{i}] must have exactly two items: [src, dst]")));
    }
    let src =
      pair[0].as_str().ok_or_else(|| fail(400, format!("glossary[{i}][0] must be a string")))?;
    let dst =
      pair[1].as_str().ok_or_else(|| fail(400, format!("glossary[{i}][1] must be a string")))?;
    let (src, dst) = (src.trim(), dst.trim());
    if src.is_empty() || dst.is_empty() {
      return Err(fail(400, format!("glossary[{i}] has an empty term")));
    }
    if let Some(existing) = out.iter_mut().find(|(k, _)| k == src) {
      existing.1 = dst.to_string();
    } else {
      out.push((src.to_string(), dst.to_string()));
    }
  }
  Ok(())
}

fn parse_translate_cue(value: &serde_json::Value, i: usize) -> Res<TranslateCue> {
  let obj = value.as_object().ok_or_else(|| fail(400, format!("cues[{i}] must be an object")))?;
  let start_ms = json_u32(obj, "start_ms")
    .ok_or_else(|| fail(400, format!("cues[{i}].start_ms must be a non-negative integer")))?;
  let end_ms = json_u32(obj, "end_ms")
    .ok_or_else(|| fail(400, format!("cues[{i}].end_ms must be a non-negative integer")))?;
  let speaker = match obj.get("speaker") {
    None | Some(serde_json::Value::Null) => None,
    Some(v) => Some(v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
      fail(400, format!("cues[{i}].speaker must be a non-negative integer or null"))
    })?),
  };
  let text = obj
    .get("text")
    .and_then(serde_json::Value::as_str)
    .ok_or_else(|| fail(400, format!("cues[{i}].text must be a string")))?
    .to_string();
  Ok(TranslateCue { start_ms, end_ms, speaker, text })
}

fn json_u32(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u32> {
  obj.get(key).and_then(serde_json::Value::as_u64).and_then(|n| u32::try_from(n).ok())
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

/// Formats the `GET /health` response.
fn health(device: &str, models: &[&str], warning: Option<&str>) -> Reply {
  let names: Vec<String> = models.iter().copied().map(quote).collect();
  let warning = warning.map(quote).unwrap_or_default();
  let (device, names) = (quote(device), names.join(", "));
  let fields = format!("\"device\": {device}, \"models\": [{names}], \"warnings\": [{warning}]");
  let body = format!("{{\"status\": \"ok\", {fields}, \"max_concurrency\": {MAX_CONCURRENCY}}}\n");
  Reply { content_type: JSON, body, note: String::new() }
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
    assert_eq!(wanted("index-translate-2b"), None, "not a speech-to-text model");
  }

  /// Effective trailing form fields are fine when they match what the stream started with
  /// (including shadowed `segment` or matching duplicates), and a 400 when they would change it.
  #[test]
  fn streamed_fields_match_or_reject() {
    let whisper = hub::lookup("whisper-tiny").unwrap();
    let moonshine = hub::lookup("moonshine-tiny").unwrap();
    let whisper_langs: Vec<String> = whisper.langs.iter().map(|&s| s.to_string()).collect();
    let used = Used {
      model_name: "whisper-tiny".into(),
      language: Some("en".into()),
      hotwords: None,
      segment_ms: None,
      clean: false,
      diarize: false,
    };
    let check = |pairs: &[(&str, &str)], routed: Option<&'static ModelInfo>, diarize: bool| {
      let fields: Vec<(String, Vec<u8>)> =
        pairs.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect();
      let field = |name| form_field(&fields, name);
      let segment_ms =
        parse_window(field("window_ms").unwrap().as_deref(), field("segment").unwrap().as_deref())
          .unwrap();
      let use_vad = parse_bool("vad", field("vad").unwrap().as_deref()).unwrap().unwrap_or(false);
      let clean = parse_bool("clean", field("clean").unwrap().as_deref()).unwrap().unwrap_or(false);
      let language = field("language").unwrap().filter(|l| !l.is_empty());
      let hotwords = form_text(&fields, HOTWORDS_FIELD, MAX_HOTWORDS).unwrap();
      let name = field("model").unwrap().unwrap_or_default();
      check_streamed_effective(
        &used,
        whisper,
        false,
        true,
        &whisper_langs,
        use_vad,
        segment_ms,
        clean,
        language.as_deref(),
        hotwords.as_deref(),
        routed,
        &name,
        diarize,
      )
    };

    // The same fields, sent before or after the file, are fine.
    assert_eq!(
      check(&[("model", "whisper-tiny"), ("language", "en")], Some(whisper), false),
      Ok(())
    );
    // A default model name or an alias routing to the same model is no contradiction.
    assert_eq!(check(&[("model", "whisper-1"), ("language", "en")], Some(whisper), false), Ok(()));
    // A shadowed `segment` does not contradict `window_ms` when effective `segment_ms` matches.
    let used_win = Used {
      segment_ms: Some(15_000),
      ..Used {
        model_name: "whisper-tiny".into(),
        language: None,
        hotwords: None,
        segment_ms: None,
        clean: false,
        diarize: false,
      }
    };
    assert_eq!(
      check_streamed_effective(
        &used_win,
        whisper,
        false,
        true,
        &whisper_langs,
        false,
        Some(15_000),
        false,
        None,
        None,
        Some(whisper),
        "whisper-tiny",
        false
      ),
      Ok(())
    );

    // Changing any effective option—including `clean` or `model=auto` routing elsewhere—is 400.
    for (pairs, routed) in [
      (&[("model", "moonshine-tiny")][..], Some(moonshine)),
      (&[("model", "auto"), ("language", "en")][..], Some(moonshine)),
      (&[("language", "ja")][..], Some(whisper)),
      (&[("window_ms", "15000")][..], Some(whisper)),
      (&[("vad", "true")][..], Some(whisper)),
      (&[("clean", "true")][..], Some(whisper)),
      (&[("hotwords", "QuirkQuid")][..], Some(whisper)),
    ] {
      let e = check(pairs, routed, false).unwrap_err();
      assert_eq!(e.status, 400, "{pairs:?}");
      assert!(e.message.contains("after the audio"), "{}", e.message);
    }

    // Diarization after the file needs native speakers.
    assert!(check(&[("language", "en")], Some(whisper), true).is_err());
    assert_eq!(
      check_streamed_effective(
        &used,
        whisper,
        true,
        true,
        &whisper_langs,
        false,
        None,
        false,
        Some("en"),
        None,
        Some(whisper),
        "whisper-tiny",
        true
      ),
      Ok(())
    );

    // Self-detecting models (`!takes_language`) allow a supported trailing `language` when routing
    // is unchanged, while still rejecting unsupported languages or rerouting.
    let parakeet = hub::lookup("parakeet-v3").unwrap();
    let parakeet_langs: Vec<String> = parakeet.langs.iter().map(|&s| s.to_string()).collect();
    let used_auto = Used {
      model_name: "parakeet-v3".into(),
      language: None,
      hotwords: None,
      segment_ms: None,
      clean: false,
      diarize: false,
    };
    assert_eq!(
      check_streamed_effective(
        &used_auto,
        parakeet,
        false,
        false,
        &parakeet_langs,
        false,
        None,
        false,
        Some("en"),
        None,
        Some(parakeet),
        "parakeet-v3",
        false
      ),
      Ok(())
    );
    assert_eq!(
      check_streamed_effective(
        &used_auto,
        parakeet,
        false,
        false,
        &parakeet_langs,
        false,
        None,
        false,
        Some("ja"),
        None,
        Some(parakeet),
        "parakeet-v3",
        false
      )
      .unwrap_err()
      .status,
      400
    );
    assert_eq!(
      check_streamed_effective(
        &used_auto,
        parakeet,
        false,
        false,
        &parakeet_langs,
        false,
        None,
        false,
        Some("en"),
        None,
        Some(moonshine),
        "auto",
        false
      )
      .unwrap_err()
      .status,
      400
    );
  }

  #[test]
  fn health_reports_max_concurrency() {
    let reply = health("Test GPU", &["whisper-tiny"], None);
    assert_eq!(reply.content_type, JSON);
    assert_eq!(
      reply.body,
      "{\"status\": \"ok\", \"device\": \"Test GPU\", \"models\": [\"whisper-tiny\"], \"warnings\": [], \"max_concurrency\": 1}\n"
    );

    let with_warning = health("llvmpipe", &[], Some("software GPU"));
    assert_eq!(
      with_warning.body,
      "{\"status\": \"ok\", \"device\": \"llvmpipe\", \"models\": [], \"warnings\": [\"software GPU\"], \"max_concurrency\": 1}\n"
    );
  }

  #[test]
  fn form_fields() {
    let body = format!("whisper-1{}", "x".repeat(257));
    let fields = |len: usize| [("model".into(), body.as_bytes()[..len].to_vec())];
    assert_eq!(form_field(&fields(9), "model"), Ok(Some("whisper-1".into())));
    assert_eq!(form_field(&fields(9), "language"), Ok(None));
    assert!(form_field(&fields(256), "model").is_ok());
    let e = fail(400, "the form field model is over 256 bytes");
    assert_eq!(form_field(&fields(257), "model"), Err(e));
    assert!(form_text(&fields(266), "model", MAX_HOTWORDS).is_ok());
  }

  /// Bazarr's `encode=false` audio: 16 kHz mono 16-bit little-endian PCM, without a header.
  #[test]
  fn raw_pcm() {
    // An odd last byte of a chunk is the first byte of the next sample.
    let (mut carry, mut pcm) = (None, Vec::new());
    pcm16(b"\x00\x80\xff", &mut carry, &mut pcm);
    assert_eq!(pcm, [-1.0]);
    assert_eq!(carry, Some(0xff));
    pcm.clear();
    pcm16(b"\x7f\x01\x00", &mut carry, &mut pcm);
    assert_eq!(pcm, [32767.0 / 32768.0, 1.0 / 32768.0]);
    assert_eq!(carry, None);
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
  fn slot_keeps_in_use_entry_alive_until_dropped() {
    let slot = Slot::new("m", None::<Arc<&'static str>>);
    let held = slot.get_or_load(|| Ok(Arc::new("m"))).unwrap();
    assert_eq!(slot.loaded_name(), Some("m"));
    slot.free_idle(Duration::ZERO);
    assert_eq!(slot.loaded_name(), Some("m"), "active caller keeps slot alive");
    drop(held);
    slot.free_idle(Duration::ZERO);
    assert_eq!(slot.loaded_name(), None, "evicted once idle and unheld");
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
  fn models_list_and_capabilities() {
    let pick = |name| hub::lookup(name).unwrap();
    let list = [
      pick("parakeet-ultra"),
      pick("whisper-turbo"),
      pick("whisper-tiny.en"),
      pick("moonshine-tiny"),
      pick("gigaam-v3"),
      pick("gigaam-v4"),
      pick("cohere-v2"),
      pick("qwen3-asr-0.6b"),
      pick("moss-transcribe"),
    ];

    // GET /v1/models stays strictly OpenAI-shaped (id, object, created, owned_by only).
    let openai: serde_json::Value = serde_json::from_str(&openai_models_json(&list)).unwrap();
    assert_eq!(openai["object"], "list");
    for item in openai["data"].as_array().unwrap() {
      let mut keys: Vec<&str> = item.as_object().unwrap().keys().map(String::as_str).collect();
      keys.sort_unstable();
      assert_eq!(keys, ["created", "id", "object", "owned_by"]);
    }

    // GET /models exposes wavo's static ModelInfo capabilities and the translation pipeline.
    let body = wavo_models_json(&list, Some("parakeet-ultra"), Some("index-translate-2b"));
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    let models = json["models"].as_array().unwrap();
    let entry = |id: &str| models.iter().find(|m| m["id"] == id).unwrap();
    assert!(json["translate_pipeline"].is_boolean());
    assert_eq!(json["translate_pipeline"], true);
    assert_eq!(json["translate_model"], "index-translate-2b");

    let parakeet = entry("parakeet-ultra");
    assert_eq!(parakeet["family"], "Parakeet");
    assert_eq!(parakeet["languages"].as_array().unwrap().len(), 25);
    assert!(parakeet["languages"].as_array().unwrap().iter().any(|l| l == "en"));
    assert_eq!(parakeet["takes_language"], false);
    assert_eq!(parakeet["word_times"], true);
    assert_eq!(parakeet["hotwords"], true);
    assert_eq!(parakeet["punctuated"], true);
    assert_eq!(parakeet["default"], true);

    let whisper = entry("whisper-turbo");
    assert_eq!(whisper["family"], "Whisper");
    assert_eq!(whisper["languages"].as_array().unwrap().len(), 100);
    assert_eq!(whisper["takes_language"], true);
    assert_eq!(whisper["word_times"], false);
    assert_eq!(whisper["hotwords"], false);
    assert_eq!(whisper["punctuated"], true);
    assert_eq!(whisper["default"], false);

    let whisper_en = entry("whisper-tiny.en");
    assert_eq!(whisper_en["family"], "Whisper");
    assert_eq!(whisper_en["languages"], serde_json::json!(["en"]));
    assert_eq!(whisper_en["takes_language"], true);
    assert_eq!(whisper_en["word_times"], false);
    assert_eq!(whisper_en["default"], false);

    let moonshine = entry("moonshine-tiny");
    assert_eq!(moonshine["family"], "Moonshine");
    assert_eq!(moonshine["languages"], serde_json::json!(["en"]));
    assert_eq!(moonshine["takes_language"], true);
    assert_eq!(moonshine["word_times"], false);
    assert_eq!(moonshine["hotwords"], false);
    assert_eq!(moonshine["default"], false);

    let gigaam = entry("gigaam-v3");
    assert_eq!(gigaam["family"], "GigaAM");
    assert_eq!(gigaam["languages"], serde_json::json!(["ru"]));
    assert_eq!(gigaam["takes_language"], true);
    assert_eq!(gigaam["word_times"], true);
    assert_eq!(gigaam["hotwords"], true);
    assert_eq!(gigaam["default"], false);

    let gigaam_v4 = entry("gigaam-v4");
    assert_eq!(gigaam_v4["takes_language"], false);
    assert_eq!(gigaam_v4["word_times"], true);

    let cohere = entry("cohere-v2");
    assert_eq!(cohere["family"], "Cohere");
    assert_eq!(cohere["takes_language"], true);
    assert_eq!(cohere["word_times"], false);

    let qwen = entry("qwen3-asr-0.6b");
    assert_eq!(qwen["family"], "Qwen3-ASR");
    assert_eq!(qwen["takes_language"], true);
    assert_eq!(qwen["word_times"], false);
    assert_eq!(qwen["hotwords"], true);
    assert_eq!(qwen["speakers"], false);

    let moss = entry("moss-transcribe");
    assert_eq!(moss["family"], "MOSS");
    assert_eq!(moss["languages"].as_array().unwrap().len(), 32);
    assert_eq!(moss["takes_language"], true);
    assert_eq!(moss["word_times"], false);
    assert_eq!(moss["hotwords"], true);
    assert_eq!(moss["speakers"], true);
    assert_eq!(moss["translation"], false);

    // Native speech translation stays false on every speech model: the pipeline translates.
    for model in models {
      assert_eq!(model["translation"], false, "{}", model["id"]);
    }

    // Without an available translation model the pipeline is off and names no model.
    let off = wavo_models_json(&list, Some("parakeet-ultra"), None);
    let off: serde_json::Value = serde_json::from_str(&off).unwrap();
    assert_eq!(off["translate_pipeline"], false);
    assert_eq!(off["translate_model"], serde_json::Value::Null);
  }

  /// A custom model path is reported by its file name, so clients never see the server's paths.
  #[test]
  fn translation_name_hides_paths() {
    assert_eq!(translate_name("index-translate-2b"), "index-translate-2b");
    assert_eq!(translate_name("/home/me/models/mt-Q8_0.gguf"), "mt-Q8_0.gguf");
    assert_eq!(translate_name("models/mt.gguf"), "mt.gguf");
    assert_eq!(translate_name("owner/repo"), "owner/repo");
  }

  #[test]
  fn language_routing() {
    let pick = |name| hub::lookup(name).unwrap();
    let downloaded = [
      pick("parakeet-ultra"),
      pick("parakeet-v3"),
      pick("gigaam-v3"),
      pick("whisper-tiny"),
      pick("cohere-v2"),
      pick("moonshine-tiny"),
    ];

    // Omitted/alias model keeps the first CLI-given model when it lists the language.
    let given = [pick("parakeet-v3")];
    let route = |code, diarize, prefer| {
      choose_by_language(&given, &downloaded, code, diarize, prefer).map(|m| m.name)
    };
    assert_eq!(route("en", false, true), Some("parakeet-v3"));
    assert_eq!(route("uk", false, true), Some("parakeet-v3"));
    // When CLI-given models don't list the language, fall back to the lowest-WER downloaded model.
    assert_eq!(route("ja", false, true), Some("cohere-v2"));
    // diarized_json skips Cohere (no word/segment timings) and picks Whisper.
    assert_eq!(route("ja", true, true), Some("whisper-tiny"));
    assert_eq!(route("xx", false, true), None);

    // model=auto picks the lowest-WER downloaded model regardless of CLI order.
    assert_eq!(route("ru", false, false), Some("gigaam-v3"));
    assert_eq!(route("en", false, false), Some("cohere-v2"));
    assert_eq!(route("en", true, false), Some("parakeet-ultra"));

    // Multiple CLI-given models: prefer_given picks the first given model listing the language.
    let multi = [pick("gigaam-v3"), pick("parakeet-v3")];
    assert_eq!(
      choose_by_language(&multi, &downloaded, "en", false, true).map(|m| m.name),
      Some("parakeet-v3")
    );
    assert_eq!(
      choose_by_language(&multi, &downloaded, "ru", false, true).map(|m| m.name),
      Some("gigaam-v3")
    );

    // Ties on unmeasured languages (WER = None) prefer CLI-given models, then catalog order.
    let unmeasured = [pick("whisper-medium"), pick("whisper-large")];
    assert_eq!(
      choose_by_language(&[pick("whisper-large")], &unmeasured, "ja", false, false).map(|m| m.name),
      Some("whisper-large")
    );
    assert_eq!(
      choose_by_language(&[], &unmeasured, "ja", false, false).map(|m| m.name),
      Some("whisper-medium")
    );
  }

  #[test]
  fn language_validation() {
    let langs = ["en", "de", "uk"].map(String::from);
    assert_eq!(check_language("parakeet-ultra", &langs, None), Ok(()));
    assert_eq!(check_language("parakeet-ultra", &langs, Some("en")), Ok(()));
    let err = check_language("parakeet-ultra", &langs, Some("ja")).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("parakeet-ultra"), "{}", err.message);
    assert!(err.message.contains("ja"), "{}", err.message);
    assert!(err.message.contains("en, de, uk"), "{}", err.message);

    let empty: [String; 0] = [];
    let err = check_language("m", &empty, Some("en")).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("no languages"), "{}", err.message);
  }

  #[test]
  fn parses_channel_query_param() {
    let head = |query: &str| Head {
      method: "POST".into(),
      path: "/v1/audio/transcriptions".into(),
      query: query.into(),
      headers: Vec::new(),
    };
    assert_eq!(channel_mode(&head("")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel_mode(&head("channel=")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel_mode(&head("channel=mix")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel_mode(&head("channel=center")).unwrap(), audio::ChannelMode::Center);
    assert_eq!(
      channel_mode(&head("language=en&channel=auto-center")).unwrap(),
      audio::ChannelMode::AutoCenter
    );
    let err = channel_mode(&head("channel=bogus")).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("mix, center, auto-center"), "{}", err.message);
  }

  #[test]
  fn unescapes_form_encoded_query_values() {
    assert_eq!(unescape_query("mjc%2Fmodel.gguf"), "mjc/model.gguf");
    assert_eq!(unescape_query("New+York,Quirk%20Quid"), "New York,Quirk Quid");
    assert_eq!(unescape_query("100%+ok%ZZ"), "100% ok%ZZ");
  }

  #[test]
  fn translate_json_requires_target_language() {
    let err = parse_translate_json(br#"{"text":"hello"}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("\"to\""), "{}", err.message);

    let err = parse_translate_json(br#"{"to":"","text":"hello"}"#, "").unwrap_err();
    assert_eq!(err.status, 400);

    let ok = parse_translate_json(br#"{"text":"hello"}"#, "to=en").unwrap();
    assert_eq!(ok.to, "en");
  }

  #[test]
  fn translate_json_rejects_malformed_or_ambiguous_payloads() {
    let err = parse_translate_json(br#"{not json"#, "to=en").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("invalid JSON"), "{}", err.message);

    let err = parse_translate_json(br#"{"to":"en"}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("text"), "{}", err.message);

    let err = parse_translate_json(br#"{"to":"en","text":"hi","texts":["hi"]}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("only one"), "{}", err.message);

    let err = parse_translate_json(br#"["en"]"#, "to=en").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("object"), "{}", err.message);
  }

  #[test]
  fn translate_json_parses_text_texts_and_cues() {
    let text = parse_translate_json(
      r#"{"to":"en","source":"ru","context":"prev","glossary":["Резидентура=Rezidentura"],"text":"привет"}"#
        .as_bytes(),
      "",
    )
    .unwrap();
    assert_eq!(text.to, "en");
    assert_eq!(text.source.as_deref(), Some("ru"));
    assert_eq!(text.context.as_deref(), Some("prev"));
    assert_eq!(text.glossary, vec![("Резидентура".to_string(), "Rezidentura".to_string())]);
    assert_eq!(text.payload, TranslatePayload::Text("привет".to_string()));

    let texts = parse_translate_json(br#"{"to":"en","texts":["a","b"]}"#, "").unwrap();
    assert_eq!(texts.payload, TranslatePayload::Texts(vec!["a".into(), "b".into()]));

    let cues = parse_translate_json(
      br#"{"to":"en","cues":[{"start_ms":0,"end_ms":1000,"speaker":1,"text":"hi"},{"start_ms":1000,"end_ms":2000,"speaker":null,"text":"yo"}]}"#,
      "",
    )
    .unwrap();
    assert_eq!(
      cues.payload,
      TranslatePayload::Cues(vec![
        TranslateCue { start_ms: 0, end_ms: 1000, speaker: Some(1), text: "hi".into() },
        TranslateCue { start_ms: 1000, end_ms: 2000, speaker: None, text: "yo".into() },
      ])
    );
  }

  #[test]
  fn translate_json_parses_glossary_forms_and_query_fallback() {
    let req = parse_translate_json(
      br#"{"to":"en","text":"hi","glossary":["A=B",["C","D"]]}"#,
      "glossary=E%3DF",
    )
    .unwrap();
    assert_eq!(req.glossary, vec![("A".into(), "B".into()), ("C".into(), "D".into())]);

    let req =
      parse_translate_json(br#"{"to":"en","text":"hi"}"#, "glossary=E%3DF&source=ru").unwrap();
    assert_eq!(req.source.as_deref(), Some("ru"));
    assert_eq!(req.glossary, vec![("E".into(), "F".into())]);

    let err =
      parse_translate_json(br#"{"to":"en","text":"hi","glossary":[{"bad":1}]}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
  }

  #[test]
  fn translate_mode_detects_format() {
    assert_eq!(translate_mode("application/json", None, br#"{"a":1}"#), TranslateHttpMode::Json);
    assert_eq!(translate_mode("", None, br#"  {"a":1}"#), TranslateHttpMode::Json);
    assert_eq!(translate_mode("text/plain", None, b"hello"), TranslateHttpMode::Text);
    assert_eq!(translate_mode("text/vtt; charset=utf-8", None, b"WEBVTT"), TranslateHttpMode::Vtt);
    assert_eq!(
      translate_mode("application/x-subrip", None, b"1\n00:00:00,000 --> 00:00:01,000\nhi\n"),
      TranslateHttpMode::Srt
    );
    assert_eq!(translate_mode("application/json", Some("srt"), br#"{}"#), TranslateHttpMode::Srt);
    assert_eq!(translate_mode("application/json", Some("vtt"), br#"{}"#), TranslateHttpMode::Vtt);
    assert_eq!(translate_mode("application/json", Some("txt"), br#"{}"#), TranslateHttpMode::Text);
  }

  fn short_reply(note: &str) -> Reply {
    Reply { content_type: TEXT, body: String::new(), note: note.to_string() }
  }

  fn short_model() -> &'static ModelInfo {
    hub::lookup("gigaam-v3").unwrap()
  }

  /// A queued job, and the receiver of the reply it will send.
  fn short_job(
    model: &'static ModelInfo,
    samples: usize,
  ) -> (ShortJob, mpsc::Receiver<Res<Reply>>) {
    let (done, reply) = mpsc::sync_channel(1);
    let job = ShortJob {
      model,
      key: None,
      samples,
      work: JobWork::Task(Box::new(|_| Ok(short_reply("")))),
      done,
    };
    (job, reply)
  }

  fn clip_key(language: Option<&str>, hotwords: &[&str]) -> Option<BatchKey> {
    Some(BatchKey {
      language: language.map(str::to_string),
      hotwords: hotwords.iter().map(|s| s.to_string()).collect(),
    })
  }

  /// Two short requests queued for the same model and a similar length run as one batch.
  #[test]
  fn queued_short_requests_batch() {
    let (a, _a) = short_job(short_model(), 16_000);
    let (b, _b) = short_job(short_model(), 17_000);
    let mut queue: VecDeque<_> = [a, b].into();
    let batch = take_batch(&mut queue);
    assert_eq!(batch.len(), 2);
    assert!(queue.is_empty(), "both were taken");
  }

  /// A request that arrives alone runs immediately: no partner is waited for.
  #[test]
  fn a_lone_request_runs_at_once() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = ran.clone();
    let reply = batcher.run(short_model(), 16_000, move |_| {
      flag.store(true, Ordering::Relaxed);
      Ok(short_reply("lone"))
    });
    assert_eq!(reply.unwrap().note, "lone");
    assert!(ran.load(Ordering::Relaxed), "it runs before `run` returns");
  }

  /// Without the opt-in, or for long audio, a request runs on its own thread and takes no lane.
  #[test]
  fn off_or_long_audio_bypasses_the_lane() {
    for (enabled, samples) in [(false, 16_000), (true, SHORT_MAX + 1)] {
      let batcher = Arc::new(ShortBatcher::new(enabled));
      let probe = batcher.clone();
      let seen = Arc::new(Mutex::new(None));
      let record = seen.clone();
      let reply = batcher.run(short_model(), samples, move |_| {
        let lane = probe.lane.lock().unwrap();
        *record.lock().unwrap() = Some((lane.running, lane.queue.len()));
        Ok(short_reply("direct"))
      });
      assert_eq!(reply.unwrap().note, "direct");
      assert_eq!(*seen.lock().unwrap(), Some((false, 0)), "no lane was taken");
    }
  }

  /// Only the same model and a similar length combine; others wait for their own batch.
  #[test]
  fn only_matching_model_and_length_batch() {
    let gigaam = short_model();
    let whisper = hub::lookup("whisper-tiny").unwrap();
    let jobs = [
      short_job(gigaam, 16_000),
      short_job(whisper, 16_000),
      short_job(gigaam, 16_000 + SHORT_SPREAD + 1),
      short_job(gigaam, 17_000),
    ];
    let mut queue: VecDeque<_> = jobs.into_iter().map(|(job, _)| job).collect();
    let batch = take_batch(&mut queue);
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[1].samples, 17_000);
    assert_eq!(queue.len(), 2, "the other model and the far longer clip wait");

    // A clip past `SHORT_MAX` runs alone even when others are queued.
    let (a, _a) = short_job(gigaam, SHORT_MAX + 1);
    let (b, _b) = short_job(gigaam, SHORT_MAX + 1);
    let mut queue: VecDeque<_> = [a, b].into();
    assert_eq!(take_batch(&mut queue).len(), 1);
  }

  /// Every request of a batch gets the same batch number.
  #[test]
  fn a_batch_shares_its_number() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut replies = Vec::new();
    {
      let mut lane = batcher.lane.lock().unwrap();
      lane.running = true;
      for samples in [16_000, 17_000] {
        let seen = seen.clone();
        let (done, reply) = mpsc::sync_channel(1);
        replies.push(reply);
        let task = Box::new(move |id| {
          seen.lock().unwrap().push(id);
          Ok(short_reply(""))
        });
        lane.queue.push_back(ShortJob {
          model: short_model(),
          key: None,
          samples,
          work: JobWork::Task(task),
          done,
        });
      }
    }
    Arc::clone(&batcher).work();
    let ids = seen.lock().unwrap().clone();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1], "one batch");
    assert!(!batcher.lane.lock().unwrap().running, "the lane is freed");
    for reply in replies {
      assert!(reply.recv().unwrap().is_ok());
    }
  }

  /// The request whose reply is ready returns it without running the queued ones on its thread.
  #[test]
  fn a_queued_request_does_not_run_on_the_first_requests_thread() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let model = short_model();
    let (first_thread, second_thread) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None)));
    let (ran, first, second) = (batcher.clone(), first_thread.clone(), second_thread.clone());
    let (ran_tx, ran_rx) = mpsc::channel();
    let queued = Arc::new(Mutex::new(None));
    let wait = queued.clone();
    let reply = batcher.run(model, 16_000, move |_| {
      *first.lock().unwrap() = Some(std::thread::current().id());
      let batcher = ran.clone();
      let second = second.clone();
      let spawned = std::thread::spawn(move || {
        batcher.run(model, 17_000, move |_| {
          *second.lock().unwrap() = Some(std::thread::current().id());
          ran_tx.send(()).unwrap();
          Ok(short_reply("second"))
        })
      });
      // Wait until the second request is queued, so it cannot take the lane itself.
      let deadline = std::time::Instant::now() + Duration::from_secs(5);
      while ran.lane.lock().unwrap().queue.is_empty() {
        assert!(std::time::Instant::now() < deadline, "second request never queued");
        std::thread::yield_now();
      }
      *wait.lock().unwrap() = Some(spawned);
      Ok(short_reply("first"))
    });
    assert_eq!(reply.unwrap().note, "first");
    ran_rx.recv_timeout(Duration::from_secs(10)).expect("the queued request runs");
    let first = first_thread.lock().unwrap().unwrap();
    let second = second_thread.lock().unwrap().unwrap();
    assert_ne!(first, second, "the worker ran the queued request");
    queued.lock().unwrap().take().unwrap().join().unwrap().unwrap();
  }

  /// Spread is bounded across the whole batch (min to max), not just from the oldest request.
  #[test]
  fn batch_spread_checks_min_to_max() {
    let model = &crate::hub::MODELS[0];
    let mut queue = VecDeque::new();
    for samples in [3 * 16_000, 16_000, 5 * 16_000] {
      let (done, _) = std::sync::mpsc::sync_channel(1);
      queue.push_back(ShortJob {
        model,
        key: None,
        samples,
        work: JobWork::Task(Box::new(|_| Ok(short_reply("ok")))),
        done,
      });
    }
    let batch = take_batch(&mut queue);
    let lens: Vec<usize> = batch.iter().map(|j| j.samples).collect();
    assert_eq!(lens, vec![3 * 16_000, 16_000]);
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].samples, 5 * 16_000);
  }

  /// Rolling staging buffers grow geometrically up to `limit` without doubling to 2× `limit`.
  #[test]
  fn extend_capped_never_doubles_past_limit() {
    let limit = 3_840_000usize; // 2 * 120s * 16 kHz = 15.36 MiB of f32
    let chunk = vec![0.25f32; 16_000];
    let mut buf = Vec::new();
    for _ in 0..(limit / chunk.len()) {
      extend_capped(&mut buf, &chunk, Some(limit));
    }
    assert_eq!(buf.len(), limit);
    assert!(buf.capacity() <= limit, "capacity {} exceeded limit {limit}", buf.capacity());
  }

  /// Upload concurrency gate admits up to `limit` holders and releases slots on drop.
  #[test]
  fn upload_gate_bounds_concurrency_and_releases() {
    let counter = AtomicUsize::new(0);
    let a = try_acquire_slot(&counter, 2).expect("slot 1");
    let b = try_acquire_slot(&counter, 2).expect("slot 2");
    assert!(try_acquire_slot(&counter, 2).is_none());
    drop(a);
    let _c = try_acquire_slot(&counter, 2).expect("slot released");
    assert!(try_acquire_slot(&counter, 2).is_none());
    drop((b, _c));
    assert_eq!(counter.load(Ordering::Relaxed), 0);
  }

  /// Only `1`, `true` or `yes`, any case, turn the opt-in on.
  #[test]
  fn batch_short_opt_in_is_strict() {
    for on in ["1", "true", "TRUE", " yes "] {
      assert!(batch_short(Some(on)), "{on}");
    }
    for off in ["", "0", "false", "off", "no", "on", "y", "2", "truee"] {
      assert!(!batch_short(Some(off)), "{off}");
    }
    assert!(!batch_short(None));
  }

  /// Clips with different language hints or hotwords never share one GPU batch.
  #[test]
  fn batch_separates_mismatched_language_or_hotwords() {
    let model = hub::lookup("moss-transcribe").unwrap();
    let mk = |key, samples| {
      let (done, _) = mpsc::sync_channel(1);
      ShortJob { model, key, samples, work: JobWork::Task(Box::new(|_| Ok(short_reply("")))), done }
    };
    let mut queue: VecDeque<_> = [
      mk(clip_key(Some("en"), &[]), 16_000),
      mk(clip_key(Some("ru"), &[]), 16_000),
      mk(clip_key(Some("en"), &["wavo"]), 16_000),
      mk(None, 16_000),
      mk(clip_key(Some("en"), &[]), 17_000),
    ]
    .into();
    let batch = take_batch(&mut queue);
    let lens: Vec<usize> = batch.iter().map(|j| j.samples).collect();
    assert_eq!(lens, vec![16_000, 17_000]);
    assert_eq!(queue.len(), 3, "mismatched lang, hotwords, and untagged task wait");
  }

  /// `run_group` calls the batch executor once for 2+ items and uses the single path for 1 item.
  #[test]
  fn run_group_batches_multiple_and_skips_for_single() {
    let batch_calls = AtomicUsize::new(0);
    let single_calls = AtomicUsize::new(0);

    let (tx0, rx0) = mpsc::sync_channel(1);
    run_group(
      vec![("solo", tx0)],
      |item| {
        single_calls.fetch_add(1, Ordering::Relaxed);
        Ok(short_reply(item))
      },
      |_| {
        batch_calls.fetch_add(1, Ordering::Relaxed);
        vec![]
      },
    );
    assert_eq!(rx0.recv().unwrap().unwrap().note, "solo");
    assert_eq!(single_calls.load(Ordering::Relaxed), 1);
    assert_eq!(batch_calls.load(Ordering::Relaxed), 0);

    let (tx1, rx1) = mpsc::sync_channel(1);
    let (tx2, rx2) = mpsc::sync_channel(1);
    let (tx3, rx3) = mpsc::sync_channel(1);
    run_group(
      vec![("a", tx1), ("b", tx2), ("c", tx3)],
      |_| {
        single_calls.fetch_add(1, Ordering::Relaxed);
        Ok(short_reply("bad"))
      },
      |items| {
        batch_calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(items.len(), 3);
        items.iter().map(|s| Ok(short_reply(s))).collect()
      },
    );
    assert_eq!(rx1.recv().unwrap().unwrap().note, "a");
    assert_eq!(rx2.recv().unwrap().unwrap().note, "b");
    assert_eq!(rx3.recv().unwrap().unwrap().note, "c");
    assert_eq!(single_calls.load(Ordering::Relaxed), 1);
    assert_eq!(batch_calls.load(Ordering::Relaxed), 1);
  }

  /// If the worker exits via panic, `WorkerGuard` frees the lane and fails every queued caller.
  #[test]
  fn worker_guard_releases_lane_and_drains_queue_on_unwind() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let (job, rx) = short_job(short_model(), 16_000);
    {
      let mut lane = batcher.lane.lock().unwrap();
      lane.running = true;
      lane.queue.push_back(job);
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
      let _guard = WorkerGuard { batcher: &batcher, active: true };
      panic!("simulated worker panic");
    }));
    assert!(res.is_err());
    let lane = batcher.lane.lock().unwrap();
    assert!(!lane.running, "lane must be released on unwind");
    assert!(lane.queue.is_empty(), "queued callers must be drained");
    drop(lane);
    let Err(err) = rx.recv().unwrap() else { panic!("expected 500 error") };
    assert_eq!(err.status, 500);
  }
}
