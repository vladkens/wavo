// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Custom models: GGUFs of the families wavo runs from repositories of their own, given by a
//! link. The cache is their record: a model is a GGUF in a repository's snapshot that passes
//! `Model::load`'s checks, the newest revision of each file.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use super::cache::{Pin, hex};
use super::link::{self, Link};
use super::{Hub, MODELS, ModelInfo};
use crate::gguf::{self, Gguf};
use crate::{Error, Facts, Result};

/// What a custom model's [`ModelInfo`] holds beyond the public fields.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Custom {
  pub(super) repo: &'static str,
  pub(super) file: &'static str,
  pub(super) variant: &'static str,
  pub(super) base: Option<&'static ModelInfo>,
  pub(super) hotwords: bool,
  pub(super) word_times: bool,
  pub(super) neural_engine: bool,
  pub(super) speakers: bool,
}

/// The custom models made in this process, each once: a `ModelInfo` is `&'static`, so a custom
/// one is leaked, a few hundred bytes per distinct file.
static MADE: Mutex<Vec<&'static ModelInfo>> = Mutex::new(Vec::new());

type CheckedEntry = (u64, Option<SystemTime>, std::result::Result<&'static ModelInfo, String>);

/// The cache's files checked in this process, by path, size, and mtime: their model or error.
static CHECKED: LazyLock<Mutex<HashMap<PathBuf, CheckedEntry>>> =
  LazyLock::new(|| Mutex::new(HashMap::new()));

/// The custom model of the pinned file whose header gave `facts`.
pub(super) fn model(pin: &Pin, facts: Facts) -> &'static ModelInfo {
  let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
  let same = |m: &&&ModelInfo| {
    m.custom.is_some_and(|c| c.repo == pin.repo && c.file == pin.file)
      && (m.commit, m.sha256, m.size) == (&pin.commit, &pin.sha256, pin.size)
  };
  if let Some(m) = made.iter().find(same) {
    return m;
  }

  let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
  let variant = match facts.variant {
    // transcribe.cpp names Parakeet's variants without the family.
    Some(v) if facts.arch == "parakeet" && !v.starts_with("parakeet") => format!("parakeet-{v}"),
    Some(v) => v,
    None => facts.title.unwrap_or(facts.arch.clone()),
  };
  let base = MODELS.iter().find(|m| m.full_name.eq_ignore_ascii_case(&variant));
  let (langs, languages) = match base {
    Some(b) if b.langs.iter().eq(&facts.languages) => (b.langs, b.languages),
    _ => {
      let codes: Vec<&'static str> = facts.languages.into_iter().map(leak).collect();
      let n = codes.len();
      let languages = match n {
        0 => "languages not listed".to_string(),
        1..=5 => codes.join(", "),
        _ => format!("{n} languages"),
      };
      (&*Box::leak(codes.into_boxed_slice()), leak(languages))
    }
  };
  let name = leak(format!("{}/{}", pin.repo, pin.file));
  let owner = leak(pin.repo.split('/').next().unwrap_or_default().into());
  let custom = Custom {
    repo: leak(pin.repo.clone()),
    file: leak(pin.file.clone()),
    variant: leak(variant),
    base,
    hotwords: facts.hotwords,
    word_times: facts.word_times,
    neural_engine: facts.neural_engine,
    speakers: facts.speakers,
  };
  let m = Box::leak(Box::new(ModelInfo {
    name,
    owner,
    full_name: name,
    size: pin.size,
    languages,
    langs,
    punctuated: facts.punctuated,
    family: family(&facts.arch),
    maker: owner,
    card: leak(format!("https://huggingface.co/{}", pin.repo)),
    commit: leak(pin.commit.clone()),
    sha256: leak(pin.sha256.clone()),
    custom: Some(Box::leak(Box::new(custom))),
  }));
  made.push(m);
  m
}

/// The family's name in [`ModelInfo::family`] of a `general.architecture` wavo runs.
fn family(arch: &str) -> &'static str {
  match arch {
    "gigaam" => "GigaAM",
    "parakeet" => "Parakeet",
    "whisper" => "Whisper",
    "moonshine" => "Moonshine",
    "cohere_v2" => "Cohere",
    "qwen3_asr" => "Qwen3-ASR",
    "moss_transcribe_diarize" => "MOSS",
    "canary_qwen" => "Canary-Qwen",
    _ => "Other",
  }
}

/// `Model::load`'s checks of a file's header, its architecture first from the first 64 KiB: an
/// LLM's vocabulary takes megabytes.
pub(super) fn check(path: &Path) -> Result<Facts> {
  let mut first = Vec::new();
  let mut file = File::open(path)?;
  let len = file.metadata()?.len();
  file.by_ref().take(64 << 10).read_to_end(&mut first)?;
  if let Some(arch) = gguf::peek(&first, len, "general.architecture") {
    crate::supported(&arch)?;
  }
  crate::check(Gguf::open(path)?)
}

/// The built-in model a link gives: its repository, or its file in it, at any revision.
pub(super) fn built_in(l: &Link) -> Option<&'static ModelInfo> {
  let file = |m: &ModelInfo| l.file.as_ref().is_none_or(|f| *f == m.file());
  MODELS.iter().find(|m| m.repo().eq_ignore_ascii_case(&l.repo) && file(m))
}

/// A GGUF of a repository in the cache: its path in the repository, the commit of its snapshot
/// and the file there.
pub(super) struct Cached {
  pub(super) file: String,
  pub(super) commit: String,
  pub(super) path: PathBuf,
}

impl Hub {
  /// The repositories in the cache, `<owner>/<name>`.
  fn repos(&self) -> Vec<String> {
    let dirs = fs::read_dir(&self.root).into_iter().flatten().flatten();
    let names = dirs.filter_map(|d| d.file_name().into_string().ok());
    let repo = |n: String| {
      let (owner, name) = n.strip_prefix("models--")?.split_once("--")?;
      (link::segment(owner) && link::segment(name)).then(|| format!("{owner}/{name}"))
    };
    names.filter_map(repo).collect()
  }

  /// The GGUFs of `repo` in the cache other than a built-in model's, the newest revision of each
  /// by when its snapshot linked it, or of `commit` only; sorted by file.
  pub(super) fn cached(&self, repo: &str, commit: Option<&str>) -> Vec<Cached> {
    let built_in =
      |file: &str| MODELS.iter().any(|m| m.repo().eq_ignore_ascii_case(repo) && m.file() == file);
    let mut found: Vec<(Cached, std::time::SystemTime)> = Vec::new();
    for snapshot in self.snapshots(repo) {
      let Some(at) = snapshot.file_name().and_then(|n| n.to_str()).map(String::from) else {
        continue;
      };
      if !hex(&at, &[40]) || commit.is_some_and(|c| c != at) {
        continue;
      }

      for (file, path) in ggufs(&snapshot, "", 0) {
        let Ok(when) = path.symlink_metadata().and_then(|m| m.modified()) else { continue };
        if built_in(&file) || !path.is_file() {
          continue;
        }

        match found.iter_mut().find(|(c, _)| c.file == file) {
          Some(newest) if newest.1 >= when => {}
          Some(newest) => *newest = (Cached { file, commit: at.clone(), path }, when),
          None => found.push((Cached { file, commit: at.clone(), path }, when)),
        }
      }
    }
    let mut found: Vec<Cached> = found.into_iter().map(|(c, _)| c).collect();
    found.sort_by(|a, b| a.file.cmp(&b.file));
    found
  }

  /// The custom model of a cached file, checked once per process per `(size, modified)`.
  pub(super) fn custom(&self, repo: &str, c: &Cached) -> Option<&'static ModelInfo> {
    self.custom_result(repo, c).ok()
  }

  /// Like [`Self::custom`], keeping the rejection reason so callers do not re-check bad GGUFs.
  fn custom_result(
    &self,
    repo: &str,
    c: &Cached,
  ) -> std::result::Result<&'static ModelInfo, String> {
    let meta = fs::metadata(&c.path).map_err(|e| format!("{}: {e}", c.path.display()))?;
    let (size, modified) = (meta.len(), meta.modified().ok());
    let checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((s, m, result)) = checked.get(&c.path)
      && *s == size
      && *m == modified
    {
      return result.clone();
    }
    drop(checked);

    // The blob's name is the file's SHA-256, unless symlinks are off (Windows without developer
    // mode) and the blob itself is in the snapshot.
    let target = fs::read_link(&c.path).ok();
    let sha256 = target.as_ref().and_then(|t| t.file_name()?.to_str()).filter(|h| hex(h, &[64]));
    let pin = Pin {
      repo: repo.into(),
      file: c.file.clone(),
      commit: c.commit.clone(),
      sha256: sha256.unwrap_or_default().into(),
      size,
    };
    let result = match check(&c.path) {
      Ok(facts) => Ok(model(&pin, facts)),
      Err(Error::Model(s)) => Err(s),
      Err(e) => Err(e.to_string()),
    };
    let mut checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((s, m, existing)) = checked.get(&c.path)
      && *s == size
      && *m == modified
    {
      return existing.clone();
    }
    checked.insert(c.path.clone(), (size, modified, result.clone()));
    result
  }

  /// The custom models in the cache, with their files, sorted by name.
  pub(super) fn customs(&self) -> Vec<(&'static ModelInfo, PathBuf)> {
    let mut all = Vec::new();
    for repo in self.repos() {
      for c in self.cached(&repo, None) {
        all.extend(self.custom(&repo, &c).map(|m| (m, c.path)));
      }
    }
    all.sort_by(|a, b| a.0.name.cmp(b.0.name));
    all
  }

  /// The custom model a link gives, from the cache: its file, else the one model of its
  /// repository.
  pub(super) fn cached_model(&self, l: &Link, name: &str) -> Result<&'static ModelInfo> {
    // Repository names ignore case on the Hub: the cache's spelling, which the Hub's id gave.
    let repos = self.repos();
    let same = |r: &&String| r.eq_ignore_ascii_case(&l.repo);
    let repo = repos.iter().find(|r| **r == l.repo).or_else(|| repos.iter().find(same));
    let repo = repo.unwrap_or(&l.repo);
    // The default branch, as a name without a revision gives it, is the newest one cached.
    let commit = l.rev.as_deref().filter(|r| hex(r, &[40]));
    if let Some(r) = moving(l) {
      let why = format!("{name}: {r} is no commit, and only the Hub knows which one it is");
      return Err(super::not_found(why));
    }
    let files = self.cached(repo, commit);
    let missing = || Err(super::not_found(format!("{name} is not in {self}")));
    if let Some(file) = &l.file {
      let Some(c) = files.iter().find(|c| c.file == *file) else { return missing() };
      return self.custom_result(repo, c).map_err(Error::Model);
    }

    let models: Vec<_> = files.iter().filter_map(|c| self.custom(repo, c)).collect();
    match models[..] {
      [] => missing(),
      [m] => Ok(m),
      _ => {
        let names: Vec<&str> = models.iter().map(|m| m.name).collect();
        let n = names.len();
        Err(Error::Hub(format!(
          "{name} has {n} models in {self}: name one of {}",
          names.join(", ")
        )))
      }
    }
  }
}

/// A link's revision that only the Hub can pin: another branch than `main`, a tag or a short
/// commit.
pub(super) fn moving(l: &Link) -> Option<&str> {
  l.rev.as_deref().filter(|r| *r != "main" && !hex(r, &[40]))
}

/// The `.gguf` files under `dir`, by their path from the snapshot (`prefix`), at most 8 folders
/// deep.
fn ggufs(dir: &Path, prefix: &str, depth: usize) -> Vec<(String, PathBuf)> {
  let entries = fs::read_dir(dir).into_iter().flatten().flatten();
  let mut out = Vec::new();
  for e in entries {
    let Ok(name) = e.file_name().into_string() else { continue };
    let (path, rel) = (e.path(), format!("{prefix}{name}"));
    if e.file_type().is_ok_and(|t| t.is_dir()) && depth < 8 {
      out.extend(ggufs(&path, &format!("{rel}/"), depth + 1));
    } else if name.to_ascii_lowercase().ends_with(".gguf") {
      out.push((rel, path));
    }
  }
  out
}

#[cfg(test)]
pub(super) mod tests {
  use std::io::{BufRead, BufReader, Write};
  use std::net::{TcpListener, TcpStream};
  use std::ops::ControlFlow;
  use std::sync::{Arc, Mutex};

  use super::super::sha256::Sha256;
  use super::super::{Progress, cache};
  use super::*;
  use crate::gguf::tests::Builder;

  /// A GigaAM CTC model of one block of 32 channels, for Russian, its tensors zeros: the smallest
  /// GGUF `Model::load`'s checks pass.
  pub(in crate::hub) fn gigaam() -> Vec<u8> {
    let tokens = [" ", "а", "б", "в", "<blank>"];
    let mut b = Builder::default()
      .str("general.architecture", "gigaam")
      .str("general.name", "GigaAM v3 CTC")
      .strs("general.languages", &["ru"])
      .str("stt.variant", "gigaam-v3-ctc")
      .str("stt.gigaam.head_kind", "ctc")
      .str("tokenizer.ggml.model", "char")
      .u32("tokenizer.ggml.blank_token_id", 4)
      .u32("stt.gigaam.encoder.n_layers", 1)
      .u32("stt.gigaam.encoder.d_model", 32)
      .u32("stt.gigaam.encoder.n_heads", 2)
      .u32("stt.gigaam.encoder.d_ff", 64)
      .u32("stt.gigaam.encoder.conv_kernel", 5)
      .u32("stt.gigaam.encoder.subsampling_factor", 4)
      .u32("stt.gigaam.encoder.subs_kernel_size", 5)
      .u32("stt.gigaam.encoder.pos_emb_max_len", 5000)
      .u32("stt.gigaam.encoder.feat_in", 64)
      .str("stt.gigaam.encoder.self_attention_model", "rotary")
      .str("stt.gigaam.encoder.conv_norm_type", "layer_norm")
      .u32("stt.gigaam.head.feat_in", 32)
      .u32("stt.gigaam.head.num_classes", 5)
      .str("stt.frontend.type", "mel")
      .u32("stt.frontend.num_mels", 64)
      .u32("stt.frontend.sample_rate", 16000)
      .u32("stt.frontend.n_fft", 320)
      .u32("stt.frontend.win_length", 320)
      .u32("stt.frontend.hop_length", 160)
      .str("stt.frontend.window", "hann_periodic")
      .str("stt.frontend.normalize", "none")
      .f32("stt.frontend.dither", 0.0)
      .f32("stt.frontend.pre_emphasis", 0.0)
      .f32("stt.frontend.f_min", 0.0)
      .f32("stt.frontend.f_max", 8000.0)
      .bool("stt.frontend.center", false)
      .str("stt.frontend.mel_norm", "htk")
      .f32("stt.frontend.log_clamp_min", 1e-9)
      .f32("stt.frontend.log_clamp_max", 1e9)
      .strs("tokenizer.ggml.tokens", &tokens)
      .i32s("tokenizer.ggml.token_type", &[1, 1, 1, 1, 3])
      .tensor("frontend.mel_filterbank", &[161, 64])
      .tensor("frontend.window", &[320])
      .tensor("enc.pre_encode.conv.0.weight", &[5, 64, 32])
      .tensor("enc.pre_encode.conv.0.bias", &[32])
      .tensor("enc.pre_encode.conv.2.weight", &[5, 32, 32])
      .tensor("enc.pre_encode.conv.2.bias", &[32]);
    let (d, ff) = (32, 64);
    let block: &[(&str, &[usize])] = &[
      ("norm_ff1.weight", &[d]),
      ("norm_ff1.bias", &[d]),
      ("ff1.linear1.weight", &[d, ff]),
      ("ff1.linear1.bias", &[ff]),
      ("ff1.linear2.weight", &[ff, d]),
      ("ff1.linear2.bias", &[d]),
      ("norm_conv.weight", &[d]),
      ("norm_conv.bias", &[d]),
      ("conv.pointwise1.weight", &[1, d, 2 * d]),
      ("conv.pointwise1.bias", &[2 * d]),
      ("conv.depthwise.weight", &[5, 1, d]),
      ("conv.depthwise.bias", &[d]),
      ("conv.ln.weight", &[d]),
      ("conv.ln.bias", &[d]),
      ("conv.pointwise2.weight", &[1, d, d]),
      ("conv.pointwise2.bias", &[d]),
      ("norm_attn.weight", &[d]),
      ("norm_attn.bias", &[d]),
      ("attn.linear_q.weight", &[d, d]),
      ("attn.linear_q.bias", &[d]),
      ("attn.linear_k.weight", &[d, d]),
      ("attn.linear_k.bias", &[d]),
      ("attn.linear_v.weight", &[d, d]),
      ("attn.linear_v.bias", &[d]),
      ("attn.linear_out.weight", &[d, d]),
      ("attn.linear_out.bias", &[d]),
      ("norm_ff2.weight", &[d]),
      ("norm_ff2.bias", &[d]),
      ("ff2.linear1.weight", &[d, ff]),
      ("ff2.linear1.bias", &[ff]),
      ("ff2.linear2.weight", &[ff, d]),
      ("ff2.linear2.bias", &[d]),
      ("norm_out.weight", &[d]),
      ("norm_out.bias", &[d]),
    ];
    for (name, dims) in block {
      b = b.tensor(&format!("enc.blocks.0.{name}"), dims);
    }
    b.tensor("head.ctc.weight", &[1, d, 5]).tensor("head.ctc.bias", &[5]).build()
  }

  /// [`gigaam`] with more data after it, so that a read of its header alone shows.
  fn padded(languages: &[&str]) -> Vec<u8> {
    let mut f = gigaam();
    // `general.languages` is the third key: rewrite it in place, the same length.
    let at = f.windows(2).position(|w| w == b"ru").unwrap();
    assert_eq!(languages.concat().len(), 2);
    f[at..at + 2].copy_from_slice(languages[0].as_bytes());
    f.resize(f.len() + (1 << 20), 0);
    f
  }

  /// An LLM's GGUF: another architecture, a vocabulary of megabytes, a Q4_K tensor.
  fn llm() -> Vec<u8> {
    let vocab: Vec<String> = (0..200_000).map(|i| format!("token{i}")).collect();
    let vocab: Vec<&str> = vocab.iter().map(String::as_str).collect();
    Builder::default()
      .str("general.architecture", "llama")
      .strs("tokenizer.ggml.tokens", &vocab)
      .raw("token_embd.weight", &[256, 1], 12, vec![0; 144])
      .build()
  }

  /// A file of a repository on the mock Hub: its path, bytes, and whether it is in LFS.
  struct File(&'static str, Vec<u8>, bool);

  struct Repo {
    id: &'static str,
    commit: String,
    files: Vec<File>,
  }

  fn sha256(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.hex()
  }

  /// A Hub on a local port that answers as huggingface.co does: the API's file list, HEAD of
  /// `resolve/` with a redirect to its CDN, and the CDN's Range reads. Returns its endpoint and
  /// the requests, `METHOD path range`.
  fn mock_hub(repos: Vec<Repo>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let (repos, seen, base) = (Arc::new(repos), log.clone(), endpoint.clone());
    std::thread::spawn(move || {
      for stream in listener.incoming() {
        let (repos, seen, base) = (repos.clone(), seen.clone(), base.clone());
        std::thread::spawn(move || answer(stream.unwrap(), &repos, &seen, &base));
      }
    });
    (endpoint, log)
  }

  fn answer(mut stream: TcpStream, repos: &[Repo], log: &Mutex<Vec<String>>, base: &str) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut lines = Vec::new();
    loop {
      let mut line = String::new();
      if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
        break;
      }
      lines.push(line.trim().to_string());
    }
    let Some(first) = lines.first() else { return };
    let mut words = first.split(' ');
    let (method, target) = (words.next().unwrap().to_string(), words.next().unwrap().to_string());
    let range =
      (lines.iter()).find_map(|l| l.to_lowercase().strip_prefix("range: bytes=").map(String::from));
    log.lock().unwrap().push(format!("{method} {target} {}", range.clone().unwrap_or_default()));

    let path = target.split('?').next().unwrap();
    let repo = |id: &str| repos.iter().find(|r| r.id.eq_ignore_ascii_case(id));
    let (status, headers, body): (&str, String, Vec<u8>) = if let Some(api) =
      path.strip_prefix("/api/models/")
    {
      let parts: Vec<&str> = api.split('/').collect();
      let rev = parts.get(3).map(|r| r.replace("%2F", "/"));
      match repo(&parts[..2].join("/")) {
        None => (
          "401 Unauthorized",
          String::new(),
          br#"{"error":"Invalid username or password."}"#.into(),
        ),
        Some(r)
          if rev.as_ref().is_some_and(|v| !["main", "v1", &r.commit].contains(&v.as_str())) =>
        {
          let body = format!(r#"{{"error":"Invalid rev id: {}"}}"#, rev.unwrap());
          ("404 Not Found", String::new(), body.into_bytes())
        }
        Some(r) => {
          let files: Vec<String> = (r.files.iter())
            .map(|File(name, bytes, lfs)| {
              let lfs = match lfs {
                true => format!(
                  r#", "lfs": {{"sha256": "{}", "size": {}, "pointerSize": 134}}"#,
                  sha256(bytes),
                  bytes.len()
                ),
                false => String::new(),
              };
              format!(r#"{{"rfilename": "{name}", "size": {}{lfs}}}"#, bytes.len())
            })
            .collect();
          let body = format!(
            r#"{{"id": "{}", "sha": "{}", "gated": false, "siblings": [{}]}}"#,
            r.id,
            r.commit,
            files.join(", ")
          );
          ("200 OK", String::new(), body.into_bytes())
        }
      }
    } else if let Some(hash) = path.strip_prefix("/cdn/") {
      let file = repos.iter().flat_map(|r| &r.files).find(|f| sha256(&f.1) == hash).unwrap();
      let len = file.1.len();
      match range.as_deref().and_then(|r| r.split_once('-')) {
        Some((from, to)) => {
          let from: usize = from.parse().unwrap();
          let to = to.parse::<usize>().map_or(len, |t| (t + 1).min(len));
          let headers = format!("Content-Range: bytes {from}-{}/{len}\r\n", to - 1);
          ("206 Partial Content", headers, file.1[from..to].to_vec())
        }
        None => ("200 OK", String::new(), file.1.clone()),
      }
    } else {
      // HEAD /<owner>/<repo>/resolve/<commit>/<file>
      let parts: Vec<&str> = path.trim_start_matches('/').splitn(5, '/').collect();
      let r = repo(&parts[..2].join("/")).filter(|r| r.commit == parts[3]);
      match r.and_then(|r| r.files.iter().find(|f| f.0 == parts[4]).map(|f| (r, f))) {
        Some((r, File(_, bytes, _))) => {
          let sha = sha256(bytes);
          let headers = format!(
            "X-Repo-Commit: {}\r\nX-Linked-Etag: \"{sha}\"\r\nX-Linked-Size: {}\r\nLocation: {base}/cdn/{sha}\r\n",
            r.commit,
            bytes.len()
          );
          ("302 Found", headers, Vec::new())
        }
        None => ("404 Not Found", String::new(), Vec::new()),
      }
    };
    let length = if method == "HEAD" { 0 } else { body.len() };
    let head = format!(
      "HTTP/1.1 {status}\r\n{headers}Content-Length: {length}\r\nConnection: close\r\n\r\n"
    );
    let _ = stream.write_all(head.as_bytes());
    if method != "HEAD" {
      let _ = stream.write_all(&body);
    }
  }

  fn repos() -> Vec<Repo> {
    let commit = |c: char| c.to_string().repeat(40);
    let mut broken = gigaam();
    let at = broken.windows(15).position(|w| w == b"head.ctc.weight").unwrap();
    broken[at] = b'x'; // the head goes missing
    vec![
      Repo {
        id: "Org/Two",
        commit: commit('a'),
        files: vec![
          File("README.md", b"# two".to_vec(), false),
          File("a.gguf", padded(&["ru"]), true),
          File("q8/b.gguf", padded(&["kk"]), true),
        ],
      },
      Repo { id: "org/llm", commit: commit('b'), files: vec![File("llm.gguf", llm(), true)] },
      Repo {
        id: "org/none",
        commit: commit('c'),
        files: vec![File("README.md", b"x".into(), false)],
      },
      Repo {
        id: "org/odd",
        commit: commit('d'),
        files: vec![File("git.gguf", gigaam(), false), File("broken.gguf", broken, true)],
      },
    ]
  }

  /// A cache of its own, talking to a mock Hub of `repos()` on this thread.
  fn hub(name: &str) -> (Hub, Arc<Mutex<Vec<String>>>) {
    let (endpoint, log) = mock_hub(repos());
    cache::TEST_HUB.set(Some(endpoint));
    let root = std::env::temp_dir().join(format!("wavo-custom-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    (Hub::at(root).prepare(false), log)
  }

  fn error(hub: &Hub, link: &str) -> String {
    hub.inspect(link).unwrap_err().to_string()
  }

  #[test]
  fn family_names_each_architecture() {
    assert_eq!(family("gigaam"), "GigaAM");
    assert_eq!(family("qwen3_asr"), "Qwen3-ASR");
    assert_eq!(family("canary_qwen"), "Canary-Qwen");
    assert_eq!(family("moss_transcribe_diarize"), "MOSS");
    assert_eq!(family("cohere_v2"), "Cohere");
  }

  #[test]
  fn inspects_before_downloading() {
    let (hub, log) = hub("inspect");
    let found = hub.inspect("https://huggingface.co/org/two").unwrap();
    assert_eq!(found.len(), 2, "README.md is no model");
    let (a, b) = (&found[0], &found[1]);
    assert_eq!(
      (a.repo.as_str(), a.commit.as_str(), a.file.as_str()),
      ("Org/Two", &*"a".repeat(40), "a.gguf")
    );
    assert_eq!((b.file.as_str(), b.size), ("q8/b.gguf", padded(&["kk"]).len() as u64));
    let m = a.model.as_ref().unwrap();
    assert_eq!(
      (m.name, m.full_name, m.owner, m.maker),
      ("Org/Two/a.gguf", "Org/Two/a.gguf", "Org", "Org")
    );
    assert_eq!(
      (m.repo(), m.file(), m.card),
      ("Org/Two".into(), "a.gguf".into(), "https://huggingface.co/Org/Two")
    );
    assert_eq!(
      (m.family, m.variant(), m.base().map(|b| b.name)),
      ("GigaAM", "gigaam-v3-ctc", Some("gigaam-v3-ctc"))
    );
    assert_eq!(
      (m.languages, m.langs),
      ("Russian", &["ru"][..]),
      "its base model's, as the codes are"
    );
    assert!(m.custom() && !m.punctuated && m.word_times() && !m.hotwords() && m.neural_engine());
    assert!(!m.diarization() && !m.vad() && m.wer("ru").is_none() && m.speed().is_none());
    let m = b.model.as_ref().unwrap();
    assert_eq!((m.languages, m.langs), ("kk", &["kk"][..]));
    // The headers alone came: well under the files' 1 MiB of data each.
    let read: usize = log.lock().unwrap().iter().filter(|l| l.starts_with("GET /cdn/")).count();
    assert_eq!(read, 2, "one Range request per header: {:?}", log.lock().unwrap());
    assert!(log.lock().unwrap().iter().any(|l| l.ends_with("0-262143")));

    // Each form of a link; the same file gives the same `&'static ModelInfo`.
    let one = |link: &str| {
      let found = hub.inspect(link).unwrap();
      assert_eq!(found.len(), 1, "{link}");
      found.into_iter().next().unwrap().model.unwrap()
    };
    let a = a.model.as_ref().unwrap();
    assert!(std::ptr::eq(one("org/two/a.gguf"), *a));
    assert!(std::ptr::eq(one("https://hf.co/org/two/blob/main/a.gguf"), *a));
    assert!(std::ptr::eq(
      one(&format!("huggingface.co/org/two/resolve/{}/a.gguf", "a".repeat(40))),
      *a
    ));
    assert_eq!(one("https://huggingface.co/org/two/blob/main/q8/b.gguf").langs, ["kk"]);
    assert_eq!(
      hub
        .inspect(&format!("https://huggingface.co/org/two/tree/{}", "a".repeat(40)))
        .unwrap()
        .len(),
      2
    );

    // A built-in model by name or by its repository, without the network.
    let before = log.lock().unwrap().len();
    let builtin = hub.inspect("https://huggingface.co/handy-computer/gigaam-v3-ctc-gguf").unwrap();
    assert_eq!(builtin[0].model.as_ref().unwrap().name, "gigaam-v3-ctc");
    assert_eq!(hub.inspect("gigaam-v4").unwrap()[0].file, "gigaam-v4-e2e-rnnt-Q8_0.gguf");
    assert_eq!(log.lock().unwrap().len(), before);
    assert!(cache::hex(&builtin[0].commit, &[40]));
    assert!(error(&hub, "gigam-v3").contains("did you mean gigaam-v3?"));
  }

  #[test]
  fn tells_why_a_file_doesnt_run() {
    let (hub, log) = hub("unsupported");
    let found = hub.inspect("org/llm").unwrap();
    let e = found[0].model.as_ref().unwrap_err().to_string();
    assert!(e.contains(r#"general.architecture is "llama""#), "{e}");
    // Its vocabulary of 3 MB stays on the Hub: the architecture came in the first read.
    let reads: Vec<String> =
      log.lock().unwrap().iter().filter(|l| l.starts_with("GET /cdn/")).cloned().collect();
    assert_eq!(reads.len(), 1, "{reads:?}");

    let found = hub.inspect("org/odd").unwrap();
    let why: Vec<String> =
      found.iter().map(|f| f.model.as_ref().unwrap_err().to_string()).collect();
    assert_eq!(why[0], "invalid model: missing tensor head.ctc.weight", "broken.gguf");
    assert_eq!(why[1], "git.gguf: not in Git LFS, so without a SHA-256");

    assert!(error(&hub, "org/none").contains("org/none has no .gguf file at its default branch"));
    assert!(error(&hub, "org/two/c.gguf").contains("Org/Two has no c.gguf at its default branch"));
    let e = error(&hub, "https://huggingface.co/org/two/tree/v9");
    assert_eq!(e, "org/two: not found (the Hub: Invalid rev id: v9)");
    let e = error(&hub, "org/private");
    assert!(
      e.starts_with(
        "org/private: no such model repository, or a private or gated one: set HF_TOKEN"
      ),
      "{e}"
    );
    assert!(error(&hub, "https://huggingface.co/datasets/org/two").contains("unknown model"));
  }

  #[test]
  fn pulls_lists_and_removes() {
    let (hub, log) = hub("pull");
    let none = |_: Progress<'_>| ControlFlow::Continue(());
    let e = hub.pull("org/two", none).unwrap_err().to_string();
    assert_eq!(e, "org/two has 2 models: name one, such as Org/Two/a.gguf");
    let e = hub.pull("org/llm", none).unwrap_err().to_string();
    assert!(e.contains("llama"), "{e}");

    // The file at the commit `inspect` pinned, into the spec's layout.
    let a = hub.pull("https://huggingface.co/org/two/blob/main/a.gguf", none).unwrap();
    let snapshot = hub.root().join("models--Org--Two/snapshots").join("a".repeat(40));
    assert_eq!(a, snapshot.join("a.gguf"));
    assert_eq!(fs::read(&a).unwrap(), padded(&["ru"]));

    // b.gguf resumes the part an earlier pull left.
    let b = padded(&["kk"]);
    let blobs = hub.root().join("models--Org--Two/blobs");
    fs::write(blobs.join(format!("{}.incomplete", sha256(&b))), &b[..1000]).unwrap();
    let found = hub.inspect("org/two/q8/b.gguf").unwrap();
    let m = found[0].model.as_ref().unwrap();
    let path = hub.pull_model(m, none).unwrap();
    assert_eq!((path.clone(), fs::read(&path).unwrap()), (snapshot.join("q8/b.gguf"), b));
    assert!(
      log.lock().unwrap().iter().any(|l| l.starts_with("GET /cdn/") && l.ends_with(" 1000-"))
    );

    // The cache is the record: a GGUF another program put there that isn't a model, and another
    // revision of a built-in model's file, are none.
    let snapshot = hub.root().join("models--org--llm/snapshots").join("b".repeat(40));
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("llm.gguf"), llm()).unwrap();
    let other =
      hub.root().join("models--handy-computer--gigaam-v3-ctc-gguf/snapshots").join("e".repeat(40));
    fs::create_dir_all(&other).unwrap();
    fs::write(other.join("gigaam-v3-ctc-Q8_0.gguf"), gigaam()).unwrap();
    let names = |hub: &Hub| hub.downloaded().into_iter().map(|(m, _)| m.name).collect::<Vec<_>>();
    assert_eq!(names(&hub), ["Org/Two/a.gguf", "Org/Two/q8/b.gguf"]);
    assert!(std::ptr::eq(hub.lookup("Org/Two/q8/b.gguf").unwrap(), *m));
    assert_eq!(hub.find("https://huggingface.co/org/two/blob/main/a.gguf"), Some(a.clone()));
    assert_eq!(hub.resolve("org/two/a.gguf").unwrap(), a);
    let e = hub.resolve("org/two/c.gguf").unwrap_err().to_string();
    assert_eq!(e, format!("org/two/c.gguf: no such file, nor a model in {}", hub.root().display()));
    assert!(hub.lookup("org/llm/llm.gguf").unwrap_err().to_string().contains("llama"));
    let e = hub.lookup("org/two").unwrap_err().to_string();
    assert!(e.starts_with("org/two has 2 models in"), "{e}");

    // A pulled model is found without the network, by name or a link of the default branch.
    let before = log.lock().unwrap().len();
    assert_eq!(hub.pull("org/two/a.gguf", none).unwrap(), a);
    assert_eq!(hub.pull("https://hf.co/org/two/blob/main/a.gguf", none).unwrap(), a);
    assert_eq!(log.lock().unwrap().len(), before);
    // A tag or short commit is the Hub's to resolve: v1 is the cached commit, `aaaaaaa` none.
    let v1 = "https://hf.co/org/two/blob/v1/a.gguf";
    assert!(hub.find(v1).is_none());
    assert_eq!(hub.pull(v1, none).unwrap(), a);
    let asked = log.lock().unwrap()[before..].to_vec();
    assert!(asked[0].starts_with("GET /api/models/org/two/revision/v1"), "{asked:?}");
    assert!(!asked.iter().any(|l| l.starts_with("GET /cdn/") && l.ends_with(" ")), "{asked:?}");
    let e = hub.pull("https://hf.co/org/two/blob/aaaaaaa/a.gguf", none).unwrap_err();
    assert!(e.to_string().contains("Invalid rev id: aaaaaaa"), "{e}");

    // A link of a tag the cache can't pin still names the file, every revision of which goes.
    assert!(hub.remove(v1).unwrap().unwrap() > 0);
    assert_eq!(hub.remove("org/two/a.gguf").unwrap(), None);
    assert_eq!(names(&hub), ["Org/Two/q8/b.gguf"]);
    assert_eq!(hub.lookup("org/two").unwrap().name, "Org/Two/q8/b.gguf", "the one left");
    // A nested file's folders go with it, its snapshot and the repository's folder once empty.
    assert!(hub.remove("Org/Two").unwrap().is_some());
    assert!(!hub.root().join("models--Org--Two").exists());
    assert!(hub.downloaded().is_empty());
    fs::remove_dir_all(hub.root()).unwrap();
  }

  #[test]
  fn a_download_must_match_its_sha256() {
    let (hub, _) = hub("sha256");
    let found = hub.inspect("org/two/a.gguf").unwrap();
    let m = *found[0].model.as_ref().unwrap();
    // The same file under another pin: the Hub serves the pinned content, the bytes differ.
    let wrong = ModelInfo { sha256: "0".repeat(64).leak(), ..*m };
    let e = hub.pull_model(&wrong, |_| ControlFlow::Continue(())).unwrap_err().to_string();
    assert!(e.contains("not the pinned"), "{e}");
    assert!(hub.find(m.name).is_none());
    let _ = fs::remove_dir_all(hub.root());
  }

  /// The motivating repository, read over the network: two fine-tunes of GigaAM v4, inspected
  /// without downloading them.
  #[test]
  #[ignore = "uses the network"]
  fn gigaam_dev_on_the_hub() {
    let root = std::env::temp_dir().join(format!("wavo-gigaam-dev-{}", std::process::id()));
    let hub = Hub::at(&root);
    let found = hub.inspect("https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF").unwrap();
    let files: Vec<&str> = found.iter().map(|f| f.file.as_str()).collect();
    assert_eq!(files, ["GigaAM-Dev-10K-Q8_0.gguf", "GigaAM-Dev-Q8_0.gguf"]);
    for f in &found {
      let m = f.model.as_ref().unwrap();
      assert_eq!((m.family, m.base().map(|b| b.name)), ("GigaAM", Some("gigaam-v4")));
      assert_eq!((m.langs, m.languages), (&["ru", "en"][..], "Russian and English"));
      assert!(m.punctuated && m.hotwords() && m.word_times() && m.neural_engine());
      assert!(f.size > 200_000_000);
    }
    assert!(!root.exists(), "nothing downloaded");
  }
}
