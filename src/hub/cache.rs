// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Files in the Hugging Face cache, laid out as the Hub local cache spec says
//! (<https://huggingface.co/docs/hub/local-cache>), so `hf` and `wavo` find each other's downloads:
//!
//! ```text
//! <root>/models--<org>--<repo>/blobs/<etag>                 file content; LFS etag = SHA-256
//!                             /snapshots/<commit>/<file>     -> ../../blobs/<etag>
//!                             /refs/main                     <commit>; hf's, wavo writes no refs
//! <root>/.locks/models--<org>--<repo>/<etag>.lock            held while downloading
//!                                    /wavo.lock              wavo's: held by pull and remove
//! <root>/blobs/<xx>/<hash>                                   newer hf: content shared by repos
//!             /<xx>/<hash>.refs                              repo blobs linked to it, one a line
//!             /<xx>/<hash>.lock                              hf's: held to link, publish, delete
//! ```
//!
//! Newer `hf` versions make `blobs/<etag>` a symlink into that shared store (marked by
//! `<root>/blobs/.huggingface-shared-blobs`): reading just follows it, and `remove` deletes the
//! shared file only once no repo links to it any more, as `hf cache rm` does.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::sha256::Sha256;
use super::{Hub, Progress, RETRIES, link};
use crate::{Error, Result};

/// How long connecting, TLS handshake included, may take.
const CONNECT: Duration = Duration::from_secs(15);
/// How long a response may go without a byte, headers or body, before it counts as broken off.
pub(super) const IDLE: Duration = Duration::from_secs(30);

/// The file wavo takes: `file` of `repo` at `commit`, `size` bytes whose SHA-256 is `sha256` (its
/// LFS oid, the etag the Hub sends for it and its blob's name).
pub(super) struct Pin {
  pub(super) repo: String,
  pub(super) file: String,
  pub(super) commit: String,
  pub(super) sha256: String,
  pub(super) size: u64,
}

/// A failed try, with how long the Hub asked to wait before the next one.
#[derive(Debug)]
pub(super) struct Failed(pub(super) Error, Option<Duration>);

pub(super) type Try<T> = std::result::Result<T, Failed>;

impl From<Error> for Failed {
  fn from(e: Error) -> Self {
    Self(e, None)
  }
}

impl From<io::Error> for Failed {
  fn from(e: io::Error) -> Self {
    Self(e.into(), None)
  }
}

impl Hub {
  /// The root as huggingface_hub resolves it (`constants.py`).
  pub(super) fn from_env(var: impl Fn(&str) -> Option<OsString>) -> Self {
    let set =
      |k: &'static str, hub: fn(PathBuf) -> PathBuf| var(k).map(|v| (hub(v.into()), Some(k)));
    let (root, from) = (set("HF_HUB_CACHE", |p| p))
      .or_else(|| set("HUGGINGFACE_HUB_CACHE", |p| p))
      .or_else(|| set("HF_HOME", |p| p.join("hub")))
      .unwrap_or_else(|| {
        let user = || PathBuf::from(var("HOME").or_else(|| var("USERPROFILE")).unwrap_or_default());
        let xdg = var("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(|| user().join(".cache"));
        (xdg.join("huggingface").join("hub"), None)
      });
    Self { root, from, prepare: true }
  }

  fn folder(&self, repo: &str) -> PathBuf {
    self.root.join(format!("models--{}", repo.replace('/', "--")))
  }

  pub(super) fn snapshots(&self, repo: &str) -> impl Iterator<Item = PathBuf> {
    let dirs = fs::read_dir(self.folder(repo).join("snapshots")).into_iter().flatten().flatten();
    dirs.map(|e| e.path()).filter(|p| p.is_dir())
  }

  /// The pinned file in the cache: in its commit's snapshot, else in another snapshot that links
  /// to the blob of its content. A file of any other revision doesn't count.
  pub(super) fn find_file(&self, pin: &Pin) -> Option<PathBuf> {
    let exact = self.folder(&pin.repo).join("snapshots").join(&pin.commit).join(&pin.file);
    if exact.exists() {
      return Some(exact);
    }

    let same = |p: &PathBuf| {
      fs::read_link(p).is_ok_and(|t| t.file_name() == Some(pin.sha256.as_ref())) && p.exists()
    };
    self.snapshots(&pin.repo).map(|s| s.join(&pin.file)).find(same)
  }

  /// Links the pinned file into its commit's snapshot, downloading `resolve/<commit>/<file>` first
  /// unless its blob is cached, as huggingface_hub does for a commit, from `$HF_ENDPOINT` with
  /// `$HF_TOKEN`. Returns the repository lock still held, so that `remove` can't delete the file
  /// before the caller is done with it.
  pub(super) fn pull_file(
    &self,
    pin: &Pin,
    mut progress: impl FnMut(Progress<'_>) -> ControlFlow<()>,
  ) -> Result<(PathBuf, File)> {
    self.install(pin, |part| fetch(&endpoint(), token().as_deref(), pin, part, &mut progress))
  }

  /// Holds `<root>/.locks/<repo folder>/<name>.lock` until the file is dropped.
  fn lock(&self, repo: &str, name: &str) -> Result<File> {
    let dir = self.root.join(".locks").join(self.folder(repo).file_name().unwrap());
    fs::create_dir_all(&dir)?;
    crate::hold(&dir.join(format!("{name}.lock")))
  }

  /// Links the pinned file into its commit's snapshot, `fetch`ing the blob into
  /// `<sha256>.incomplete` first when the cache lacks it; `fetch` returns the size the file must
  /// have. `refs/` stays as it is: huggingface_hub writes a ref for a branch or tag, not for a
  /// commit. Returns the repository lock, held since before the download.
  fn install(
    &self,
    pin: &Pin,
    fetch: impl FnOnce(&Path) -> Result<u64>,
  ) -> Result<(PathBuf, File)> {
    let lock = self.lock(&pin.repo, "wavo")?;
    let dir = self.folder(&pin.repo);
    let pointer = dir.join("snapshots").join(&pin.commit).join(&pin.file);
    if pointer.exists() {
      return Ok((pointer, lock));
    }

    let blob = dir.join("blobs").join(&pin.sha256);
    fs::create_dir_all(blob.parent().unwrap())?;
    fs::create_dir_all(pointer.parent().unwrap())?;
    let _blob = self.lock(&pin.repo, &pin.sha256)?; // huggingface_hub's own per-blob lock
    if !blob.exists() {
      let part = blob.with_file_name(format!("{}.incomplete", pin.sha256));
      let size = fetch(&part)?;
      let got = fs::metadata(&part)?.len();
      if got != size {
        let file = &pin.file;
        return Err(Error::Hub(format!("{file}: downloaded {got} bytes, expected {size}")));
      }

      fs::rename(&part, &blob)?;
    }

    link(&blob, &pointer, &pin.file, &pin.sha256)?;
    Ok((pointer, lock))
  }

  /// Deletes the file from every snapshot along with its blobs, then the snapshots and refs left
  /// empty, and the repo folder once no snapshot is left; other files stay. A blob in the shared
  /// store goes only once no repo links to it. Returns the bytes freed, or `None` when nothing was
  /// cached.
  pub(super) fn remove_file(&self, repo: &str, file: &str) -> Result<Option<u64>> {
    let dir = self.folder(repo);
    if !dir.exists() {
      return Ok(None);
    }
    let _repo = self.lock(repo, "wavo")?;
    let pointers: Vec<(PathBuf, PathBuf)> = (self.snapshots(repo).map(|s| (s.join(file), s)))
      .filter(|(p, _)| p.symlink_metadata().is_ok())
      .collect();
    if pointers.is_empty() {
      return Ok(None);
    }

    // What `Model::prepare` made for each revision's file, named by the file: hashed before it
    // goes, under the lock a pull holds while it prepares.
    let mut prepared = Vec::new();
    for (p, _) in pointers.iter().filter(|(p, _)| p.is_file()) {
      prepared.extend(crate::ane::key(p)?);
    }

    prepared.sort();
    prepared.dedup();
    let blobs: Vec<PathBuf> = (pointers.iter().filter_map(|(p, _)| fs::read_link(p).ok()))
      .filter_map(|target| target.file_name().map(|etag| dir.join("blobs").join(etag)))
      .collect();
    let (mut freed, mut emptied) = (0, Vec::new());
    for (pointer, snapshot) in &pointers {
      let meta = pointer.symlink_metadata()?;
      freed += if meta.is_file() { meta.len() } else { 0 };
      fs::remove_file(pointer)?;
      // The folders it leaves empty, a nested file's too, up to its snapshot.
      for folder in pointer.ancestors().skip(1).take_while(|f| f.starts_with(snapshot)) {
        if fs::remove_dir(folder).is_err() {
          break;
        }
        if folder == snapshot {
          emptied.push(snapshot.file_name().unwrap().to_string_lossy().into_owned());
        }
      }
    }
    // Blobs are content-addressed: another file name may still point at the same one. A blob two
    // snapshots share is listed twice, and gone on its second turn.
    let (used, mut shared) = (linked(&dir.join("snapshots")), Vec::new());
    for blob in &blobs {
      let Ok(meta) = blob.symlink_metadata() else { continue };
      if used.iter().any(|u| Some(u.as_os_str()) == blob.file_name()) {
        continue;
      }
      if meta.is_symlink() {
        shared.extend(self.shared(blob));
      } else {
        freed += meta.len();
      }
      fs::remove_file(blob)?;
    }
    for r in fs::read_dir(dir.join("refs")).into_iter().flatten().flatten() {
      if fs::read_to_string(r.path()).is_ok_and(|c| emptied.iter().any(|e| e == c.trim())) {
        fs::remove_file(r.path())?;
      }
    }
    if self.snapshots(repo).next().is_none() {
      let rest = fs::read_dir(dir.join("blobs")).into_iter().flatten().flatten();
      shared.extend(rest.filter_map(|b| self.shared(&b.path())));
      fs::remove_dir_all(&dir)?;
    }
    for store in &shared {
      freed += self.sweep(store)?;
    }
    for key in &prepared {
      freed += crate::ane::remove(key)?;
    }

    Ok(Some(freed))
  }

  /// The file in the shared store, `<root>/blobs/<xx>/<hash>`, that a repo blob links to.
  fn shared(&self, blob: &Path) -> Option<PathBuf> {
    let store = self.root.join("blobs");
    let hash = fs::read_link(blob).ok()?.file_name()?.to_str()?.to_owned();
    let target = store.join(hash.get(..2)?).join(&hash);
    let marked = store.join(".huggingface-shared-blobs").is_file();
    let same = fs::canonicalize(blob).ok()? == fs::canonicalize(&target).ok()?;
    (hex(&hash, &[64]) && marked && same).then_some(target)
  }

  /// Deletes a shared-store file unless a repo still links to it, and returns the bytes freed.
  /// As in `hf cache rm`, the links listed in its `<hash>.refs` are checked under `hf`'s lock for
  /// the file, so a download that links it meanwhile waits; without the list the file stays. Links
  /// in every `<root>/*/blobs/` count as well, listed or not. A link that can't be checked (no
  /// permission) counts as one, so the file stays.
  fn sweep(&self, store: &Path) -> Result<u64> {
    let name = store.file_name().unwrap().to_string_lossy();
    let _lock = crate::hold(&store.with_file_name(format!("{name}.lock")))?;
    let refs = store.with_file_name(format!("{name}.refs"));
    let Ok(listed) = fs::read_to_string(&refs) else { return Ok(0) };
    let target = fs::canonicalize(store)?;
    let absent =
      |e: &io::Error| matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory);
    let links = |b: &Path| match b.symlink_metadata() {
      Ok(m) if m.is_symlink() => match fs::canonicalize(b) {
        Err(e) if absent(&e) => Ok(false),
        t => Ok(t? == target),
      },
      Err(e) if !absent(&e) => Err(e),
      _ => Ok(false),
    };
    let used = || -> io::Result<bool> {
      for line in listed.lines() {
        if links(&self.root.join(line))? {
          return Ok(true);
        }
      }
      for repo in fs::read_dir(&self.root)? {
        match fs::read_dir(repo?.path().join("blobs")) {
          Err(e) if absent(&e) => {}
          blobs => {
            for b in blobs? {
              if links(&b?.path())? {
                return Ok(true);
              }
            }
          }
        }
      }
      Ok(false)
    };
    if !matches!(used(), Ok(false)) {
      return Ok(0);
    }
    let size = fs::symlink_metadata(store)?.len();
    fs::remove_file(store)?;
    fs::remove_file(&refs)?;
    Ok(size)
  }
}

#[cfg(test)]
thread_local! {
  /// The Hub a test's thread talks to instead of `$HF_ENDPOINT`, without a token: tests run on
  /// threads of one process, which share the environment.
  pub(super) static TEST_HUB: std::cell::RefCell<Option<String>> =
    const { std::cell::RefCell::new(None) };
}

/// The Hub: `$HF_ENDPOINT`, else `https://huggingface.co`, as huggingface_hub reads it.
pub(super) fn endpoint() -> String {
  #[cfg(test)]
  if let Some(hub) = TEST_HUB.with_borrow(Clone::clone) {
    return hub;
  }
  let endpoint = std::env::var("HF_ENDPOINT").ok().filter(|e| !e.is_empty());
  endpoint.unwrap_or("https://huggingface.co".into()).trim_end_matches('/').into()
}

/// `$HF_TOKEN`, for the Hub's requests only.
pub(super) fn token() -> Option<String> {
  #[cfg(test)]
  if TEST_HUB.with_borrow(Option::is_some) {
    return None;
  }
  std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
}

/// Whether `s` is lowercase hex of one of the lengths.
pub(super) fn hex(s: &str, lens: &[usize]) -> bool {
  lens.contains(&s.len()) && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The blob names the symlinks anywhere under `dir` point at.
fn linked(dir: &Path) -> Vec<OsString> {
  let entries = fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path());
  (entries.flat_map(|p| match fs::read_link(&p) {
    Ok(target) => target.file_name().map(OsString::from).into_iter().collect(),
    Err(_) => linked(&p),
  }))
  .collect()
}

pub(super) fn http(url: &str, e: ureq::Error) -> Error {
  let status = if let ureq::Error::StatusCode(code) = e { Some(code) } else { None };
  Error::Http { url: url.into(), status, message: e.to_string() }
}

/// An agent whose requests fail instead of hanging: on a connection that takes over [`CONNECT`],
/// and on a response that sends nothing for `idle`. `timeout_per_read` restarts on every read,
/// unlike `timeout_recv_body`, a budget for the whole body that a large file outlasts on a slow
/// line, so a download as a whole has no time limit. Error statuses come back as responses, for
/// `check` to read a 429's headers.
pub(super) fn agent(idle: Duration) -> ureq::Agent {
  ureq::Agent::config_builder()
    .timeout_connect(Some(CONNECT))
    .timeout_recv_response(Some(idle))
    .timeout_per_read(Some(idle))
    .http_status_as_error(false)
    .build()
    .into()
}

/// The response, or an `Http` error for an error status. A 429 brings the wait the Hub asks for:
/// `t`, the seconds until its window resets, in `RateLimit: "resolvers";r=0;t=120`, plus 1 against
/// rounding as huggingface_hub adds, else `Retry-After` in seconds.
pub(super) fn check(
  url: &str,
  resp: std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>,
) -> Try<ureq::http::Response<ureq::Body>> {
  let resp = resp.map_err(|e| http(url, e))?;
  let status = resp.status().as_u16();
  if status < 400 {
    return Ok(resp);
  }

  let header = |k: &str| resp.headers().get(k).and_then(|v| v.to_str().ok());
  let reset = header("ratelimit")
    .and_then(|v| v.split(';').find_map(|p| p.trim().strip_prefix("t=")?.parse::<u64>().ok()));
  let wait = reset.map(|t| t + 1).or_else(|| header("retry-after")?.trim().parse().ok());
  let wait = wait.filter(|_| status == 429);
  let mut message = format!("http status: {status}");
  if let Some(s) = wait {
    message += &format!(", rate limited for {s} s");
  }

  let e = Error::Http { url: url.into(), status: Some(status), message };
  Err(Failed(e, wait.map(Duration::from_secs)))
}

/// Downloads the pinned file from the Hub at `endpoint` into `part`, and returns its size. A try
/// that fails on the network, or a dropped or stalled download, goes again up to `RETRIES` more
/// times, after 1, 2 and 4 s, or after the wait a 429 asks for; `progress` hears about every
/// second of a wait, so that a cancel lands during it.
fn fetch(
  endpoint: &str,
  token: Option<&str>,
  pin: &Pin,
  part: &Path,
  progress: &mut impl FnMut(Progress<'_>) -> ControlFlow<()>,
) -> Result<u64> {
  let agent = agent(IDLE);
  let mut retry = 0;
  loop {
    let tried = head(&agent, endpoint, token, pin).and_then(|(url, size)| {
      download(&agent, &url, part, size, &pin.sha256, &mut *progress).map(|()| size)
    });
    let (e, wait) = match tried {
      Err(Failed(e, wait)) if retry < RETRIES && transient(&e) => (e, wait),
      tried => return tried.map_err(|f| f.0),
    };

    let done = fs::metadata(part).map_or(0, |m| m.len());
    let at = Progress { done, total: pin.size, retrying: Some(&e), waiting: None, preparing: None };
    if progress(at).is_break() {
      return Err(Error::Cancelled);
    }

    let (wait, start) = (wait.unwrap_or(Duration::from_secs(1 << retry)), Instant::now());
    while let Some(left) = wait.checked_sub(start.elapsed()) {
      std::thread::sleep(left.min(Duration::from_secs(1)));
      let waiting = Some(wait.saturating_sub(start.elapsed()));
      if progress(Progress { retrying: None, waiting, ..at }).is_break() {
        return Err(Error::Cancelled);
      }
    }

    retry += 1;
  }
}

/// Where to download the pinned file from, and its size: a HEAD of `resolve/<commit>/<file>` at
/// the Hub's `endpoint`, whose commit and etag must be the pinned ones. The user's `token` goes
/// only here, to the Hub, not to the CDN it redirects to: an account's rate limit is higher than
/// an IP's.
pub(super) fn head(
  agent: &ureq::Agent,
  endpoint: &str,
  token: Option<&str>,
  pin: &Pin,
) -> Try<(String, u64)> {
  let Pin { repo, file, commit: pinned, sha256, .. } = pin;
  let file = link::encode(file);
  let url = format!("{}/{repo}/resolve/{pinned}/{file}", endpoint.trim_end_matches('/'));
  let req = agent.head(&url).config().max_redirects(0).build();
  let req = req.header("Accept-Encoding", "identity");
  let req = match token {
    Some(t) => req.header("Authorization", format!("Bearer {t}")),
    None => req,
  };
  let resp = check(&url, req.call())?;
  let header = |k: &str| resp.headers().get(k).and_then(|v| v.to_str().ok());
  let missing = |what: &str| Error::Hub(format!("{url}: no {what}"));
  // A redirect's Content-Length is its own body's; X-Linked-Size is the file's.
  let length = header("content-length").filter(|_| resp.status() == 200);
  let size = header("x-linked-size").or(length);
  let size = size.and_then(|s| s.parse().ok()).ok_or_else(|| missing("file size"))?;
  let etag = header("x-linked-etag").or_else(|| header("etag")).ok_or_else(|| missing("ETag"))?;
  let etag = etag.trim_start_matches("W/").trim_matches('"');
  let commit = header("x-repo-commit").ok_or_else(|| missing("X-Repo-Commit"))?;
  if commit != pinned || etag != sha256 {
    return Err(
      Error::Hub(format!(
        "{url}: commit {commit} with ETag {etag}, not the pinned {pinned} with {sha256}"
      ))
      .into(),
    );
  }

  Ok((header("location").filter(|l| l.starts_with("http")).unwrap_or(&url).into(), size))
}

/// Continues `part` from where an interrupted pull stopped, calling `progress` before every chunk,
/// and checks that the whole has the SHA-256 `sha256`; a part that doesn't is emptied.
fn download(
  agent: &ureq::Agent,
  url: &str,
  part: &Path,
  size: u64,
  sha256: &str,
  progress: &mut impl FnMut(Progress<'_>) -> ControlFlow<()>,
) -> Try<()> {
  // Write access, not append: on Windows an append-only handle can't be truncated.
  let mut out =
    OpenOptions::new().create(true).truncate(false).read(true).write(true).open(part)?;
  let have = out.metadata()?.len();
  let mut hash = Sha256::new();
  if let Some(mut done) = resume_at(have, size) {
    // An `.incomplete` part longer than `size` restarts from 0: truncate it before requesting
    // `bytes=0-` so a 206 reply neither trips a `done != have` mismatch nor leaves trailing bytes.
    if done == 0 && have > 0 {
      out.set_len(0)?;
    }
    let resp = agent.get(url).header("Range", format!("bytes={done}-")).call();
    let resp = check(url, resp)?;
    // A server that ignores Range answers 200 with the whole file.
    if resp.status() == 206 {
      let range = resp.headers().get("content-range").and_then(|v| v.to_str().ok());
      if !content_range_matches(range, done, size) {
        let got = range.unwrap_or("missing");
        return Err(
          Error::Hub(format!("{url}: Content-Range {got:?} does not match bytes {done}-/{size}"))
            .into(),
        );
      }
    } else {
      out.set_len(0)?;
      done = 0;
    }
    hash_prefix(&mut out, done, &mut hash)?;
    copy(resp.into_body().into_reader(), &mut out, done, size, url, progress, &mut hash)?;
  } else {
    hash_prefix(&mut out, size, &mut hash)?; // complete: a pull cancelled after its last chunk
  }

  let got = hash.hex();
  if got != sha256 {
    out.set_len(0)?;
    let name = part.file_name().unwrap_or_default().to_string_lossy();
    let e = format!("{name}: the download's SHA-256 is {got}, not the pinned {sha256}");
    return Err(Error::Hub(e).into());
  }
  Ok(())
}

/// Feeds the first `n` bytes of `file` to `hash`, and leaves the file there.
fn hash_prefix(file: &mut File, n: u64, hash: &mut Sha256) -> io::Result<()> {
  file.seek(SeekFrom::Start(0))?;
  let mut buf = vec![0; 1 << 20];
  let mut left = n;
  while left > 0 {
    let piece = &mut buf[..left.min(1 << 20) as usize];
    file.read_exact(piece)?;
    hash.update(piece);
    left -= piece.len() as u64;
  }
  Ok(())
}

/// Where a download continues a part of `have` bytes: `None` when it is complete (cancelled after
/// its last chunk), from 0 when it is longer than the file.
fn resume_at(have: u64, size: u64) -> Option<u64> {
  (have != size).then_some(if have < size { have } else { 0 })
}

/// Whether an HTTP 206 `Content-Range` header matches a resumed read starting at `start` of a
/// file of `size` bytes.
fn content_range_matches(header: Option<&str>, start: u64, size: u64) -> bool {
  let Some(value) = header.and_then(|v| v.trim().strip_prefix("bytes ")) else { return false };
  let Some((range, total)) = value.split_once('/') else { return false };
  let Some((from, to)) = range.split_once('-') else { return false };
  let (Ok(from), Ok(to), Ok(total)) =
    (from.parse::<u64>(), to.parse::<u64>(), total.parse::<u64>())
  else {
    return false;
  };
  from == start && total == size && to >= from && to < size
}

/// Copies `body` to `out` behind `done` bytes already there, until `size`, through `hash`. A body
/// that ends early is an `Http` error without a status, so the retry resumes it.
fn copy(
  mut body: impl Read,
  out: &mut impl Write,
  mut done: u64,
  size: u64,
  url: &str,
  progress: &mut impl FnMut(Progress<'_>) -> ControlFlow<()>,
  hash: &mut Sha256,
) -> Result<()> {
  if done > size {
    return Err(Error::Hub(format!("{url}: download offset {done} exceeds expected {size} bytes")));
  }
  let mut buf = vec![0; 1 << 16];
  let broke = |message| Error::Http { url: url.into(), status: None, message };
  loop {
    let at = Progress { done, total: size, retrying: None, waiting: None, preparing: None };
    if progress(at).is_break() {
      return Err(Error::Cancelled);
    }
    let n = match body.read(&mut buf) {
      Ok(0) if done < size => {
        return Err(broke(format!("download ended at {done} of {size} bytes")));
      }
      Ok(0) => return Ok(()),
      Ok(n) => n,
      Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
      Err(e) => return Err(broke(format!("download interrupted: {e}"))),
    };
    let next = done.checked_add(n as u64).filter(|&next| next <= size);
    let Some(next) = next else {
      return Err(Error::Hub(format!("{url}: download exceeded expected {size} bytes")));
    };
    out.write_all(&buf[..n])?;
    hash.update(&buf[..n]);
    done = next;
  }
}

/// Whether a failed download may get further on another try: not after an HTTP 4xx other than
/// 429 (rate limited) or a disk error.
fn transient(e: &Error) -> bool {
  use io::ErrorKind::{PermissionDenied, ReadOnlyFilesystem, StorageFull};
  match e {
    Error::Http { status, .. } => status.is_none_or(|code| code == 429 || code >= 500),
    Error::Io(e) => !matches!(e.kind(), PermissionDenied | ReadOnlyFilesystem | StorageFull),
    _ => false,
  }
}

/// The relative symlink the spec asks for, `file` deep in its snapshot (`q8/m.gguf` one folder
/// more). Where symlinks are unavailable (Windows without developer mode) the blob itself moves
/// into the snapshot, as huggingface_hub does.
fn link(blob: &Path, pointer: &Path, file: &str, etag: &str) -> io::Result<()> {
  let _ = fs::remove_file(pointer);
  let up = 2 + file.matches('/').count();
  let target = (0..up).fold(PathBuf::new(), |p, _| p.join("..")).join("blobs").join(etag);
  #[cfg(unix)]
  let linked = std::os::unix::fs::symlink(&target, pointer);
  #[cfg(windows)]
  let linked = std::os::windows::fs::symlink_file(&target, pointer);
  linked.or_else(|_| fs::rename(blob, pointer))
}

#[cfg(test)]
mod tests {
  use super::*;

  fn temp(name: &str) -> Hub {
    let root = std::env::temp_dir().join(format!("wavo-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    Hub::at(root)
  }

  /// `file` of `repo` pinned to the commit of 40 `commit`s, its content's SHA-256 64 `sha256`s.
  fn pin(repo: &str, file: &str, commit: char, sha256: char) -> Pin {
    let (commit, sha256) = (commit.to_string().repeat(40), sha256.to_string().repeat(64));
    Pin { repo: repo.into(), file: file.into(), commit, sha256, size: 5 }
  }

  /// A download of `text`, complete.
  fn write(text: &'static str) -> impl FnOnce(&Path) -> Result<u64> {
    move |part| Ok(fs::write(part, text).map(|()| text.len() as u64)?)
  }

  fn fail(_: &Path) -> Result<u64> {
    panic!("downloaded again")
  }

  #[test]
  fn root_follows_huggingface_hub() {
    // Paths compare as `Path`s, so the test holds with Windows' separators too.
    let root = |vars: &[(&str, &str)]| {
      let hub = Hub::from_env(|k| vars.iter().rev().find(|v| v.0 == k).map(|v| v.1.into()));
      (hub.root, hub.from)
    };
    let mut vars = vec![("USERPROFILE", "/u")];
    assert_eq!(root(&vars), (PathBuf::from("/u/.cache/huggingface/hub"), None));
    for (var, value, expected, from) in [
      ("HOME", "/h", "/h/.cache/huggingface/hub", None),
      ("XDG_CACHE_HOME", "/x", "/x/huggingface/hub", None),
      ("HF_HOME", "/hf", "/hf/hub", Some("HF_HOME")),
      ("HUGGINGFACE_HUB_CACHE", "/old", "/old", Some("HUGGINGFACE_HUB_CACHE")),
      ("HF_HUB_CACHE", "/c", "/c", Some("HF_HUB_CACHE")),
    ] {
      vars.push((var, value));
      assert_eq!(root(&vars), (PathBuf::from(expected), from), "{var}");
    }
    let hub = Hub { root: PathBuf::from("/c"), from: Some("HF_HUB_CACHE"), prepare: true };
    assert_eq!(hub.to_string(), "/c (set by HF_HUB_CACHE)");
    assert_eq!(Hub::at("/c").to_string(), "/c");
  }

  #[test]
  fn retries_only_what_may_pass() {
    let status = |code| http("u", ureq::Error::StatusCode(code));
    assert!(transient(&status(503)) && transient(&status(429)) && !transient(&status(404)));
    assert!(transient(&http("u", ureq::Error::Io(io::ErrorKind::ConnectionReset.into()))));
    assert!(transient(&http("u", ureq::Error::Timeout(ureq::Timeout::Connect))));
    let broke = Error::Http { url: "u".into(), status: None, message: "interrupted".into() };
    assert!(transient(&broke));
    assert!(transient(&io::Error::from(io::ErrorKind::UnexpectedEof).into()));
    assert!(!transient(&io::Error::from(io::ErrorKind::StorageFull).into()));
    assert!(!transient(&Error::Cancelled) && !transient(&Error::Hub("size".into())));
  }

  #[test]
  fn resumes_what_may_continue() {
    assert_eq!(resume_at(0, 10), Some(0));
    assert_eq!(resume_at(4, 10), Some(4));
    assert_eq!(resume_at(10, 10), None, "complete: no new request");
    assert_eq!(resume_at(12, 10), Some(0), "too long: start over");

    let (mut out, mut seen) = (Vec::new(), Vec::new());
    let mut progress = |p: Progress<'_>| {
      seen.push(p.done);
      ControlFlow::Continue(())
    };
    let mut hash = Sha256::new();
    assert!(copy(&b"6789"[..], &mut out, 6, 10, "u", &mut progress, &mut hash).is_ok());
    let early = copy(&b"67"[..], &mut out, 6, 10, "u", &mut progress, &mut hash).unwrap_err();
    assert!(transient(&early), "an early end is retried: {early}");
    assert_eq!((out, seen), (b"678967".to_vec(), vec![6, 10, 6, 8]));
    let mut stop = |_: Progress<'_>| ControlFlow::Break(());
    let cancelled = copy(&b"6789"[..], &mut Vec::new(), 6, 10, "u", &mut stop, &mut hash);
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    // Exceeding expected size is rejected without writing past `size`.
    let mut over_out = Vec::new();
    let mut noop = |_: Progress<'_>| ControlFlow::Continue(());
    let over = copy(&b"67890"[..], &mut over_out, 6, 10, "u", &mut noop, &mut hash).unwrap_err();
    assert!(!transient(&over) && over.to_string().contains("exceeded expected 10 bytes"), "{over}");
    assert!(over_out.is_empty());
    let offset = copy(&b""[..], &mut over_out, 11, 10, "u", &mut noop, &mut hash).unwrap_err();
    assert!(!transient(&offset) && offset.to_string().contains("exceeds expected 10 bytes"));
  }

  #[test]
  fn content_range_and_dedup_sorting() {
    assert!(content_range_matches(Some("bytes 5-11/12"), 5, 12));
    assert!(!content_range_matches(None, 5, 12));
    assert!(!content_range_matches(Some("bytes 0-11/12"), 5, 12));
    assert!(!content_range_matches(Some("bytes 5-11/13"), 5, 12));
    assert!(!content_range_matches(Some("bytes 5-12/12"), 5, 12));
    assert!(!content_range_matches(Some("bytes 5-4/12"), 5, 12));
    assert!(!content_range_matches(Some("bytes 5-11/*"), 5, 12));

    let mut prepared = vec!["b", "a", "b", "c", "a"];
    prepared.sort();
    prepared.dedup();
    assert_eq!(prepared, ["a", "b", "c"]);
  }

  #[test]
  fn download_restarts_oversized_part_on_206() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let payload = b"0123456789";
    let mut sha = Sha256::new();
    sha.update(payload);
    let expected = sha.hex();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
      let (mut stream, _) = listener.accept().unwrap();
      let mut buf = [0u8; 1024];
      let n = stream.read(&mut buf).unwrap();
      let req = String::from_utf8_lossy(&buf[..n]);
      assert!(req.to_ascii_lowercase().contains("range: bytes=0-"), "{req}");
      let resp = format!(
        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 0-{}/{}\r\nConnection: close\r\n\r\n",
        payload.len(),
        payload.len() - 1,
        payload.len()
      );
      stream.write_all(resp.as_bytes()).unwrap();
      stream.write_all(payload).unwrap();
    });

    let dir = temp("oversized-206");
    std::fs::create_dir_all(&dir.root).unwrap();
    let part = dir.root.join("model.gguf.incomplete");
    std::fs::write(&part, b"0123456789extra-garbage").unwrap();
    let agent = super::agent(Duration::from_secs(5));
    let mut noop = |_: Progress<'_>| ControlFlow::Continue(());
    download(&agent, &url, &part, payload.len() as u64, &expected, &mut noop).unwrap();
    server.join().unwrap();
    assert_eq!(std::fs::read(&part).unwrap(), payload);
  }

  #[cfg(unix)]
  #[test]
  fn install_writes_the_spec_layout() {
    let hub = temp("install");
    let dir = hub.root.join("models--org--m-gguf");
    let a = pin("org/m-gguf", "m.gguf", 'a', '1');
    let path = hub.install(&a, write("hello")).unwrap().0;
    assert_eq!(path, dir.join("snapshots").join(&a.commit).join("m.gguf"));
    assert_eq!(fs::read_link(&path).unwrap(), Path::new("../../blobs").join(&a.sha256));
    assert_eq!(fs::read_to_string(&path).unwrap(), "hello");
    assert!(!dir.join("refs").exists(), "huggingface_hub writes no ref for a commit");
    let locks = hub.root.join(".locks/models--org--m-gguf");
    assert!(
      locks.join(format!("{}.lock", a.sha256)).is_file() && locks.join("wavo.lock").is_file()
    );
    assert_eq!(hub.find_file(&a).as_ref(), Some(&path));

    // The pinned revision cached, or another one of the same content, downloads nothing.
    assert_eq!(hub.install(&a, fail).unwrap().0, path);
    let b = pin("org/m-gguf", "m.gguf", 'b', '1');
    let path = hub.install(&b, fail).unwrap().0;
    assert_eq!(path, dir.join("snapshots").join(&b.commit).join("m.gguf"));
    assert_eq!(hub.find_file(&b), Some(path));

    // A short or cancelled download fails and stays for the next pull to resume.
    let c = pin("org/m-gguf", "m.gguf", 'c', '3');
    let short = |part: &Path| -> Result<u64> { Ok(fs::write(part, "short").map(|()| 10)?) };
    assert!(hub.install(&c, short).is_err());
    let part = dir.join("blobs").join(format!("{}.incomplete", c.sha256));
    assert_eq!(fs::read_to_string(&part).unwrap(), "short");
    let cancel = |_: &Path| -> Result<u64> { Err(Error::Cancelled) };
    assert!(matches!(hub.install(&c, cancel), Err(Error::Cancelled)));
    assert_eq!(fs::read_to_string(&part).unwrap(), "short");
    assert_eq!(hub.find_file(&c), None);
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn remove_waits_for_the_repo_lock() {
    let hub = temp("lock");
    hub.install(&pin("org/m", "m.gguf", 'a', '1'), write("hello")).unwrap();
    let lock = hub.lock("org/m", "wavo").unwrap();
    std::thread::scope(|s| {
      let (tx, rx) = std::sync::mpsc::channel();
      let h = &hub;
      s.spawn(move || tx.send(h.remove_file("org/m", "m.gguf").unwrap()).unwrap());
      assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "rm ran under the lock");
      drop(lock);
      assert_eq!(rx.recv().unwrap(), Some(5));
    });
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn find_takes_only_the_pinned_file() {
    let hub = temp("find");
    let dir = hub.folder("org/m");
    let p = pin("org/m", "m.gguf", 'p', '1');
    assert_eq!(hub.find_file(&p), None);

    // A newer revision that refs/main names, as `hf download` leaves it, and a file of an unknown
    // one, as huggingface_hub moves it into a snapshot where symlinks are unavailable.
    hub.install(&pin("org/m", "m.gguf", 'n', '2'), write("newer")).unwrap();
    fs::create_dir_all(dir.join("refs")).unwrap();
    fs::write(dir.join("refs/main"), "n".repeat(40)).unwrap();
    let moved = dir.join("snapshots/x/m.gguf");
    fs::create_dir_all(moved.parent().unwrap()).unwrap();
    fs::write(&moved, "older").unwrap();
    assert_eq!(hub.find_file(&p), None);

    // The pinned content in another commit's snapshot counts; then the pinned commit's own.
    let other = hub.install(&pin("org/m", "m.gguf", 'o', '1'), write("pinned")).unwrap().0;
    assert_eq!(hub.find_file(&p), Some(other));
    let path = hub.install(&p, fail).unwrap().0;
    assert_eq!(hub.find_file(&p), Some(path));
    assert_eq!(fs::read_to_string(dir.join("refs/main")).unwrap(), "n".repeat(40));

    // A link to a blob that is gone doesn't.
    fs::remove_file(dir.join("blobs").join(&p.sha256)).unwrap();
    assert_eq!(hub.find_file(&p), None);
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn find_and_remove_by_name() {
    let hub = temp("names");
    let m = super::super::lookup("gigaam-v3").unwrap();
    let newer = Pin { commit: "f".repeat(40), sha256: "f".repeat(64), ..m.pin() };
    hub.install(&newer, write("newer")).unwrap();
    assert_eq!(hub.find("gigaam-v3"), None, "not the pinned revision");
    hub.install(&m.pin(), write("hello")).unwrap();
    let path = hub.find("gigaam-v3-e2e-rnnt").unwrap();
    assert!(path.starts_with(hub.root.join("models--handy-computer--gigaam-v3-e2e-rnnt-gguf")));
    assert_eq!(hub.resolve("gigaam-v3").unwrap(), path);
    assert_eq!(hub.downloaded(), vec![(m, path)]);
    assert_eq!(hub.remove("gigaam-v3").unwrap(), Some(10), "every revision goes");
    assert_eq!((hub.find("gigaam-v3"), hub.remove("gigaam-v3").unwrap()), (None, None));
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn remove_keeps_other_files() {
    let hub = temp("remove");
    let dir = hub.folder("org/m");
    hub.install(&pin("org/m", "m.gguf", 'a', '1'), write("hello")).unwrap();
    hub.install(&pin("org/m", "other.gguf", 'a', '2'), write("abc")).unwrap();
    hub.install(&pin("org/m", "m.gguf", 'b', '1'), write("hello")).unwrap();
    fs::create_dir_all(dir.join("refs")).unwrap();
    fs::write(dir.join("refs/main"), "b".repeat(40)).unwrap(); // as `hf download` leaves it
    assert_eq!(hub.remove_file("org/m", "m.gguf").unwrap(), Some(5));
    assert_eq!(hub.find_file(&pin("org/m", "m.gguf", 'a', '1')), None);
    assert!(!dir.join("blobs").join("1".repeat(64)).exists());
    assert!(!dir.join("snapshots").join("b".repeat(40)).exists());
    assert!(!dir.join("refs/main").exists(), "refs/main named the removed snapshot");
    assert!(hub.find_file(&pin("org/m", "other.gguf", 'a', '2')).is_some());
    assert_eq!(hub.remove_file("org/m", "m.gguf").unwrap(), None);

    // Two names with the same content share a blob: it goes with the last of them.
    hub.install(&pin("org/m", "x.gguf", 'c', '4'), write("four")).unwrap();
    hub.install(&pin("org/m", "y.gguf", 'c', '4'), write("four")).unwrap();
    assert_eq!(hub.remove_file("org/m", "x.gguf").unwrap(), Some(0));
    assert_eq!(
      fs::read_to_string(hub.find_file(&pin("org/m", "y.gguf", 'c', '4')).unwrap()).unwrap(),
      "four"
    );
    assert_eq!(hub.remove_file("org/m", "y.gguf").unwrap(), Some(4));
    assert!(!dir.join("blobs").join("4".repeat(64)).exists());
    assert_eq!(hub.remove_file("org/m", "other.gguf").unwrap(), Some(3));
    assert!(!dir.exists());
    fs::remove_dir_all(&hub.root).unwrap();
  }

  /// Puts `text` into the shared store, as a newer `hf` does, and links `file` of `repo` to it
  /// through the repo blob for `etag`; `listed` adds the link to the store's `.refs`. Returns the
  /// shared file.
  #[cfg(unix)]
  fn share(
    hub: &Hub,
    repo: &str,
    file: &str,
    etag: char,
    text: &'static str,
    listed: bool,
  ) -> PathBuf {
    let r = pin(repo, file, 'a', etag);
    let hash = format!("ab{}", etag.to_string().repeat(62));
    let store = hub.root.join("blobs/ab").join(&hash);
    fs::create_dir_all(store.parent().unwrap()).unwrap();
    fs::write(hub.root.join("blobs/.huggingface-shared-blobs"), "1\n").unwrap();
    fs::write(&store, text).unwrap();
    let blobs = hub.folder(repo).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    std::os::unix::fs::symlink(format!("../../blobs/ab/{hash}"), blobs.join(&r.sha256)).unwrap();
    if listed {
      let refs = store.with_file_name(format!("{hash}.refs"));
      let mut refs = OpenOptions::new().create(true).append(true).open(refs).unwrap();
      let folder = hub.folder(repo).file_name().unwrap().to_str().unwrap().to_owned();
      writeln!(refs, "{folder}/blobs/{}", r.sha256).unwrap();
    }
    let path = hub.install(&r, fail).unwrap().0;
    assert_eq!(fs::read_to_string(path).unwrap(), text);
    store
  }

  #[cfg(unix)]
  #[test]
  fn remove_deletes_a_shared_blob_only_it_links() {
    let hub = temp("shared-sole");
    let store = share(&hub, "org/m", "m.gguf", '1', "hello", true);
    assert_eq!(hub.remove_file("org/m", "m.gguf").unwrap(), Some(5));
    assert!(!store.exists() && !store.with_extension("refs").exists());
    assert!(!hub.folder("org/m").exists());

    // Without a `.refs` list hf keeps the file, and so does remove.
    let store = share(&hub, "org/m", "m.gguf", '1', "hello", false);
    assert_eq!(hub.remove_file("org/m", "m.gguf").unwrap(), Some(0));
    assert!(store.exists() && !hub.folder("org/m").exists());
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn remove_keeps_a_shared_blob_another_repo_links() {
    let hub = temp("shared-other");
    let store = share(&hub, "org/m", "m.gguf", '1', "hello", true);
    share(&hub, "org/n", "n.gguf", '1', "hello", true);
    assert_eq!(hub.remove_file("org/m", "m.gguf").unwrap(), Some(0));
    assert!(store.exists() && !hub.folder("org/m").exists());
    assert_eq!(
      fs::read_to_string(hub.find_file(&pin("org/n", "n.gguf", 'a', '1')).unwrap()).unwrap(),
      "hello"
    );
    assert_eq!(hub.remove_file("org/n", "n.gguf").unwrap(), Some(5));
    assert!(!store.exists());

    // A link the list misses counts too.
    let store = share(&hub, "org/m", "m.gguf", '1', "hello", true);
    share(&hub, "org/n", "n.gguf", '1', "hello", false);
    assert_eq!(hub.remove_file("org/m", "m.gguf").unwrap(), Some(0));
    assert_eq!(
      fs::read_to_string(hub.find_file(&pin("org/n", "n.gguf", 'a', '1')).unwrap()).unwrap(),
      "hello"
    );
    assert!(store.exists());
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn remove_keeps_a_shared_blob_it_cannot_check() {
    use std::os::unix::fs::PermissionsExt;
    let hub = temp("shared-denied");
    for listed in [true, false] {
      let store = share(&hub, "org/m", "m.gguf", '1', "hello", true);
      share(&hub, "org/n", "n.gguf", '1', "hello", listed);
      let blobs = hub.folder("org/n").join("blobs");
      fs::set_permissions(&blobs, fs::Permissions::from_mode(0o000)).unwrap();
      if fs::read_dir(&blobs).is_ok() {
        fs::set_permissions(&blobs, fs::Permissions::from_mode(0o755)).unwrap();
        break; // root reads it anyway
      }
      let freed = hub.remove_file("org/m", "m.gguf").unwrap();
      fs::set_permissions(&blobs, fs::Permissions::from_mode(0o755)).unwrap();
      assert_eq!((freed, store.exists()), (Some(0), true), "listed: {listed}");
      fs::remove_dir_all(hub.folder("org/n")).unwrap();
      fs::remove_file(store.with_extension("refs")).unwrap();
    }
    fs::remove_dir_all(&hub.root).unwrap();
  }

  #[cfg(unix)]
  #[test]
  fn remove_mixes_shared_and_own_blobs() {
    let hub = temp("shared-mixed");
    let kept = share(&hub, "org/m", "x.gguf", '1', "hello", true);
    share(&hub, "org/n", "x.gguf", '1', "hello", true);
    let gone = share(&hub, "org/m", "y.gguf", '2', "four", true);
    hub.install(&pin("org/m", "z.gguf", 'a', '3'), write("abc")).unwrap();
    assert_eq!(hub.remove_file("org/m", "x.gguf").unwrap(), Some(0));
    assert_eq!(hub.remove_file("org/m", "y.gguf").unwrap(), Some(4));
    assert!(kept.exists() && !gone.exists());
    assert_eq!(
      fs::read_to_string(hub.find_file(&pin("org/m", "z.gguf", 'a', '3')).unwrap()).unwrap(),
      "abc"
    );
    assert_eq!(hub.remove_file("org/m", "z.gguf").unwrap(), Some(3));
    assert!(!hub.folder("org/m").exists());
    assert_eq!(
      fs::read_to_string(hub.find_file(&pin("org/n", "x.gguf", 'a', '1')).unwrap()).unwrap(),
      "hello"
    );
    fs::remove_dir_all(&hub.root).unwrap();
  }

  /// Serves `body` to one request: honours `Range: bytes=N-` with 206, or always 200 when `range`
  /// is false, like a mirror that ignores it. With `stall` it sends only the first `stall` bytes
  /// and keeps the connection open until the client hangs up.
  fn serve_once(body: &'static [u8], range: bool, stall: Option<usize>) -> String {
    use std::io::{BufRead, BufReader};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/f", listener.local_addr().unwrap());
    std::thread::spawn(move || {
      let (stream, _) = listener.accept().unwrap();
      let mut reader = BufReader::new(stream.try_clone().unwrap());
      let mut from = 0;
      loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
          break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
          from = v.trim().trim_end_matches('-').parse().unwrap();
        }
      }
      let (status, range_header, part) = if range {
        let range_header =
          format!("Content-Range: bytes {from}-{}/{}\r\n", body.len() - 1, body.len());
        ("206 Partial Content", range_header, &body[from..])
      } else {
        ("200 OK", String::new(), body)
      };
      let mut out = stream;
      let head = format!(
        "HTTP/1.1 {status}\r\n{range_header}Content-Length: {}\r\nConnection: close\r\n\r\n",
        part.len()
      );
      out.write_all(head.as_bytes()).unwrap();
      out.write_all(&part[..stall.unwrap_or(part.len())]).unwrap();
      let _ = reader.read_to_end(&mut Vec::new());
    });
    url
  }

  /// Answers one request with `status` and `headers`, as the Hub answers a HEAD of a file in a
  /// repository (302 to its CDN): the Hub's endpoint, and the request's lines.
  fn hub_once(
    status: &'static str,
    headers: String,
  ) -> (String, std::sync::mpsc::Receiver<String>) {
    use std::io::{BufRead, BufReader};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let (endpoint, (tx, rx)) =
      (format!("http://{}", listener.local_addr().unwrap()), std::sync::mpsc::channel());
    std::thread::spawn(move || {
      let (mut stream, _) = listener.accept().unwrap();
      let lines = BufReader::new(stream.try_clone().unwrap()).lines().map(|l| l.unwrap());
      let request: Vec<String> = lines.take_while(|l| !l.is_empty()).collect();
      tx.send(request.join("\n")).unwrap();
      let reply = format!("HTTP/1.1 {status}\r\n{headers}Content-Length: 0\r\n\r\n");
      stream.write_all(reply.as_bytes()).unwrap();
    });
    (endpoint, rx)
  }

  #[test]
  fn head_takes_only_the_pinned_file() {
    let p = pin("org/m", "m.gguf", 'a', '1');
    let head = |commit: &str, etag: &str| {
      let headers = format!("X-Repo-Commit: {commit}\r\nX-Linked-Etag: \"{etag}\"\r\n");
      let headers = headers + "X-Linked-Size: 5\r\nLocation: https://cdn/b\r\n";
      let (endpoint, request) = hub_once("302 Found", headers);
      let got = head(&agent(Duration::from_secs(5)), &endpoint, None, &p);
      let request = request.recv().unwrap().to_lowercase();
      assert!(request.starts_with(&format!("head /org/m/resolve/{}/m.gguf ", p.commit)));
      assert!(!request.contains("authorization"), "no token, no header");
      got
    };
    assert_eq!(head(&p.commit, &p.sha256).unwrap(), ("https://cdn/b".into(), 5));
    let hub = |got: Try<_>| matches!(got, Err(Failed(Error::Hub(_), None)));
    assert!(hub(head(&p.commit, &"2".repeat(64))), "another content");
    assert!(hub(head(&"b".repeat(40), &p.sha256)), "another commit");
  }

  #[test]
  fn head_sends_the_token_and_waits_out_a_429() {
    let p = pin("org/m", "m.gguf", 'a', '1');
    let limit = "RateLimit: \"resolvers\";r=0;t=120\r\n".into();
    let (endpoint, request) = hub_once("429 Too Many Requests", limit);
    let got = head(&agent(Duration::from_secs(5)), &endpoint, Some("hf_x"), &p);
    assert!(request.recv().unwrap().to_lowercase().contains("\nauthorization: bearer hf_x"));
    let Err(Failed(e, wait)) = got else { panic!("a 429 passed") };
    assert!(matches!(e, Error::Http { status: Some(429), .. }) && transient(&e), "{e}");
    assert!(e.to_string().ends_with("http status: 429, rate limited for 121 s"), "{e}");
    assert_eq!(wait, Some(Duration::from_secs(121)));
  }

  #[test]
  fn a_cancel_lands_during_the_wait() {
    let p = pin("org/m", "m.gguf", 'a', '1');
    let limit = "RateLimit: \"resolvers\";r=0;t=60\r\n".into();
    let (endpoint, _request) = hub_once("429 Too Many Requests", limit);
    let part = std::env::temp_dir().join(format!("wavo-{}-wait.incomplete", std::process::id()));
    let (start, mut calls) = (Instant::now(), Vec::new());
    let got = fetch(&endpoint, None, &p, &part, &mut |p: Progress<'_>| {
      calls.push((p.retrying.map(|e| e.to_string()), p.waiting, p.total));
      if calls.len() < 2 { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
    });
    assert!(matches!(got, Err(Error::Cancelled)), "{got:?}");
    assert!(start.elapsed() < Duration::from_secs(5), "took {:?}", start.elapsed());
    let (retrying, waiting, total) = &calls[0];
    assert!(retrying.as_ref().unwrap().ends_with("rate limited for 61 s"));
    assert_eq!((waiting, total), (&None, &5));
    let left = calls[1].1.unwrap();
    assert!(calls[1].0.is_none() && left < Duration::from_secs(61) && left > Duration::ZERO);
  }

  #[test]
  fn waits_only_as_a_429_asks() {
    let wait = |status: u16, header: Option<(&str, &str)>| {
      let mut resp = ureq::http::Response::builder().status(status);
      if let Some((k, v)) = header {
        resp = resp.header(k, v);
      }

      match check("u", Ok(resp.body(ureq::Body::builder().data("")).unwrap())) {
        Ok(_) => None,
        Err(Failed(e, wait)) => Some((e.to_string(), wait.map(|w| w.as_secs()))),
      }
    };
    let after = Some(("Retry-After", "30"));
    assert_eq!(wait(302, after), None);
    assert_eq!(
      wait(429, after),
      Some(("u: http status: 429, rate limited for 30 s".into(), Some(30)))
    );
    assert_eq!(wait(429, None), Some(("u: http status: 429".into(), None)), "the backoff then");
    assert_eq!(wait(503, after), Some(("u: http status: 503".into(), None)));
    assert_eq!(wait(404, None), Some(("u: http status: 404".into(), None)));
  }

  #[test]
  fn download_resumes_or_restarts() {
    let hub = temp("download");
    fs::create_dir_all(&hub.root).unwrap();
    let part = hub.root.join("f.incomplete");
    let body: &[u8] = b"hello, world";
    let mut hash = Sha256::new();
    hash.update(body);
    let sha256 = hash.hex();
    let agent = agent(Duration::from_millis(300));
    let get = |range, stall| {
      let url = serve_once(body, range, stall);
      let size = body.len() as u64;
      download(&agent, &url, &part, size, &sha256, &mut |_| ControlFlow::Continue(()))
    };
    for range in [true, false] {
      fs::write(&part, b"hello").unwrap();
      get(range, None).unwrap();
      // 206 continues after the 5 bytes already there; 200 ignored Range, so the part starts over.
      assert_eq!(fs::read(&part).unwrap(), body, "range: {range}");
    }

    // A body that stops coming fails after the idle time, and the retry continues from there.
    fs::write(&part, b"hello").unwrap();
    let start = std::time::Instant::now();
    let stalled = get(true, Some(2)).unwrap_err().0;
    assert!(start.elapsed() < Duration::from_secs(5), "took {:?}", start.elapsed());
    assert!(transient(&stalled), "a stall is retried: {stalled}");
    assert_eq!(fs::read(&part).unwrap(), b"hello, ");
    get(true, None).unwrap();
    assert_eq!(fs::read(&part).unwrap(), body);

    // Other bytes than the pin's: the part goes, and the pull fails without a retry.
    fs::write(&part, b"HELLO").unwrap();
    let wrong = get(true, None).unwrap_err().0;
    assert!(!transient(&wrong) && wrong.to_string().contains("SHA-256"), "{wrong}");
    assert_eq!(fs::read(&part).unwrap(), b"");
    // A part complete before, as a pull cancelled after its last chunk leaves it, is checked too.
    fs::write(&part, body).unwrap();
    download(&agent, "http://unused", &part, 12, &sha256, &mut |_| ControlFlow::Continue(()))
      .unwrap();

    // A 206 with a mismatched Content-Range is rejected.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let bad_url = format!("http://{}/f", listener.local_addr().unwrap());
    std::thread::spawn(move || {
      let (mut stream, _) = listener.accept().unwrap();
      let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
      loop {
        let mut line = String::new();
        if std::io::BufRead::read_line(&mut reader, &mut line).unwrap_or(0) == 0
          || line.trim().is_empty()
        {
          break;
        }
      }
      let reply = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-11/12\r\n\
                   Content-Length: 12\r\nConnection: close\r\n\r\nhello, world";
      let _ = stream.write_all(reply.as_bytes());
    });
    fs::write(&part, b"hello").unwrap();
    let bad = download(&agent, &bad_url, &part, 12, &sha256, &mut |_| ControlFlow::Continue(()))
      .unwrap_err()
      .0;
    assert!(!transient(&bad) && bad.to_string().contains("Content-Range"), "{bad}");
    fs::remove_dir_all(&hub.root).unwrap();
  }
}
