// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! What a repository on the Hub holds, read before anything downloads: its GGUF files at a
//! commit from the Hub's API, and each file's header in Range requests.

use std::io::{self, Read};

use serde_json::Value;

use super::cache::{self, Pin};
use super::link;
use crate::gguf::{self, Gguf, Parse};
use crate::{Error, Result};

/// What the first request of a header asks for: the whole header of most models.
const FIRST: u64 = 256 << 10;

/// The longest answer of the Hub's API read: a repository of thousands of files.
const MAX_LISTING: u64 = 32 << 20;

/// A GGUF file of a repository at a commit, from the Hub's API.
pub(super) struct Listed {
  /// Its path in the repository.
  pub(super) file: String,
  pub(super) size: u64,
  /// Its LFS oid; `None` for a file in Git itself, whose ETag is no SHA-256.
  pub(super) sha256: Option<String>,
}

/// The Hub at `$HF_ENDPOINT` with `$HF_TOKEN`, as `Hub::pull` reaches it.
pub(super) struct Remote {
  endpoint: String,
  token: Option<String>,
  agent: ureq::Agent,
}

impl Remote {
  pub(super) fn new() -> Self {
    Self { endpoint: cache::endpoint(), token: cache::token(), agent: cache::agent(cache::IDLE) }
  }

  /// The repository as the Hub spells it, the commit `rev` of it is at (the default branch's for
  /// `None`), and its `.gguf` files: one request of the API's
  /// `models/<repo>/revision/<rev>?blobs=true`.
  pub(super) fn files(
    &self,
    repo: &str,
    rev: Option<&str>,
  ) -> Result<(String, String, Vec<Listed>)> {
    let at = rev.map(|r| format!("/revision/{}", link::encode(r).replace('/', "%2F")));
    let url = format!("{}/api/models/{repo}{}?blobs=true", self.endpoint, at.unwrap_or_default());
    let req = self.agent.get(&url).header("Accept", "application/json");
    let resp = req.header("Accept-Encoding", "identity");
    let resp = match &self.token {
      Some(t) => resp.header("Authorization", format!("Bearer {t}")).call(),
      None => resp.call(),
    };
    // The refusals' bodies say why; `check` makes the other error statuses errors.
    let resp = match resp.map_err(|e| cache::http(&url, e))? {
      r if matches!(r.status().as_u16(), 401 | 403 | 404) => r,
      r => cache::check(&url, Ok(r)).map_err(|f| f.0)?,
    };
    let status = resp.status().as_u16();
    let text = resp.into_body().with_config().limit(MAX_LISTING).read_to_string();
    let json = text.as_deref().ok().and_then(|t| serde_json::from_str::<Value>(t).ok());
    if status >= 400 {
      let said = json.as_ref().and_then(|j| Some(field(j, "error")?.as_str()?.to_owned()));
      return Err(Error::Hub(self.denied(repo, status, said)));
    }

    text.map_err(|e| cache::http(&url, e))?;
    let bad = |what: &str| Error::Hub(format!("{url}: {what}"));
    let json = json.ok_or_else(|| bad("not JSON"))?;
    let id = field(&json, "id").and_then(Value::as_str).map(str::to_owned);
    let repo = id.filter(|id| id.eq_ignore_ascii_case(repo)).unwrap_or(repo.into());
    let repo = repo.as_str();
    let commit = field(&json, "sha").and_then(Value::as_str).map(str::to_owned);
    let commit = commit.filter(|c| cache::hex(c, &[40])).ok_or_else(|| bad("no commit"))?;
    let siblings = field(&json, "siblings").and_then(Value::as_array);
    let mut files = Vec::new();
    for s in siblings.ok_or_else(|| bad("no file list"))? {
      let name = field(s, "rfilename").and_then(Value::as_str);
      let Some(file) = name.filter(|n| n.to_ascii_lowercase().ends_with(".gguf")) else { continue };
      // The path as a link names it, so that `link::parse` takes it back.
      if link::parse(&format!("{repo}/{file}")).is_none_or(|l| l.file.as_deref() != Some(file)) {
        continue;
      }

      let lfs = field(s, "lfs");
      let size = lfs.and_then(|l| field(l, "size")).or_else(|| field(s, "size"));
      let size = size.and_then(Value::as_u64);
      let sha256 = lfs.and_then(|l| Some(field(l, "sha256")?.as_str()?.to_owned()));
      let sha256 = sha256.filter(|h| cache::hex(h, &[64]));
      let size = size.ok_or_else(|| bad(&format!("no size of {file}")))?;
      files.push(Listed { file: file.to_owned(), size, sha256 });
    }
    files.sort_by(|a, b| a.file.cmp(&b.file));
    Ok((repo.into(), commit, files))
  }

  /// Why the Hub refused `repo`: it answers 401 for a repository that doesn't exist, as for a
  /// private one, so that names don't leak.
  fn denied(&self, repo: &str, status: u16, said: Option<String>) -> String {
    let said = said.map(|s| format!(" (the Hub: {s})")).unwrap_or_default();
    match (status, &self.token) {
      (404, _) => format!("{repo}: not found{said}"),
      (_, None) => format!(
        "{repo}: no such model repository, or a private or gated one: set HF_TOKEN to a token of \
         an account with access{said}"
      ),
      (_, Some(_)) => {
        format!("{repo}: no such model repository, or one HF_TOKEN's account can't read{said}")
      }
    }
  }

  /// The header of the pinned file, read in Range requests of as many bytes as it takes: 256 KiB,
  /// then what the parse says it needs, at least twice as much each time, up to
  /// [`gguf::MAX_HEADER`]. The architecture is checked as soon as it arrives, so an LLM's
  /// vocabulary of megabytes isn't read.
  pub(super) fn header(&self, pin: &Pin) -> Result<Gguf> {
    let head = cache::head(&self.agent, &self.endpoint, self.token.as_deref(), pin);
    let (url, size) = head.map_err(|f| match f.0 {
      Error::Http { status: Some(status @ (401 | 403)), .. } => {
        Error::Hub(self.denied(&pin.repo, status, None))
      }
      e => e,
    })?;
    if size != pin.size {
      let (file, listed) = (&pin.file, pin.size);
      return Err(Error::Hub(format!("{file}: {size} bytes, the Hub's list said {listed}")));
    }
    if size == 0 {
      return Err(Error::Hub(format!("{}: empty file", pin.file)));
    }

    let (mut head, mut want, mut arch) = (Vec::new(), FIRST.min(size), None);
    loop {
      self.read(&url, &mut head, want)?;
      if arch.is_none() {
        arch = gguf::peek(&head, size, "general.architecture");
        if let Some(arch) = &arch {
          crate::supported(arch)?;
        }
      }

      match Gguf::from_head(&head, size) {
        Ok(g) => return Ok(g),
        Err(Parse::Short(need)) => {
          want = (need as u64).max(2 * head.len() as u64).min(size).min(gguf::MAX_HEADER as u64);
          if want <= head.len() as u64 {
            return Err(Error::Hub(format!("{}: truncated header", pin.file)));
          }
        }
        Err(Parse::Bad(e)) => return Err(e),
      }
    }
  }

  /// Appends bytes `head.len()..want` of the file at `url` to `head`. A server that ignores Range
  /// sends the whole file: the bytes before are skipped and the rest isn't read.
  fn read(&self, url: &str, head: &mut Vec<u8>, want: u64) -> Result<()> {
    let from = head.len() as u64;
    if want <= from {
      return Ok(());
    }
    let req = self.agent.get(url).header("Range", format!("bytes={from}-{}", want - 1));
    let resp =
      cache::check(url, req.header("Accept-Encoding", "identity").call()).map_err(|f| f.0)?;
    let range = resp.headers().get("content-range").and_then(|v| v.to_str().ok());
    let skip = match resp.status().as_u16() {
      206 if range.is_some_and(|r| r.starts_with(&format!("bytes {from}-"))) => 0,
      200 => from,
      status => {
        let message = format!("a header read of bytes {from}-{want} answered {status}");
        return Err(Error::Http { url: url.into(), status: Some(status), message });
      }
    };

    let mut body = resp.into_body().into_reader();
    io::copy(&mut (&mut body).take(skip), &mut io::sink())?;
    let n = (&mut body).take(want - from).read_to_end(head)? as u64;
    if n < want - from {
      let message = format!("the header broke off at byte {}", from + n);
      return Err(Error::Http { url: url.into(), status: None, message });
    }
    Ok(())
  }
}

/// The value of `key` in a JSON object.
fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
  v.get(key)
}

#[cfg(test)]
mod tests {
  use std::io::{BufRead, BufReader, Write};
  use std::net::TcpListener;

  use super::*;

  #[test]
  fn rejects_zero_size_remote_gguf_without_underflow() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let sha = "0".repeat(64);
    let sha_reply = sha.clone();
    std::thread::spawn(move || {
      let (mut stream, _) = listener.accept().unwrap();
      let mut reader = BufReader::new(stream.try_clone().unwrap());
      loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
          break;
        }
      }
      let reply = format!(
        "HTTP/1.1 200 OK\r\nX-Repo-Commit: {}\r\nX-Linked-Etag: \"{sha_reply}\"\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n",
        "a".repeat(40)
      );
      let _ = stream.write_all(reply.as_bytes());
    });

    let remote = Remote { endpoint, token: None, agent: cache::agent(cache::IDLE) };
    let pin = Pin {
      repo: "o/r".into(),
      file: "empty.gguf".into(),
      commit: "a".repeat(40),
      sha256: sha,
      size: 0,
    };
    let Err(err) = remote.header(&pin) else { panic!("expected empty file error") };
    assert!(err.to_string().contains("empty file"), "{err}");

    let mut head = Vec::new();
    assert!(remote.read("http://127.0.0.1:9/unused", &mut head, 0).is_ok());
    assert!(head.is_empty());
  }
}
