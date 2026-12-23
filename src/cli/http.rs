// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The HTTP/1.1 that `wavo serve` speaks: a request head parsed by `httparse`, a body by
//! Content-Length or chunked, a `multipart/form-data` form, and a response that closes the
//! connection.

use std::io::{self, BufRead, Read, Write};

/// The longest request head (request line and headers), and line of a chunked body, in bytes.
const MAX_HEAD: usize = 64 << 10;
/// The most fields a form may have, the unnamed ones too.
const MAX_PARTS: usize = 32;

/// Why a request fails: its status code and a message for the client and the log.
#[derive(Debug, PartialEq)]
pub struct Fail {
  pub status: u16,
  pub message: String,
}

pub type Res<T> = Result<T, Fail>;

pub fn fail(status: u16, message: impl Into<String>) -> Fail {
  Fail { status, message: message.into() }
}

impl From<io::Error> for Fail {
  fn from(e: io::Error) -> Self {
    match e.kind() {
      io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
        fail(408, "the request came too slowly")
      }
      _ => fail(400, format!("reading the request: {e}")),
    }
  }
}

/// A request line and its headers.
pub struct Head {
  pub method: String,
  /// The path without the query.
  pub path: String,
  /// What follows the `?`, as sent: `a=1&b=2`.
  pub query: String,
  /// Names in lowercase, values as sent.
  pub headers: Vec<(String, String)>,
}

impl Head {
  /// The first header named `name`, given in lowercase.
  pub fn header(&self, name: &str) -> Option<&str> {
    self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
  }
}

/// Reads a request head: `None` when the connection closes before a request starts.
pub fn head(r: &mut impl BufRead) -> Res<Option<Head>> {
  let mut buf = Vec::new();
  while !buf.ends_with(b"\r\n\r\n") && !buf.ends_with(b"\n\n") {
    let room = (MAX_HEAD + 1 - buf.len()) as u64;
    if r.by_ref().take(room).read_until(b'\n', &mut buf)? == 0 {
      return if buf.is_empty() { Ok(None) } else { Err(fail(400, "the request ended early")) };
    }

    if buf.len() > MAX_HEAD {
      return Err(fail(431, "the request head is over 64 KiB"));
    }
  }

  let mut headers = [httparse::EMPTY_HEADER; 64];
  let mut req = httparse::Request::new(&mut headers);
  match req.parse(&buf) {
    Ok(httparse::Status::Complete(_)) => {}
    Err(httparse::Error::TooManyHeaders) => return Err(fail(431, "over 64 headers")),
    _ => return Err(fail(400, "not an HTTP request")),
  }

  let (method, path) = (req.method.unwrap_or_default(), req.path.unwrap_or_default());
  let (path, query) = path.split_once('?').unwrap_or((path, ""));
  let header = |h: &httparse::Header| {
    (h.name.to_ascii_lowercase(), String::from_utf8_lossy(h.value).into_owned())
  };
  let headers = req.headers.iter().map(header).collect();
  Ok(Some(Head { method: method.into(), path: path.into(), query: query.into(), headers }))
}

/// The value of `key` in a `query` such as `a=1&b=2`, as sent: not percent-decoded, which the
/// values `wavo serve` reads (codes and format names) don't need.
pub fn query<'a>(query: &'a str, key: &str) -> Option<&'a str> {
  query.split('&').find_map(|p| p.split_once('=').filter(|(k, _)| *k == key).map(|(_, v)| v))
}

/// The request body with `head`, read by its Content-Length or chunked encoding, of up to
/// `limit` bytes. Once the length is known to fit, it answers `Expect: 100-continue` on `w`.
///
/// It reads as the body's bytes arrive, so a form can be parsed as it is uploaded: at most a
/// chunk or the caller's buffer is held in memory.
pub struct BodyReader<'a, R: BufRead> {
  r: &'a mut R,
  framing: Framing,
  /// The body bytes read so far, for `limit`.
  read: usize,
  limit: usize,
}

enum Framing {
  /// Content-Length body with `left` bytes remaining.
  Length(u64),
  /// Chunked body with `left` bytes remaining in the current chunk (`0` before the next size line).
  Chunked { left: u64 },
  /// Clean EOF reached.
  Done,
  /// HTTP-level failure reported through `Read` as an `io::Error`, kept for `take_error`.
  Failed(Option<Fail>),
}

impl<'a, R: BufRead> BodyReader<'a, R> {
  pub fn new(
    r: &'a mut R,
    w: &mut impl Write,
    head: &Head,
    limit: usize,
  ) -> Res<BodyReader<'a, R>> {
    let encoding = head.header("transfer-encoding").map(str::to_ascii_lowercase);
    let chunked = encoding.is_some_and(|e| e.ends_with("chunked"));
    let framing = match head.header("content-length") {
      _ if chunked => Framing::Chunked { left: 0 },
      Some(len) => {
        let len = len.trim().parse::<u64>().map_err(|_| fail(400, "bad Content-Length"))?;
        if len > limit as u64 {
          return Err(too_large(limit));
        }
        Framing::Length(len)
      }
      None => return Err(fail(411, "send the body with a Content-Length or chunked")),
    };

    if head.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
      w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
      w.flush()?;
    }

    Ok(BodyReader { r, framing, read: 0, limit })
  }

  /// The length of a Content-Length body, for sizing a buffer up front.
  pub fn len(&self) -> Option<usize> {
    match self.framing {
      Framing::Length(left) => usize::try_from(left).ok(),
      _ => None,
    }
  }

  /// The status of the last failure, when `Read` reported one.
  pub fn take_error(&mut self) -> Option<Fail> {
    match &mut self.framing {
      Framing::Failed(error) => error.take(),
      _ => None,
    }
  }

  /// Converts a failed `Read` call into its HTTP-level `Fail` when recorded, else maps `err`.
  fn finish_err(&mut self, err: io::Error) -> Fail {
    self.take_error().unwrap_or_else(|| err.into())
  }

  fn http_error(&mut self, f: Fail) -> io::Error {
    let message = f.message.clone();
    self.framing = Framing::Failed(Some(f));
    io::Error::new(io::ErrorKind::InvalidData, message)
  }

  /// A line of the framing, its HTTP-level failure kept for `take_error`.
  fn next_line(&mut self) -> io::Result<Vec<u8>> {
    match line(self.r) {
      Ok(l) => Ok(l),
      Err(f) => Err(self.http_error(f)),
    }
  }

  /// Reads one chunked chunk: its size line, its data and line end, up to the empty chunk and
  /// its trailers.
  fn chunk(&mut self, mut left: u64, buf: &mut [u8]) -> io::Result<usize> {
    if left == 0 {
      let size = match httparse::parse_chunk_size(&self.next_line()?) {
        Ok(httparse::Status::Complete((_, size))) => size,
        _ => return Err(self.http_error(fail(400, "bad chunk size"))),
      };
      if size == 0 {
        self.trailers()?;
        self.framing = Framing::Done;
        return Ok(0);
      }
      if size > self.limit.saturating_sub(self.read) as u64 {
        return Err(self.http_error(too_large(self.limit)));
      }
      left = size;
      self.framing = Framing::Chunked { left };
    }

    let want = (buf.len() as u64).min(left) as usize;
    let n = self.r.read(&mut buf[..want])?;
    if n == 0 {
      return Err(self.http_error(fail(400, "a chunked body ended early")));
    }
    left -= n as u64;
    self.read = self.read.saturating_add(n);
    self.framing = Framing::Chunked { left };
    if left == 0 && !matches!(&self.next_line()?[..], b"\r\n" | b"\n") {
      return Err(self.http_error(fail(400, "bad chunk")));
    }
    Ok(n)
  }

  /// The trailer lines after the last chunk, up to an empty one.
  fn trailers(&mut self) -> io::Result<()> {
    let mut trailers = 0usize;
    loop {
      let l = self.next_line()?;
      match &l[..] {
        b"\r\n" | b"\n" => return Ok(()),
        _ if trailers.saturating_add(l.len()) > MAX_HEAD => {
          return Err(self.http_error(fail(431, "the trailers are over 64 KiB")));
        }
        _ => trailers = trailers.saturating_add(l.len()),
      }
    }
  }
}

impl<R: BufRead> Read for BodyReader<'_, R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    if buf.is_empty() {
      return Ok(0);
    }
    match self.framing {
      Framing::Done => Ok(0),
      Framing::Failed(ref err) => {
        let msg = err.as_ref().map_or("body reader already failed", |f| f.message.as_str());
        Err(io::Error::new(io::ErrorKind::InvalidData, msg))
      }
      Framing::Length(0) => {
        self.framing = Framing::Done;
        Ok(0)
      }
      Framing::Length(left) => {
        let want = (buf.len() as u64).min(left) as usize;
        let n = self.r.read(&mut buf[..want])?;
        if n == 0 {
          return Err(self.http_error(fail(400, "the body ended early")));
        }
        let remaining = left - n as u64;
        self.framing = if remaining == 0 { Framing::Done } else { Framing::Length(remaining) };
        self.read = self.read.saturating_add(n);
        Ok(n)
      }
      Framing::Chunked { left } => self.chunk(left, buf),
    }
  }
}

/// Reads the body of the request with `head`, of up to `limit` bytes, by its Content-Length or
/// chunked. Once the length is known to fit, answers `Expect: 100-continue` on `w`.
pub fn body(r: &mut impl BufRead, w: &mut impl Write, head: &Head, limit: usize) -> Res<Vec<u8>> {
  let mut body = BodyReader::new(r, w, head, limit)?;
  // Reserve what a normal payload is, never what a forged Content-Length claims.
  let len = body.len().unwrap_or(0).min(4 << 20);
  let mut bytes = Vec::with_capacity(len);
  match body.read_to_end(&mut bytes) {
    Ok(_) => Ok(bytes),
    Err(e) => Err(body.finish_err(e)),
  }
}

fn too_large(limit: usize) -> Fail {
  fail(413, format!("the body is over {} MB", limit >> 20))
}

/// A line with its line end.
fn line(r: &mut impl BufRead) -> Res<Vec<u8>> {
  let mut line = Vec::new();
  r.by_ref().take(MAX_HEAD as u64).read_until(b'\n', &mut line)?;
  if !line.ends_with(b"\n") {
    return Err(fail(400, "a chunked body ended early"));
  }

  Ok(line)
}

/// The parameter `key` of a header value such as `form-data; name="file"`, unquoted.
fn param(value: &str, key: &str) -> Option<String> {
  value.split(';').skip(1).find_map(|p| {
    let (k, v) = p.split_once('=')?;
    k.trim().eq_ignore_ascii_case(key).then(|| v.trim().trim_matches('"').to_string())
  })
}

/// Finds `needle` in `haystack[from..]`, prefiltering on its first and last byte with one
/// AVX2 scan on x86_64 instead of re-entering a vector routine at every byte offset.
fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
  if needle.is_empty() {
    return (from <= haystack.len()).then_some(from);
  }
  let hay = haystack.get(from..)?;
  #[cfg(target_arch = "x86_64")]
  {
    if needle.len() > 1 && hay.len() >= 32 && std::is_x86_feature_detected!("avx2") {
      // SAFETY: AVX2 support was just checked, and `find_avx2` keeps every load within `hay`.
      return unsafe { find_avx2(hay, needle) }.map(|pos| from + pos);
    }
  }
  find_scalar(hay, needle).map(|pos| from + pos)
}

/// Finds the first occurrence of `needle` in `hay`, one candidate offset at a time.
fn find_scalar(hay: &[u8], needle: &[u8]) -> Option<usize> {
  if needle.is_empty() {
    return Some(0);
  }
  let last_idx = needle.len() - 1;
  let last = needle[last_idx];
  (0..hay.len().checked_sub(last_idx)?).find(|&pos| {
    hay[pos] == needle[0] && hay[pos + last_idx] == last && &hay[pos..pos + needle.len()] == needle
  })
}

/// Finds the first occurrence of `needle` in `hay` with one AVX2 scan: each 32-byte chunk
/// compares the bytes at `i` with the first byte and the bytes at `i + last_idx` with the last
/// one, so only their matches are compared in full. The bytes past the last whole chunk are
/// scanned by [`find_scalar`].
///
/// `needle` must not be empty.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_avx2(hay: &[u8], needle: &[u8]) -> Option<usize> {
  use std::arch::x86_64::{
    _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
  };
  let Some(&second) = needle.get(1) else {
    return find_scalar(hay, needle);
  };
  let last_idx = needle.len() - 1;
  let first_v = _mm256_set1_epi8(needle[0] as i8);
  let last_v = _mm256_set1_epi8(needle[last_idx] as i8);
  let ptr = hay.as_ptr();
  let mut i = 0usize;
  // Both loads read 32 bytes from `i` and `i + last_idx`, so they need that much room.
  while i + 32 <= hay.len().saturating_sub(last_idx) {
    // SAFETY: `i + last_idx + 32 <= hay.len()`, so both 32-byte loads stay within `hay`.
    let head = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
    let tail = unsafe { _mm256_loadu_si256(ptr.add(i + last_idx).cast()) };
    let both = _mm256_and_si256(_mm256_cmpeq_epi8(head, first_v), _mm256_cmpeq_epi8(tail, last_v));
    let mut mask = _mm256_movemask_epi8(both) as u32;
    while mask != 0 {
      let bit = mask.trailing_zeros() as usize;
      mask &= mask - 1;
      let pos = i + bit;
      if hay[pos + 1] == second && &hay[pos..pos + needle.len()] == needle {
        return Some(pos);
      }
    }
    i += 32;
  }

  find_scalar(&hay[i..], needle).map(|pos| i + pos)
}

/// The longest small form field `multipart_stream` keeps, in bytes.
const MAX_FORM_FIELD: usize = 64 << 10;
/// The buffer `multipart_stream` scans the boundary in: compacted before it grows past this size,
/// so a file upload is never held in memory.
const FORM_BUFFER: usize = 64 << 10;

/// The audio field of a form being streamed: a `Read` of its bytes, from the request as they
/// arrive.
pub struct FileReader<'p, 'a, R: BufRead> {
  form: &'p mut Form<'a, R>,
}

impl<R: BufRead> Read for FileReader<'_, '_, R> {
  fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
    match self.form.read_part(out) {
      Ok(n) => Ok(n),
      Err(f) => {
        let e = io::Error::new(io::ErrorKind::InvalidData, f.message.clone());
        self.form.state = FormState::Failed(Some(f));
        Err(e)
      }
    }
  }
}

enum FormState {
  /// Ready to scan for the next boundary delimiter (at form start or after a completed part).
  Boundary,
  /// Streaming bytes of the current part up to the next boundary delimiter.
  Part,
  /// Closing `--boundary--` delimiter reached.
  Done,
  /// HTTP/framing failure recorded while reading a part through `FileReader`.
  Failed(Option<Fail>),
}

/// A `multipart/form-data` body streamed from `BodyReader`, with a sliding buffer over the
/// boundary.
struct Form<'a, R: BufRead> {
  body: BodyReader<'a, R>,
  buf: Vec<u8>,
  pos: usize,
  len: usize,
  /// Offset in `buf` (`>= pos`) proven free of `delim` before this position, so repeated small
  /// reads scan each byte at most once.
  scanned: usize,
  delim: Vec<u8>,
  parts: usize,
  state: FormState,
}

impl<'a, R: BufRead> Form<'a, R> {
  fn new(r: &'a mut R, w: &mut impl Write, head: &Head, limit: usize) -> Res<Form<'a, R>> {
    let content_type = head.header("content-type").unwrap_or_default();
    let kind = content_type.split(';').next().unwrap_or_default().trim();
    if !kind.eq_ignore_ascii_case("multipart/form-data") {
      return Err(fail(415, "send the request as multipart/form-data"));
    }
    let boundary = param(content_type, "boundary")
      .ok_or_else(|| fail(415, "send the request as multipart/form-data"))?;
    if !(1..=70).contains(&boundary.len()) {
      return Err(fail(400, "a multipart boundary is 1 to 70 characters (RFC 2046)"));
    }
    let body = BodyReader::new(r, w, head, limit)?;
    // A leading line end lets the first boundary match like every other one.
    let mut buf = vec![0u8; FORM_BUFFER];
    buf[0] = b'\r';
    buf[1] = b'\n';
    Ok(Form {
      body,
      buf,
      pos: 0,
      len: 2,
      scanned: 0,
      delim: format!("\r\n--{boundary}").into_bytes(),
      parts: 0,
      state: FormState::Boundary,
    })
  }

  fn take_error(&mut self) -> Option<Fail> {
    match &mut self.state {
      FormState::Failed(err) => err.take(),
      _ => None,
    }
  }

  fn advance(&mut self, n: usize) {
    self.pos += n;
    if self.scanned < self.pos {
      self.scanned = self.pos;
    }
  }

  fn find_delim(&mut self) -> Option<usize> {
    if let Some(abs) = find(&self.buf[..self.len], &self.delim, self.scanned) {
      self.scanned = abs;
      return Some(abs - self.pos);
    }
    let overlap = self.delim.len().saturating_sub(1);
    self.scanned = self.len.saturating_sub(overlap).max(self.pos);
    None
  }

  /// Reads from the body directly into `self.buf` until `want` bytes are unread, unless it ends
  /// first.
  fn fill(&mut self, want: usize) -> Res<bool> {
    while self.len - self.pos < want {
      let avail = self.len - self.pos;
      if avail == 0 {
        self.pos = 0;
        self.len = 0;
        self.scanned = 0;
      } else if self.len == self.buf.len()
        || (self.pos > 0 && self.buf.len() - self.len < want.saturating_sub(avail))
      {
        self.buf.copy_within(self.pos..self.len, 0);
        self.len -= self.pos;
        self.scanned = self.scanned.saturating_sub(self.pos);
        self.pos = 0;
      }
      if self.buf.len() < want {
        self.buf.resize(want, 0);
      }
      let n = match self.body.read(&mut self.buf[self.len..]) {
        Ok(0) => return Ok(false),
        Ok(n) => n,
        Err(e) => return Err(self.body.finish_err(e)),
      };
      self.len += n;
    }
    Ok(true)
  }

  /// Moves to the next part, past its boundary: false after the closing one.
  fn next_part(&mut self) -> Res<bool> {
    match &mut self.state {
      FormState::Done => return Ok(false),
      FormState::Failed(err) => {
        return Err(err.take().unwrap_or_else(|| fail(400, "a broken multipart/form-data body")));
      }
      FormState::Part => self.skip_part()?,
      FormState::Boundary => {}
    }
    loop {
      if let Some(i) = self.find_delim() {
        self.advance(i + self.delim.len());
        self.fill(2)?;
        let rest = &self.buf[self.pos..self.len];
        if rest.starts_with(b"--") {
          self.state = FormState::Done;
          return Ok(false);
        }
        if rest.starts_with(b"\r\n") {
          if self.parts == MAX_PARTS {
            return Err(fail(400, format!("a form of over {MAX_PARTS} fields")));
          }
          self.parts += 1;
          self.advance(2);
          return Ok(true);
        }
        return Err(fail(400, "a broken multipart/form-data body"));
      }
      let available = self.len - self.pos;
      if available > MAX_HEAD + self.delim.len() {
        return Err(fail(400, "a broken multipart/form-data body"));
      }
      if !self.fill(available + 1)? {
        return Err(fail(400, "a broken multipart/form-data body"));
      }
    }
  }

  /// The headers of the current part: its field name and file name.
  fn headers(&mut self) -> Res<(String, Option<String>)> {
    let mut bytes = Vec::new();
    loop {
      let Some(nl) = self.buf[self.pos..self.len].iter().position(|&b| b == b'\n') else {
        let available = self.len - self.pos;
        if bytes.len().saturating_add(available) > MAX_HEAD {
          return Err(fail(431, "the part's headers are over 64 KiB"));
        }
        if !self.fill(available + 1)? {
          return Err(fail(400, "a broken multipart/form-data body"));
        }
        continue;
      };
      let end = self.pos + nl + 1;
      let line = &self.buf[self.pos..end];
      let empty = matches!(line, b"\r\n" | b"\n");
      if bytes.len().saturating_add(line.len()) > MAX_HEAD {
        return Err(fail(431, "the part's headers are over 64 KiB"));
      }
      bytes.extend_from_slice(line);
      self.advance(nl + 1);
      if empty {
        break;
      }
    }

    let mut headers = [httparse::EMPTY_HEADER; 16];
    let headers = match httparse::parse_headers(&bytes, &mut headers) {
      Ok(httparse::Status::Complete((_, headers))) => headers,
      _ => return Err(fail(400, "a broken multipart/form-data body")),
    };
    let disposition = headers.iter().find(|h| h.name.eq_ignore_ascii_case("content-disposition"));
    let disposition = disposition.map(|h| String::from_utf8_lossy(h.value)).unwrap_or_default();
    self.state = FormState::Part;
    Ok((param(&disposition, "name").unwrap_or_default(), param(&disposition, "filename")))
  }

  /// Reads the current part's bytes into `out`, up to the boundary. 0 at its end.
  fn read_part(&mut self, out: &mut [u8]) -> Res<usize> {
    if out.is_empty() {
      return Ok(0);
    }
    match &mut self.state {
      FormState::Boundary | FormState::Done => return Ok(0),
      FormState::Failed(err) => {
        return Err(err.take().unwrap_or_else(|| fail(400, "a broken multipart/form-data body")));
      }
      FormState::Part => {}
    }
    loop {
      if let Some(i) = self.find_delim() {
        if i == 0 {
          self.state = FormState::Boundary;
          return Ok(0);
        }
        let n = out.len().min(i);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.advance(n);
        return Ok(n);
      }
      let available = self.len - self.pos;
      let safe = available.saturating_sub(self.delim.len() - 1);
      if safe > 0 {
        let n = out.len().min(safe);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.advance(n);
        return Ok(n);
      }
      if !self.fill(self.delim.len())? {
        return Err(fail(400, "a multipart/form-data body ended before its boundary"));
      }
    }
  }

  /// Reads the rest of the current part and drops it.
  fn skip_part(&mut self) -> Res<()> {
    let mut tmp = [0u8; 8192];
    while self.read_part(&mut tmp)? > 0 {}
    Ok(())
  }

  /// Reads the current part as a small field into `out`, failing past `MAX_FORM_FIELD`.
  fn field(&mut self, out: &mut Vec<u8>) -> Res<()> {
    let mut tmp = [0u8; 8192];
    loop {
      let n = self.read_part(&mut tmp)?;
      if n == 0 {
        return Ok(());
      }
      if out.len().saturating_add(n) > MAX_FORM_FIELD {
        return Err(fail(400, format!("the form field is over {MAX_FORM_FIELD} bytes")));
      }
      out.extend_from_slice(&tmp[..n]);
    }
  }
}

/// Reads a `multipart/form-data` body as it arrives: the small fields into `fields` (name and
/// value, in the order sent) and the field `file_field` into `file` as a streaming `Read`, so
/// that a field's position in the form doesn't matter and the upload is never held whole.
pub fn multipart_stream<'a, R: BufRead, T>(
  r: &'a mut R,
  w: &mut impl Write,
  head: &Head,
  limit: usize,
  file_field: &str,
  fields: &mut Vec<(String, Vec<u8>)>,
  mut file: impl FnMut(Option<&str>, &mut FileReader<'_, 'a, R>) -> Res<T>,
) -> Res<Option<T>> {
  multipart_stream_with(r, w, head, limit, file_field, fields, |filename, reader, _| {
    file(filename, reader)
  })
}

/// [`multipart_stream`], giving the file callback the small fields read before it too: it can
/// decide on the file by fields sent ahead of it, while fields after it are read once it returns.
pub fn multipart_stream_with<'a, R: BufRead, T>(
  r: &'a mut R,
  w: &mut impl Write,
  head: &Head,
  limit: usize,
  file_field: &str,
  fields: &mut Vec<(String, Vec<u8>)>,
  mut file: impl FnMut(Option<&str>, &mut FileReader<'_, 'a, R>, &[(String, Vec<u8>)]) -> Res<T>,
) -> Res<Option<T>> {
  let mut form = Form::new(r, w, head, limit)?;
  let mut found = None;
  while form.next_part()? {
    let (name, filename) = form.headers()?;
    if name == file_field && found.is_none() {
      let value = {
        let mut reader = FileReader { form: &mut form };
        file(filename.as_deref(), &mut reader, fields)
      };
      if let Some(err) = form.take_error() {
        return Err(err);
      }
      found = Some(value?);
      form.skip_part()?;
    } else if name == file_field {
      form.skip_part()?;
    } else {
      let mut value = Vec::new();
      form.field(&mut value)?;
      fields.push((name, value));
    }
  }
  Ok(found)
}

/// Writes a whole response, which closes the connection.
pub fn respond(w: &mut impl Write, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
  let reason = match status {
    200 => "OK",
    401 => "Unauthorized",
    404 => "Not Found",
    408 => "Request Timeout",
    411 => "Length Required",
    413 => "Content Too Large",
    415 => "Unsupported Media Type",
    431 => "Request Header Fields Too Large",
    503 => "Service Unavailable",
    500.. => "Internal Server Error",
    _ => "Bad Request",
  };
  let auth = if status == 401 { "WWW-Authenticate: Bearer\r\n" } else { "" };
  let len = body.len();
  let head = format!(
    "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {len}\r\n\
     Connection: close\r\n{auth}\r\n"
  );
  w.write_all(head.as_bytes())?;
  w.write_all(body)?;
  w.flush()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The body of a raw request, and what was written back before it.
  fn request(raw: &[u8]) -> (Res<Vec<u8>>, String) {
    let (mut r, mut w) = (raw, Vec::new());
    let head = head(&mut r).unwrap().unwrap();
    (body(&mut r, &mut w, &head, 100), String::from_utf8(w).unwrap())
  }

  fn status<T>(x: &Res<T>) -> u16 {
    x.as_ref().map_or_else(|e| e.status, |_| 200)
  }

  #[test]
  fn heads() {
    let raw = b"GET /v1/models?x=1 HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer k\r\n\r\n";
    let head = head(&mut &raw[..]).unwrap().unwrap();
    assert_eq!((head.method.as_str(), head.path.as_str()), ("GET", "/v1/models"));
    assert_eq!(head.query, "x=1");
    assert_eq!(head.header("authorization"), Some("Bearer k"));
    let parse = |raw: &[u8]| super::head(&mut &raw[..]);
    assert!(matches!(parse(b""), Ok(None)), "closed before a request");
    assert_eq!(status(&parse(b"GET / HTTP/1.1\r\nHost")), 400);
    assert_eq!(status(&parse(b"\x16\x03\x01 TLS\r\n\r\n")), 400);
    let long = [b"GET / HTTP/1.1\r\nX: ".as_slice(), &[b'a'; 70_000], b"\r\n\r\n"].concat();
    assert_eq!(status(&parse(&long)), 431);
  }

  #[test]
  fn queries() {
    let q = "task=transcribe&language=en&output=srt&encode=false&video_file=%2Fa%20b.mkv";
    assert_eq!(query(q, "language"), Some("en"));
    assert_eq!(query(q, "encode"), Some("false"));
    assert_eq!(query(q, "video_file"), Some("%2Fa%20b.mkv"), "not decoded");
    assert_eq!(
      (query(q, "lang"), query("", "output"), query("output", "output")),
      (None, None, None)
    );
    assert_eq!(query("output=&output=srt", "output"), Some(""), "the first one");
  }

  #[test]
  fn bodies_by_length() {
    let (body, written) = request(b"POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello, and more");
    assert_eq!(body.unwrap(), b"hello");
    assert_eq!(written, "");
    let body = |raw: &[u8]| status(&request(raw).0);
    assert_eq!(body(b"POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nhel"), 400);
    assert_eq!(body(b"POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n"), 400);
    assert_eq!(body(b"POST / HTTP/1.1\r\n\r\n"), 411);
  }

  #[test]
  fn expect_continue_only_for_a_body_that_fits() {
    let raw = b"POST / HTTP/1.1\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\nok";
    let (body, written) = request(raw);
    assert_eq!(body.unwrap(), b"ok");
    assert_eq!(written, "HTTP/1.1 100 Continue\r\n\r\n");
    let raw = b"POST / HTTP/1.1\r\nContent-Length: 101\r\nExpect: 100-continue\r\n\r\n";
    let (body, written) = request(raw);
    assert_eq!(status(&body), 413);
    assert_eq!(written, "", "no 100 Continue before a 413");
  }

  #[test]
  fn chunked_bodies() {
    let head = "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
    let body = |chunks: &str| request(format!("{head}{chunks}").as_bytes()).0;
    let chunks = "5\r\nhello\r\n7;ext=1\r\n, world\r\n0\r\nTrailer: x\r\n\r\n";
    assert_eq!(body(chunks).unwrap(), b"hello, world");
    assert_eq!(body("0\r\n\r\n").unwrap(), b"");
    assert_eq!(status(&body("5\r\nhel")), 400);
    assert_eq!(status(&body("5\r\nhelloXX0\r\n\r\n")), 400);
    assert_eq!(status(&body("zz\r\n")), 400);
    assert_eq!(status(&body("64\r\n")), 400, "100 bytes fit, but none come");
    assert_eq!(status(&body("65\r\n")), 413, "101 bytes don't");
    assert_eq!(status(&body(&format!("0\r\n{}\r\n", "X: y\r\n".repeat(11_000)))), 431);
    // A 2-byte non-empty trailer line like "X\n" must not terminate trailers prematurely.
    assert_eq!(status(&body("0\r\nX\n")), 400, "missing empty trailer terminator");
    assert_eq!(body("0\r\nX\n\n").unwrap(), b"");
    assert_eq!(body("0\r\nX\n\r\n").unwrap(), b"");
  }

  #[test]
  fn forms() {
    let stream_ct = |content_type: &str, body: &[u8]| {
      let raw = format!(
        "POST / HTTP/1.1\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
        body.len()
      );
      let req = [raw.as_bytes(), body].concat();
      stream_form(&mut &req[..], 1 << 20)
    };
    let body = b"preamble\r\n--XyZ\r\ncontent-disposition: form-data; name=\"file\"; filename=\"a b.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--X\r\n\r\n--XyZ\r\nContent-Disposition: form-data; name=model\r\n\r\nwhisper-1\r\n--XyZ--\r\n";
    let (file, fields) = stream_ct("multipart/form-data; boundary=\"XyZ\"", body);
    let (filename, data) = file.unwrap().unwrap();
    assert_eq!(filename.as_deref(), Some("a b.wav"));
    assert_eq!(data, b"RIFF\r\n--X\r\n", "a delimiter needs the whole boundary");
    assert_eq!(fields, [("model".into(), b"whisper-1".to_vec())]);

    let (empty, fields) = stream_ct("Multipart/Form-Data; boundary=XyZ", b"--XyZ--\r\n");
    assert_eq!((empty.unwrap(), fields), (None, Vec::new()));
    assert_eq!(stream_ct("application/json", b"{}").0.unwrap_err().status, 415);
    assert_eq!(stream_ct("multipart/form-data", b"").0.unwrap_err().status, 415);
    for boundary in ["\"\"", &"b".repeat(71)] {
      let content_type = format!("multipart/form-data; boundary={boundary}");
      assert_eq!(stream_ct(&content_type, b"--\r\n").0.unwrap_err().status, 400, "{boundary}");
    }
    let longest = format!("multipart/form-data; boundary={}", "b".repeat(70));
    let (empty, _) = stream_ct(&longest, format!("--{}--", "b".repeat(70)).as_bytes());
    assert_eq!(empty.unwrap(), None);
    let unclosed = b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n\r\nvalue";
    assert_eq!(stream_ct("multipart/form-data; boundary=XyZ", unclosed).0.unwrap_err().status, 400);
    let form = |n: usize| format!("--XyZ{}--", "\r\n\r\n\r\n--XyZ".repeat(n)); // unnamed, empty
    let (ok, fields) = stream_ct("multipart/form-data; boundary=XyZ", form(32).as_bytes());
    assert!(ok.is_ok());
    assert_eq!(fields.len(), 32);
    let e = stream_ct("multipart/form-data; boundary=XyZ", form(33).as_bytes()).0.unwrap_err();
    assert_eq!(e, fail(400, "a form of over 32 fields"));
  }

  #[test]
  fn responses() {
    let mut w = Vec::new();
    respond(&mut w, 401, "application/json", b"{}").unwrap();
    assert_eq!(
      String::from_utf8(w).unwrap(),
      "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\
       Connection: close\r\nWWW-Authenticate: Bearer\r\n\r\n{}"
    );
  }

  /// A reader that gives at most `n` bytes per read, to split boundaries at every edge.
  struct Trickle<'a> {
    data: &'a [u8],
    n: usize,
  }

  impl Read for Trickle<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
      let n = buf.len().min(self.n).min(self.data.len());
      buf[..n].copy_from_slice(&self.data[..n]);
      self.data = &self.data[n..];
      Ok(n)
    }
  }

  impl BufRead for Trickle<'_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
      Ok(&self.data[..self.n.min(self.data.len())])
    }

    fn consume(&mut self, amt: usize) {
      self.data = &self.data[amt.min(self.data.len())..];
    }
  }

  type StreamedFile = Option<(Option<String>, Vec<u8>)>;
  type FormFields = Vec<(String, Vec<u8>)>;

  /// The multipart form `body` streamed through `multipart_stream` from `r`: the file field's
  /// name and bytes, and the other fields.
  fn stream_form<R: BufRead>(r: &mut R, limit: usize) -> (Res<StreamedFile>, FormFields) {
    let head = head(r).unwrap().unwrap();
    let mut w = Vec::new();
    let mut fields = Vec::new();
    let file = multipart_stream(r, &mut w, &head, limit, "file", &mut fields, |name, reader| {
      let mut data = Vec::new();
      reader.read_to_end(&mut data).map_err(|e| fail(400, e.to_string()))?;
      Ok((name.map(String::from), data))
    });
    (file, fields)
  }

  fn form_request(body: &[u8]) -> Vec<u8> {
    let head = format!(
      "POST / HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=XyZ\r\n\
       Content-Length: {}\r\n\r\n",
      body.len()
    );
    [head.as_bytes(), body].concat()
  }

  #[test]
  fn streams_a_form_with_the_file_in_any_position() {
    let body =
      b"preamble\r\n--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n\
      --XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
      Content-Type: audio/wav\r\n\r\nRIFF\r\n--X not the boundary\r\n--XyZ\r\n\
      Content-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--XyZ--\r\n";
    let (file, fields) = stream_form(&mut &form_request(body)[..], 1 << 20);
    assert_eq!(
      file.unwrap().unwrap(),
      (Some("a.wav".into()), b"RIFF\r\n--X not the boundary".to_vec())
    );
    assert_eq!(
      fields,
      [("model".into(), b"whisper-1".to_vec()), ("language".into(), b"en".to_vec())]
    );

    // The same read one byte at a time: every boundary and header splits.
    let (file, fields) = stream_form(&mut Trickle { data: &form_request(body), n: 1 }, 1 << 20);
    assert_eq!(
      file.unwrap().unwrap(),
      (Some("a.wav".into()), b"RIFF\r\n--X not the boundary".to_vec())
    );
    assert_eq!(fields.len(), 2);

    // An empty form, and a form whose file is empty.
    let (file, fields) = stream_form(&mut &form_request(b"--XyZ--\r\n")[..], 1 << 20);
    assert_eq!((file.unwrap(), fields), (None, Vec::new()));
    let empty = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\r\n--XyZ--\r\n";
    let (file, _) = stream_form(&mut &form_request(empty)[..], 1 << 20);
    assert_eq!(file.unwrap().unwrap(), (None, Vec::new()));
  }

  #[test]
  fn streams_a_chunked_form() {
    let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nhello, world\r\n\
      --XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n--XyZ--\r\n";
    // One byte per chunk, so every boundary crosses a chunk edge.
    let mut chunked = Vec::new();
    for &b in body {
      chunked.extend_from_slice(b"1\r\n");
      chunked.push(b);
      chunked.extend_from_slice(b"\r\n");
    }
    chunked.extend_from_slice(b"0\r\n\r\n");
    let request = [
      b"POST / HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=XyZ\r\n\
        Transfer-Encoding: chunked\r\n\r\n"
        .as_slice(),
      &chunked,
    ]
    .concat();
    let (file, fields) = stream_form(&mut &request[..], 1 << 20);
    assert_eq!(file.unwrap().unwrap(), (None, b"hello, world".to_vec()));
    assert_eq!(fields, [("model".into(), b"m".to_vec())]);
  }

  #[test]
  fn streamed_forms_reject_bad_bodies() {
    // Missing closing boundary and partial boundary at EOF.
    for unclosed in [
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nvalue".as_slice(),
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nvalue\r\n--Xy",
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nvalue\r\n--XyZ",
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nvalue\r\n--XyZ-",
      b"--XyZ\nContent-Disposition: form-data; name=\"file\"\r\n\r\nvalue\r\n--XyZ--\r\n",
    ] {
      let (file, _) = stream_form(&mut &form_request(unclosed)[..], 1 << 20);
      assert_eq!(status(&file.map(|_| ())), 400, "broken boundary");
    }

    // Oversized part headers and oversized small form field.
    let big_head =
      [b"--XyZ\r\nX-Big: ".as_slice(), &vec![b'a'; MAX_HEAD + 1], b"\r\n\r\n--XyZ--\r\n"].concat();
    let (file, _) = stream_form(&mut &form_request(&big_head)[..], 1 << 20);
    assert_eq!(status(&file.map(|_| ())), 431);

    let big_field = [
      b"--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n".as_slice(),
      &vec![b'a'; MAX_FORM_FIELD + 1],
      b"\r\n--XyZ--\r\n",
    ]
    .concat();
    let (file, _) = stream_form(&mut &form_request(&big_field)[..], 1 << 20);
    assert_eq!(status(&file.map(|_| ())), 400);

    // A body over the limit is refused before it is read.
    let body = b"--XyZ--\r\n";
    let (file, _) = stream_form(&mut &form_request(body)[..], 4);
    assert_eq!(status(&file.map(|_| ())), 413);

    // A chunked upload exceeding the limit mid-file keeps its 413 status through FileReader.
    let part_head = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n";
    let chunked = format!(
      "POST / HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=XyZ\r\n\
       Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n20\r\n",
      part_head.len(),
      std::str::from_utf8(part_head).unwrap()
    );
    let (file, _) = stream_form(&mut chunked.as_bytes(), part_head.len() + 10);
    assert_eq!(status(&file.map(|_| ())), 413, "413 preserved inside file callback");
  }

  #[test]
  fn early_callback_return_drains_part_and_bounds_buffer() {
    let payload = vec![b'x'; 4 * FORM_BUFFER + 123];
    let body = [
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n".as_slice(),
      &payload,
      b"\r\n--XyZ\r\nContent-Disposition: form-data; name=\"after\"\r\n\r\nok\r\n--XyZ--\r\n",
    ]
    .concat();
    let req = form_request(&body);
    let mut r = &req[..];
    let req_head = head(&mut r).unwrap().unwrap();
    let (mut w, mut fields) = (Vec::new(), Vec::new());
    let first4 =
      multipart_stream(&mut r, &mut w, &req_head, 1 << 20, "file", &mut fields, |_, r| {
        let mut head4 = [0u8; 4];
        r.read_exact(&mut head4).map_err(|e| fail(400, e.to_string()))?;
        Ok(head4)
      })
      .unwrap();
    assert_eq!(first4, Some(*b"xxxx"));
    assert_eq!(fields, [("after".into(), b"ok".to_vec())]);

    // Streaming a large payload compacts the sliding buffer within FORM_BUFFER.
    let mut r = &req[..];
    let req_head = head(&mut r).unwrap().unwrap();
    let mut form = Form::new(&mut r, &mut w, &req_head, 1 << 20).unwrap();
    assert!(form.next_part().unwrap());
    let _ = form.headers().unwrap();
    let mut total = 0;
    let mut tmp = [0u8; 4096];
    loop {
      let n = form.read_part(&mut tmp).unwrap();
      if n == 0 {
        break;
      }
      total += n;
      assert!(form.buf.len() <= FORM_BUFFER, "buffer grew to {}", form.buf.len());
    }
    assert_eq!(total, payload.len());
  }

  #[test]
  fn body_reader_keeps_its_status() {
    let mut r = &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n65\r\n"[..];
    let head = head(&mut r).unwrap().unwrap();
    let mut w = Vec::new();
    let mut body = BodyReader::new(&mut r, &mut w, &head, 100).unwrap();
    let mut bytes = Vec::new();
    assert!(body.read_to_end(&mut bytes).is_err());
    assert_eq!(body.take_error().unwrap().status, 413, "not a plain 400");
    assert!(body.read(&mut [0u8; 4]).is_err(), "subsequent reads stay failed");
  }

  #[test]
  fn find_handles_edges_and_one_byte_stream_reads() {
    assert_eq!(find(b"abcdef", b"", 2), Some(2));
    assert_eq!(find(b"abcdef", b"", 7), None);
    assert_eq!(find(b"abcdef", b"a", 0), Some(0));
    assert_eq!(find(b"abcdef", b"f", 0), Some(5));
    assert_eq!(find(b"abcdef", b"f", 6), None);
    assert_eq!(find(b"\r\n--ab\r\n--abc", b"\r\n--abc", 0), Some(6));
    assert_eq!(find(b"\r\n--ab", b"\r\n--abc", 0), None);
    assert_eq!(find(b"xx\r\r\n--b", b"\r\n--b", 0), Some(3));

    // One-byte reads force the cached `scanned` cursor through every partial overlap.
    let payload = [b"abc\r\n--fake\r\n".as_slice(), &vec![b'\r'; 200], b"end"].concat();
    let body = [
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n".as_slice(),
      &payload,
      b"\r\n--XyZ--\r\n",
    ]
    .concat();
    let req = form_request(&body);
    let mut r = &req[..];
    let req_head = self::head(&mut r).unwrap().unwrap();
    let mut w = Vec::new();
    let mut form = Form::new(&mut r, &mut w, &req_head, 1 << 20).unwrap();
    assert!(form.next_part().unwrap());
    assert_eq!(form.headers().unwrap().0, "file");
    let mut got = Vec::new();
    let mut one = [0u8; 1];
    loop {
      let n = form.read_part(&mut one).unwrap();
      if n == 0 {
        break;
      }
      got.extend_from_slice(&one[..n]);
    }
    assert_eq!(got, payload);
    assert!(!form.next_part().unwrap());

    // Compaction across FORM_BUFFER with small reads and a fake prefix near the wrap seam.
    let mut big = vec![b'a'; FORM_BUFFER + 17];
    big[FORM_BUFFER - 10..FORM_BUFFER - 4].copy_from_slice(b"\r\n--Xy");
    let big_body = [
      b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n".as_slice(),
      &big,
      b"\r\n--XyZ--\r\n",
    ]
    .concat();
    let req = form_request(&big_body);
    let mut r = &req[..];
    let req_head = self::head(&mut r).unwrap().unwrap();
    let mut w = Vec::new();
    let mut form = Form::new(&mut r, &mut w, &req_head, 1 << 20).unwrap();
    assert!(form.next_part().unwrap());
    assert_eq!(form.headers().unwrap().0, "file");
    let mut out = Vec::with_capacity(big.len());
    let mut chunk = [0u8; 777];
    loop {
      let n = form.read_part(&mut chunk).unwrap();
      if n == 0 {
        break;
      }
      out.extend_from_slice(&chunk[..n]);
      assert_eq!(form.buf.len(), FORM_BUFFER);
    }
    assert_eq!(out, big);
    assert!(!form.next_part().unwrap());
  }

  /// The naive reference `find` and the vector scan are checked against.
  fn naive(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() {
      return (from <= hay.len()).then_some(from);
    }
    hay.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| from + i)
  }

  /// Checks `find` and, where the CPU has AVX2, the vector scan itself against [`naive`] at
  /// every start offset.
  fn check_find(hay: &[u8], needle: &[u8]) {
    for from in 0..=hay.len() {
      let want = naive(hay, needle, from);
      assert_eq!(find(hay, needle, from), want, "find({hay:?}, {needle:?}, {from})");
      #[cfg(target_arch = "x86_64")]
      if needle.len() > 1 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available here.
        let got = unsafe { find_avx2(&hay[from..], needle) };
        let want = naive(&hay[from..], needle, 0);
        assert_eq!(got, want, "find_avx2({hay:?}, {needle:?}, {from})");
      }
    }
  }

  /// A needle of `len` bytes that starts and ends like a multipart delimiter.
  fn needle_of(len: usize) -> Vec<u8> {
    match len {
      0 => Vec::new(),
      1 => vec![0xfe],
      n => {
        let mut v = vec![b'\r', 0xff];
        v.extend((2..n.saturating_sub(1)).map(|i| b'a' + (i % 26) as u8));
        v.push(b'\n');
        v.truncate(n);
        v
      }
    }
  }

  /// Decoy bytes: many `\r` and `\n`, but no `0xff`, so [`needle_of`] never occurs in them.
  fn find_noise(len: usize) -> Vec<u8> {
    const NOISE: &[u8] = b"\r\n\rXa\n\ry";
    (0..len).map(|i| NOISE[i % NOISE.len()]).collect()
  }

  #[test]
  fn find_matches_naive_for_every_length_and_alignment() {
    for len in [0usize, 1, 2, 3, 16, 31, 32, 33, 70] {
      let needle = needle_of(len);
      let last_idx = len.saturating_sub(1);
      // Every alignment, plus the offsets around the first vector chunk's edge.
      let mut positions: Vec<usize> = (0..64).collect();
      positions.extend([last_idx + 31, last_idx + 32, last_idx + 33]);
      for pos in positions {
        let mut hay = find_noise(pos + len + 40);
        hay[pos..pos + len].copy_from_slice(&needle);
        if len > 0 {
          assert_eq!(naive(&hay, &needle, 0), Some(pos), "one occurrence at {pos}");
        }
        check_find(&hay, &needle);
      }
      // The needle ends exactly at the end of the haystack.
      let mut hay = find_noise(48);
      hay.extend_from_slice(&needle);
      check_find(&hay, &needle);
      // Shorter than the needle, and empty.
      check_find(&needle[..len.saturating_sub(1)], &needle);
      check_find(b"", &needle);
    }
  }

  #[test]
  fn find_rejects_fake_first_and_last_bytes() {
    // First and last match at the fake offset, the middle does not, until the real copy.
    let needle = [b"\r".as_slice(), &[b'q'; 31], b"\n"].concat();
    let mut hay = [b"\r".as_slice(), &[b'z'; 31], b"\n"].concat();
    hay.extend_from_slice(&needle);
    check_find(&hay, &needle);
    assert_eq!(find(&hay, &needle, 0), Some(33));

    // Many candidates in one chunk: first and last match every 3 bytes, the second byte only
    // in the real copy.
    let mut hay = b"\rab".repeat(100);
    hay.extend_from_slice(b"\r\nb");
    check_find(&hay, b"\r\nb");
    assert_eq!(find(&hay, b"\r\nb", 0), Some(300));

    // A long run of the first byte: the prefilter passes each offset, the last byte rejects.
    let mut hay = vec![b'\r'; 300];
    hay.extend_from_slice(b"\r\n");
    check_find(&hay, b"\r\n");
    assert_eq!(find(&hay, b"\r\n", 0), Some(300));

    // A long run of the last byte at a fixed distance, with no first byte to start on.
    let mut hay = vec![b'\n'; 300];
    hay.extend_from_slice(&[b'\r'; 10]);
    hay.push(b'\n');
    check_find(&hay, b"\r\n");
    assert_eq!(find(&hay, b"\r\n", 0), Some(309));
  }
}
