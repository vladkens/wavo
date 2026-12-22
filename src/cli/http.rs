// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The HTTP/1.1 that `wavo serve` speaks: a request head parsed by `httparse`, a body by
//! Content-Length or chunked, a `multipart/form-data` form, and a response that closes the
//! connection.

use std::io::{self, BufRead, Read, Write};
use std::ops::Range;

/// The longest request head (request line and headers), and line of a chunked body, in bytes.
const MAX_HEAD: usize = 64 << 10;
/// The most fields a form may have, the unnamed ones too.
#[allow(dead_code)]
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
  mode: Mode,
  /// The bytes left of the Content-Length body, or of the current chunk.
  left: u64,
  /// The body bytes read so far, for `limit`.
  read: usize,
  limit: usize,
  /// The status of an HTTP-level failure, which `Read` reports as an `io::Error`.
  error: Option<Fail>,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
  Length,
  Chunked,
  Done,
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
    let len = match head.header("content-length") {
      _ if chunked => None,
      Some(len) => Some(len.trim().parse::<u64>().map_err(|_| fail(400, "bad Content-Length"))?),
      None => return Err(fail(411, "send the body with a Content-Length or chunked")),
    };
    if len.is_some_and(|len| len > limit as u64) {
      return Err(too_large(limit));
    }

    if head.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
      w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
      w.flush()?;
    }

    let mode = if chunked { Mode::Chunked } else { Mode::Length };
    Ok(BodyReader { r, mode, left: len.unwrap_or(0), read: 0, limit, error: None })
  }

  /// The length of a Content-Length body, for sizing a buffer up front.
  pub fn len(&self) -> Option<usize> {
    (self.mode == Mode::Length).then_some(self.left as usize)
  }

  /// The status of the last failure, when `Read` reported one.
  pub fn take_error(&mut self) -> Option<Fail> {
    self.error.take()
  }

  fn http_error(&mut self, f: Fail) -> io::Error {
    let message = f.message.clone();
    self.error = Some(f);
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
  fn chunk(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    if self.left == 0 {
      let size = match httparse::parse_chunk_size(&self.next_line()?) {
        Ok(httparse::Status::Complete((_, size))) => size,
        _ => return Err(self.http_error(fail(400, "bad chunk size"))),
      };
      if size == 0 {
        self.trailers()?;
        self.mode = Mode::Done;
        return Ok(0);
      }
      if size > (self.limit - self.read) as u64 {
        return Err(self.http_error(too_large(self.limit)));
      }
      self.left = size;
    }

    let want = buf.len().min(self.left as usize);
    let n = self.r.read(&mut buf[..want])?;
    if n == 0 {
      return Err(self.http_error(fail(400, "a chunked body ended early")));
    }
    self.left -= n as u64;
    self.read += n;
    if self.left == 0 && !matches!(&self.next_line()?[..], b"\r\n" | b"\n") {
      return Err(self.http_error(fail(400, "bad chunk")));
    }
    Ok(n)
  }

  /// The trailer lines after the last chunk, up to an empty one.
  fn trailers(&mut self) -> io::Result<()> {
    let mut trailers = 0;
    loop {
      let l = self.next_line()?;
      match &l[..] {
        b"\r\n" | b"\n" => return Ok(()),
        _ if trailers + l.len() > MAX_HEAD => {
          return Err(self.http_error(fail(431, "the trailers are over 64 KiB")));
        }
        _ => trailers += l.len(),
      }
    }
  }
}

impl<R: BufRead> Read for BodyReader<'_, R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    if buf.is_empty() || self.mode == Mode::Done {
      return Ok(0);
    }
    match self.mode {
      Mode::Length => {
        if self.left == 0 {
          self.mode = Mode::Done;
          return Ok(0);
        }
        let want = buf.len().min(self.left as usize);
        let n = self.r.read(&mut buf[..want])?;
        if n == 0 {
          return Err(self.http_error(fail(400, "the body ended early")));
        }
        self.left -= n as u64;
        self.read += n;
        Ok(n)
      }
      Mode::Chunked => self.chunk(buf),
      Mode::Done => Ok(0),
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
    Err(e) => Err(body.take_error().unwrap_or_else(|| e.into())),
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

/// One field of a `multipart/form-data` form.
#[derive(Debug, PartialEq)]
#[allow(dead_code)]
pub struct Part {
  pub name: String,
  pub filename: Option<String>,
  /// Where its value lies in the body.
  pub data: Range<usize>,
}

/// The fields of a form `body` sent with the Content-Type `content_type`.
#[allow(dead_code)]
pub fn multipart(content_type: &str, body: &[u8]) -> Res<Vec<Part>> {
  let kind = content_type.split(';').next().unwrap_or_default().trim();
  let form = kind.eq_ignore_ascii_case("multipart/form-data");
  let boundary = param(content_type, "boundary").filter(|_| form);
  let boundary = boundary.ok_or_else(|| fail(415, "send the request as multipart/form-data"))?;
  if !(1..=70).contains(&boundary.len()) {
    return Err(fail(400, "a multipart boundary is 1 to 70 characters (RFC 2046)"));
  }

  let bad = || fail(400, "a broken multipart/form-data body");
  // Each part ends at a line end and a delimiter; the first delimiter needs no line end.
  let delimiter = format!("\r\n--{boundary}").into_bytes();
  let mut pos = find(body, &delimiter[2..], 0).ok_or_else(bad)? + delimiter.len() - 2;
  let mut parts = Vec::new();
  while !body[pos..].starts_with(b"--") {
    if !body[pos..].starts_with(b"\r\n") {
      return Err(bad());
    }

    if parts.len() == MAX_PARTS {
      return Err(fail(400, format!("a form of over {MAX_PARTS} fields")));
    }

    let mut headers = [httparse::EMPTY_HEADER; 16];
    let Ok(httparse::Status::Complete((n, headers))) =
      httparse::parse_headers(&body[pos + 2..], &mut headers)
    else {
      return Err(bad());
    };
    let disposition = headers.iter().find(|h| h.name.eq_ignore_ascii_case("content-disposition"));
    let disposition = disposition.map(|h| String::from_utf8_lossy(h.value)).unwrap_or_default();
    let start = pos + 2 + n;
    let end = find(body, &delimiter, start).ok_or_else(bad)?;
    let (name, filename) = (param(&disposition, "name"), param(&disposition, "filename"));
    parts.push(Part { name: name.unwrap_or_default(), filename, data: start..end });
    pos = end + delimiter.len();
  }

  Ok(parts)
}

/// The parameter `key` of a header value such as `form-data; name="file"`, unquoted.
fn param(value: &str, key: &str) -> Option<String> {
  value.split(';').skip(1).find_map(|p| {
    let (k, v) = p.split_once('=')?;
    k.trim().eq_ignore_ascii_case(key).then(|| v.trim().trim_matches('"').to_string())
  })
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
  let i = haystack.get(from..)?.windows(needle.len()).position(|w| w == needle)?;
  Some(from + i)
}

/// The longest small form field `multipart_stream` keeps, in bytes.
const MAX_FORM_FIELD: usize = 64 << 10;
/// The buffer `multipart_stream` scans the boundary in: it flushes all but the boundary's
/// length before every read, so a file upload is never held in memory.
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
        self.form.error = Some(f);
        Err(e)
      }
    }
  }
}

/// A `multipart/form-data` body streamed from `BodyReader`, with a sliding buffer over the
/// boundary.
struct Form<'a, R: BufRead> {
  body: BodyReader<'a, R>,
  buf: Vec<u8>,
  pos: usize,
  delim: Vec<u8>,
  eof: bool,
  done: bool,
  /// The current part's bytes are all read.
  part_done: bool,
  error: Option<Fail>,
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
    Ok(Form {
      body,
      buf: b"\r\n".to_vec(),
      pos: 0,
      delim: format!("\r\n--{boundary}").into_bytes(),
      eof: false,
      done: false,
      part_done: true,
      error: None,
    })
  }

  /// Reads from the body until `want` bytes are unread, unless it ends first.
  fn fill(&mut self, want: usize) -> Res<bool> {
    let mut tmp = [0u8; 8192];
    while self.buf.len() - self.pos < want {
      if self.eof {
        return Ok(false);
      }
      let n = match self.body.read(&mut tmp) {
        Ok(n) => n,
        Err(e) => return Err(self.body.take_error().unwrap_or_else(|| e.into())),
      };
      if n == 0 {
        self.eof = true;
        return Ok(false);
      }
      self.buf.extend_from_slice(&tmp[..n]);
      self.compact();
    }
    Ok(true)
  }

  /// Drops the bytes read before `pos` once they are worth a move.
  fn compact(&mut self) {
    if self.pos >= FORM_BUFFER {
      self.buf.drain(..self.pos);
      self.pos = 0;
    }
  }

  /// Moves to the next part, past its boundary: false after the closing one.
  fn next_part(&mut self) -> Res<bool> {
    loop {
      if let Some(i) = find(&self.buf[self.pos..], &self.delim, 0) {
        self.pos += i + self.delim.len();
        self.fill(2)?;
        let rest = &self.buf[self.pos..];
        if rest.starts_with(b"--") {
          self.done = true;
          return Ok(false);
        }
        if rest.starts_with(b"\r\n") {
          self.pos += 2;
          return Ok(true);
        }
        return Err(fail(400, "a broken multipart/form-data body"));
      }
      let available = self.buf.len() - self.pos;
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
      let Some(nl) = self.buf[self.pos..].iter().position(|&b| b == b'\n') else {
        let available = self.buf.len() - self.pos;
        if available > MAX_HEAD {
          return Err(fail(431, "the part's headers are over 64 KiB"));
        }
        if !self.fill(available + 1)? {
          return Err(fail(400, "a broken multipart/form-data body"));
        }
        continue;
      };
      let end = self.pos + nl + 1;
      let empty = matches!(&self.buf[self.pos..end], b"\r\n" | b"\n");
      bytes.extend_from_slice(&self.buf[self.pos..end]);
      self.pos = end;
      if bytes.len() > MAX_HEAD {
        return Err(fail(431, "the part's headers are over 64 KiB"));
      }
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
    self.part_done = false;
    Ok((param(&disposition, "name").unwrap_or_default(), param(&disposition, "filename")))
  }

  /// Reads the current part's bytes into `out`, up to the boundary. 0 at its end.
  fn read_part(&mut self, out: &mut [u8]) -> Res<usize> {
    if self.part_done || out.is_empty() {
      return Ok(0);
    }
    loop {
      if let Some(i) = find(&self.buf[self.pos..], &self.delim, 0) {
        if i == 0 {
          self.part_done = true;
          return Ok(0);
        }
        let n = out.len().min(i);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        return Ok(n);
      }
      let available = self.buf.len() - self.pos;
      let safe = available.saturating_sub(self.delim.len() - 1);
      if safe > 0 {
        let n = out.len().min(safe);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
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
      if out.len() + n > MAX_FORM_FIELD {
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
  let mut form = Form::new(r, w, head, limit)?;
  let mut found = None;
  while form.next_part()? {
    let (name, filename) = form.headers()?;
    if name == file_field && found.is_none() {
      let mut reader = FileReader { form: &mut form };
      found = Some(file(filename.as_deref(), &mut reader)?);
      if !reader.form.part_done {
        skip(&mut reader)?;
      }
    } else if name == file_field {
      form.skip_part()?;
    } else {
      let mut value = Vec::new();
      form.field(&mut value)?;
      fields.push((name, value));
    }
    form.part_done = true;
  }
  Ok(found)
}

/// Reads the rest of a file part through `reader` and drops it.
fn skip<R: BufRead>(reader: &mut FileReader<'_, '_, R>) -> Res<()> {
  let mut tmp = [0u8; 8192];
  loop {
    match reader.read(&mut tmp) {
      Ok(0) => return Ok(()),
      Ok(_) => {}
      Err(e) => return Err(reader.form.error.take().unwrap_or_else(|| e.into())),
    }
  }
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
    let body = b"preamble\r\n--XyZ\r\ncontent-disposition: form-data; name=\"file\"; filename=\"a b.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--X\r\n\r\n--XyZ\r\nContent-Disposition: form-data; name=model\r\n\r\nwhisper-1\r\n--XyZ--\r\n";
    let parts = multipart("multipart/form-data; boundary=\"XyZ\"", body).unwrap();
    let value = |i: usize| std::str::from_utf8(&body[parts[i].data.clone()]).unwrap();
    assert_eq!((parts[0].name.as_str(), parts[0].filename.as_deref()), ("file", Some("a b.wav")));
    assert_eq!(value(0), "RIFF\r\n--X\r\n", "a delimiter needs the whole boundary");
    assert_eq!((parts[1].name.as_str(), parts[1].filename.as_deref()), ("model", None));
    assert_eq!(value(1), "whisper-1");
    let empty = multipart("Multipart/Form-Data; boundary=XyZ", b"--XyZ--\r\n").unwrap();
    assert_eq!(empty, []);
    assert_eq!(multipart("application/json", b"{}").unwrap_err().status, 415);
    assert_eq!(multipart("multipart/form-data", b"").unwrap_err().status, 415);
    for boundary in ["\"\"", &"b".repeat(71)] {
      let content_type = format!("multipart/form-data; boundary={boundary}");
      assert_eq!(multipart(&content_type, b"--\r\n").unwrap_err().status, 400, "{boundary}");
    }
    let longest = format!("multipart/form-data; boundary={}", "b".repeat(70));
    assert_eq!(multipart(&longest, format!("--{}--", "b".repeat(70)).as_bytes()).unwrap(), []);
    let unclosed = b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n\r\nvalue";
    assert_eq!(multipart("multipart/form-data; boundary=XyZ", unclosed).unwrap_err().status, 400);
    let form = |n: usize| format!("--XyZ{}--", "\r\n\r\n\r\n--XyZ".repeat(n)); // unnamed, empty
    assert_eq!(
      multipart("multipart/form-data; boundary=XyZ", form(32).as_bytes()).unwrap().len(),
      32
    );
    let e = multipart("multipart/form-data; boundary=XyZ", form(33).as_bytes()).unwrap_err();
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

  /// The multipart form `body` streamed through `multipart_stream` from `r`: the file field's
  /// bytes and the other fields.
  #[allow(clippy::type_complexity)]
  fn stream_form<R: BufRead>(
    r: &mut R,
    limit: usize,
  ) -> (Res<Option<Vec<u8>>>, Vec<(String, Vec<u8>)>) {
    let head = head(r).unwrap().unwrap();
    let mut w = Vec::new();
    let mut fields = Vec::new();
    let file = multipart_stream(r, &mut w, &head, limit, "file", &mut fields, |_, reader| {
      let mut data = Vec::new();
      reader.read_to_end(&mut data).map_err(|e| fail(400, e.to_string()))?;
      Ok(data)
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
    assert_eq!(file.unwrap().unwrap(), b"RIFF\r\n--X not the boundary");
    assert_eq!(
      fields,
      [("model".into(), b"whisper-1".to_vec()), ("language".into(), b"en".to_vec())]
    );

    // The same read one byte at a time: every boundary and header splits.
    let (file, fields) = stream_form(&mut Trickle { data: &form_request(body), n: 1 }, 1 << 20);
    assert_eq!(file.unwrap().unwrap(), b"RIFF\r\n--X not the boundary");
    assert_eq!(fields.len(), 2);

    // An empty form, and a form whose file is empty.
    let (file, fields) = stream_form(&mut &form_request(b"--XyZ--\r\n")[..], 1 << 20);
    assert_eq!((file.unwrap(), fields), (None, Vec::new()));
    let empty = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\r\n--XyZ--\r\n";
    let (file, _) = stream_form(&mut &form_request(empty)[..], 1 << 20);
    assert_eq!(file.unwrap().unwrap(), b"");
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
    assert_eq!(file.unwrap().unwrap(), b"hello, world");
    assert_eq!(fields, [("model".into(), b"m".to_vec())]);
  }

  #[test]
  fn streamed_forms_reject_bad_bodies() {
    let unclosed = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nvalue";
    let (file, _) = stream_form(&mut &form_request(unclosed)[..], 1 << 20);
    assert_eq!(status(&file.map(|_| ())), 400, "no closing boundary");

    // A body over the limit is refused before it is read.
    let body = b"--XyZ--\r\n";
    let (file, _) = stream_form(&mut &form_request(body)[..], 4);
    assert_eq!(status(&file.map(|_| ())), 413);

    // The chunked framing, too, is kept within the limit.
    let request = b"POST / HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=XyZ\r\n\
                    Transfer-Encoding: chunked\r\n\r\n5\r\n--XyZ\r\n";
    let (file, _) = stream_form(&mut &request[..], 4);
    assert_eq!(status(&file.map(|_| ())), 413);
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
  }
}
