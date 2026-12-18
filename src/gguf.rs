// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GGUF v3 reader: metadata from the header, F32/F16/Q8_0 tensors streamed from the file.
//!
//! A file may come from any link, so the header is checked against the file's size as it is read:
//! every count, length and offset, each tensor's data range, and its byte size from its shape and
//! type. A crafted or truncated header is an error, never a panic, a read past the file or an
//! allocation the file doesn't back. The checks run once, at load; tensor reads trust them.

use std::collections::HashMap;
use std::fmt::Debug;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use half::f16;

use crate::error::{Error, Result, bail};

/// The longest header read, metadata and tensor infos: a few MiB in every model, a vocabulary of
/// 150k tokens with its merges included.
pub const MAX_HEADER: usize = 64 << 20;

/// What `open` reads first: the whole header of most models.
const FIRST: usize = 1 << 20;

/// ggml's `GGML_MAX_DIMS`.
const MAX_DIMS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
  F32,
  F16,
  /// Blocks of 32 weights: f16 scale + 32 × i8 (34 bytes).
  Q8_0,
}

impl Type {
  fn from_ggml(id: u32) -> Option<Self> {
    match id {
      0 => Some(Self::F32),
      1 => Some(Self::F16),
      8 => Some(Self::Q8_0),
      _ => None,
    }
  }

  /// The bytes of a tensor of ggml-order `dims`; `None` when they pass `usize`, or for Q8_0 when
  /// rows aren't whole blocks, as ggml requires.
  fn bytes(self, dims: &[usize]) -> Option<usize> {
    let n = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    match self {
      Self::F32 => n.checked_mul(4),
      Self::F16 => n.checked_mul(2),
      Self::Q8_0 => dims.first().filter(|&&row| row % 32 == 0).and((n / 32).checked_mul(34)),
    }
  }
}

/// The name of a ggml type wavo doesn't read, for the error that names it.
fn type_name(id: u32) -> String {
  let name = match id {
    2 => "Q4_0",
    3 => "Q4_1",
    6 => "Q5_0",
    7 => "Q5_1",
    9 => "Q8_1",
    10 => "Q2_K",
    11 => "Q3_K",
    12 => "Q4_K",
    13 => "Q5_K",
    14 => "Q6_K",
    15 => "Q8_K",
    30 => "BF16",
    _ => return format!("ggml type {id}"),
  };
  name.into()
}

/// A metadata value, decoded from the header when a model reads it.
#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
  /// Any integer type: no model reads a u64 above `i64::MAX`.
  Int(i64),
  Float(f64),
  Bool(bool),
  /// `None` when not UTF-8.
  Str(Option<&'a str>),
  /// Items of GGUF type `item`, read by `Gguf::array`.
  Array {
    item: u32,
    len: usize,
  },
}

/// A metadata type that models read: `u32`, `i32`, `f32`, `bool` or `&str`.
pub trait Meta<'a>: Sized {
  fn from(v: Value<'a>) -> Option<Self>;
}

impl Meta<'_> for u32 {
  fn from(v: Value) -> Option<Self> {
    if let Value::Int(v) = v { v.try_into().ok() } else { None }
  }
}

impl Meta<'_> for i32 {
  fn from(v: Value) -> Option<Self> {
    if let Value::Int(v) = v { v.try_into().ok() } else { None }
  }
}

impl Meta<'_> for f32 {
  fn from(v: Value) -> Option<Self> {
    if let Value::Float(v) = v { Some(v as f32) } else { None }
  }
}

impl Meta<'_> for bool {
  fn from(v: Value) -> Option<Self> {
    if let Value::Bool(v) = v { Some(v) } else { None }
  }
}

impl<'a> Meta<'a> for &'a str {
  fn from(v: Value<'a>) -> Option<Self> {
    if let Value::Str(s) = v { s } else { None }
  }
}

struct Info {
  dims: Vec<usize>,
  /// The ggml type id of one wavo doesn't read: an error only when the tensor is read.
  ty: std::result::Result<Type, u32>,
  /// From the start of the data section, a multiple of the alignment.
  offset: usize,
  /// Bytes, from `dims` and `ty`; 0 for a type wavo doesn't read.
  size: usize,
}

pub struct Gguf {
  /// The file tensors are read from; `None` for a header alone, whose tensors past `head` read as
  /// zeros: `Model::load`'s checks without the data (`crate::check`).
  path: Option<PathBuf>,
  /// The start of the file, at least the header; tensors inside it are read from here.
  head: Vec<u8>,
  /// Per key the value's GGUF type and its offset in `head`. Values are decoded when read, so a
  /// vocabulary nobody reads costs nothing.
  meta: HashMap<String, (u32, usize)>,
  tensors: HashMap<String, Info>,
  data: usize,
}

/// Why a header didn't parse from the bytes given.
#[derive(Debug)]
pub enum Parse {
  /// The header goes on past them: it needs at least this many bytes of the file.
  Short(usize),
  /// It is not a GGUF wavo reads, or corrupt.
  Bad(Error),
}

impl Parse {
  fn into_error(self) -> Error {
    match self {
      Self::Short(_) => Error::Model("truncated GGUF header".into()),
      Self::Bad(e) => e,
    }
  }
}

/// `Parse::Bad` with a formatted `Error::Model`.
macro_rules! bad {
  ($($arg:tt)*) => {
    return Err(Parse::Bad(Error::Model(format!($($arg)*))))
  };
}

/// A header's maps, checked against the file's size.
struct Parsed {
  meta: HashMap<String, (u32, usize)>,
  tensors: HashMap<String, Info>,
  data: usize,
}

/// A file's header from its first bytes `head`, the file `len` bytes long.
fn parse(head: &[u8], len: u64) -> std::result::Result<Parsed, Parse> {
  let mut r = Reader { bytes: head, pos: 0, len };
  if r.take(4)? != b"GGUF" {
    bad!("not a GGUF file");
  }
  let version = r.u32()?;
  if version != 3 {
    bad!("unsupported GGUF version {version}");
  }
  let (n_tensors, n_meta) = (r.u64()?, r.u64()?);
  // A key takes at least 13 bytes (its length, type and a value of one), a tensor 24 (its name's
  // length, dimension count, type and offset).
  if n_meta > len / 13 || n_tensors > len / 24 {
    bad!("the header lists {n_meta} keys and {n_tensors} tensors, more than {len} bytes hold");
  }

  let mut meta = HashMap::new();
  for _ in 0..n_meta {
    let key = r.string()?;
    let ty = r.u32()?;
    let pos = r.pos;
    r.skip(ty)?;
    if meta.insert(key.clone(), (ty, pos)).is_some() {
      bad!("metadata key {key} twice");
    }
  }

  let mut tensors = HashMap::new();
  for _ in 0..n_tensors {
    let name = r.string()?;
    let n_dims = r.u32()? as usize;
    if n_dims > MAX_DIMS {
      bad!("tensor {name}: {n_dims} dimensions, at most {MAX_DIMS}");
    }
    let mut dims = Vec::with_capacity(n_dims);
    for _ in 0..n_dims {
      dims.push(usize::try_from(r.u64()?).map_err(|_| r.bad(&name))?);
    }
    // Loaders divide by and index the dims: a weight has at least one, none empty.
    if dims.is_empty() || dims.contains(&0) {
      bad!("tensor {name}: shape {dims:?}");
    }
    let id = r.u32()?;
    let ty = Type::from_ggml(id).ok_or(id);
    let offset = usize::try_from(r.u64()?).map_err(|_| r.bad(&name))?;
    let size = match ty {
      Ok(t) => t.bytes(&dims).ok_or_else(|| r.bad(&format!("{name}: {t:?} of shape {dims:?}")))?,
      Err(_) => 0,
    };
    if tensors.insert(name.clone(), Info { dims, ty, offset, size }).is_some() {
      bad!("tensor {name} twice");
    }
  }

  let align = match meta.get("general.alignment") {
    None => 32,
    Some(&(ty, pos)) => match (Reader { bytes: head, pos, len }).value(ty)? {
      Value::Int(a @ 1..=0x10000) if a.count_ones() == 1 => a as usize,
      v => bad!("general.alignment is {v:?}, not a power of two"),
    },
  };
  let data = r.pos.next_multiple_of(align);
  for (name, t) in &tensors {
    if t.offset % align != 0 {
      bad!("tensor {name}: offset {} is not a multiple of the alignment {align}", t.offset);
    }
    let end = data.checked_add(t.offset).and_then(|start| start.checked_add(t.size));
    if end.is_none_or(|end| end as u64 > len) {
      bad!("tensor {name} runs past the end of the file");
    }
  }
  Ok(Parsed { meta, tensors, data })
}

impl Gguf {
  /// Reads the header only, as many bytes as it takes; tensor data is read when used.
  pub fn open(path: &Path) -> Result<Self> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let (mut head, mut want) = (Vec::new(), len.min(FIRST as u64) as usize);
    loop {
      (&mut file).take((want - head.len()) as u64).read_to_end(&mut head)?;
      if head.len() < want {
        bail!("the file shrank while read");
      }

      match parse(&head, len) {
        Ok(p) => return Ok(Self::new(Some(path.into()), head, p)),
        // `take` asks only for bytes inside the file and `MAX_HEADER`.
        Err(Parse::Short(need)) => {
          want = need.max(2 * head.len()).min(len as usize).min(MAX_HEADER)
        }
        Err(Parse::Bad(e)) => return Err(e),
      }
    }
  }

  /// The header of a file of `len` bytes from its first bytes, without the file: its tensors read
  /// as zeros. `Parse::Short` asks for more of the file.
  #[cfg(feature = "hub")]
  pub fn from_head(head: &[u8], len: u64) -> std::result::Result<Self, Parse> {
    let p = parse(head, len)?;
    Ok(Self::new(None, head[..p.data.min(head.len())].to_vec(), p))
  }

  /// The header alone, its tensors read as zeros: `Model::load`'s checks without the data.
  #[cfg(feature = "hub")]
  pub fn without_data(mut self) -> Self {
    self.path = None;
    self.head.truncate(self.data);
    self
  }

  fn new(path: Option<PathBuf>, head: Vec<u8>, p: Parsed) -> Self {
    Self { path, head, meta: p.meta, tensors: p.tensors, data: p.data }
  }

  /// The value of `key`, and a reader past it (at an array's items).
  fn value(&self, key: &str) -> Result<(Reader<'_>, Value<'_>)> {
    let Some(&(ty, pos)) = self.meta.get(key) else { bail!("missing metadata {key}") };
    let mut r = Reader { bytes: &self.head, pos, len: self.head.len() as u64 };
    let v = r.value(ty).map_err(Parse::into_error)?;
    Ok((r, v))
  }

  /// The metadata value `key` as a `T`.
  pub fn get<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<T> {
    let (_, v) = self.value(key)?;
    match T::from(v) {
      Some(v) => Ok(v),
      None => bail!("metadata {key}: expected {}, got {v:?}", std::any::type_name::<T>()),
    }
  }

  /// The metadata value `key` as a `T`, or `None` when the file has no `key`.
  pub fn optional<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<Option<T>> {
    if !self.meta.contains_key(key) {
      return Ok(None);
    }
    self.get(key).map(Some)
  }

  /// Fails unless the metadata value `key` is one of `allowed`.
  pub fn check<'a, T: Meta<'a> + PartialEq + Debug>(
    &'a self,
    key: &str,
    allowed: &[T],
  ) -> Result<()> {
    let got = self.get::<T>(key)?;
    if !allowed.contains(&got) {
      bail!("{key} is {got:?}, only {allowed:?} supported");
    }
    Ok(())
  }

  /// The metadata array `key` as `T`s.
  pub fn array<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<Vec<T>> {
    let (mut r, Value::Array { item, len }) = self.value(key)? else {
      bail!("metadata {key}: expected an array")
    };
    let items = (0..len).map(|_| r.value(item).map(T::from)).collect::<std::result::Result<_, _>>();
    let Some(items) = items.map_err(Parse::into_error)? else {
      bail!("metadata {key}: expected an array of {}", std::any::type_name::<T>())
    };
    Ok(items)
  }

  /// The metadata array `key` as `T`s, empty when the file has no `key`.
  pub fn optional_array<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<Vec<T>> {
    if !self.meta.contains_key(key) {
      return Ok(Vec::new());
    }
    self.array(key)
  }

  /// The ggml-order dims of the tensor `name`.
  pub fn dims(&self, name: &str) -> Result<&[usize]> {
    match self.tensors.get(name) {
      Some(t) => Ok(&t.dims),
      None => bail!("missing tensor {name}"),
    }
  }

  /// The tensor `name`, which must have exactly the ggml-order `dims`.
  pub fn tensor(&self, name: &str, dims: &[usize]) -> Result<Tensor<'_>> {
    let Some(t) = self.tensors.get(name) else { bail!("missing tensor {name}") };
    if t.dims != dims {
      bail!("tensor {name}: shape {:?}, expected {dims:?}", t.dims);
    }
    let ty = match t.ty {
      Ok(ty) => ty,
      Err(id) => bail!("tensor {name} is {}: wavo reads F32, F16 and Q8_0", type_name(id)),
    };
    Ok(Tensor { dims: &t.dims, ty, gguf: self, start: self.data + t.offset, size: t.size })
  }
}

/// The string value of `key` from a header's first bytes `head`, the file `len` bytes long, read
/// as far as they go: the architecture before the rest of a large header arrives.
#[cfg(feature = "hub")]
pub fn peek(head: &[u8], len: u64, key: &str) -> Option<String> {
  let mut r = Reader { bytes: head, pos: 0, len };
  (r.take(4).ok()? == b"GGUF" && r.u32().ok()? == 3).then_some(())?;
  let (_, n_meta) = (r.u64().ok()?, r.u64().ok()?);
  for _ in 0..n_meta {
    let (name, ty) = (r.string().ok()?, r.u32().ok()?);
    if name == key && ty == 8 {
      return String::from_utf8(r.bytes().ok()?.to_vec()).ok();
    }
    r.skip(ty).ok()?;
  }
  None
}

/// A tensor in the file. `dims` are in ggml order: `dims[0]` is the contiguous axis, so a linear
/// weight `[in, out]` is row-major `[out][in]`.
pub struct Tensor<'a> {
  pub dims: &'a [usize],
  pub ty: Type,
  gguf: &'a Gguf,
  start: usize,
  size: usize,
}

impl Tensor<'_> {
  pub fn len(&self) -> usize {
    self.dims.iter().product()
  }

  /// Whether its bytes can be read: not past the header read of a `Gguf` without its file, where
  /// `read` reads nothing and `to_f32` zeros.
  pub fn has_data(&self) -> bool {
    self.gguf.path.is_some() || self.start + self.size <= self.gguf.head.len()
  }

  /// Calls `f(offset, bytes)` on consecutive pieces of the tensor's data of up to `chunk` bytes;
  /// never without data (`has_data`).
  pub fn read(&self, chunk: usize, mut f: impl FnMut(usize, &[u8])) -> Result<()> {
    if let Some(bytes) = self.gguf.head.get(self.start..self.start + self.size) {
      bytes.chunks(chunk).enumerate().for_each(|(i, c)| f(i * chunk, c));
      return Ok(());
    }
    let Some(path) = &self.gguf.path else { return Ok(()) };
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(self.start as u64))?;
    let mut buf = vec![0; chunk.min(self.size)];
    for offset in (0..self.size).step_by(chunk) {
      let piece = &mut buf[..chunk.min(self.size - offset)];
      file.read_exact(piece)?;
      f(offset, piece);
    }
    Ok(())
  }

  pub fn to_f32(&self) -> Result<Vec<f32>> {
    if !self.has_data() {
      return Ok(vec![0.0; self.len()]);
    }
    let mut b = Vec::with_capacity(self.size);
    self.read(self.size.max(1), |_, piece| b.extend_from_slice(piece))?;
    Ok(match self.ty {
      Type::F32 => b.as_chunks().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
      Type::F16 => b.as_chunks().0.iter().map(|&c| f16::from_le_bytes(c).to_f32()).collect(),
      Type::Q8_0 => (b.as_chunks::<34>().0.iter())
        .flat_map(|block| {
          let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
          block[2..].iter().map(move |&q| q as i8 as f32 * d)
        })
        .collect(),
    })
  }
}

#[cfg(test)]
impl Gguf {
  /// An in-memory file holding `(name, ggml dims, type, data)` tensors, for tests.
  pub(crate) fn with_tensors(tensors: &[(&str, &[usize], Type, &[u8])]) -> Self {
    let mut head = Vec::new();
    let mut infos = HashMap::new();
    for &(name, dims, ty, data) in tensors {
      let (offset, size) = (head.len(), data.len());
      infos.insert(name.to_string(), Info { dims: dims.to_vec(), ty: Ok(ty), offset, size });
      head.extend_from_slice(data);
    }
    Self { path: None, head, meta: HashMap::new(), tensors: infos, data: 0 }
  }
}

struct Reader<'a> {
  bytes: &'a [u8],
  pos: usize,
  /// The file's size: a value past it is corrupt, one past `bytes` needs more of the file.
  len: u64,
}

impl<'a> Reader<'a> {
  fn take(&mut self, n: u64) -> std::result::Result<&'a [u8], Parse> {
    let Some(end) = (self.pos as u64).checked_add(n).filter(|&end| end <= self.len) else {
      bad!("truncated GGUF header: a value of {n} bytes at {} runs past the end", self.pos)
    };
    if end > MAX_HEADER as u64 {
      bad!("GGUF header over {} MiB", MAX_HEADER >> 20);
    }
    let Some(s) = self.bytes.get(self.pos..end as usize) else {
      return Err(Parse::Short(end as usize));
    };
    self.pos = end as usize;
    Ok(s)
  }

  /// A corrupt tensor info: a dimension or offset past `usize`, or a shape its type can't have.
  fn bad(&self, what: &str) -> Parse {
    Parse::Bad(Error::Model(format!("tensor {what}: corrupt tensor info at {}", self.pos)))
  }

  fn array<const N: usize>(&mut self) -> std::result::Result<[u8; N], Parse> {
    Ok(self.take(N as u64)?.try_into().unwrap())
  }

  fn u32(&mut self) -> std::result::Result<u32, Parse> {
    Ok(u32::from_le_bytes(self.array()?))
  }

  fn u64(&mut self) -> std::result::Result<u64, Parse> {
    Ok(u64::from_le_bytes(self.array()?))
  }

  fn bytes(&mut self) -> std::result::Result<&'a [u8], Parse> {
    let n = self.u64()?;
    self.take(n)
  }

  fn string(&mut self) -> std::result::Result<String, Parse> {
    Ok(String::from_utf8_lossy(self.bytes()?).into_owned())
  }

  /// Moves past a value of type `ty`. Arrays of arrays are refused, as ggml does: none of the
  /// models has one.
  fn skip(&mut self, ty: u32) -> std::result::Result<(), Parse> {
    let size = |ty| match ty {
      0 | 1 | 7 => Some(1),
      2 | 3 => Some(2),
      4..=6 => Some(4),
      10..=12 => Some(8),
      _ => None,
    };
    match ty {
      8 => _ = self.bytes()?,
      9 => {
        let item = self.u32()?;
        let n = self.u64()?;
        let left = self.len - self.pos as u64;
        match (item, size(item)) {
          (_, Some(size)) => _ = self.take(n.saturating_mul(size))?,
          // Each string takes at least its 8-byte length.
          (8, None) if n <= left / 8 => (0..n).try_for_each(|_| self.bytes().map(drop))?,
          (8, None) => bad!("an array of {n} strings runs past the end of the file"),
          (9, None) => bad!("arrays of arrays are not supported"),
          _ => bad!("unknown GGUF value type {item}"),
        }
      }
      _ => match size(ty) {
        Some(size) => _ = self.take(size)?,
        None => bad!("unknown GGUF value type {ty}"),
      },
    }
    Ok(())
  }

  /// Reads a value of type `ty`; for an array its item type and length, the items follow.
  fn value(&mut self, ty: u32) -> std::result::Result<Value<'a>, Parse> {
    Ok(match ty {
      0 => Value::Int(self.array::<1>()?[0] as i64),
      1 => Value::Int(self.array::<1>()?[0] as i8 as i64),
      2 => Value::Int(u16::from_le_bytes(self.array()?) as i64),
      3 => Value::Int(i16::from_le_bytes(self.array()?) as i64),
      4 => Value::Int(self.u32()? as i64),
      5 => Value::Int(i32::from_le_bytes(self.array()?) as i64),
      6 => Value::Float(f32::from_le_bytes(self.array()?) as f64),
      7 => Value::Bool(self.array::<1>()?[0] != 0),
      8 => Value::Str(std::str::from_utf8(self.bytes()?).ok()),
      9 => {
        let item = self.u32()?;
        let len = usize::try_from(self.u64()?).unwrap_or(usize::MAX);
        Value::Array { item, len }
      }
      10 => Value::Int(self.u64()? as i64),
      11 => Value::Int(i64::from_le_bytes(self.array()?)),
      12 => Value::Float(f64::from_le_bytes(self.array()?)),
      _ => bad!("unknown GGUF value type {ty}"),
    })
  }
}

#[cfg(test)]
pub(crate) mod tests {
  use super::*;

  /// A GGUF file in memory, for tests: metadata, then tensors whose data is zeros, or the bytes
  /// given.
  #[derive(Default)]
  pub(crate) struct Builder {
    meta: Vec<u8>,
    keys: u64,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
  }

  impl Builder {
    fn key(&mut self, key: &str, ty: u32) -> &mut Vec<u8> {
      self.keys += 1;
      string(&mut self.meta, key);
      self.meta.extend(ty.to_le_bytes());
      &mut self.meta
    }

    pub(crate) fn str(mut self, key: &str, v: &str) -> Self {
      string(self.key(key, 8), v);
      self
    }

    pub(crate) fn u32(mut self, key: &str, v: u32) -> Self {
      self.key(key, 4).extend(v.to_le_bytes());
      self
    }

    pub(crate) fn f32(mut self, key: &str, v: f32) -> Self {
      self.key(key, 6).extend(v.to_le_bytes());
      self
    }

    pub(crate) fn bool(mut self, key: &str, v: bool) -> Self {
      self.key(key, 7).push(v as u8);
      self
    }

    pub(crate) fn strs(mut self, key: &str, v: &[&str]) -> Self {
      let out = self.key(key, 9);
      out.extend(8u32.to_le_bytes());
      out.extend((v.len() as u64).to_le_bytes());
      v.iter().for_each(|s| string(out, s));
      self
    }

    pub(crate) fn u32s(mut self, key: &str, v: &[u32]) -> Self {
      let out = self.key(key, 9);
      out.extend(4u32.to_le_bytes());
      out.extend((v.len() as u64).to_le_bytes());
      v.iter().for_each(|x| out.extend(x.to_le_bytes()));
      self
    }

    pub(crate) fn i32s(mut self, key: &str, v: &[i32]) -> Self {
      let out = self.key(key, 9);
      out.extend(5u32.to_le_bytes());
      out.extend((v.len() as u64).to_le_bytes());
      v.iter().for_each(|x| out.extend(x.to_le_bytes()));
      self
    }

    /// An F32 tensor of zeros.
    pub(crate) fn tensor(self, name: &str, dims: &[usize]) -> Self {
      let bytes = vec![0; dims.iter().product::<usize>() * 4];
      self.raw(name, dims, 0, bytes)
    }

    /// A tensor of ggml type `ty` and its bytes.
    pub(crate) fn raw(mut self, name: &str, dims: &[usize], ty: u32, data: Vec<u8>) -> Self {
      self.tensors.push((name.into(), dims.to_vec(), ty, data));
      self
    }

    pub(crate) fn build(self) -> Vec<u8> {
      let mut f = b"GGUF".to_vec();
      f.extend(3u32.to_le_bytes());
      f.extend((self.tensors.len() as u64).to_le_bytes());
      f.extend(self.keys.to_le_bytes());
      f.extend(&self.meta);
      let mut offset = 0;
      for (name, dims, ty, data) in &self.tensors {
        string(&mut f, name);
        f.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| f.extend((*d as u64).to_le_bytes()));
        f.extend(ty.to_le_bytes());
        f.extend((offset as u64).to_le_bytes());
        offset += data.len().next_multiple_of(32);
      }
      for (_, _, _, data) in &self.tensors {
        f.resize(f.len().next_multiple_of(32), 0);
        f.extend(data);
      }
      f
    }
  }

  fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
  }

  /// A file with a u32, a string array, a bool, a negative i32, an i32 array and an f32, and an
  /// F32 + a Q8_0 tensor.
  fn sample() -> Vec<u8> {
    let mut q = f16::from_f32(0.5).to_le_bytes().to_vec();
    q.extend((0..32).map(|i| (i as i8 - 16) as u8));
    let w = [1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut f =
      Builder::default().u32("a.n", 7).strs("a.tokens", &["▁x", "y"]).bool("a.flag", true);
    f.key("a.left", 5).extend((-1i32).to_le_bytes());
    f.i32s("a.durations", &[0, 2, -4])
      .f32("a.alpha", 0.97)
      .raw("w", &[2, 1], 0, w)
      .raw("q", &[32], 8, q)
      .build()
  }

  /// The `Gguf` of a whole file `f`.
  pub(crate) fn parse(f: Vec<u8>) -> Result<Gguf> {
    let len = f.len() as u64;
    let p = super::parse(&f, len).map_err(Parse::into_error)?;
    Ok(Gguf::new(None, f, p))
  }

  /// The error of parsing `f` whole.
  fn error(f: &[u8]) -> String {
    match super::parse(f, f.len() as u64) {
      Err(Parse::Bad(e)) => e.to_string(),
      Err(Parse::Short(n)) => panic!("short at {n} of a whole file"),
      Ok(_) => panic!("parsed"),
    }
  }

  /// The offset of the end of the metadata in `sample()`, where the tensor infos start.
  fn infos(f: &[u8]) -> usize {
    f.windows(9).position(|w| w == b"\x01\0\0\0\0\0\0\0w").unwrap()
  }

  #[test]
  fn reads_metadata_and_tensors() {
    let g = parse(sample()).unwrap();
    assert_eq!(g.get::<u32>("a.n").unwrap(), 7);
    assert_eq!(g.get::<i32>("a.n").unwrap(), 7);
    assert!(g.get::<u32>("missing").is_err());
    assert!(g.get::<&str>("a.n").is_err());
    assert_eq!(g.array::<&str>("a.tokens").unwrap(), ["▁x", "y"]);
    assert!(g.get::<bool>("a.flag").unwrap());
    assert_eq!(g.optional::<bool>("a.flag").unwrap(), Some(true));
    assert_eq!(g.optional::<bool>("missing").unwrap(), None);
    assert!(g.optional::<&str>("a.flag").is_err());
    assert_eq!(g.get::<i32>("a.left").unwrap(), -1);
    assert!(g.get::<u32>("a.left").is_err());
    assert_eq!(g.array::<i32>("a.durations").unwrap(), [0, 2, -4]);
    assert!(g.array::<u32>("a.durations").is_err());
    assert_eq!(g.optional_array::<i32>("a.durations").unwrap(), [0, 2, -4]);
    assert!(g.optional_array::<i32>("missing").unwrap().is_empty());
    assert!(g.optional_array::<u32>("a.durations").is_err());
    assert_eq!(g.get::<f32>("a.alpha").unwrap(), 0.97);

    assert_eq!(g.tensor("w", &[2, 1]).unwrap().to_f32().unwrap(), [1.5, -2.0]);
    assert!(g.tensor("w", &[1, 2]).is_err());

    let q = g.tensor("q", &[32]).unwrap();
    assert_eq!(q.ty, Type::Q8_0);
    let expected: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.5).collect();
    assert_eq!(q.to_f32().unwrap(), expected);

    let mut pieces = Vec::new();
    q.read(16, |offset, piece| pieces.push((offset, piece.len()))).unwrap();
    assert_eq!(pieces, [(0, 16), (16, 16), (32, 2)]);
  }

  /// Every prefix of a file is an error on its own, and asks for more of the file while the header
  /// goes on; past the header, the tensors' data is missing.
  #[test]
  fn rejects_truncated_files() {
    let f = sample();
    let (mut end, mut needs) = (None, Vec::new());
    for n in 0..f.len() {
      assert!(super::parse(&f[..n], n as u64).is_err(), "{n} bytes");
      match super::parse(&f[..n], f.len() as u64) {
        Err(Parse::Short(need)) => {
          assert!(end.is_none() && need > n, "{n}: {need}");
          needs.push(need);
        }
        Ok(_) => _ = end.get_or_insert(n),
        Err(Parse::Bad(e)) => panic!("{n}: {e}"),
      }
    }
    let end = end.unwrap();
    assert!(
      needs.iter().all(|&need| need <= end) && end <= super::parse(&f, 1 << 20).unwrap().data
    );
    let short = error(&f[..f.len() - 1]);
    assert_eq!(short, "invalid model: tensor q runs past the end of the file");
  }

  /// No byte of a corrupted header panics or reads past the file.
  #[test]
  fn survives_any_corrupted_byte() {
    let f = sample();
    for i in 0..super::parse(&f, f.len() as u64).unwrap().data {
      for x in [0x01, 0x80, 0xff] {
        let mut bad = f.clone();
        bad[i] ^= x;
        if let Ok(g) = parse(bad) {
          for key in g.meta.keys() {
            let _ =
              (g.value(key).is_ok(), g.array::<&str>(key).is_ok(), g.array::<i32>(key).is_ok());
          }
          for (name, t) in &g.tensors {
            if let Ok(t) = g.tensor(name, &t.dims.clone()) {
              t.to_f32().unwrap();
            }
          }
        }
      }
    }
  }

  #[test]
  fn rejects_corrupt_counts_and_lengths() {
    let f = sample();
    let set = |at: usize, v: u64| {
      let mut f = f.clone();
      f[at..at + 8].copy_from_slice(&v.to_le_bytes());
      error(&f)
    };
    assert!(set(16, u64::MAX).contains("more than"), "keys");
    assert!(set(8, 1 << 40).contains("more than"), "tensors");
    // The first key's length, and the first array's count (`a.tokens` after `a.n`'s 19 bytes).
    assert!(set(24, u64::MAX).contains("runs past the end"), "{}", set(24, u64::MAX));
    let count = 24 + 19 + 8 + 8 + 4 + 4;
    assert_eq!(f[count], 2);
    assert!(set(count, u64::MAX).contains("strings runs past"), "{}", set(count, u64::MAX));
    let count = f.windows(11).position(|w| w == b"a.durations").unwrap() + 11 + 4 + 4;
    assert!(set(count, u64::MAX / 2).contains("runs past the end"));
    assert!(set(count, 1 << 62).contains("runs past the end"));

    // `w`'s dims, its offset, and the type of `q`.
    let w = infos(&f);
    assert!(set(w + 9 + 4, u64::MAX).contains("corrupt tensor info"), "{}", set(w + 13, u64::MAX));
    assert!(set(w + 9 + 4, 1 << 40).contains("runs past the end"));
    assert!(set(w + 9 + 4 + 16 + 4, 7).contains("not a multiple of the alignment"));
    assert!(set(w + 9 + 4 + 16 + 4, 1 << 20).contains("runs past the end"));
    let mut n_dims = f.clone();
    n_dims[w + 9] = 5;
    assert!(error(&n_dims).contains("5 dimensions"));
  }

  #[test]
  fn rejects_corrupt_structure() {
    let tensor = |b: Builder| b.raw("w", &[32], 0, vec![0; 128]);
    let mut nested = Builder::default();
    let out = nested.key("a", 9);
    out.extend(9u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    assert_eq!(error(&nested.build()), "invalid model: arrays of arrays are not supported");
    let mut unknown = Builder::default();
    unknown.key("a", 13).push(0);
    assert_eq!(error(&unknown.build()), "invalid model: unknown GGUF value type 13");
    let twice = Builder::default().u32("a", 1).u32("a", 2).build();
    assert_eq!(error(&twice), "invalid model: metadata key a twice");
    let twice = tensor(tensor(Builder::default())).build();
    assert_eq!(error(&twice), "invalid model: tensor w twice");
    for align in [0, 3, 1 << 20] {
      let f = tensor(Builder::default().u32("general.alignment", align)).build();
      assert!(error(&f).contains("not a power of two"), "{align}");
    }
    // Q8_0 rows of whole 32-weight blocks only.
    let q8 = Builder::default().raw("q", &[33], 8, vec![0; 64]).build();
    assert!(error(&q8).contains("corrupt tensor info"), "{}", error(&q8));
    let dims = Builder::default().raw("w", &[1 << 32, 1 << 32, 1 << 32], 0, Vec::new()).build();
    assert!(error(&dims).contains("corrupt tensor info"));
    // Q8_0 bytes past `usize`: n / 32 · 34 wraps to 16 unchecked.
    let q8 = Builder::default().raw("q", &[17361641481138401536], 8, Vec::new()).build();
    assert!(error(&q8).contains("corrupt tensor info"), "{}", error(&q8));
    // A tensor without dims, or with an empty one, which loaders would index or divide by.
    for dims in [&[][..], &[0], &[32, 0]] {
      let f = Builder::default().raw("w", dims, 0, Vec::new()).build();
      assert_eq!(error(&f), format!("invalid model: tensor w: shape {dims:?}"));
    }
    let mut version = sample();
    version[4] = 2;
    assert_eq!(error(&version), "invalid model: unsupported GGUF version 2");
    assert_eq!(error(b"GGUG\x03\0\0\0"), "invalid model: not a GGUF file");
  }

  /// A header of more than `MAX_HEADER` fails before it is read; a type wavo doesn't read fails
  /// only when its tensor is.
  #[test]
  fn limits_and_other_types() {
    let mut f = Builder::default().str("a", "").build();
    let at = 24 + 8 + 1 + 4;
    f[at..at + 8].copy_from_slice(&(100u64 << 20).to_le_bytes());
    match super::parse(&f, 1 << 30) {
      Err(Parse::Bad(e)) => assert!(e.to_string().contains("over 64 MiB"), "{e}"),
      _ => panic!("parsed"),
    }

    let f = Builder::default().raw("k", &[256], 12, vec![0; 144]).tensor("w", &[2]).build();
    let g = parse(f).unwrap();
    let e = g.tensor("k", &[256]).err().unwrap().to_string();
    assert_eq!(e, "invalid model: tensor k is Q4_K: wavo reads F32, F16 and Q8_0");
    assert!(g.tensor("w", &[2]).is_ok());
  }

  /// A header of 3 MiB and a tensor of 2 floats, after the architecture.
  fn long() -> Vec<u8> {
    let long = "x".repeat(3 << 20);
    let f = Builder::default().str("general.architecture", "gigaam").str("a", &long).raw(
      "w",
      &[2],
      0,
      [1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    f.build()
  }

  /// `open` reads past its first MiB when the header is longer.
  #[test]
  fn long_headers() {
    let path = std::env::temp_dir().join(format!("wavo-{}-long.gguf", std::process::id()));
    std::fs::write(&path, long()).unwrap();
    let g = Gguf::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(g.get::<&str>("a").unwrap().len(), 3 << 20);
    assert_eq!(g.tensor("w", &[2]).unwrap().to_f32().unwrap(), [1.5, -2.0]);
    #[cfg(feature = "hub")]
    assert_eq!(g.without_data().tensor("w", &[2]).unwrap().to_f32().unwrap(), [0.0, 0.0]);
  }

  /// `peek` finds a key in a part of a header, and a header alone reads its tensors as zeros.
  #[cfg(feature = "hub")]
  #[test]
  fn headers_alone() {
    let f = long();
    let len = f.len() as u64;
    assert_eq!(peek(&f[..200], len, "general.architecture").as_deref(), Some("gigaam"));
    assert_eq!(peek(&f[..200], len, "a"), None);
    let mut n = FIRST;
    let g = loop {
      match Gguf::from_head(&f[..n], len) {
        Ok(g) => break g,
        Err(Parse::Short(need)) => (need > n).then(|| n = need).unwrap(),
        Err(Parse::Bad(e)) => panic!("{e}"),
      }
    };
    let w = g.tensor("w", &[2]).unwrap();
    assert!(!w.has_data());
    assert_eq!(w.to_f32().unwrap(), [0.0, 0.0]);
    let mut called = false;
    w.read(8, |_, _| called = true).unwrap();
    assert!(!called);
  }
}
