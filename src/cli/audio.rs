// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Audio files to the 16 kHz mono samples the models take.

use std::f32::consts::TAU;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::{ControlFlow, Range};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Indexing, Resampler};
use symphonia::core::audio::{ChannelLabel, Channels, Position};
use symphonia::core::codecs::audio::{AudioCodecParameters, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;

const RATE: usize = 16000;
const SILENCE_FLOOR: f32 = 1e-4;
const ENTER_SPEECH_FLOOR: f32 = 0.015;
const EXIT_SPEECH_FLOOR: f32 = 0.008;
const ENTER_SPEECH_RATIO: f32 = 0.30;
const EXIT_SPEECH_RATIO: f32 = 0.20;
const ENTER_REL_RATIO: f32 = 0.70;
const EXIT_REL_RATIO: f32 = 0.45;
const CENTER_QUIET_FLOOR: f32 = 0.008;
const HANGOVER_WINDOWS: usize = 1;
const WHOLE_FALLBACK_FRACTION: f32 = 0.60;
const SHORT_REPLY_MAX_MS: usize = 800;

/// How multi-channel audio is reduced to mono before resampling.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelMode {
  /// Average all channels (existing default behavior).
  #[default]
  Mix,
  /// Select the labeled `FRONT_CENTER` channel when present and non-silent, else fall back to
  /// `Mix`.
  Center,
  /// Compare labeled `FRONT_CENTER` against `Mix` in level-matched speech-band windows and fall
  /// back to `Mix` for flagged windows or the whole track when dialogue is missing from center.
  AutoCenter,
}

/// Which channel source produced the returned mono PCM.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectedSource {
  /// Single-channel input passed through untouched.
  MonoPassthrough,
  /// Full-track downmix across all channels.
  Mix,
  /// Labeled `FRONT_CENTER` channel.
  FrontCenter,
  /// Mostly `FRONT_CENTER`, with flagged windows switched to level-matched `Mix`.
  HybridCenterMix,
}

/// Why a center-based selection fell back to `Mix` (fully or per window).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
  /// The layout has no labeled `FRONT_CENTER` channel (e.g. stereo or quad).
  NoFrontCenter,
  /// The layout is empty, discrete, ambisonic, ambiguous, or changed mid-stream.
  UnknownLayout,
  /// The labeled `FRONT_CENTER` channel is silent while the mix has speech-band energy.
  SilentCenter,
  /// Off-axis speech-band energy appears in non-center channels without matching center energy.
  OffAxisDialogue,
  /// A brief reply in non-center channels appears missing from `FRONT_CENTER`.
  ShortReplyMissing,
}

/// Structured channel-selection metadata (contains no audio samples or transcript text).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelSelection {
  pub mode: ChannelMode,
  pub selected_source: SelectedSource,
  pub fallback_reason: Option<FallbackReason>,
  /// Summary of the decoded channel layout (e.g. `[FL,FR,FC,LFE1,SL,SR]` or `discrete(6)`).
  pub layout: String,
  pub channel_count: usize,
  /// Source sample rate in Hz before resampling to 16 kHz.
  pub sample_rate: usize,
  /// Number of analysis windows switched from `FRONT_CENTER` to `Mix`.
  pub fallback_windows: usize,
  /// Number of contiguous fallback spans (deduplicated boundaries).
  pub fallback_spans: usize,
  /// Whether the whole recording fell back to `Mix`.
  pub whole_track_fallback: bool,
}

impl ChannelSelection {
  /// A short log note when `AutoCenter` recovered anything from `Mix`, with its retry counts;
  /// `None` when nothing fell back or the mode wasn't `AutoCenter`. Internal: it changes no
  /// response body.
  pub fn fallback_note(&self) -> Option<String> {
    if self.mode != ChannelMode::AutoCenter {
      return None;
    }
    let reason = self.fallback_reason?;
    Some(format!(
      "auto-center fallback ({reason}): {} window(s) in {} span(s), whole track: {}",
      self.fallback_windows, self.fallback_spans, self.whole_track_fallback
    ))
  }
}

impl std::fmt::Display for FallbackReason {
  fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    f.write_str(match self {
      FallbackReason::NoFrontCenter => "no front center",
      FallbackReason::UnknownLayout => "unknown layout",
      FallbackReason::SilentCenter => "silent center",
      FallbackReason::OffAxisDialogue => "off-axis dialogue",
      FallbackReason::ShortReplyMissing => "short reply missing",
    })
  }
}

/// Selected mono PCM, optional `Mix` PCM for comparison, and structured selection metadata.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SelectedAudio {
  pub pcm: Vec<f32>,
  pub mix_pcm: Option<Vec<f32>>,
  pub selection: ChannelSelection,
}

/// Multi-channel interleaved PCM preserving layout and sample rate until channel selection.
#[derive(Debug, Clone)]
struct DecodedMulti {
  interleaved: Vec<f32>,
  channels: Channels,
  sample_rate: usize,
}

/// Whether channel selection retains the comparison `Mix` PCM alongside the selected track.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MixTrack {
  Keep,
  Drop,
}

enum CenterLookup {
  Index(usize),
  NoFrontCenter,
  UnknownLayout,
}

/// A format or codec wavo doesn't decode, such as Opus or WebM.
#[derive(Debug)]
pub struct Unsupported;

impl std::fmt::Display for Unsupported {
  fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    f.write_str("not a wav, mp3, m4a, flac or ogg file")
  }
}

impl std::error::Error for Unsupported {}

/// Decodes wav, mp3, m4a/aac, flac or ogg/vorbis, averages the channels and resamples to 16 kHz.
/// A 16 kHz mono file passes through untouched, so its samples are exactly the WAV's.
pub fn read(path: &str) -> Result<Vec<f32>> {
  let file = File::open(path).with_context(|| format!("reading {path}"))?;
  let ext = Path::new(path).extension().and_then(|e| e.to_str());
  pcm(Box::new(file), ext, None).map_err(|e| match e.is::<Unsupported>() {
    true => anyhow!("{path}: {e}"),
    false => e.context(format!("reading {path}")),
  })
}

/// [`read`] for the bytes of a file whose name ends in `ext`, a hint at the format, of up to
/// `max_secs` seconds (fewer above 48 kHz): a small compressed file can decode to more samples
/// than fit in memory.
/// Fails with [`Unsupported`] for a format it doesn't decode.
#[cfg(test)]
fn decode_bytes(bytes: Vec<u8>, ext: Option<&str>, max_secs: usize) -> Result<Vec<f32>> {
  pcm(Box::new(Cursor::new(bytes)), ext, Some(max_secs))
}

/// [`read`] using an explicit [`ChannelMode`], returning selected mono PCM and metadata.
#[allow(dead_code)]
pub fn read_with_mode(path: &str, mode: ChannelMode) -> Result<SelectedAudio> {
  let file = File::open(path).with_context(|| format!("reading {path}"))?;
  let ext = Path::new(path).extension().and_then(|e| e.to_str());
  pcm_with_mode(Box::new(file), ext, None, mode, MixTrack::Keep).map_err(|e| {
    match e.is::<Unsupported>() {
      true => anyhow!("{path}: {e}"),
      false => e.context(format!("reading {path}")),
    }
  })
}

/// [`decode_bytes`] using an explicit [`ChannelMode`], returning selected mono PCM and metadata.
#[allow(dead_code)]
pub fn decode_bytes_with_mode(
  bytes: Vec<u8>,
  ext: Option<&str>,
  max_secs: usize,
  mode: ChannelMode,
) -> Result<SelectedAudio> {
  pcm_with_mode(Box::new(Cursor::new(bytes)), ext, Some(max_secs), mode, MixTrack::Keep)
}

/// Decodes `bytes` to 16 kHz mono using `mode`, without retaining a separate comparison `Mix`
/// track: the server uses the selected PCM alone, and its [`ChannelSelection`] for the log.
pub fn decode_bytes_channel(
  bytes: Vec<u8>,
  ext: Option<&str>,
  max_secs: usize,
  mode: ChannelMode,
) -> Result<SelectedAudio> {
  pcm_with_mode(Box::new(Cursor::new(bytes)), ext, Some(max_secs), mode, MixTrack::Drop)
}

/// Wraps caller-prepared 16 kHz mono samples without modifying any sample value.
#[allow(dead_code)]
pub fn passthrough_mono_16k(pcm: Vec<f32>) -> SelectedAudio {
  SelectedAudio {
    pcm,
    mix_pcm: None,
    selection: ChannelSelection {
      mode: ChannelMode::Mix,
      selected_source: SelectedSource::MonoPassthrough,
      fallback_reason: None,
      layout: layout_summary(&Channels::Positioned(Position::FRONT_CENTER)),
      channel_count: 1,
      sample_rate: RATE,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: false,
    },
  }
}

fn pcm(source: Box<dyn MediaSource>, ext: Option<&str>, max: Option<usize>) -> Result<Vec<f32>> {
  let mut pcm = Vec::new();
  let mut exact = true;
  decode_into(source, ext, max, &mut |step| {
    match step {
      Step::Reserve { frames, exact: known } => {
        pcm.reserve(frames);
        exact = known;
      }
      Step::Samples(samples) => pcm.extend_from_slice(samples),
    }
    ControlFlow::Continue(())
  })
  .map_err(|e| match e.downcast_ref() {
    Some(Error::Unsupported(_)) => Unsupported.into(),
    _ => e,
  })?;
  // The header's frame count was unknown: give back what the guess reserved.
  if !exact {
    pcm.shrink_to_fit();
  }
  Ok(pcm)
}

fn pcm_with_mode(
  source: Box<dyn MediaSource>,
  ext: Option<&str>,
  max: Option<usize>,
  mode: ChannelMode,
  mix_track: MixTrack,
) -> Result<SelectedAudio> {
  let decoded = decode_multi(source, ext, max).map_err(|e| match e.downcast_ref() {
    Some(Error::Unsupported(_)) => Unsupported.into(),
    _ => e,
  })?;
  let mut selected =
    select_with_mix(&decoded.interleaved, &decoded.channels, decoded.sample_rate, mode, mix_track)?;
  if decoded.sample_rate != RATE {
    let same_mix = selected.selection.selected_source == SelectedSource::Mix;
    selected.pcm = resample_to_16k(selected.pcm, decoded.sample_rate)?;
    selected.mix_pcm = match selected.mix_pcm {
      Some(_) if same_mix => Some(selected.pcm.clone()),
      Some(mix) => Some(resample_to_16k(mix, decoded.sample_rate)?),
      None => None,
    };
  }
  Ok(selected)
}

fn resample_to_16k(pcm: Vec<f32>, rate: usize) -> Result<Vec<f32>> {
  if pcm.is_empty() || rate == RATE {
    return Ok(pcm);
  }

  let mut resampler = Fft::<f32>::new(rate, RATE, 1024, 1, FixedSync::Input)?;
  let input = InterleavedSlice::new(&pcm, 1, pcm.len())?;
  Ok(resampler.process_all(&input, pcm.len(), None)?.take_data())
}

/// What [`decode_into`] reports: the expected length before the samples, then the samples.
enum Step<'a> {
  /// The output should hold `frames` 16 kHz frames; `exact` when the file's header says so.
  Reserve {
    frames: usize,
    exact: bool,
  },
  Samples(&'a [f32]),
}

/// Decodes `source` to 16 kHz mono, passing the samples to `out` as they decode: a packet is
/// downmixed, resampled and handed on, so no full native-rate buffer is held.
fn decode_into(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  let mut source = source;
  // A plain 16 kHz mono PCM16 WAV decodes sample-for-sample without Symphonia's packet copies.
  if source.is_seekable() {
    if wav_pcm16(source.as_mut(), max_secs, out)? {
      return Ok(());
    }
    return decode_symphonia_into(source, ext, max_secs, out);
  }
  // A streaming source (such as an HTTP upload) can't seek back: record the probed header bytes
  // up to a small cap and replay them into Symphonia if the stream isn't plain 16 kHz mono PCM16.
  let mut seen = Vec::new();
  if let Some(data) = wav_data_stream(source.as_mut(), &mut seen) {
    return wav_pcm16_data(source.as_mut(), data, max_secs, out);
  }
  let replay = ReplaySource { prefix: Cursor::new(seen), rest: source };
  decode_symphonia_into(Box::new(replay), ext, max_secs, out)
}

/// [`decode_into`] through Symphonia, for every source the WAV fast path declines.
fn decode_symphonia_into(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  let mut hint = Hint::new();
  if let Some(ext) = ext {
    hint.with_extension(ext);
  }
  let source = MediaSourceStream::new(source, Default::default());
  let options = (FormatOptions::default(), MetadataOptions::default());
  let mut format = symphonia::default::get_probe().probe(&hint, source, options.0, options.1)?;
  let track = format.default_track(TrackType::Audio).context("no audio track")?;
  let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("not audio")?.clone();
  let (id, rate, frames) = (track.id, bounded(&params)?, track.num_frames);
  let codecs = symphonia::default::get_codecs();
  let mut decoder = codecs.make_audio_decoder(&params, &AudioDecoderOptions::default())?;

  // Reserve from the header's frame count, scaled to 16 kHz and clamped to the longest audio
  // taken: a forged count can never make a huge allocation.
  let cap = max_secs.unwrap_or(DEFAULT_SECS).saturating_mul(RATE);
  let (expected, exact) = match frames {
    Some(n) => {
      let scaled = (n as u128 * RATE as u128).div_ceil(rate as u128);
      (scaled.min(cap as u128) as usize, scaled <= cap as u128)
    }
    None => (0, false),
  };
  if out(Step::Reserve { frames: expected, exact }).is_break() {
    return Ok(());
  }

  let mut resampler = (rate != RATE).then(|| Resample::new(rate)).transpose()?;
  let (mut mono, mut frame) = (Vec::new(), Vec::new());
  let mut total = 0usize;
  while let Some(packet) = format.next_packet()? {
    if packet.track_id != id {
      continue;
    }
    let audio = match decoder.decode(&packet) {
      Ok(audio) => audio,
      Err(Error::DecodeError(_)) => continue, // a corrupt packet: skip it, as players do
      Err(e) => return Err(e.into()),
    };
    let channels = audio.spec().channels().count();
    if channels == 0 {
      continue;
    }
    audio.copy_to_vec_interleaved(&mut frame);
    mono.clear();
    append_downmixed(&mut mono, &frame, channels);
    match &mut resampler {
      None => {
        total = total.saturating_add(mono.len());
        if let Some(max) = max_secs.filter(|&max| total > max.saturating_mul(RATE)) {
          return Err(too_long(max));
        }
        if out(Step::Samples(&mono)).is_break() {
          return Ok(());
        }
      }
      Some(rs) => {
        let next_total = rs.input().saturating_add(mono.len());
        if let Some(max) = max_secs.filter(|&max| next_total > max.saturating_mul(rate.min(48_000)))
        {
          return Err(too_long(max));
        }
        if rs.push(&mono, &mut |samples| out(Step::Samples(samples)))?.is_break() {
          return Ok(());
        }
      }
    }
  }
  if let Some(mut rs) = resampler {
    let _ = rs.finish(&mut |samples| out(Step::Samples(samples)))?;
  }
  Ok(())
}

/// The error for audio past `max_secs`.
fn too_long(max: usize) -> anyhow::Error {
  anyhow!("the audio is longer than {:.1} hours: send it in parts", max as f64 / 3600.0)
}

/// A RIFF/WAVE data chunk of a plain 16-bit PCM stream.
enum WavData {
  /// The chunk's length in bytes.
  Bytes(u32),
  /// An unknown length (`0xFFFF_FFFF`, as ffmpeg writes when streaming): read to the end.
  ToEof,
}

/// Maximum header bytes buffered while probing a non-seekable stream for plain PCM16 WAV.
const MAX_WAV_HEADER: usize = 64 * 1024;

/// A non-seekable `MediaSource` that replays already-read header bytes before continuing with
/// `rest`.
struct ReplaySource<'a> {
  prefix: Cursor<Vec<u8>>,
  rest: Box<dyn MediaSource + 'a>,
}

impl Read for ReplaySource<'_> {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    if (self.prefix.position() as usize) < self.prefix.get_ref().len() {
      return self.prefix.read(buf);
    }
    self.rest.read(buf)
  }
}

impl Seek for ReplaySource<'_> {
  fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
    Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
  }
}

impl MediaSource for ReplaySource<'_> {
  fn is_seekable(&self) -> bool {
    false
  }

  fn byte_len(&self) -> Option<u64> {
    None
  }
}

/// Decodes a plain 16 kHz mono PCM16 WAV straight from its data chunk, handing 16 kHz samples to
/// `out` as they are read, and returns true; or returns false, having rewound `source`, for any
/// other stream, which Symphonia decodes as before.
///
/// Only an uncompressed PCM format chunk of 16 bytes, one channel, 16 kHz and 16 bits takes this
/// path. Any other header, a malformed or truncated chunk, or a chunk past the file's end falls
/// back, so Symphonia's output and errors stay exactly the same. `source` must be seekable.
fn wav_pcm16(
  source: &mut dyn MediaSource,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<bool> {
  let Some(data) = wav_data(source) else {
    source.seek(SeekFrom::Start(0))?;
    return Ok(false);
  };
  wav_pcm16_data(source, data, max_secs, out)?;
  Ok(true)
}

fn wav_pcm16_data(
  source: &mut dyn MediaSource,
  data: WavData,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  // The header's frame count, scaled to 16 kHz and clamped to the longest audio taken, as
  // `decode_symphonia_into` reserves it.
  let cap = max_secs.unwrap_or(DEFAULT_SECS).saturating_mul(RATE);
  let (frames, exact) = match data {
    WavData::Bytes(len) => {
      let frames = usize::try_from(u64::from(len) / 2).unwrap_or(usize::MAX);
      (frames.min(cap), frames <= cap)
    }
    WavData::ToEof => (0, false),
  };
  if out(Step::Reserve { frames, exact }).is_break() {
    return Ok(());
  }

  let mut remaining = match data {
    WavData::Bytes(len) => Some(u64::from(len)),
    WavData::ToEof => None,
  };
  let mut buf = [0u8; 16 * 1024];
  let mut samples = Vec::new();
  let mut carry: Option<u8> = None;
  let mut total = 0usize;
  loop {
    let want = match remaining {
      Some(0) => break,
      Some(len) => buf.len().min(usize::try_from(len).unwrap_or(usize::MAX)),
      None => buf.len(),
    };
    let n = match source.read(&mut buf[..want]) {
      Ok(0) if remaining.is_none() => break,
      Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into()),
      Ok(n) => n,
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(e) => return Err(e.into()),
    };
    if let Some(len) = &mut remaining {
      *len -= n as u64;
    }
    samples.clear();
    append_pcm16(&mut samples, &mut carry, &buf[..n]);
    total = total.saturating_add(samples.len());
    if let Some(max) = max_secs.filter(|&max| total > max.saturating_mul(RATE)) {
      return Err(too_long(max));
    }
    if out(Step::Samples(&samples)).is_break() {
      return Ok(());
    }
  }
  Ok(())
}

/// Reads exactly `len` bytes from `source` into `seen`, returning None on EOF, error, or when
/// `seen` would exceed [`MAX_WAV_HEADER`].
fn read_into(source: &mut (impl Read + ?Sized), seen: &mut Vec<u8>, len: usize) -> Option<usize> {
  if len > MAX_WAV_HEADER.saturating_sub(seen.len()) {
    return None;
  }
  let start = seen.len();
  seen.resize(start + len, 0);
  let mut done = 0;
  while done < len {
    match source.read(&mut seen[start + done..]) {
      Ok(0) => {
        seen.truncate(start + done);
        return None;
      }
      Ok(n) => done += n,
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(_) => {
        seen.truncate(start + done);
        return None;
      }
    }
  }
  Some(start)
}

/// The header probe [`wav_data_with`] walks a RIFF/WAVE stream through: a seekable source, or a
/// buffered stream that records what it reads for replay.
trait WavProbe {
  /// Reads exactly `N` header bytes.
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]>;
  /// Skips a chunk body of `len` bytes.
  fn skip_chunk(&mut self, len: u32) -> Option<()>;
  /// Ends the data chunk of `len` bytes.
  fn finish_data(&mut self, len: u32) -> Option<WavData>;
}

/// A non-seekable stream, recording every header byte it reads in `seen` (up to
/// [`MAX_WAV_HEADER`]).
struct StreamProbe<'a> {
  source: &'a mut dyn MediaSource,
  seen: &'a mut Vec<u8>,
}

impl WavProbe for StreamProbe<'_> {
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]> {
    let start = read_into(&mut *self.source, &mut *self.seen, N)?;
    self.seen[start..start + N].try_into().ok()
  }

  fn skip_chunk(&mut self, len: u32) -> Option<()> {
    read_into(&mut *self.source, &mut *self.seen, usize::try_from(len).ok()?)?;
    Some(())
  }

  fn finish_data(&mut self, len: u32) -> Option<WavData> {
    Some(match len {
      u32::MAX => WavData::ToEof,
      len => WavData::Bytes(len),
    })
  }
}

impl WavProbe for &mut dyn MediaSource {
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]> {
    read_arr(&mut **self)
  }

  fn skip_chunk(&mut self, len: u32) -> Option<()> {
    let end = stream_len(&mut **self)?;
    skip(&mut **self, u64::from(len), end)
  }

  fn finish_data(&mut self, len: u32) -> Option<WavData> {
    if len == u32::MAX {
      return Some(WavData::ToEof);
    }
    let end = stream_len(&mut **self)?;
    let start = self.stream_position().ok()?;
    // A data chunk past the end is truncation: let Symphonia raise its own error.
    (start + u64::from(len) <= end).then_some(WavData::Bytes(len))
  }
}

/// Whether `fmt` is the one format chunk Symphonia decodes as 16-bit mono PCM at 16 kHz.
fn parse_pcm16_fmt(fmt: [u8; 16]) -> bool {
  let format = u16::from_le_bytes([fmt[0], fmt[1]]);
  let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
  let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
  let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
  let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
  format == 1 && channels == 1 && rate as usize == RATE && bits == 16 && block_align == 2
}

/// Walks a RIFF/WAVE header through `probe` to its data chunk, if the stream is plain 16 kHz mono
/// PCM16, else None after reading only its header.
fn wav_data_with(probe: &mut impl WavProbe) -> Option<WavData> {
  let head: [u8; 12] = probe.read_exact_n()?;
  if &head[..4] != b"RIFF" || &head[8..] != b"WAVE" {
    return None;
  }
  let riff_len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
  if riff_len < 4 {
    return None;
  }
  // The bytes after the form type that the RIFF chunk covers, or none when unknown.
  let limit = (riff_len < u32::MAX).then(|| u64::from(riff_len) - 4);
  let (mut consumed, mut pcm) = (0u64, false);
  loop {
    if limit.is_some_and(|limit| consumed >= limit) {
      return None;
    }
    if consumed & 1 == 1 {
      probe.read_exact_n::<1>()?; // RIFF pads odd chunks to an even length
      consumed += 1;
    }
    if limit.is_some_and(|limit| consumed + 8 > limit) {
      return None;
    }
    let tag: [u8; 4] = probe.read_exact_n()?;
    let len = u32::from_le_bytes(probe.read_exact_n()?);
    consumed += 8;
    if limit.is_some_and(|limit| limit - consumed < u64::from(len)) {
      return None; // Symphonia's own error for a chunk past its parent
    }
    consumed = consumed.saturating_add(u64::from(len));

    match &tag {
      b"fmt " => {
        // The one format Symphonia decodes as 16-bit mono PCM: a plain 16-byte fmt chunk.
        if len != 16 {
          return None;
        }
        pcm = parse_pcm16_fmt(probe.read_exact_n()?);
        if !pcm {
          return None;
        }
      }
      b"data" => {
        if !pcm {
          return None;
        }
        return probe.finish_data(len);
      }
      _ => probe.skip_chunk(len)?,
    }
  }
}

/// The data chunk of a plain 16 kHz mono PCM16 WAV, leaving `source` at its first byte, or None
/// for any other stream after reading only its header.
fn wav_data(mut source: &mut dyn MediaSource) -> Option<WavData> {
  wav_data_with(&mut source)
}

/// Non-seekable variant of [`wav_data`] for streaming sources: records probed header bytes in
/// `seen` (up to [`MAX_WAV_HEADER`]) so callers can replay them into Symphonia on `None`.
fn wav_data_stream(source: &mut dyn MediaSource, seen: &mut Vec<u8>) -> Option<WavData> {
  wav_data_with(&mut StreamProbe { source, seen })
}

/// Appends `bytes` as little-endian 16-bit samples, scaled like Symphonia's, keeping an odd last
/// byte for the next chunk.
fn append_pcm16(out: &mut Vec<f32>, carry: &mut Option<u8>, bytes: &[u8]) {
  let mut bytes = bytes;
  if let Some(lo) = carry.take() {
    let Some((hi, rest)) = bytes.split_first() else {
      *carry = Some(lo);
      return;
    };
    out.push(f32::from(i16::from_le_bytes([lo, *hi])) / 32768.0);
    bytes = rest;
  }
  let (pairs, rest) = bytes.as_chunks::<2>();
  out.extend(pairs.iter().map(|p| f32::from(i16::from_le_bytes(*p)) / 32768.0));
  *carry = rest.first().copied();
}

/// Reads exactly `N` bytes.
fn read_arr<const N: usize>(source: &mut (impl Read + ?Sized)) -> Option<[u8; N]> {
  let mut bytes = [0; N];
  source.read_exact(&mut bytes).ok()?;
  Some(bytes)
}

/// Skips `len` bytes of a chunk body, or None when they run past the stream's end.
fn skip(source: &mut dyn MediaSource, len: u64, end: u64) -> Option<()> {
  let pos = source.stream_position().ok()?;
  if pos.checked_add(len)? > end {
    return None;
  }
  source.seek(SeekFrom::Current(len as i64)).ok()?;
  Some(())
}

/// The stream's length in bytes.
fn stream_len(source: &mut dyn MediaSource) -> Option<u64> {
  let pos = source.stream_position().ok()?;
  let end = source.seek(SeekFrom::End(0)).ok()?;
  source.seek(SeekFrom::Start(pos)).ok()?;
  Some(end)
}

/// Decodes `source`, which need not be seekable, to 16 kHz mono samples of up to `max_secs`
/// seconds, handing each decoded chunk to `out`: a request's upload streams straight into it.
/// Returning `ControlFlow::Break(())` stops decoding early.
pub fn decode_stream(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: usize,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Result<()> {
  let seekable = source.is_seekable();
  decode_into(source, ext, Some(max_secs), &mut |step| match step {
    Step::Samples(samples) => out(samples),
    Step::Reserve { .. } => ControlFlow::Continue(()),
  })
  .map_err(|e| map_stream_error(e, seekable))
}

/// Maps Symphonia errors from a streaming decode: a non-seekable container (including an MP4
/// whose `moov` atom sits after `mdat`) gets a seek hint; other unsupported formats become
/// [`Unsupported`].
fn map_stream_error(e: anyhow::Error, seekable: bool) -> anyhow::Error {
  if !seekable {
    let missing_moov = matches!(
      e.downcast_ref::<Error>(),
      Some(Error::Unsupported(msg)) if msg.contains("missing moov")
    );
    let needs_seek = missing_moov
      || matches!(e.downcast_ref::<Error>(), Some(Error::SeekError(_)))
      || format!("{e:#}").to_ascii_lowercase().contains("seek");
    if needs_seek {
      return e.context(
        "the audio's container needs seeking to read it from a request: send wav, flac, ogg, mp3 \
         or a faststart mp4 (its index at the start), or convert it to one",
      );
    }
  }
  match e.downcast_ref() {
    Some(Error::Unsupported(_)) => Unsupported.into(),
    _ => e,
  }
}

/// The longest audio decoded when the caller names no limit, for a reserve hint.
const DEFAULT_SECS: usize = 3600;

/// Resamples one mono stream to 16 kHz as it arrives, keeping a chunk or two in memory.
struct Resample {
  inner: Fft<f32>,
  pending_in: Vec<f32>,
  pending_out: Vec<f32>,
  scratch: Vec<f32>,
  /// The startup delay still to drop from the output.
  delay: usize,
  emitted: usize,
  total_in: usize,
}

impl Resample {
  fn new(rate: usize) -> Result<Resample> {
    let inner = Fft::<f32>::new(rate, RATE, 1024, 1, FixedSync::Input)?;
    let delay = inner.output_delay();
    Ok(Resample {
      inner,
      pending_in: Vec::new(),
      pending_out: Vec::new(),
      scratch: Vec::new(),
      delay,
      emitted: 0,
      total_in: 0,
    })
  }

  /// The input frames resampled so far, for the length limit.
  fn input(&self) -> usize {
    self.total_in
  }

  /// Resamples `samples`, handing on all but the last chunk (the end may not need it).
  fn push(
    &mut self,
    samples: &[f32],
    out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
  ) -> Result<ControlFlow<()>> {
    self.pending_in.extend_from_slice(samples);
    self.total_in = self.total_in.saturating_add(samples.len());
    while self.pending_in.len() >= self.inner.input_frames_next() {
      if self.process(None, None, out)?.is_break() {
        return Ok(ControlFlow::Break(()));
      }
    }
    Ok(ControlFlow::Continue(()))
  }

  /// Resamples the end, then zeros until the expected output is complete.
  fn finish(&mut self, out: &mut impl FnMut(&[f32]) -> ControlFlow<()>) -> Result<ControlFlow<()>> {
    let expected = (self.inner.resample_ratio() * self.total_in as f64).ceil() as usize;
    if !self.pending_in.is_empty() {
      let left = self.pending_in.len();
      if self.process(Some(left), Some(expected), out)?.is_break() {
        return Ok(ControlFlow::Break(()));
      }
    } else if self.flush(Some(expected), out).is_break() {
      return Ok(ControlFlow::Break(()));
    }
    while self.emitted < expected {
      if self.process(Some(0), Some(expected), out)?.is_break() {
        return Ok(ControlFlow::Break(()));
      }
    }
    Ok(ControlFlow::Continue(()))
  }

  /// One resampler call: `partial` valid input frames (zeros past them), and with `target` the
  /// final length, emitted at once instead of held back.
  fn process(
    &mut self,
    partial: Option<usize>,
    target: Option<usize>,
    out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
  ) -> Result<ControlFlow<()>> {
    let frames = self.inner.input_frames_next();
    let len = partial.unwrap_or(frames).min(self.pending_in.len());
    let input = InterleavedSlice::new(&self.pending_in[..len], 1, len)?;
    let out_frames = self.inner.output_frames_next();
    self.scratch.resize(out_frames, 0.0);
    let mut adapter = InterleavedSlice::new_mut(&mut self.scratch, 1, out_frames)?;
    let indexing = Indexing {
      input_offset: 0,
      output_offset: 0,
      partial_len: partial,
      active_channels_mask: None,
    };
    let (_, n) = self.inner.process_into_buffer(&input, &mut adapter, Some(&indexing))?;
    self.pending_in.drain(..len);

    // Drop the resampler's startup delay, then hold back a chunk until the end sets the length.
    let drop = self.delay.min(n);
    self.delay -= drop;
    self.pending_out.extend_from_slice(&self.scratch[drop..n]);
    Ok(self.flush(target, out))
  }

  fn flush(
    &mut self,
    target: Option<usize>,
    out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
  ) -> ControlFlow<()> {
    let keep = if target.is_some() { 0 } else { self.inner.output_frames_next() };
    let room = target.map_or(usize::MAX, |target| target.saturating_sub(self.emitted));
    let n = self.pending_out.len().saturating_sub(keep).min(room);
    if n > 0 {
      let flow = out(&self.pending_out[..n]);
      self.emitted += n;
      self.pending_out.drain(..n);
      return flow;
    }
    ControlFlow::Continue(())
  }
}

/// Decodes interleaved multi-channel samples while preserving channel layout until selection.
fn decode_multi(
  source: Box<dyn MediaSource>,
  ext: Option<&str>,
  max_secs: Option<usize>,
) -> Result<DecodedMulti> {
  let mut hint = Hint::new();
  if let Some(ext) = ext {
    hint.with_extension(ext);
  }
  let source = MediaSourceStream::new(source, Default::default());
  let options = (FormatOptions::default(), MetadataOptions::default());
  let mut format = symphonia::default::get_probe().probe(&hint, source, options.0, options.1)?;
  let track = format.default_track(TrackType::Audio).context("no audio track")?;
  let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("not audio")?.clone();
  let (id, rate) = (track.id, bounded(&params)?);
  let codecs = symphonia::default::get_codecs();
  let mut decoder = codecs.make_audio_decoder(&params, &AudioDecoderOptions::default())?;
  let (mut interleaved, mut frame) = (Vec::new(), Vec::new());
  let mut layout: Option<Channels> = None;
  let mut frames = 0usize;
  while let Some(packet) = format.next_packet()? {
    if packet.track_id != id {
      continue;
    }
    let audio = match decoder.decode(&packet) {
      Ok(audio) => audio,
      Err(Error::DecodeError(_)) => continue,
      Err(e) => return Err(e.into()),
    };
    let packet_channels = audio.spec().channels().clone();
    let count = packet_channels.count();
    if count == 0 {
      continue;
    }
    match &mut layout {
      None => layout = Some(packet_channels),
      Some(existing) if existing.count() != count => {
        bail!("audio channel count changed mid-stream from {} to {count}", existing.count());
      }
      Some(existing) if *existing != packet_channels => {
        // Channel labels changed mid-stream; stop trusting positional labels.
        *existing = Channels::None;
      }
      Some(_) => {}
    }
    audio.copy_to_vec_interleaved(&mut frame);
    frames += frame.len() / count;
    interleaved.extend_from_slice(&frame);

    if let Some(max) = max_secs.filter(|&max| frames > max * rate.min(48_000)) {
      bail!("the audio is longer than {:.1} hours: send it in parts", max as f64 / 3600.0);
    }
  }
  Ok(DecodedMulti { interleaved, channels: layout.unwrap_or(Channels::None), sample_rate: rate })
}

/// Appends `frame` downmixed across `channels` to `pcm`, skipping 0-channel packets.
fn append_downmixed(pcm: &mut Vec<f32>, frame: &[f32], channels: usize) {
  match channels {
    0 => {}
    1 => pcm.extend_from_slice(frame),
    n => pcm.extend(frame.chunks(n).map(|f| f.iter().sum::<f32>() / n as f32)),
  }
}

/// Validates `channels` and returns the labeled `FRONT_CENTER` index without guessing by position.
fn locate_front_center(channels: &Channels) -> CenterLookup {
  match channels {
    Channels::Positioned(pos) => {
      if pos.is_empty() {
        return CenterLookup::UnknownLayout;
      }
      if !pos.contains(Position::FRONT_CENTER) {
        return CenterLookup::NoFrontCenter;
      }
      let idx = (pos.bits() & (Position::FRONT_CENTER.bits() - 1)).count_ones() as usize;
      CenterLookup::Index(idx)
    }
    Channels::Custom(labels) => {
      if labels.is_empty() {
        return CenterLookup::UnknownLayout;
      }
      let mut all_positioned = true;
      let mut center_idx = None;
      for (i, label) in labels.iter().enumerate() {
        match label {
          ChannelLabel::Positioned(pos) if pos.bits().count_ones() != 1 => {
            return CenterLookup::UnknownLayout;
          }
          ChannelLabel::Positioned(pos) if *pos == Position::FRONT_CENTER => {
            if center_idx.is_some() {
              return CenterLookup::UnknownLayout;
            }
            center_idx = Some(i);
          }
          ChannelLabel::Positioned(_) => {}
          _ => all_positioned = false,
        }
      }
      match center_idx {
        Some(idx) => CenterLookup::Index(idx),
        None if all_positioned => CenterLookup::NoFrontCenter,
        None => CenterLookup::UnknownLayout,
      }
    }
    Channels::Discrete(_) | Channels::Ambisonic(_) | Channels::None => CenterLookup::UnknownLayout,
    _ => CenterLookup::UnknownLayout,
  }
}

fn layout_summary(channels: &Channels) -> String {
  match channels {
    Channels::Positioned(pos) => pos.to_string(),
    Channels::Discrete(n) => format!("discrete({n})"),
    Channels::Ambisonic(order) => format!("ambisonic({order})"),
    Channels::Custom(_) => channels.to_string(),
    Channels::None => "none".into(),
    _ => "unknown".into(),
  }
}

fn sanitize(sample: f32) -> f32 {
  if sample.is_finite() { sample.clamp(-1.0, 1.0) } else { 0.0 }
}

fn mix_interleaved(interleaved: &[f32], channels: usize) -> Vec<f32> {
  if channels == 0 {
    return Vec::new();
  }
  if channels == 1 {
    return interleaved.to_vec();
  }
  interleaved
    .chunks_exact(channels)
    .map(|f| (f.iter().copied().map(sanitize).sum::<f32>() / channels as f32).clamp(-1.0, 1.0))
    .collect()
}

fn extract_channel(interleaved: &[f32], channels: usize, idx: usize) -> Vec<f32> {
  interleaved.chunks_exact(channels).map(|f| f.get(idx).copied().map_or(0.0, sanitize)).collect()
}

fn rms(samples: &[f32]) -> f32 {
  if samples.is_empty() {
    return 0.0;
  }
  let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
  (energy / samples.len() as f64).sqrt() as f32
}

/// Selects a mono track from `interleaved` samples according to `mode` and the labeled `channels`.
/// Single-channel input passes through bit-for-bit untouched.
#[allow(dead_code)]
pub fn select_channels(
  interleaved: &[f32],
  channels: &Channels,
  sample_rate: usize,
  mode: ChannelMode,
) -> Result<SelectedAudio> {
  let mix_track = if mode == ChannelMode::AutoCenter { MixTrack::Keep } else { MixTrack::Drop };
  select_with_mix(interleaved, channels, sample_rate, mode, mix_track)
}

/// [`select_channels`], keeping `mix_pcm` only when `mix_track == MixTrack::Keep`: callers that
/// use `pcm` alone don't pay for a second copy of the track.
fn select_with_mix(
  interleaved: &[f32],
  channels: &Channels,
  sample_rate: usize,
  mode: ChannelMode,
  mix_track: MixTrack,
) -> Result<SelectedAudio> {
  let keep_mix = mix_track == MixTrack::Keep;
  if sample_rate == 0 {
    bail!("sample rate must be positive");
  }
  let channel_count = channels.count();
  let layout = layout_summary(channels);
  if channel_count == 0 || interleaved.is_empty() {
    return Ok(SelectedAudio {
      pcm: Vec::new(),
      mix_pcm: keep_mix.then(Vec::new),
      selection: ChannelSelection {
        mode,
        selected_source: if channel_count == 1 {
          SelectedSource::MonoPassthrough
        } else {
          SelectedSource::Mix
        },
        fallback_reason: (channel_count == 0 && mode != ChannelMode::Mix)
          .then_some(FallbackReason::UnknownLayout),
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: channel_count == 0 && mode != ChannelMode::Mix,
      },
    });
  }
  if !interleaved.len().is_multiple_of(channel_count) {
    bail!("interleaved buffer length {} is not divisible by {channel_count}", interleaved.len());
  }

  if channel_count == 1 {
    return Ok(SelectedAudio {
      pcm: interleaved.to_vec(),
      mix_pcm: keep_mix.then(|| interleaved.to_vec()),
      selection: ChannelSelection {
        mode,
        selected_source: SelectedSource::MonoPassthrough,
        fallback_reason: None,
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: false,
      },
    });
  }

  let mix = mix_interleaved(interleaved, channel_count);
  if mode == ChannelMode::Mix {
    return Ok(SelectedAudio {
      pcm: mix,
      mix_pcm: None,
      selection: ChannelSelection {
        mode,
        selected_source: SelectedSource::Mix,
        fallback_reason: None,
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: false,
      },
    });
  }

  let center_idx = match locate_front_center(channels) {
    CenterLookup::Index(idx) if idx < channel_count => idx,
    CenterLookup::NoFrontCenter => {
      let mix_pcm = keep_mix.then(|| mix.clone());
      return Ok(SelectedAudio {
        pcm: mix,
        mix_pcm,
        selection: ChannelSelection {
          mode,
          selected_source: SelectedSource::Mix,
          fallback_reason: Some(FallbackReason::NoFrontCenter),
          layout,
          channel_count,
          sample_rate,
          fallback_windows: 0,
          fallback_spans: 0,
          whole_track_fallback: true,
        },
      });
    }
    _ => {
      let mix_pcm = keep_mix.then(|| mix.clone());
      return Ok(SelectedAudio {
        pcm: mix,
        mix_pcm,
        selection: ChannelSelection {
          mode,
          selected_source: SelectedSource::Mix,
          fallback_reason: Some(FallbackReason::UnknownLayout),
          layout,
          channel_count,
          sample_rate,
          fallback_windows: 0,
          fallback_spans: 0,
          whole_track_fallback: true,
        },
      });
    }
  };

  let center = extract_channel(interleaved, channel_count, center_idx);
  if mode == ChannelMode::AutoCenter {
    return auto_center(&center, &mix, channels, sample_rate, mix_track);
  }

  if rms(&center) < SILENCE_FLOOR && rms(&mix) >= SILENCE_FLOOR {
    return Ok(SelectedAudio {
      pcm: mix,
      mix_pcm: None,
      selection: ChannelSelection {
        mode,
        selected_source: SelectedSource::Mix,
        fallback_reason: Some(FallbackReason::SilentCenter),
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: true,
      },
    });
  }

  Ok(SelectedAudio {
    pcm: center,
    mix_pcm: None,
    selection: ChannelSelection {
      mode,
      selected_source: SelectedSource::FrontCenter,
      fallback_reason: None,
      layout,
      channel_count,
      sample_rate,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: false,
    },
  })
}

/// Cascaded 2-pole high-pass (300 Hz) and 2-pole low-pass (3400 Hz) speech-band filter.
struct SpeechBand {
  alpha_hp: f32,
  alpha_lp: f32,
  hp1_x: f32,
  hp1_y: f32,
  hp2_x: f32,
  hp2_y: f32,
  lp1_y: f32,
  lp2_y: f32,
}

impl SpeechBand {
  fn new(sample_rate: usize) -> Self {
    let dt = 1.0 / sample_rate as f32;
    let rc_hp = 1.0 / (TAU * 300.0);
    let rc_lp = 1.0 / (TAU * 3400.0);
    Self {
      alpha_hp: rc_hp / (rc_hp + dt),
      alpha_lp: dt / (rc_lp + dt),
      hp1_x: 0.0,
      hp1_y: 0.0,
      hp2_x: 0.0,
      hp2_y: 0.0,
      lp1_y: 0.0,
      lp2_y: 0.0,
    }
  }

  fn step(&mut self, x: f32) -> f32 {
    let y1 = self.alpha_hp * (self.hp1_y + x - self.hp1_x);
    self.hp1_x = x;
    self.hp1_y = y1;
    let y2 = self.alpha_hp * (self.hp2_y + y1 - self.hp2_x);
    self.hp2_x = y1;
    self.hp2_y = y2;
    self.lp1_y += self.alpha_lp * (y2 - self.lp1_y);
    self.lp2_y += self.alpha_lp * (self.lp1_y - self.lp2_y);
    self.lp2_y
  }
}

struct WindowStats {
  range: Range<usize>,
  center_sb: f32,
  mix_sb: f32,
  mix_ratio: f32,
  residual_sb: f32,
  residual_ratio: f32,
}

/// Compares labeled `FRONT_CENTER` against `Mix` across level-matched 100 ms speech-band windows
/// with hysteresis, falling back to `Mix` for the whole track or flagged spans while preserving
/// exact sample timing and deduplicating contiguous span boundaries.
#[allow(dead_code)]
pub fn select_auto_center(
  center: &[f32],
  mix: &[f32],
  channels: &Channels,
  sample_rate: usize,
) -> Result<SelectedAudio> {
  auto_center(center, mix, channels, sample_rate, MixTrack::Keep)
}

fn auto_center(
  center: &[f32],
  mix: &[f32],
  channels: &Channels,
  sample_rate: usize,
  mix_track: MixTrack,
) -> Result<SelectedAudio> {
  let keep_mix = mix_track == MixTrack::Keep;
  if sample_rate == 0 {
    bail!("sample rate must be positive");
  }
  if center.len() != mix.len() {
    bail!("center length {} does not match mix length {}", center.len(), mix.len());
  }

  let channel_count = channels.count();
  let layout = layout_summary(channels);
  let fallback = |reason: FallbackReason| SelectedAudio {
    pcm: mix.iter().copied().map(sanitize).collect(),
    mix_pcm: keep_mix.then(|| mix.iter().copied().map(sanitize).collect()),
    selection: ChannelSelection {
      mode: ChannelMode::AutoCenter,
      selected_source: SelectedSource::Mix,
      fallback_reason: Some(reason),
      layout: layout.clone(),
      channel_count,
      sample_rate,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: true,
    },
  };

  if channel_count == 1 {
    return Ok(SelectedAudio {
      pcm: center.to_vec(),
      mix_pcm: keep_mix.then(|| mix.to_vec()),
      selection: ChannelSelection {
        mode: ChannelMode::AutoCenter,
        selected_source: SelectedSource::MonoPassthrough,
        fallback_reason: None,
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: false,
      },
    });
  }
  match locate_front_center(channels) {
    CenterLookup::Index(idx) if idx < channel_count => {}
    CenterLookup::NoFrontCenter => return Ok(fallback(FallbackReason::NoFrontCenter)),
    _ => return Ok(fallback(FallbackReason::UnknownLayout)),
  }
  if center.is_empty() {
    return Ok(SelectedAudio {
      pcm: Vec::new(),
      mix_pcm: keep_mix.then(Vec::new),
      selection: ChannelSelection {
        mode: ChannelMode::AutoCenter,
        selected_source: SelectedSource::FrontCenter,
        fallback_reason: None,
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: false,
      },
    });
  }

  let win = (sample_rate / 10).max(1);
  let scale = channel_count as f32;
  let mut cen_bp = SpeechBand::new(sample_rate);
  let mut mix_bp = SpeechBand::new(sample_rate);
  let mut res_bp = SpeechBand::new(sample_rate);
  let mut windows = Vec::with_capacity(center.len().div_ceil(win));
  let mut center_full_e = 0.0f64;

  for start in (0..center.len()).step_by(win) {
    let end = (start + win).min(center.len());
    let len = (end - start) as f64;
    let (mut c_sb, mut m_sb, mut m_full, mut r_sb, mut r_full) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for i in start..end {
      let c = sanitize(center[i]);
      let m = sanitize(mix[i]);
      let r = m * scale - c;
      let cs = cen_bp.step(c) as f64;
      let ms = mix_bp.step(m) as f64;
      let rs = res_bp.step(r) as f64;
      center_full_e += (c as f64) * (c as f64);
      c_sb += cs * cs;
      m_sb += ms * ms;
      m_full += (m as f64) * (m as f64);
      r_sb += rs * rs;
      r_full += (r as f64) * (r as f64);
    }
    let m_full_rms = (m_full / len).sqrt() as f32;
    let m_sb_rms = (m_sb / len).sqrt() as f32;
    let r_full_rms = (r_full / len).sqrt() as f32;
    let r_sb_rms = (r_sb / len).sqrt() as f32;
    windows.push(WindowStats {
      range: start..end,
      center_sb: (c_sb / len).sqrt() as f32,
      mix_sb: m_sb_rms,
      mix_ratio: if m_full_rms > SILENCE_FLOOR { m_sb_rms / m_full_rms } else { 0.0 },
      residual_sb: r_sb_rms,
      residual_ratio: if r_full_rms > SILENCE_FLOOR { r_sb_rms / r_full_rms } else { 0.0 },
    });
  }

  let center_full_rms = (center_full_e / center.len() as f64).sqrt() as f32;
  let mix_has_speech = windows
    .iter()
    .any(|w| w.mix_sb * scale > ENTER_SPEECH_FLOOR && w.mix_ratio >= ENTER_SPEECH_RATIO);
  if center_full_rms < SILENCE_FLOOR {
    if mix_has_speech {
      return Ok(SelectedAudio {
        pcm: mix.iter().copied().map(sanitize).collect(),
        mix_pcm: keep_mix.then(|| mix.iter().copied().map(sanitize).collect()),
        selection: ChannelSelection {
          mode: ChannelMode::AutoCenter,
          selected_source: SelectedSource::Mix,
          fallback_reason: Some(FallbackReason::SilentCenter),
          layout,
          channel_count,
          sample_rate,
          fallback_windows: windows.len(),
          fallback_spans: 1,
          whole_track_fallback: true,
        },
      });
    }
    return Ok(SelectedAudio {
      pcm: center.iter().copied().map(sanitize).collect(),
      mix_pcm: keep_mix.then(|| mix.iter().copied().map(sanitize).collect()),
      selection: ChannelSelection {
        mode: ChannelMode::AutoCenter,
        selected_source: SelectedSource::FrontCenter,
        fallback_reason: None,
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: false,
      },
    });
  }

  // Hysteresis scan across 100 ms windows.
  let mut flagged = vec![false; windows.len()];
  let mut in_fallback = false;
  let mut quiet_streak = 0usize;
  for (i, w) in windows.iter().enumerate() {
    let enter = w.residual_sb > ENTER_SPEECH_FLOOR
      && w.residual_ratio >= ENTER_SPEECH_RATIO
      && (w.center_sb < CENTER_QUIET_FLOOR || w.residual_sb >= ENTER_REL_RATIO * w.center_sb);
    let stay = w.residual_sb > EXIT_SPEECH_FLOOR
      && w.residual_ratio >= EXIT_SPEECH_RATIO
      && (w.center_sb < CENTER_QUIET_FLOOR || w.residual_sb >= EXIT_REL_RATIO * w.center_sb);
    if !in_fallback {
      if enter {
        flagged[i] = true;
        in_fallback = true;
        quiet_streak = 0;
      }
    } else if stay {
      flagged[i] = true;
      quiet_streak = 0;
    } else if quiet_streak < HANGOVER_WINDOWS {
      flagged[i] = true;
      quiet_streak += 1;
    } else {
      in_fallback = false;
    }
  }

  // Merge contiguous flagged windows into deduplicated sample spans.
  let mut spans: Vec<Range<usize>> = Vec::new();
  let mut fallback_windows = 0usize;
  for (w, &is_flagged) in windows.iter().zip(&flagged) {
    if !is_flagged {
      continue;
    }
    fallback_windows += 1;
    match spans.last_mut() {
      Some(last) if last.end >= w.range.start => last.end = w.range.end,
      _ => spans.push(w.range.clone()),
    }
  }

  if spans.is_empty() {
    return Ok(SelectedAudio {
      pcm: center.iter().copied().map(sanitize).collect(),
      mix_pcm: keep_mix.then(|| mix.iter().copied().map(sanitize).collect()),
      selection: ChannelSelection {
        mode: ChannelMode::AutoCenter,
        selected_source: SelectedSource::FrontCenter,
        fallback_reason: None,
        layout,
        channel_count,
        sample_rate,
        fallback_windows: 0,
        fallback_spans: 0,
        whole_track_fallback: false,
      },
    });
  }

  let active_windows = windows
    .iter()
    .filter(|w| w.center_sb > EXIT_SPEECH_FLOOR || w.residual_sb > EXIT_SPEECH_FLOOR)
    .count()
    .max(1);
  if fallback_windows as f32 / active_windows as f32 >= WHOLE_FALLBACK_FRACTION {
    return Ok(SelectedAudio {
      pcm: mix.iter().copied().map(sanitize).collect(),
      mix_pcm: keep_mix.then(|| mix.iter().copied().map(sanitize).collect()),
      selection: ChannelSelection {
        mode: ChannelMode::AutoCenter,
        selected_source: SelectedSource::Mix,
        fallback_reason: Some(FallbackReason::OffAxisDialogue),
        layout,
        channel_count,
        sample_rate,
        fallback_windows,
        fallback_spans: spans.len(),
        whole_track_fallback: true,
      },
    });
  }

  // Estimate level-matching gain from center-dominant windows so spliced mix spans match center.
  let (mut cen_sum, mut mix_sum) = (0.0f64, 0.0f64);
  for (w, &is_flagged) in windows.iter().zip(&flagged) {
    if !is_flagged && w.center_sb > ENTER_SPEECH_FLOOR && w.mix_sb > SILENCE_FLOOR {
      cen_sum += w.center_sb as f64;
      mix_sum += w.mix_sb as f64;
    }
  }
  let gain = if mix_sum > 0.0 { ((cen_sum / mix_sum) as f32).clamp(1.0, scale) } else { 1.0 };

  let mut pcm: Vec<f32> = center.iter().copied().map(sanitize).collect();
  for span in &spans {
    for i in span.clone() {
      pcm[i] = (sanitize(mix[i]) * gain).clamp(-1.0, 1.0);
    }
  }

  let max_span_ms =
    spans.iter().map(|r| r.len().saturating_mul(1000) / sample_rate).max().unwrap_or(0);
  let reason = if max_span_ms <= SHORT_REPLY_MAX_MS {
    FallbackReason::ShortReplyMissing
  } else {
    FallbackReason::OffAxisDialogue
  };

  Ok(SelectedAudio {
    pcm,
    mix_pcm: keep_mix.then(|| mix.iter().copied().map(sanitize).collect()),
    selection: ChannelSelection {
      mode: ChannelMode::AutoCenter,
      selected_source: SelectedSource::HybridCenterMix,
      fallback_reason: Some(reason),
      layout,
      channel_count,
      sample_rate,
      fallback_windows,
      fallback_spans: spans.len(),
      whole_track_fallback: false,
    },
  })
}

/// The sample rate of a track with `params`, checked against headers that would make the
/// resampler or the decoder allocate gigabytes: a rate of GHz, or packets of billions of samples.
fn bounded(params: &AudioCodecParameters) -> Result<usize> {
  let rate = params.sample_rate.context("unknown sample rate")? as usize;
  if !(1000..=384_000).contains(&rate) {
    bail!("a sample rate of {rate} Hz: wavo takes 1 to 384 kHz");
  }

  // FLAC's largest, 65535 frames of 8 channels, is half of it.
  const MAX_PACKET: u64 = 1 << 20;
  let channels = params.channels.as_ref().map_or(1, |c| c.count()) as u64;
  let samples = params.max_frames_per_packet.unwrap_or(0).saturating_mul(channels);
  if samples > MAX_PACKET {
    bail!("packets of {samples} samples: wavo takes up to {MAX_PACKET}");
  }

  Ok(rate)
}

#[cfg(test)]
mod tests {
  use std::f32::consts::TAU;

  use super::*;

  /// Writes `samples` as a WAV in the temp dir, decodes it with `read` and deletes it.
  fn decode_wav<S: hound::Sample + Copy>(
    name: &str,
    spec: hound::WavSpec,
    samples: &[S],
  ) -> Vec<f32> {
    let path = std::env::temp_dir().join(format!("wavo-{}-{name}.wav", std::process::id()));
    let mut wav = hound::WavWriter::create(&path, spec).unwrap();
    samples.iter().for_each(|&s| wav.write_sample(s).unwrap());
    wav.finalize().unwrap();
    let pcm = read(path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    pcm
  }

  fn spec(channels: u16, sample_rate: u32, format: hound::SampleFormat) -> hound::WavSpec {
    let bits_per_sample = if format == hound::SampleFormat::Int { 16 } else { 32 };
    hound::WavSpec { channels, sample_rate, bits_per_sample, sample_format: format }
  }

  /// The fixtures' samples: a 16 kHz mono PCM16 WAV read with hound as `s as f32 / 32768.0`.
  #[test]
  fn pcm16_16k_mono_is_bit_exact() {
    let mut x = 1u32;
    let mut samples = vec![i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
    samples.extend((0..48000).map(|_| {
      x = x.wrapping_mul(1664525).wrapping_add(1013904223);
      (x >> 16) as i16
    }));
    let pcm = decode_wav("pcm16", spec(1, 16000, hound::SampleFormat::Int), &samples);
    let expected: Vec<u32> = samples.iter().map(|&s| (s as f32 / 32768.0).to_bits()).collect();
    assert!(pcm.iter().map(|s| s.to_bits()).eq(expected), "samples differ from hound's");
  }

  #[test]
  fn bytes_decode_as_files_do() {
    let mut wav = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut wav, spec(1, 16000, hound::SampleFormat::Int)).unwrap();
    [0i16, 1000, -1000].iter().for_each(|&s| w.write_sample(s).unwrap());
    w.finalize().unwrap();
    let pcm = decode_bytes(wav.into_inner(), None, 1).unwrap();
    assert_eq!(pcm, [0.0, 1000.0 / 32768.0, -1000.0 / 32768.0]);
    // WebM's magic, then nothing a decoder knows
    let e = decode_bytes(b"\x1a\x45\xdf\xa3 then junk".repeat(100), Some("webm"), 1).unwrap_err();
    assert!(e.is::<Unsupported>(), "{e:#}");
    let mut wav = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut wav, spec(2, 8000, hound::SampleFormat::Int)).unwrap();
    (0..2 * 8001).for_each(|_| w.write_sample(0i16).unwrap());
    w.finalize().unwrap();
    let e = decode_bytes(wav.into_inner(), None, 1).unwrap_err().to_string();
    assert_eq!(e, "the audio is longer than 0.0 hours: send it in parts", "1 s and a sample");
    let mut wav = Cursor::new(Vec::new());
    let mut w =
      hound::WavWriter::new(&mut wav, spec(1, 2_000_000, hound::SampleFormat::Int)).unwrap();
    w.write_sample(0i16).unwrap();
    w.finalize().unwrap();
    let e = decode_bytes(wav.into_inner(), None, 1).unwrap_err().to_string();
    assert_eq!(e, "a sample rate of 2000000 Hz: wavo takes 1 to 384 kHz");
  }

  #[test]
  fn headers_that_would_take_gigabytes() {
    use symphonia::core::audio::Channels;
    let mut params = AudioCodecParameters::new();
    params.with_sample_rate(16000).with_channels(Channels::Discrete(8));
    assert_eq!(bounded(&params).unwrap(), 16000, "no packet size");
    assert_eq!(bounded(params.clone().with_max_frames_per_packet(65535)).unwrap(), 16000, "FLAC");
    let e = bounded(params.with_max_frames_per_packet(1 << 18)).unwrap_err().to_string();
    assert_eq!(e, "packets of 2097152 samples: wavo takes up to 1048576", "8 channels count");
    let e = bounded(params.with_max_frames_per_packet(u64::MAX)).unwrap_err().to_string();
    assert_eq!(e, format!("packets of {} samples: wavo takes up to 1048576", u64::MAX));
  }

  #[test]
  fn skips_zero_channel_packets_and_empty_pcm() {
    let mut out = Vec::new();
    append_downmixed(&mut out, &[0.5, -0.5], 0);
    assert!(out.is_empty());

    // Empty PCM at a non-16 kHz rate must return immediately without entering rubato.
    let mut wav = Cursor::new(Vec::new());
    let w = hound::WavWriter::new(&mut wav, spec(1, 44100, hound::SampleFormat::Int)).unwrap();
    w.finalize().unwrap();
    assert!(decode_bytes(wav.into_inner(), Some("wav"), 1).unwrap().is_empty());
  }

  #[test]
  fn stereo_44k_is_averaged_and_resampled() {
    let tone = |t: f32| (TAU * 440.0 * t).sin();
    let samples: Vec<f32> =
      (0..44100).map(|i| tone(i as f32 / 44100.0)).flat_map(|s| [s, 0.5 * s]).collect();
    let pcm = decode_wav("stereo", spec(2, 44100, hound::SampleFormat::Float), &samples);
    assert!(pcm.len().abs_diff(16000) <= 1, "{} samples", pcm.len());
    // The resampler leaves a delay of a fraction of a sample (~11 µs here).
    for (i, s) in pcm.iter().enumerate().take(15000).skip(1000) {
      let expected = 0.75 * tone(i as f32 / 16000.0);
      assert!((s - expected).abs() < 0.03, "sample {i}: {s} vs {expected}");
    }
    let peak = pcm[1000..15000].iter().fold(0f32, |m, s| m.max(s.abs()));
    assert!((peak - 0.75).abs() < 0.005, "peak {peak}");
  }

  /// Interleaves per-channel impulse tracks into a flat interleaved buffer.
  fn interleave_tracks(tracks: &[Vec<f32>]) -> Vec<f32> {
    let frames = tracks[0].len();
    let mut out = Vec::with_capacity(frames * tracks.len());
    for i in 0..frames {
      for track in tracks {
        out.push(track[i]);
      }
    }
    out
  }

  fn sine(len: usize, sample_rate: usize, freq: f32, amp: f32) -> Vec<f32> {
    (0..len).map(|i| amp * (TAU * freq * i as f32 / sample_rate as f32).sin()).collect()
  }

  #[test]
  fn labeled_center_selection_across_layouts() {
    use symphonia::core::audio::layouts;

    // 5.1(side), 5.1(back), 7.1 with unique impulse amplitudes per channel: FC is index 2 in each.
    for layout in
      [layouts::CHANNEL_LAYOUT_5P1_SIDE, layouts::CHANNEL_LAYOUT_5P1, layouts::CHANNEL_LAYOUT_7P1]
    {
      let n = layout.count();
      let tracks: Vec<Vec<f32>> = (0..n)
        .map(|c| {
          let mut t = vec![0.0f32; 8];
          t[c] = (c + 1) as f32 / 10.0;
          t
        })
        .collect();
      let interleaved = interleave_tracks(&tracks);
      let sel = select_channels(&interleaved, &layout, 16_000, ChannelMode::Center).unwrap();
      assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter, "{layout}");
      assert_eq!(sel.selection.fallback_reason, None);
      assert_eq!(sel.selection.channel_count, n);
      assert_eq!(sel.selection.sample_rate, 16_000);
      assert_eq!(sel.pcm, tracks[2], "must pick labeled FC track for {layout}");
    }

    // Custom order with FC at index 5 (never infer index 2).
    let custom = Channels::Custom(
      vec![
        ChannelLabel::Positioned(Position::FRONT_LEFT),
        ChannelLabel::Positioned(Position::FRONT_RIGHT),
        ChannelLabel::Positioned(Position::LFE1),
        ChannelLabel::Positioned(Position::SIDE_LEFT),
        ChannelLabel::Positioned(Position::SIDE_RIGHT),
        ChannelLabel::Positioned(Position::FRONT_CENTER),
      ]
      .into_boxed_slice(),
    );
    let tracks: Vec<Vec<f32>> = (0..6)
      .map(|c| {
        let mut t = vec![0.0f32; 8];
        t[c] = (c + 1) as f32 / 10.0;
        t
      })
      .collect();
    let sel =
      select_channels(&interleave_tracks(&tracks), &custom, 16_000, ChannelMode::Center).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.pcm, tracks[5], "must follow FRONT_CENTER label, not index 2");

    // Stereo has no FRONT_CENTER -> Mix fallback.
    let stereo = interleave_tracks(&[vec![0.4, 0.4], vec![0.2, 0.2]]);
    let sel =
      select_channels(&stereo, &layouts::CHANNEL_LAYOUT_STEREO, 16_000, ChannelMode::Center)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::NoFrontCenter));
    assert!(sel.selection.whole_track_fallback);
    assert!((sel.pcm[0] - 0.3).abs() < 1e-6);

    // Discrete / unknown order -> never guess FC.
    let discrete = interleave_tracks(&[
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.9; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
    ]);
    let sel =
      select_channels(&discrete, &Channels::Discrete(6), 16_000, ChannelMode::Center).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));

    // Silent center with active mix -> SilentCenter fallback.
    let silent_fc = interleave_tracks(&[
      vec![0.6; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
    ]);
    let sel =
      select_channels(&silent_fc, &layouts::CHANNEL_LAYOUT_5P1_SIDE, 16_000, ChannelMode::Center)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::SilentCenter));

    // Exact mono passthrough (bit-exact, including caller-prepared helper).
    let raw_mono = vec![-1.0f32, -0.0, 0.12345679, 0.9999695];
    let expected_bits: Vec<u32> = raw_mono.iter().map(|s| s.to_bits()).collect();
    let sel =
      select_channels(&raw_mono, &layouts::CHANNEL_LAYOUT_MONO, 16_000, ChannelMode::Center)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::MonoPassthrough);
    assert!(sel.pcm.iter().map(|s| s.to_bits()).eq(expected_bits.iter().copied()));
    let prepared = passthrough_mono_16k(raw_mono);
    assert_eq!(prepared.selection.selected_source, SelectedSource::MonoPassthrough);
    assert!(prepared.pcm.iter().map(|s| s.to_bits()).eq(expected_bits));

    // Duplicate FRONT_CENTER labels are ambiguous -> UnknownLayout fallback.
    let dup = Channels::Custom(
      vec![
        ChannelLabel::Positioned(Position::FRONT_CENTER),
        ChannelLabel::Positioned(Position::FRONT_CENTER),
      ]
      .into_boxed_slice(),
    );
    let sel = select_channels(&[0.5, 0.1, 0.5, 0.1], &dup, 16_000, ChannelMode::Center).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));

    // Clipping / non-finite samples are sanitized on multi-channel paths.
    let hot = interleave_tracks(&[vec![2.5, f32::NAN], vec![2.5, -2.5]]);
    let sel =
      select_channels(&hot, &layouts::CHANNEL_LAYOUT_STEREO, 16_000, ChannelMode::Mix).unwrap();
    assert_eq!(sel.pcm, [1.0, -0.5]);
  }

  #[test]
  fn auto_center_selection_and_fallbacks() {
    use symphonia::core::audio::layouts;

    let sr = 16_000usize;
    let layout = layouts::CHANNEL_LAYOUT_5P1_SIDE;
    let len = sr * 3; // 3 s

    // 1. Center-dominant dialogue stays on FrontCenter.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[2] = sine(len, sr, 1000.0, 0.5);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.selection.fallback_reason, None);
    assert_eq!(sel.selection.fallback_windows, 0);
    assert_eq!(sel.selection.fallback_spans, 0);
    assert!(!sel.selection.whole_track_fallback);
    assert!(sel.mix_pcm.is_some());

    // 2. Silent center with speech-band off-axis signal falls back to whole-track Mix.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[0] = sine(len, sr, 1000.0, 0.5);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::SilentCenter));
    assert!(sel.selection.whole_track_fallback);
    assert_eq!(sel.pcm.len(), len);

    // 3. Off-axis dialogue (1.0 s in FL between center segments) recovers into HybridCenterMix.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    let fc_tone = sine(len, sr, 1000.0, 0.5);
    let fl_tone = sine(len, sr, 1200.0, 0.5);
    tracks[2][..sr].copy_from_slice(&fc_tone[..sr]);
    tracks[0][sr..2 * sr].copy_from_slice(&fl_tone[sr..2 * sr]);
    tracks[2][2 * sr..].copy_from_slice(&fc_tone[2 * sr..]);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::HybridCenterMix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::OffAxisDialogue));
    assert_eq!(sel.selection.fallback_spans, 1);
    assert_eq!(sel.pcm.len(), len);
    assert!(rms(&sel.pcm[sr..2 * sr]) > 0.25, "off-axis span must be recovered at matched level");

    // 4. Short reply (300 ms in FR) recovers with ShortReplyMissing.
    let short_len = sr * 4;
    let mut tracks = vec![vec![0.0f32; short_len]; 6];
    let fc_tone = sine(short_len, sr, 1000.0, 0.5);
    let fr_reply = sine(short_len, sr, 1100.0, 0.5);
    let (rs, re) = (sr * 2, sr * 2 + sr * 3 / 10);
    tracks[2][..rs].copy_from_slice(&fc_tone[..rs]);
    tracks[1][rs..re].copy_from_slice(&fr_reply[rs..re]);
    tracks[2][re..].copy_from_slice(&fc_tone[re..]);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::HybridCenterMix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::ShortReplyMissing));
    assert_eq!(sel.selection.fallback_spans, 1);
    assert_eq!(sel.pcm.len(), short_len);
    assert!(rms(&sel.pcm[rs..re]) > 0.25, "short reply must be recovered");

    // 5. Stereo-only falls back cleanly with NoFrontCenter.
    let stereo = interleave_tracks(&[sine(sr, sr, 1000.0, 0.4), sine(sr, sr, 1000.0, 0.4)]);
    let sel =
      select_channels(&stereo, &layouts::CHANNEL_LAYOUT_STEREO, sr, ChannelMode::AutoCenter)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::NoFrontCenter));
    assert!(sel.selection.whole_track_fallback);

    // 6. Effects-only / LFE rumble does not falsely trigger off-axis fallback.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[2] = sine(len, sr, 1000.0, 0.4);
    tracks[3] = sine(len, sr, 60.0, 0.8);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.selection.fallback_windows, 0);
    assert_eq!(sel.selection.fallback_reason, None);

    // Effects-only with silent center (low rumble + high shimmer) stays clean without panic.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[0] = sine(len, sr, 60.0, 0.6);
    tracks[1] = sine(len, sr, 7500.0, 0.4);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.selection.fallback_windows, 0);

    // Corrupt/discrete layout in AutoCenter falls back cleanly with UnknownLayout.
    let sel = select_channels(
      &interleave_tracks(&tracks),
      &Channels::Discrete(6),
      sr,
      ChannelMode::AutoCenter,
    )
    .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));
  }

  #[test]
  fn channel_fallback_note_reports_retries() {
    let selection = |mode, reason, windows, spans, whole| ChannelSelection {
      mode,
      selected_source: SelectedSource::HybridCenterMix,
      fallback_reason: reason,
      layout: "[FL,FR,FC]".into(),
      channel_count: 3,
      sample_rate: 16_000,
      fallback_windows: windows,
      fallback_spans: spans,
      whole_track_fallback: whole,
    };
    assert_eq!(
      selection(ChannelMode::AutoCenter, Some(FallbackReason::OffAxisDialogue), 30, 2, false)
        .fallback_note()
        .unwrap(),
      "auto-center fallback (off-axis dialogue): 30 window(s) in 2 span(s), whole track: false"
    );
    assert_eq!(selection(ChannelMode::AutoCenter, None, 0, 0, false).fallback_note(), None);
    assert_eq!(
      selection(ChannelMode::Center, Some(FallbackReason::SilentCenter), 5, 1, true)
        .fallback_note(),
      None,
      "only auto-center is reported"
    );
  }

  #[test]
  fn streaming_resampler_matches_process_all() {
    for rate in [8000, 11025, 22050, 44100, 48000, 96000] {
      for len in [0, 1, 100, 1023, 1024, 1025, 5000] {
        let input: Vec<f32> =
          (0..len).map(|i| (TAU * 440.0 * i as f32 / rate as f32).sin()).collect();
        let expected = resample_to_16k(input.clone(), rate).unwrap();

        for chunk in [17, 512, 1024, 4096] {
          let mut rs = Resample::new(rate).unwrap();
          let mut got = Vec::new();
          for part in input.chunks(chunk) {
            let flow = rs
              .push(part, &mut |s| {
                got.extend_from_slice(s);
                ControlFlow::Continue(())
              })
              .unwrap();
            assert!(flow.is_continue());
          }
          let flow = rs
            .finish(&mut |s| {
              got.extend_from_slice(s);
              ControlFlow::Continue(())
            })
            .unwrap();
          assert!(flow.is_continue());
          assert_eq!(got.len(), expected.len(), "rate={rate} len={len} chunk={chunk}");
          for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!(
              (a - b).abs() < 1e-6,
              "rate={rate} len={len} chunk={chunk} sample {i}: {a} vs {b}"
            );
          }
        }
      }
    }
  }

  #[test]
  fn decode_stream_stops_early_and_maps_errors() {
    let mut wav = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut wav, spec(1, 44100, hound::SampleFormat::Int)).unwrap();
    for i in 0..44100 {
      let s = ((TAU * 440.0 * i as f32 / 44100.0).sin() * 16000.0) as i16;
      w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
    let wav = wav.into_inner();

    let mut received = 0usize;
    decode_stream(Box::new(Cursor::new(wav)), Some("wav"), 60, &mut |s| {
      received += s.len();
      if received >= 1000 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    })
    .unwrap();
    assert!((1000..16000).contains(&received), "stopped early at {received}");

    // Unsupported container maps to Unsupported (HTTP 415), not a generic decode error.
    let junk = b"\x1a\x45\xdf\xa3 then junk".repeat(100);
    let err = decode_stream(Box::new(Cursor::new(junk)), Some("webm"), 60, &mut |_| {
      ControlFlow::Continue(())
    })
    .unwrap_err();
    assert!(err.is::<Unsupported>(), "{err:#}");

    // Non-seekable missing-moov error gets the faststart seek hint rather than Unsupported.
    let moov_err = map_stream_error(Error::Unsupported("isomp4: missing moov atom").into(), false);
    assert!(!moov_err.is::<Unsupported>(), "{moov_err:#}");
    assert!(format!("{moov_err:#}").contains("faststart mp4"), "{moov_err:#}");
  }

  /// Every 16 kHz sample `decode_into` hands on for `wav`.
  fn decoded(wav: &[u8], max: Option<usize>) -> Result<Vec<f32>> {
    let mut pcm = Vec::new();
    decode_into(Box::new(Cursor::new(wav.to_vec())), None, max, &mut |step| {
      if let Step::Samples(samples) = step {
        pcm.extend_from_slice(samples);
      }
      ControlFlow::Continue(())
    })?;
    Ok(pcm)
  }

  /// The same through Symphonia alone, the fast path's reference.
  fn decoded_by_symphonia(wav: &[u8], max: Option<usize>) -> Result<Vec<f32>> {
    let mut pcm = Vec::new();
    decode_symphonia_into(Box::new(Cursor::new(wav.to_vec())), None, max, &mut |step| {
      if let Step::Samples(samples) = step {
        pcm.extend_from_slice(samples);
      }
      ControlFlow::Continue(())
    })?;
    Ok(pcm)
  }

  /// The fast path's samples for `wav`, or None when it declined the stream.
  fn fast(wav: &[u8], max: Option<usize>) -> Result<Option<Vec<f32>>> {
    let mut source = Cursor::new(wav.to_vec());
    let mut pcm = Vec::new();
    let taken = wav_pcm16(&mut source, max, &mut |step| {
      if let Step::Samples(samples) = step {
        pcm.extend_from_slice(samples);
      }
      ControlFlow::Continue(())
    })?;
    Ok(taken.then_some(pcm))
  }

  /// A RIFF/WAVE stream of `chunks`, each padded to an even length.
  fn riff(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (tag, data) in chunks {
      body.extend_from_slice(*tag);
      body.extend_from_slice(&(data.len() as u32).to_le_bytes());
      body.extend_from_slice(data);
      if data.len() & 1 == 1 {
        body.push(0);
      }
    }
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(&body);
    wav
  }

  fn fmt_pcm(channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let block_align = channels * bits / 8;
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    fmt
  }

  fn fmt_extensible(channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let mut fmt = fmt_pcm(channels, rate, bits);
    fmt[..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
    fmt.extend_from_slice(&22u16.to_le_bytes()); // extension size
    fmt.extend_from_slice(&bits.to_le_bytes()); // valid bits
    fmt.extend_from_slice(&0u32.to_le_bytes()); // channel mask
    fmt.extend_from_slice(&[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00]);
    fmt.extend_from_slice(&[0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71]);
    fmt
  }

  fn pcm16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
  }

  fn noise(n: usize) -> Vec<i16> {
    let mut x = 1u32;
    (0..n)
      .map(|_| {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        (x >> 16) as i16
      })
      .collect()
  }

  fn bits(pcm: &[f32]) -> Vec<u32> {
    pcm.iter().map(|s| s.to_bits()).collect()
  }

  #[test]
  fn wav_fast_path_matches_symphonia() {
    let samples = noise(16000);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let fast = fast(&wav, None).unwrap().expect("a plain 16 kHz mono PCM16 WAV");
    let slow = decoded_by_symphonia(&wav, None).unwrap();
    assert_eq!(fast.len(), samples.len());
    assert_eq!(bits(&fast), bits(&slow));
    assert_eq!(bits(&decoded(&wav, None).unwrap()), bits(&slow), "decode_into takes the fast path");
  }

  #[test]
  fn wav_fast_path_scales_like_symphonia() {
    let samples = [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let fast = fast(&wav, None).unwrap().unwrap();
    let expected: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    assert_eq!(bits(&fast), bits(&expected));
  }

  #[test]
  fn wav_fast_path_skips_extra_chunks_and_padding() {
    let samples = noise(1001);
    let wav = riff(&[
      (b"JUNK", vec![7; 3]), // odd: a pad byte follows
      (b"LIST", b"adtljunk".to_vec()),
      (b"fact", 4u32.to_le_bytes().to_vec()),
      (b"fmt ", fmt_pcm(1, 16000, 16)),
      (b"JUNK", vec![9; 2]),
      (b"data", pcm16(&samples)),
      (b"junk", vec![1; 7]), // after the data: never read
    ]);
    let fast = fast(&wav, None).unwrap().expect("extra chunks before data are skipped");
    assert_eq!(bits(&fast), bits(&decoded_by_symphonia(&wav, None).unwrap()));
  }

  #[test]
  fn wav_fast_path_drops_half_a_sample() {
    let samples = noise(5);
    let mut data = pcm16(&samples);
    data.push(0x7f);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", data)]);
    let fast = fast(&wav, None).unwrap().unwrap();
    assert_eq!(fast.len(), samples.len());
    assert_eq!(bits(&fast), bits(&decoded_by_symphonia(&wav, None).unwrap()));
  }

  #[test]
  fn wav_fast_path_respects_the_limit() {
    let samples = noise(2 * 16000);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let e = fast(&wav, Some(1)).unwrap_err().to_string();
    assert_eq!(e, decoded_by_symphonia(&wav, Some(1)).unwrap_err().to_string());
    assert_eq!(e, "the audio is longer than 0.0 hours: send it in parts");

    // Exactly the limit decodes, as in Symphonia's loop.
    let one_sec = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples[..16000]))]);
    assert_eq!(fast(&one_sec, Some(1)).unwrap().unwrap().len(), 16000);
  }

  #[test]
  fn wav_fast_path_reads_streaming_length_to_eof() {
    let samples = noise(3000);
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&fmt_pcm(1, 16000, 16));
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(&pcm16(&samples));
    let fast = fast(&wav, None).unwrap().expect("0xFFFF_FFFF data length reads to the end");
    let expected: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    assert_eq!(bits(&fast), bits(&expected));
  }

  #[test]
  fn wav_fast_path_declines_crafted_or_truncated_headers() {
    // A JUNK chunk claiming more than the stream holds: bounded by a seek, never read.
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"JUNK");
    wav.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    wav.extend_from_slice(&[0; 8]);
    assert!(fast(&wav, None).unwrap().is_none());

    // A data chunk past the end: the fast path declines and Symphonia raises its own error.
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&fmt_pcm(1, 16000, 16));
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&1000u32.to_le_bytes());
    wav.extend_from_slice(&[0; 10]);
    assert!(fast(&wav, None).unwrap().is_none());
    assert_eq!(
      decoded(&wav, None).unwrap_err().to_string(),
      decoded_by_symphonia(&wav, None).unwrap_err().to_string()
    );
  }

  #[test]
  fn wav_fast_path_declines_other_wavs() {
    let samples = noise(400);
    let cases = [
      ("stereo", riff(&[(b"fmt ", fmt_pcm(2, 16000, 16)), (b"data", pcm16(&samples))])),
      ("44.1 kHz", riff(&[(b"fmt ", fmt_pcm(1, 44100, 16)), (b"data", pcm16(&samples))])),
      (
        "8-bit",
        riff(&[
          (b"fmt ", fmt_pcm(1, 16000, 8)),
          (b"data", samples.iter().map(|&s| (s >> 8) as u8).collect()),
        ]),
      ),
      ("extensible", riff(&[(b"fmt ", fmt_extensible(1, 16000, 16)), (b"data", pcm16(&samples))])),
      (
        "fmt extension",
        riff(&[
          (b"fmt ", [fmt_pcm(1, 16000, 16), vec![0, 0]].concat()),
          (b"data", pcm16(&samples)),
        ]),
      ),
    ];
    for (name, wav) in cases {
      assert!(fast(&wav, None).unwrap().is_none(), "{name} must not take the fast path");
      assert_eq!(
        bits(&decoded(&wav, None).unwrap()),
        bits(&decoded_by_symphonia(&wav, None).unwrap()),
        "{name}"
      );
    }

    // Data before the format chunk: both paths end in Symphonia's error.
    let wav = riff(&[(b"data", pcm16(&samples)), (b"fmt ", fmt_pcm(1, 16000, 16))]);
    assert!(fast(&wav, None).unwrap().is_none());
    assert_eq!(
      decoded(&wav, None).unwrap_err().to_string(),
      decoded_by_symphonia(&wav, None).unwrap_err().to_string()
    );
  }

  #[test]
  fn wav_fast_path_declines_a_bad_duplicate_fmt() {
    let samples = noise(400);
    let wav = riff(&[
      (b"fmt ", fmt_pcm(1, 16000, 16)),
      (b"fmt ", fmt_pcm(1, 16000, 8)),
      (b"data", pcm16(&samples)),
    ]);
    assert!(fast(&wav, None).unwrap().is_none(), "a later bad fmt chunk declines");
    let mut seen = Vec::new();
    let mut src = NonSeekable(Cursor::new(wav));
    assert!(wav_data_stream(&mut src, &mut seen).is_none());
  }

  #[test]
  fn wav_fast_path_stops_early() {
    let samples = noise(16000);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let mut received = 0usize;
    decode_stream(Box::new(Cursor::new(wav)), Some("wav"), 60, &mut |s| {
      received += s.len();
      ControlFlow::Break(())
    })
    .unwrap();
    assert!(received > 0 && received < samples.len(), "stopped early at {received}");
  }

  /// A non-seekable `MediaSource` mirroring `serve`'s HTTP upload stream.
  struct NonSeekable(Cursor<Vec<u8>>);

  impl Read for NonSeekable {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
      self.0.read(buf)
    }
  }

  impl Seek for NonSeekable {
    fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
      Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
    }
  }

  impl MediaSource for NonSeekable {
    fn is_seekable(&self) -> bool {
      false
    }

    fn byte_len(&self) -> Option<u64> {
      None
    }
  }

  #[test]
  fn wav_fast_path_handles_non_seekable_streams() {
    let samples = noise(16000);
    let wav =
      riff(&[(b"JUNK", vec![7; 3]), (b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let mut seen = Vec::new();
    let mut src = NonSeekable(Cursor::new(wav.clone()));
    assert!(wav_data_stream(&mut src, &mut seen).is_some(), "streaming PCM16 WAV takes fast path");
    let mut pcm = Vec::new();
    decode_stream(Box::new(NonSeekable(Cursor::new(wav.clone()))), Some("wav"), 60, &mut |s| {
      pcm.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(bits(&pcm), bits(&decoded_by_symphonia(&wav, None).unwrap()));

    // Unknown `0xFFFF_FFFF` length also streams to EOF without seeking.
    let mut stream_wav = b"RIFF".to_vec();
    stream_wav.extend_from_slice(&u32::MAX.to_le_bytes());
    stream_wav.extend_from_slice(b"WAVE");
    stream_wav.extend_from_slice(b"fmt ");
    stream_wav.extend_from_slice(&16u32.to_le_bytes());
    stream_wav.extend_from_slice(&fmt_pcm(1, 16000, 16));
    stream_wav.extend_from_slice(b"data");
    stream_wav.extend_from_slice(&u32::MAX.to_le_bytes());
    stream_wav.extend_from_slice(&pcm16(&samples));
    let mut pcm_eof = Vec::new();
    decode_stream(Box::new(NonSeekable(Cursor::new(stream_wav))), Some("wav"), 60, &mut |s| {
      pcm_eof.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    let expected: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    assert_eq!(bits(&pcm_eof), bits(&expected));

    // Non-PCM and oversized-header WAVs cleanly replay into Symphonia.
    let stereo = riff(&[(b"fmt ", fmt_pcm(2, 16000, 16)), (b"data", pcm16(&samples))]);
    let mut stereo_pcm = Vec::new();
    decode_stream(Box::new(NonSeekable(Cursor::new(stereo.clone()))), Some("wav"), 60, &mut |s| {
      stereo_pcm.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(bits(&stereo_pcm), bits(&decoded_by_symphonia(&stereo, None).unwrap()));

    let big_junk = riff(&[
      (b"JUNK", vec![0; MAX_WAV_HEADER + 16]),
      (b"fmt ", fmt_pcm(1, 16000, 16)),
      (b"data", pcm16(&samples)),
    ]);
    let mut big_seen = Vec::new();
    let mut big_src = NonSeekable(Cursor::new(big_junk.clone()));
    assert!(wav_data_stream(&mut big_src, &mut big_seen).is_none());
    let mut big_pcm = Vec::new();
    decode_stream(
      Box::new(NonSeekable(Cursor::new(big_junk.clone()))),
      Some("wav"),
      60,
      &mut |s| {
        big_pcm.extend_from_slice(s);
        ControlFlow::Continue(())
      },
    )
    .unwrap();
    assert_eq!(bits(&big_pcm), bits(&decoded_by_symphonia(&big_junk, None).unwrap()));
  }
}
