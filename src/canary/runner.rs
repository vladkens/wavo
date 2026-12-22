// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! A small internal runner to try Canary on the reference's WAV samples without the CLI: load a
//! GGUF, read a WAV file, and transcribe or translate it.

use std::path::Path;

use super::Canary;
use crate::Transcript;
use crate::error::{Result, bail};

/// Loads `model` on the default backend and runs `audio` from `source` to `target`: the same code
/// transcribes (ASR) and translates (S2TT).
pub fn run(model: &Path, audio: &Path, source: &str, target: &str) -> Result<Transcript> {
  let model = Canary::load(model, crate::Backend::Auto)?;
  let pcm = read_wav(audio)?;
  match source == target {
    true => model.transcribe(&pcm, source),
    false => model.translate(&pcm, source, target),
  }
}

/// 16 kHz PCM of a WAV file as f32 in [-1, 1], mono (channels averaged).
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
  let (rate, pcm) = decode_wav(&std::fs::read(path)?)?;
  if rate != 16_000 {
    bail!("WAV is {rate} Hz, Canary needs 16 kHz: resample it first");
  }
  Ok(pcm)
}

fn u16_at(b: &[u8], i: usize) -> u16 {
  u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
  u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// The sample rate and mono samples of a WAV file: PCM 16, 24 or 32 bits, or float 32.
fn decode_wav(bytes: &[u8]) -> Result<(u32, Vec<f32>)> {
  if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
    bail!("not a WAV file");
  }
  let (mut fmt, mut data) = (None, None);
  let mut at = 12;
  while at + 8 <= bytes.len() {
    let len = u32_at(bytes, at + 4) as usize;
    let Some(body) = bytes.get(at + 8..at + 8 + len) else { bail!("WAV chunk runs past the file") };
    match &bytes[at..at + 4] {
      b"fmt " => fmt = Some(body),
      b"data" => data = Some(body),
      _ => {}
    }
    // Chunks are word-aligned.
    at += 8 + len + (len & 1);
  }
  let (Some(fmt), Some(data)) = (fmt, data) else { bail!("WAV without a fmt or data chunk") };
  if fmt.len() < 16 {
    bail!("WAV fmt chunk is {} bytes", fmt.len());
  }
  // WAVE_FORMAT_EXTENSIBLE keeps the real format in its sub-format GUID.
  let mut format = u16_at(fmt, 0);
  if format == 0xFFFE && fmt.len() >= 26 {
    format = u16_at(fmt, 24);
  }
  let channels = u16_at(fmt, 2) as usize;
  let rate = u32_at(fmt, 4);
  let block = u16_at(fmt, 12) as usize;
  let bits = u16_at(fmt, 14) as usize;
  let width = bits.div_ceil(8);
  if channels == 0 || width == 0 || block != channels * width {
    bail!("WAV of {channels} channels, {bits} bits, {block} bytes a frame");
  }
  if !data.len().is_multiple_of(block) {
    bail!("WAV data of {} bytes is not whole {block}-byte frames", data.len());
  }
  let mut out = Vec::with_capacity(data.len() / block);
  for frame in data.chunks_exact(block) {
    let mut sum = 0.0;
    for s in frame.chunks_exact(width) {
      sum += match (format, bits) {
        (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
        (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
        (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
        (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        _ => bail!("unsupported WAV: format {format}, {bits} bits"),
      };
    }
    out.push(sum / channels as f32);
  }
  Ok((rate, out))
}

#[cfg(test)]
mod tests {
  use super::decode_wav;

  /// A WAV of `fmt` (format, channels, rate, bits) and `data`.
  fn wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let block = channels * bits.div_ceil(8);
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(format.to_le_bytes());
    out.extend(channels.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * block as u32).to_le_bytes());
    out.extend(block.to_le_bytes());
    out.extend(bits.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
  }

  #[test]
  fn pcm16_mono_and_stereo() {
    let data = [0u8, 0, 0xFF, 0x7F, 0, 0x80];
    let (rate, pcm) = decode_wav(&wav(1, 1, 16_000, 16, &data)).unwrap();
    assert_eq!(rate, 16_000);
    assert_eq!(pcm, [0.0, 32767.0 / 32768.0, -1.0]);
    // Two channels average.
    let (_, pcm) = decode_wav(&wav(1, 2, 16_000, 16, &[0xFF, 0x7F, 0, 0x80])).unwrap();
    assert_eq!(pcm.len(), 1);
    assert!((pcm[0] - (32767.0 / 32768.0 - 1.0) / 2.0).abs() < 1e-6);
  }

  #[test]
  fn float32_and_24_bit() {
    let mut data = Vec::new();
    data.extend(1.0f32.to_le_bytes());
    data.extend((-0.5f32).to_le_bytes());
    let (_, pcm) = decode_wav(&wav(3, 1, 16_000, 32, &data)).unwrap();
    assert_eq!(pcm, [1.0, -0.5]);
    // The most negative 24-bit sample is -1, the most positive just under it.
    let data = [0u8, 0, 0x80, 0xFF, 0xFF, 0x7F];
    let (_, pcm) = decode_wav(&wav(1, 1, 16_000, 24, &data)).unwrap();
    assert_eq!(pcm, [-1.0, 8388607.0 / 8388608.0]);
  }

  #[test]
  fn malformed_files_fail() {
    assert!(decode_wav(b"not a wav").is_err());
    assert!(decode_wav(&wav(1, 1, 16_000, 16, &[0])).is_err(), "a partial frame");
    assert!(decode_wav(&wav(1, 1, 16_000, 8, &[0, 0])).is_err(), "8-bit PCM not supported");
  }
}
