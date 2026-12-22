// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! One recording through Canary-Qwen: `canary_qwen MODEL.gguf AUDIO.wav [gpu|cpu]`.
//!
//! AUDIO must be 16 kHz mono PCM16. Prints the transcript, then the load and call time in
//! milliseconds.

use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let args: Vec<String> = std::env::args().skip(1).collect();
  let [model, audio, rest @ ..] = &args[..] else {
    return Err("usage: canary_qwen MODEL.gguf AUDIO.wav [gpu|cpu]".into());
  };
  let backend = match rest {
    [] => wavo::Backend::Gpu,
    [s] if s.as_str() == "gpu" => wavo::Backend::Gpu,
    [s] if s.as_str() == "cpu" => wavo::Backend::Cpu,
    _ => return Err("usage: canary_qwen MODEL.gguf AUDIO.wav [gpu|cpu]".into()),
  };

  let mut wav = hound::WavReader::open(audio.as_str())?;
  let spec = wav.spec();
  if (spec.channels, spec.sample_rate, spec.bits_per_sample, spec.sample_format)
    != (1, 16000, 16, hound::SampleFormat::Int)
  {
    return Err(format!("{audio}: not 16 kHz mono PCM16").into());
  }
  let pcm = wav
    .samples::<i16>()
    .map(|s| s.map(|v| v as f32 / 32768.0))
    .collect::<std::result::Result<Vec<_>, _>>()?;

  let t = Instant::now();
  let model = wavo::Model::load_with(model.as_str(), backend)?;
  let load_ms = t.elapsed().as_secs_f64() * 1e3;
  println!("device: {}", model.device());
  let t = Instant::now();
  let transcript = model.transcribe(&pcm)?;
  let call_ms = t.elapsed().as_secs_f64() * 1e3;
  println!("{}", transcript.text);
  println!("load {load_ms:.1} ms, call {call_ms:.1} ms");
  Ok(())
}
