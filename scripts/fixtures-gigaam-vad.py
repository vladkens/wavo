#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "gigaam @ git+https://github.com/salute-developers/GigaAM@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d",
#   "torch>=2.6", "torchaudio>=2.6",
# ]
# ///
"""The voice activity detector's fixtures: GigaAM's own speech segments of each sample.

    scripts/fixtures-gigaam-vad.py [SAMPLE...]

Runs `segment_audio_file` of salute-developers/GigaAM at the pinned commit (torch on the CPU, its
`vad.ckpt` downloaded into ~/.cache/gigaam) at a limit of 25 s over `3rd/samples/<SAMPLE>.wav` or
`3rd/transcribe.cpp/samples/<SAMPLE>.wav`, and writes `tests/fixtures/gigaam-vad.txt` again: a
block per sample, those already in it and the ones given, in name order; `segments: N`, then
lines `  [   0.120 ->    2.400]` in seconds. `check_speech` in tests/models.rs holds wavo's
segments within one 40 ms frame of these.
"""

import sys
from pathlib import Path

import gigaam.vad_utils as vad
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests/fixtures/gigaam-vad.txt"


def main():
    old = FIXTURE.read_text() if FIXTURE.exists() else ""
    samples = {line[3:] for line in old.splitlines() if line.startswith("## ")} | set(sys.argv[1:])
    # GigaAM's load_audio runs ffmpeg; the samples are 16 kHz mono WAVs.
    vad.load_audio = lambda path, *_, **__: torch.from_numpy(sf.read(path, dtype="float32")[0])
    blocks = []
    for name in sorted(samples):
        path = ROOT / f"3rd/samples/{name}.wav"
        if not path.exists():
            path = ROOT / f"3rd/transcribe.cpp/samples/{name}.wav"

        _, segments = vad.segment_audio_file(str(path), 16000, strict_limit_duration=25.0)
        lines = [f"## {name}", f"segments: {len(segments)}"]
        lines += [f"  [{start:8.3f} -> {end:8.3f}]" for start, end in segments]
        blocks.append("\n".join(lines))

    FIXTURE.write_text("\n\n".join(blocks) + "\n")


if __name__ == "__main__":
    main()
