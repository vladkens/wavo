#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["qwen-asr==0.0.6", "torch>=2.6"]
# ///
"""Qwen3-ForcedAligner's fixtures: Qwen's own word times of each sample's Qwen3-ASR-1.7B text.

    scripts/fixtures-qwen3-aligner.py [SAMPLE=LANGUAGE...]

Runs `Qwen3ForcedAligner.align` of the `qwen-asr` package (torch on the CPU in float32) with
Qwen/Qwen3-ForcedAligner-0.6B at the pinned revision over `3rd/samples/<SAMPLE>.wav` or
`3rd/transcribe.cpp/samples/<SAMPLE>.wav`, the text of its block in
`tests/fixtures/Qwen3-ASR-1.7B.txt` and the language by its English name (`jfk=English`,
`zh-short=Chinese`), and writes `tests/fixtures/Qwen3-ForcedAligner-0.6B.txt` again: a block per
sample, those already in it and the ones given, in name order; `language: NAME`, `words: N`, then
lines `  [   0.120 ->    0.400] word` in seconds.
"""

import sys
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from qwen_asr import Qwen3ForcedAligner

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests/fixtures/Qwen3-ForcedAligner-0.6B.txt"
TEXTS = ROOT / "tests/fixtures/Qwen3-ASR-1.7B.txt"
MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"


def blocks(path: Path) -> dict[str, list[str]]:
    """A fixture file's blocks by name, each its lines after `## NAME`."""
    out, name = {}, None
    for line in path.read_text().splitlines() if path.exists() else []:
        if line.startswith("## "):
            name = line[3:]
            out[name] = []
        elif name and line:
            out[name].append(line)
    return out


def main():
    old = blocks(FIXTURE)
    languages = {name: lines[0].removeprefix("language: ") for name, lines in old.items()}
    languages |= dict(arg.split("=", 1) for arg in sys.argv[1:])
    texts = {name: lines[0].removeprefix("text: ") for name, lines in blocks(TEXTS).items()}
    torch.set_num_threads(8)
    # The model and its processor from the pinned files.
    folder = snapshot_download(MODEL, revision=REVISION)
    aligner = Qwen3ForcedAligner.from_pretrained(folder, dtype=torch.float32)
    out = []
    for name in sorted(languages):
        path = ROOT / f"3rd/samples/{name}.wav"
        if not path.exists():
            path = ROOT / f"3rd/transcribe.cpp/samples/{name}.wav"

        pcm, rate = sf.read(path, dtype="float32")
        [result] = aligner.align((pcm, rate), texts[name], languages[name])
        lines = [f"## {name}", f"language: {languages[name]}", f"words: {len(result)}"]
        lines += [f"  [{w.start_time:8.3f} -> {w.end_time:8.3f}] {w.text}" for w in result]
        out.append("\n".join(lines))

    FIXTURE.write_text("\n\n".join(out) + "\n")


if __name__ == "__main__":
    main()
