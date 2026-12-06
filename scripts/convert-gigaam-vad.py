#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.3", "sentencepiece>=0.2"]
# ///
"""Convert GigaAM's voice activity detector into the F16 GGUF that `wavo pull` downloads.

    scripts/convert-gigaam-vad.py SOURCE OUT

SOURCE is a snapshot of ai-sage/GigaAM-v4 at a pinned commit with its `vad.safetensors` and
`vad_config.json` (`hf download ai-sage/GigaAM-v4 vad.safetensors vad_config.json --revision
<commit> --local-dir SOURCE`); OUT is `gigaam-vad-F16.gguf`. The model is GigaAM's Conformer
with a one-class CTC head whose sigmoid is the speech probability: the GGUF has transcribe.cpp's
GigaAM keys and tensor names (its scripts/convert-gigaam.py), `stt.gigaam.head_kind` `vad`, no
tokenizer, and the window of independent probabilities in `stt.gigaam.vad.window_sec`. Converts
to F16 as scripts/convert.py would (transcribe-quantize's `--quant F16`): its segments match
GigaAM's on FLEURS and AMI, Q8_0's move a few. Prints the size and sha256 for the model card;
publish as scripts/convert.py says.
"""

import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np

# convert.py's F16; convert-zapformer.py's safetensors and GGUF code (it imports sentencepiece).
from convert import quantize

path = Path(__file__).with_name("convert-zapformer.py")
spec = importlib.util.spec_from_file_location("zap", path)
zap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zap)

REPO = "ai-sage/GigaAM-v4"
# Checkpoint to GGUF names (transcribe.cpp's ENCODER_BLOCK_TABLE); conv.batch_norm is a LayerNorm.
BLOCK = {
    "norm_feed_forward1": "norm_ff1", "feed_forward1.linear1": "ff1.linear1",
    "feed_forward1.linear2": "ff1.linear2", "norm_conv": "norm_conv",
    "conv.pointwise_conv1": "conv.pointwise1", "conv.depthwise_conv": "conv.depthwise",
    "conv.batch_norm": "conv.ln", "conv.pointwise_conv2": "conv.pointwise2",
    "norm_self_att": "norm_attn", "self_attn.linear_q": "attn.linear_q",
    "self_attn.linear_k": "attn.linear_k", "self_attn.linear_v": "attn.linear_v",
    "self_attn.linear_out": "attn.linear_out", "norm_feed_forward2": "norm_ff2",
    "feed_forward2.linear1": "ff2.linear1", "feed_forward2.linear2": "ff2.linear2",
    "norm_out": "norm_out",
}  # fmt: skip


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="the snapshot directory")
    parser.add_argument("out", type=Path, help="the GGUF to write, gigaam-vad-F16.gguf")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".convert.", dir=args.out.parent) as tmp:
        full = Path(tmp) / "gigaam-vad.gguf"
        convert(args.source, full)
        quantized = Path(tmp) / "out.gguf"
        quantize(full, quantized, f16=True)
        quantized.replace(args.out)

    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"file: {args.out}")
    print(f"size: {args.out.stat().st_size}")
    print(f"sha256: {sha}")


def convert(source: Path, out: Path):
    """The F32 GGUF of the detector in `source`."""
    cfg = json.loads((source / "vad_config.json").read_text())
    enc, pre, head = cfg["encoder"], cfg["preprocessor"], cfg["head"]
    if (enc["subsampling"], enc["self_attention_model"]) != ("conv1d", "rotary"):
        raise SystemExit(f"unsupported encoder {enc!r}")

    if int(head["num_classes"]) != 1:
        raise SystemExit(f"a head of {head['num_classes']} classes, not 1")

    sd = zap.Checkpoint(source / "vad.safetensors")
    params = sum(int(np.prod(s)) for k, s in sd.shapes.items() if not k.startswith("preprocessor."))
    sr, d = int(pre["sample_rate"]), int(enc["d_model"])

    kv = zap.Metadata()
    kv.string("general.architecture", "gigaam")
    kv.string("general.name", "GigaAM VAD")
    kv.string("general.basename", "gigaam-vad")
    kv.string("general.size_label", f"{params / 1_000_000:.1f}M")
    kv.string("general.author", "Salute Developers")
    kv.string("general.organization", "ai-sage")
    kv.string("general.license", "mit")
    kv.string("general.license.name", "MIT License")
    kv.string("general.license.link", "https://opensource.org/license/mit")
    kv.string("general.repo_url", f"https://huggingface.co/{REPO}")
    kv.uint32("general.file_type", 0)
    kv.string("stt.variant", "gigaam-vad")
    kv.string("stt.gigaam.head_kind", "vad")

    e = "stt.gigaam.encoder"
    kv.uint32(f"{e}.n_layers", int(enc["n_layers"]))
    kv.uint32(f"{e}.d_model", d)
    kv.uint32(f"{e}.n_heads", int(enc["n_heads"]))
    kv.uint32(f"{e}.d_ff", d * int(enc["ff_expansion_factor"]))
    kv.uint32(f"{e}.conv_kernel", int(enc["conv_kernel_size"]))
    kv.uint32(f"{e}.subsampling_factor", int(enc["subsampling_factor"]))
    kv.uint32(f"{e}.subs_kernel_size", int(enc["subs_kernel_size"]))
    kv.uint32(f"{e}.pos_emb_max_len", int(enc["pos_emb_max_len"]))
    kv.uint32(f"{e}.feat_in", int(enc["feat_in"]))
    kv.string(f"{e}.self_attention_model", enc["self_attention_model"])
    kv.string(f"{e}.conv_norm_type", enc["conv_norm_type"])
    kv.uint32("stt.gigaam.head.feat_in", int(head["feat_in"]))
    kv.uint32("stt.gigaam.head.num_classes", 1)
    kv.float32("stt.gigaam.vad.window_sec", float(cfg["vad"]["window_sec"]))

    f = "stt.frontend"
    kv.string(f"{f}.type", "mel")
    kv.uint32(f"{f}.num_mels", int(pre["features"]))
    kv.uint32(f"{f}.sample_rate", sr)
    for key in ("n_fft", "win_length", "hop_length"):
        kv.uint32(f"{f}.{key}", int(pre[key]))

    kv.string(f"{f}.window", "hann_periodic")
    kv.string(f"{f}.normalize", "none")
    kv.float32(f"{f}.dither", 0.0)
    kv.float32(f"{f}.pre_emphasis", 0.0)
    kv.float32(f"{f}.f_min", float(pre.get("lowfreq", 0.0)))
    kv.float32(f"{f}.f_max", float(pre.get("highfreq", sr / 2.0)))
    kv.bool(f"{f}.center", bool(pre.get("center", False)))
    kv.string(f"{f}.mel_norm", pre.get("mel_scale", "htk"))
    kv.float32(f"{f}.log_clamp_min", 1e-9)
    kv.float32(f"{f}.log_clamp_max", 1e9)

    t = {}
    t["frontend.mel_filterbank"] = sd.f32("preprocessor.featurizer.0.mel_scale.fb").T
    t["frontend.window"] = sd.f32("preprocessor.featurizer.0.spectrogram.window")
    for i in (0, 2):
        linear(t, sd, f"encoder.pre_encode.conv.{i}", f"enc.pre_encode.conv.{i}")

    for i in range(int(enc["n_layers"])):
        for src, dst in BLOCK.items():
            linear(t, sd, f"encoder.layers.{i}.{src}", f"enc.blocks.{i}.{dst}")

    linear(t, sd, "head.decoder_layers.0", "head.ctc")

    unused = sorted(sd.shapes.keys() - sd.read)
    if unused:
        raise SystemExit(f"{len(unused)} checkpoint tensors aren't converted, such as {unused[:5]}")

    zap.write(out, kv, t)


def linear(t: dict, sd: "zap.Checkpoint", src: str, dst: str):
    for kind in ("weight", "bias"):
        t[f"{dst}.{kind}"] = sd.f32(f"{src}.{kind}")


if __name__ == "__main__":
    main()
