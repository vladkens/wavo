#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.3", "sentencepiece>=0.2"]
# ///
"""Convert a GigaAM Zapformer checkpoint into the Q8_0 GGUF that `wavo pull` downloads.

    scripts/convert-zapformer.py SOURCE OUT

SOURCE is a snapshot of ai-sage/GigaAM-v4 or ai-sage/GigaAM-Multilingual-v2 at a pinned commit
(`hf download <repo> --revision <commit> --local-dir SOURCE`); OUT is `<full name>-Q8_0.gguf`,
gigaam-v4-e2e-rnnt or gigaam-multilingual-v2-e2e-rnnt. Writes the format of 70sh1's
convert-gigaam-v4.py (70sh1/transcribe.cpp@4d860cd, from transcribe.cpp's issue #279, MIT) and
quantizes it as scripts/convert.py does: for GigaAM-v4 the file 70sh1 published, byte for byte.
Multilingual-v2 adds its Swish activations (`stt.gigaam.encoder.activation`) and its language
conditioning (`stt.gigaam.language.*`, `lang.*`). Prints the size and sha256 for the model card;
publish as scripts/convert.py says.
"""

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm

# scripts/convert.py's: transcribe-quantize's Q8_0 policy, byte for byte.
from convert import quantize

# The full names and the Hugging Face repo each converts from.
REPOS = {
    "gigaam-v4-e2e-rnnt": "ai-sage/GigaAM-v4",
    "gigaam-multilingual-v2-e2e-rnnt": "ai-sage/GigaAM-Multilingual-v2",
}
# GGUF value types.
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9
# tokenizer.ggml.token_type values, as llama.cpp's.
NORMAL, UNKNOWN, CONTROL, UNUSED, BYTE = 1, 2, 3, 5, 6


# MARK: Conversion


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="the checkpoint's snapshot directory")
    parser.add_argument("out", type=Path, help="the GGUF to write, <full name>-Q8_0.gguf")
    args = parser.parse_args()
    name = args.out.name.removesuffix("-Q8_0.gguf")
    if name not in REPOS:
        sys.exit(f"{args.out}: not one of {', '.join(f'{n}-Q8_0.gguf' for n in REPOS)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".convert.", dir=args.out.parent) as tmp:
        full = Path(tmp) / f"{name}.gguf"
        convert(args.source, REPOS[name], full)
        quantized = Path(tmp) / "out.gguf"
        quantize(full, quantized)
        quantized.replace(args.out)

    sha = hashlib.sha256()
    with open(args.out, "rb") as f:
        while chunk := f.read(1 << 20):
            sha.update(chunk)

    print(f"file: {args.out}")
    print(f"size: {args.out.stat().st_size}")
    print(f"sha256: {sha.hexdigest()}")


def convert(source: Path, repo: str, out: Path):
    """The F32 GGUF of the checkpoint in `source` with its e2e RNN-T head, as 70sh1's
    convert-gigaam-v4.py writes it for GigaAM-v4."""
    cfg = json.loads((source / "config.json").read_text())["cfg"]
    enc, pre, lang = cfg["encoder"], cfg["preprocessor"], cfg.get("language_conditioning")
    head = cfg["heads"]["e2e"]
    sd = Checkpoint(source / "model.safetensors")
    tok = Tokenizer.load(source / cfg["decodings"]["e2e"]["model_path"])

    layers, dims = ints(enc["num_encoder_layers"]), ints(enc["encoder_dim"])
    ds, kernels = ints(enc["downsampling_factor"]), ints(enc["conv_params"])
    d = dims[0]
    act = str(enc.get("activation", "swish")).lower()
    if act not in ("silu", "swish"):
        sys.exit(f"activation {act!r}: only silu and swish are supported")

    if dims[-1] != d:
        sys.exit(f"the last stage's width {dims[-1]} is not d_model {d}")

    pred, joint = head["decoder"], head["joint"]
    vocab = int(pred["num_classes"])
    if len(tok.tokens) != vocab or tok.blank != vocab - 1:
        sys.exit(f"{len(tok.tokens)} tokens with blank {tok.blank} for {vocab} classes")

    slug = repo.rsplit("/", 1)[-1].lower()
    params = sum(
        int(np.prod(shape))
        for key, shape in sd.shapes.items()
        if key.startswith("model.encoder.")
        and "rope_bank" not in key
        or key.startswith(("model.heads.e2e.", "model.language_"))
    )
    sr = int(pre["sample_rate"])
    mel_norm = pre.get("mel_norm")

    kv = Metadata()
    kv.string("general.architecture", "gigaam")
    kv.string("general.name", f"{repo.rsplit('/', 1)[-1].replace('-', ' ')} E2E-RNN-T")
    kv.string("general.basename", slug)
    kv.string("general.version", slug.rsplit("-", 1)[-1])
    kv.string("general.size_label", f"{params / 1_000_000:.0f}M")
    kv.string("general.author", "Salute Developers")
    kv.string("general.organization", "ai-sage")
    kv.string("general.license", "mit")
    kv.string("general.license.name", "MIT License")
    kv.string("general.license.link", "https://opensource.org/license/mit")
    kv.string("general.repo_url", f"https://huggingface.co/{repo}")
    kv.uint32("general.file_type", 0)
    kv.array("general.languages", STRING, list(lang["languages"]) if lang else ["ru", "en"])
    kv.string("stt.variant", f"{slug}-e2e-rnnt")
    kv.bool("stt.capability.translate", False)
    kv.bool("stt.capability.lang_detect", False)
    kv.bool("stt.capability.streaming", False)
    kv.string("stt.gigaam.head_kind", "rnnt")

    kv.string("tokenizer.ggml.model", "bpe")
    kv.array("tokenizer.ggml.tokens", STRING, tok.tokens)
    kv.array("tokenizer.ggml.scores", FLOAT32, tok.scores)
    kv.array("tokenizer.ggml.token_type", INT32, tok.types)
    for key, x in (("unknown", tok.unknown), ("bos", tok.bos), ("eos", tok.eos)):
        if x >= 0:
            kv.uint32(f"tokenizer.ggml.{key}_token_id", x)

    kv.uint32("tokenizer.ggml.blank_token_id", tok.blank)

    e = "stt.gigaam.encoder"
    kv.string(f"{e}.type", "zapformer")
    # SiLU is the key's absence: GigaAM-v4's file stays the one 70sh1's converter writes.
    if act != "silu":
        kv.string(f"{e}.activation", act)

    kv.uint32(f"{e}.n_layers", sum(layers))
    kv.uint32(f"{e}.d_model", d)
    kv.uint32(f"{e}.feat_in", int(enc["in_channels"]))
    kv.uint32(f"{e}.subsampling_factor", 4)
    kv.bool(f"{e}.causal_frontend", bool(enc.get("causal_frontend", True)))
    kv.array(f"{e}.frontend_channels", INT32, ints(enc["frontend_channels"]))
    kv.array(f"{e}.stage_layers", INT32, layers)
    kv.array(f"{e}.stage_dims", INT32, dims)
    kv.array(f"{e}.stage_heads", INT32, ints(enc["num_heads"]))
    kv.array(f"{e}.stage_qdim", INT32, ints(enc["query_head_dim"]))
    kv.array(f"{e}.stage_vdim", INT32, ints(enc["value_head_dim"]))
    kv.array(f"{e}.stage_ff_mult", INT32, ints(enc["feedforward_multiple"]))
    kv.array(f"{e}.stage_conv_kernel", INT32, kernels)
    kv.array(f"{e}.stage_downsampling", INT32, ds)
    stages = [f"model.encoder.encoder.encoders.{s}" for s in range(len(layers))]
    kv.array(f"{e}.stage_input_scales", FLOAT32, [sd.scalar(f"{p}.input_scale") for p in stages])
    for s, p in enumerate(stages):
        kv.array(f"{e}.stage_{s}.residual_scales", FLOAT32, sd.f32(f"{p}.residual_scales").tolist())

    kv.float32(f"{e}.out_norm.scale", sd.scalar("model.encoder.encoder.out_norm.scale"))
    kv.float32(f"{e}.out_norm.eps", sd.scalar("model.encoder.encoder.out_norm.eps"))
    kv.float32(f"{e}.rope_base", 10000.0)

    kv.uint32("stt.gigaam.predictor.hidden", int(pred["pred_hidden"]))
    kv.uint32("stt.gigaam.predictor.n_layers", int(pred["pred_rnn_layers"]))
    kv.uint32("stt.gigaam.predictor.vocab", vocab)
    kv.uint32("stt.gigaam.joint.hidden", int(joint["joint_hidden"]))
    kv.uint32("stt.gigaam.joint.num_classes", int(joint["num_classes"]))
    kv.string("stt.gigaam.joint.activation", "relu")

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
    kv.string(f"{f}.mel_norm", pre["mel_scale"] + ("" if mel_norm is None else f"+{mel_norm}"))
    kv.float32(f"{f}.log_clamp_min", 1e-9)
    kv.float32(f"{f}.log_clamp_max", 1e9)

    t = {}
    t["frontend.mel_filterbank"] = sd.f32("model.preprocessor.featurizer.0.mel_scale.fb").T
    t["frontend.window"] = sd.f32("model.preprocessor.featurizer.0.spectrogram.window")
    fe = "model.encoder.encoder_embed"
    for i in range(3):
        for kind in ("weight", "bias"):
            t[f"enc.frontend.conv.{i}.{kind}"] = sd.f32(f"{fe}.conv{i + 1}.{kind}")

    for src, dst in (
        ("depthwise_conv", "dw"),
        ("pointwise_conv1", "pw1"),
        ("pointwise_conv2", "pw2"),
    ):
        for kind in ("weight", "bias"):
            t[f"enc.frontend.convnext.conv.{dst}.{kind}"] = sd.f32(f"{fe}.convnext.{src}.{kind}")

    for kind in ("weight", "bias"):
        t[f"enc.frontend.out.{kind}"] = sd.f32(f"{fe}.out.{kind}")

    # Each layer's tensors, the checkpoint's and the GGUF's names, with a weight and a bias.
    attn = [("self_attn.qk_in_proj", "attn.qk_in"), ("self_attn.vg_in_proj", "attn.vg_in")]
    attn += [("self_attn.out_proj", "attn.out")]
    conv = [("conv_module.in_proj", "conv_in"), ("conv_module.depthwise_conv", "conv.dw")]
    ff2 = [("feed_forward2.in_proj", "ff2.in"), ("feed_forward2.out_proj", "ff2.out")]
    for s, p in enumerate(stages):
        # OrthogonalLinear scales its weight by in^-0.5 / 0.3; proj_out is its transpose.
        proj = sd.f32(f"{p}.proj.weight") * np.float32((ds[s] * d) ** -0.5 / 0.3)
        t[f"enc.stages.{s}.proj.weight"] = proj
        t[f"enc.stages.{s}.proj_out.weight"] = proj.T
        for i in range(layers[s]):
            lp, dp = f"{p}.layers.{i}", f"enc.stages.{s}.layers.{i}"
            pairs = [("feed_forward1.in_proj", "ff1.in"), ("feed_forward1.out_proj", "ff1.out")]
            for src, dst in pairs:
                linear(t, sd, f"{lp}.{src}", f"{dp}.{dst}")

            t[f"{dp}.attn.in_norm.weight"] = sd.f32(f"{lp}.self_attn.in_norm.weight")
            for src, dst in attn:
                linear(t, sd, f"{lp}.{src}", f"{dp}.{dst}")

            if kernels[s] > 0:
                for src, dst in conv:
                    linear(t, sd, f"{lp}.{src}", f"{dp}.{dst}")

                mean = f"{lp}.conv_module.weighted_mean.weights"
                t[f"{dp}.conv.weighted_mean.weight"] = sd.f32(mean)
                linear(t, sd, f"{lp}.conv_module.out_proj", f"{dp}.conv_out")
                for src, dst in ff2:
                    linear(t, sd, f"{lp}.{src}", f"{dp}.{dst}")

            t[f"{dp}.out_norm.weight"] = sd.f32(f"{lp}.norm.weight")

    h = "model.heads.e2e"
    t["pred.embed.weight"] = sd.f32(f"{h}.decoder.embed.weight")
    for i in range(int(pred["pred_rnn_layers"])):
        t[f"pred.lstm.{i}.Wx"] = sd.f32(f"{h}.decoder.lstm.weight_ih_l{i}")
        t[f"pred.lstm.{i}.Wh"] = sd.f32(f"{h}.decoder.lstm.weight_hh_l{i}")
        bias = [sd.f32(f"{h}.decoder.lstm.bias_{g}_l{i}") for g in ("ih", "hh")]
        t[f"pred.lstm.{i}.bias"] = bias[0] + bias[1]

    for src, dst in (("enc", "enc"), ("pred", "pred"), ("joint_net.1", "out")):
        linear(t, sd, f"{h}.joint.{src}", f"joint.{dst}")

    if lang:
        language(kv, t, sd, lang)

    # transcribe.cpp's writer declares the capabilities a converter didn't, after its keys.
    kv.bool("stt.capability.speaker_diarization", False)

    unused = sorted(
        k
        for k in sd.shapes.keys() - sd.read
        if "rope_bank" not in k and not (k.startswith("model.heads.") and not k.startswith(f"{h}."))
    )
    if unused:
        sys.exit(f"{len(unused)} checkpoint tensors aren't converted, such as {unused[:5]}")

    write(out, kv, t)


def language(kv: "Metadata", t: dict, sd, lang: dict):
    """Multilingual-v2's language conditioning: the embedding's slots (0 `auto`, 1 + i the i-th
    language), a FiLM after every n-th layer (by global index) and the late fusion's MLP after the
    encoder, its first layer split into the frames' part and the embedding's."""
    film, fusion = lang["film"], lang["late_fusion"]
    if film.get("placement", "every_n") != "every_n" or not film.get("enabled", True):
        sys.exit(f"unsupported FiLM {film!r}")

    kinds = (fusion.get("fusion"), fusion.get("activation"))
    if not fusion.get("enabled", True) or kinds != ("mlp", "relu"):
        sys.exit(f"unsupported late fusion {fusion!r}")

    e = int(lang["embedding_dim"])
    prefix = "model.encoder.language_film.projections."
    films = sorted(
        int(k.split(".")[-2]) for k in sd.shapes if k.startswith(prefix) and k.endswith(".weight")
    )
    kv.array("stt.gigaam.language.codes", STRING, list(lang["languages"]))
    kv.uint32("stt.gigaam.language.embedding_dim", e)
    kv.array("stt.gigaam.language.film_layers", INT32, films)
    t["lang.embed.weight"] = sd.f32("model.language_embedding.weight")
    for i in films:
        linear(t, sd, f"{prefix}{i}", f"lang.film.{i}")

    w = sd.f32("model.language_fusion.kernel.0.weight")
    t["lang.fusion.0.weight"] = w[:, :-e]
    t["lang.fusion.0.emb.weight"] = w[:, -e:]
    t["lang.fusion.0.bias"] = sd.f32("model.language_fusion.kernel.0.bias")
    linear(t, sd, "model.language_fusion.kernel.3", "lang.fusion.1")


def ints(value) -> list[int]:
    """A config's list of ints, written as one int, a list or "a,b,c"."""
    if isinstance(value, str):
        return [int(x) for x in value.split(",")]

    return [int(x) for x in (value if isinstance(value, list) else [value])]


def linear(t: dict, sd, src: str, dst: str):
    for kind in ("weight", "bias"):
        t[f"{dst}.{kind}"] = sd.f32(f"{src}.{kind}")


# MARK: Reading


class Checkpoint:
    """A safetensors file's tensors as F32 by name, remembering which were read."""

    def __init__(self, path: Path):
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))

        header.pop("__metadata__", None)
        self.data = np.memmap(path, np.uint8, "r", offset=8 + n)
        self.header = header
        self.shapes = {k: v["shape"] for k, v in header.items()}
        self.read = set()

    def f32(self, key: str) -> np.ndarray:
        if key not in self.header:
            sys.exit(f"missing tensor {key}")

        self.read.add(key)
        h = self.header[key]
        types = {"F32": "<f4", "F16": "<f2"}
        if h["dtype"] not in types:
            sys.exit(f"{key} is {h['dtype']}, not F32 or F16")

        a, b = h["data_offsets"]
        x = np.frombuffer(self.data[a:b], types[h["dtype"]]).reshape(h["shape"])
        return x.astype(np.float32)

    def scalar(self, key: str) -> float:
        return float(self.f32(key).reshape(-1)[0])


@dataclass
class Tokenizer:
    """The SentencePiece pieces with their scores and types, `<blank>` appended as the RNN-T's
    blank, and the special ids (-1 for none)."""

    tokens: list[str]
    scores: list[float]
    types: list[int]
    unknown: int
    bos: int
    eos: int
    blank: int

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        sp = spm.SentencePieceProcessor(model_file=str(path))
        n = sp.vocab_size()
        kinds = [(sp.is_unknown, UNKNOWN), (sp.is_control, CONTROL), (sp.is_unused, UNUSED)]
        kinds.append((sp.is_byte, BYTE))
        types = [next((k for test, k in kinds if test(i)), NORMAL) for i in range(n)]
        return cls(
            tokens=[sp.id_to_piece(i) for i in range(n)] + ["<blank>"],
            scores=[sp.get_score(i) for i in range(n)] + [0.0],
            types=types + [CONTROL],
            unknown=sp.unk_id(),
            bos=sp.bos_id(),
            eos=sp.eos_id(),
            blank=n,
        )


# MARK: GGUF


class Metadata:
    """GGUF key-values in the order written: each key's type and value as the file stores them."""

    def __init__(self):
        self.kvs = {}

    def put(self, key: str, kind: int, value: bytes):
        self.kvs[key] = struct.pack("<I", kind) + value

    def string(self, key: str, value: str):
        self.put(key, STRING, text(value))

    def uint32(self, key: str, value: int):
        self.put(key, UINT32, struct.pack("<I", value))

    def float32(self, key: str, value: float):
        self.put(key, FLOAT32, struct.pack("<f", value))

    def bool(self, key: str, value: bool):
        self.put(key, BOOL, struct.pack("<?", value))

    def array(self, key: str, kind: int, values: list):
        pack = {STRING: text, INT32: lambda v: struct.pack("<i", v)}
        pack[FLOAT32] = lambda v: struct.pack("<f", v)
        items = b"".join(map(pack[kind], values))
        self.put(key, ARRAY, struct.pack("<IQ", kind, len(values)) + items)


def text(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def write(path: Path, kv: Metadata, tensors: dict):
    """A GGUF v3 of the metadata and the tensors in F32, 32-byte aligned: the dims in ggml order
    (numpy's reversed)."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv.kvs)))
    for key, value in kv.kvs.items():
        header += text(key) + value

    offset = 0
    for name, x in tensors.items():
        ne = x.shape[::-1]
        header += text(name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, 0, offset)
        offset += x.nbytes + -x.nbytes % 32

    with open(path, "wb") as f:
        f.write(header + bytes(-len(header) % 32))
        for x in tensors.values():
            data = np.ascontiguousarray(x, np.float32).tobytes()
            f.write(data + bytes(-len(data) % 32))


if __name__ == "__main__":
    main()
