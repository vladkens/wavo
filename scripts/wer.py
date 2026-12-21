#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "httpx>=0.28.1", "tqdm>=4.67.1", "whisper-normalizer>=0.1.15", "wordfreq>=3.1", "zhconv>=1.4.3"
# ]
# ///
"""Word error rate of wavo's models on public test sets, the same way on every machine.

    scripts/wer.py download [--languages en,ru|all]
    scripts/wer.py run [--models gigaam-v3,parakeet-v3|all] [--languages en,ru|all]
                       [--backend gpu|ane] [--fleurs] [--clean]
    scripts/wer.py scores
    scripts/wer.py hotwords [--models gigaam-v3,parakeet-v3|all] [--languages en,ru|all]
                            [--size 100]

By default the main models on the main languages (`MODELS`, `LANGUAGES`); `all` takes every model
and every language a model takes. `download` puts LibriSpeech test-clean and test-other (English)
and the FLEURS test split of each language into `.cache/data/`, shared with scripts/speed.py. `run`
sends each clip to `wavo serve --backend gpu` (or `ane`: Parakeet, GigaAM and `cohere-v2-nano`), one
model at a time, keeps the texts and times in `.cache/wer/texts/<backend>/` and continues where it
stopped, then writes `results/wer-<machine>.json` and prints the table: the error rate and the
speed, seconds of audio per second of a request, with the model loaded and warm. Every model runs on
every language it takes that the sets have, multilingual Whisper, Cohere Transcribe and Qwen3-ASR
told which; both sides pass one normalizer, the rate is all edits over all reference words
(characters for languages without spaces). Russian also gets a row without the clips whose reference
has digits, as FLEURS writes numbers as digits where models may spell them out. Saved texts aren't
tied to a build: after changing wavo or a model, start over with `--clean`. `scores` writes
`src/hub/scores.rs`, the numbers `wavo::hub` gives apps, from `results/wer-*.json`.

With `--backend ane` the Neural Engine is held to the GPU's texts of the same model (a run without
`--backend` first), both against the reference, as AGENTS.md asks. On the clips that fit the Neural
Engine's window, each set gets how many clips differ in words or only in punctuation and case, and
both rates twice: in words, and as written (case and punctuation kept, FLEURS only), each with the
bound of the difference and on how many clips the Neural Engine is worse and better; then both rates
on the longer clips, which the Neural Engine cuts at pauses. Each model gets the same over its sets.

`hotwords` measures `--hotwords` on FLEURS, as Le et al. 2021 build biasing lists: a clip's rare
words are those of its transcript outside the language's 5000 most common (wordfreq), as written.
Each clip goes three times through `wavo serve`'s `hotwords` field: with no list (the texts of
`run`), its own list (its rare words, then others' up to `--size` terms), and distractors only
(`--size` rare words of other clips, none in its transcript). Per set and half (the even sentences
to tune the bonus, the odd ones to report) it prints the rate, the rate on the clip's rare words
(B-WER) and on the other words (U-WER), the rare words written right (recall), the list words
written that the transcript lacks per 1000 words (false), how many clips changed from no list, and
for distractors the 95% interval of the rate's change by a paired bootstrap over clips. Then it
writes `results/hotwords-<machine>.json`.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx
from tqdm import tqdm
import zhconv
from whisper_normalizer.english import EnglishTextNormalizer

MODELS = "gigaam-v3,parakeet-v3,parakeet-ultra,parakeet-v2,whisper-turbo,moonshine-base"
LANGUAGES = "en,ru,de,fr,es,it,pt,pl,uk"
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / ".cache" / "data"
WORK = REPO / ".cache" / "wer"
WAVO = REPO / "target" / "release" / "wavo"
CLIP_BAR = {
    "ncols": 80,
    "bar_format": "{desc} |{bar}| {n:>4} / {total:>4} {rate_fmt:>9}",
    "unit": "clip",
}
PORT = 8123
# `ModelInfo::speed` compares models on one machine, relative to one model; its doc names both.
SPEED_BASE = "whisper-turbo"
ON_ANE = ("Parakeet", "GigaAM", "Cohere")
# Of those, the models without a Neural Engine program, as `ModelInfo::neural_engine` has it.
OFF_ANE = ("cohere-v2",)
# The Neural Engine's window, in seconds: longer audio is cut at pauses into pieces that fit.
ANE_WINDOW_S = 15
# Its F16 tips a model's near-ties either way, so the GPU isn't the truth: both are held to the
# reference. Within the window the Neural Engine's rate may lie this many points above the GPU's,
# or 3 times the noise of those near-ties when that is more: on a set, and over a model's sets.
ANE_MARGIN, ANE_POOLED = 0.1, 0.05
# A sign test of the clips where the Neural Engine is worse against those where it is better: over
# a model's sets it fails below the first p, and on a set it is printed below the second.
ANE_FAILS, ANE_LEANS = 0.01, 0.1
BAR = {
    "unit": "B",
    "unit_scale": True,
    "ncols": 80,
    "bar_format": "{desc} |{bar}| {n_fmt:>6} / {total_fmt:>6} {rate_fmt:>10}",
}

LIBRISPEECH = "https://www.openslr.org/resources/12/{}.tar.gz"
SPLITS = ["test-clean", "test-other"]
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REV}/data"
# wavo's language codes that FLEURS has, and its folder for each.
FOLDERS = (
    "af_za am_et ar_eg as_in az_az be_by bg_bg bn_in bs_ba ca_es cs_cz cy_gb da_dk de_de "
    "el_gr en_us es_419 et_ee fa_ir fi_fi fr_fr gl_es gu_in ha_ng he_il hi_in hr_hr hu_hu "
    "hy_am id_id is_is it_it ja_jp ka_ge kk_kz km_kh kn_in ko_kr ky_kg lb_lu ln_cd lo_la "
    "lt_lt lv_lv mi_nz mk_mk ml_in mn_mn mr_in ms_my mt_mt my_mm ne_np nl_nl oc_fr pa_in pl_pl "
    "ps_af pt_br ro_ro ru_ru sd_in sk_sk sl_si sn_zw so_so sr_rs sv_se sw_ke ta_in te_in "
    "tg_tj th_th tr_tr uk_ua ur_pk uz_uz vi_vn yo_ng "
)
FLEURS_DIR = {x.split("_")[0]: x for x in FOLDERS.split()} | {
    "fil": "fil_ph",
    "jw": "jv_id",
    "no": "nb_no",
    "yue": "yue_hant_hk",
    "zh": "cmn_hans_cn",
}
# FLEURS clips cut short in the archive itself: their WAV header promises more than is there.
BROKEN = {"4248701110553593570.wav"}  # ar
# Written without spaces between words: the rate counts characters.
BY_CHARACTER = {"zh", "yue", "ja", "th", "lo", "my", "km"}

SCORES = """\
// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Generated by `scripts/wer.py scores` from results/wer-*.json: don't edit, run it again.
#![allow(clippy::approx_constant)] // a rate of 3.14 is no pi

/// Model, then each language and its `ModelInfo::wer`.
#[rustfmt::skip]
pub(super) static WER: &[(&str, &[(&str, f32)])] = &[
{rates}
];

/// Model and `ModelInfo::speed`.
#[rustfmt::skip]
pub(super) static SPEED: &[(&str, f32)] = &[
{speeds}
];
"""

english = EnglishTextNormalizer()


def models() -> dict[str, dict]:
    """`hub::MODELS`: each model's languages and family, so this list can't drift from wavo's."""
    source = (REPO / "src" / "hub" / "mod.rs").read_text(encoding="utf-8")
    lists = {
        name: re.findall(r'"([^"]+)"', body)
        for name, body in re.findall(r"static (\w+): &\[&str\] =\s*&\[(.*?)\];", source, re.S)
    }
    for name, mod, const in re.findall(
        r"static (\w+): &\[&str\] = &crate::(\w+)::(\w+);", source
    ):
        other = (REPO / "src" / mod / "mod.rs").read_text(encoding="utf-8")
        if m := re.search(rf"const {const}: \[&str; \d+\] = \[(.*?)\];", other, re.S):
            lists[name] = re.findall(r'"([^"]+)"', m.group(1))
    found = re.findall(r'ModelInfo \{ name: "([^"]+)".*?langs: (\w+),.*?family: "([^"]+)"', source)
    return {name: {"langs": lists[langs], "family": family} for name, langs, family in found}


def sets_of(lang: str) -> list[str]:
    """The test sets of a language."""
    fleurs = [f"fleurs-{lang}"] if lang in FLEURS_DIR else []
    return [*SPLITS, *fleurs] if lang == "en" else fleurs


def fetch(client: httpx.Client, url: str, to: Path, bar: tqdm):
    """`url` into `to`, continuing what an earlier try left there."""
    for attempt in range(5):
        have = to.stat().st_size if to.exists() else 0
        headers = {"Accept-Encoding": "identity", **({"Range": f"bytes={have}-"} if have else {})}
        try:
            with client.stream("GET", url, headers=headers) as r:
                if r.status_code == 416:  # nothing past `have`: it is all there
                    return

                r.raise_for_status()
                with open(to, "ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_raw(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))

            return
        except httpx.TransportError:
            if attempt == 4:
                raise

            time.sleep(5)


def archive_url(job: str) -> str:
    if job in SPLITS:
        return LIBRISPEECH.format(job)

    return f"{FLEURS}/{FLEURS_DIR[job]}/audio/test.tar.gz"


def size_of(client: httpx.Client, job: str) -> int:
    r = client.head(archive_url(job), headers={"Accept-Encoding": "identity"})
    r.raise_for_status()
    return int(r.headers.get("content-length", 0))


def get_set(client: httpx.Client, job: str, bar: tqdm):
    """A set into its folder; `.done` comes last, after its text."""
    folder = set_folder(job)
    folder.mkdir(parents=True, exist_ok=True)
    tsv = folder / "test.tsv"
    if job not in SPLITS and not tsv.exists():
        r = client.get(f"{FLEURS}/{FLEURS_DIR[job]}/test.tsv")
        r.raise_for_status()
        write_atomic(tsv, r.content)

    archive = folder / "archive.tar.gz"
    fetch(client, archive_url(job), archive, bar)
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")

    archive.unlink()
    (folder / ".done").touch()


def download(args):
    langs = chosen_languages(args)
    get_sets([x for x in SPLITS if "en" in langs] + [x for x in langs if x in FLEURS_DIR])


def get_sets(jobs: list[str]):
    """What is missing of these sets; `run` calls it too, so a language needs no separate step."""
    todo = [x for x in jobs if not (set_folder(x) / ".done").exists()]
    if not todo:
        return

    with httpx.Client(follow_redirects=True, timeout=60) as client:
        with ThreadPoolExecutor(16) as pool:
            size = sum(pool.map(lambda x: size_of(client, x), todo))

        parts = [set_folder(x) / "archive.tar.gz" for x in todo]
        have = sum(x.stat().st_size for x in parts if x.exists())
        with tqdm(total=size, initial=have, **BAR) as bar:
            for n, job in enumerate(todo, len(jobs) - len(todo) + 1):
                bar.set_description_str(f"{n:>2}/{len(jobs)} {job:<10}")
                get_set(client, job, bar)

    print(f"data in {DATA}")


def write_atomic(to: Path, data: bytes):
    part = to.with_suffix(".part")
    part.write_bytes(data)
    part.rename(to)


def set_folder(job: str) -> Path:
    return DATA / job if job in SPLITS else DATA / "fleurs" / job


def clips(dataset: str) -> list[tuple[str, Path, str]]:
    """Each clip of a set: its id, audio file and reference text."""
    if dataset in SPLITS:
        rows = []
        for file in sorted((DATA / dataset).rglob("*.trans.txt")):
            for line in file.read_text().splitlines():
                id, text = line.split(" ", 1)
                rows.append((id, file.parent / f"{id}.flac", text))

        return rows

    folder = DATA / "fleurs" / dataset.removeprefix("fleurs-")
    with open(folder / "test.tsv", newline="", encoding="utf-8") as f:
        # Its `transcription`: the raw one has spoken words in parentheses, gone after normalizing.
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    seen = {}
    for row in rows:
        if row[1] not in BROKEN:
            seen.setdefault(row[1], (row[1], folder / "test" / row[1], row[3]))

    return list(seen.values())


def normalize(text: str, lang: str) -> str:
    if lang == "en":
        return english(text)

    if lang in ("zh", "yue"):  # one script for both sides: models write traditional or simplified
        text = zhconv.convert(text, "zh-cn")

    if lang == "uz":  # oʻ, gʻ and the tutuq belgisi: references write ʻ and ʼ, models often '
        text = re.sub("[ʻʼ‘’'`]", "", text)

    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    kept = (c if unicodedata.category(c)[0] not in "PS" else " " for c in text)
    return " ".join("".join(kept).split())


def tokens(text: str, lang: str) -> list[str]:
    text = normalize(text, lang)
    return list(text.replace(" ", "")) if lang in BY_CHARACTER else text.split()


def edits(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))

    return row[-1]


def rate(pairs: list[tuple[str, str]], lang: str) -> float | None:
    """Errors in percent, over all (reference, text) pairs at once."""
    pairs = [(tokens(ref, lang), tokens(text, lang)) for ref, text in pairs]
    words = sum(len(ref) for ref, _ in pairs)
    return round(100 * sum(edits(ref, x) for ref, x in pairs) / words, 2) if words else None


def post(model: str, file: Path, language: str | None, hotwords: list[str] | None = None) -> dict:
    """One clip through `wavo serve`, with `hotwords` when given: its text, seconds of audio and
    seconds of work."""
    audio = file.read_bytes()
    fields = {"model": model, "response_format": "verbose_json"}
    if hotwords is not None:
        fields["hotwords"] = "\n".join(hotwords)

    start = time.perf_counter()
    r = httpx.post(
        f"http://127.0.0.1:{PORT}/v1/audio/transcriptions",
        data=fields | ({"language": language} if language else {}),
        files={"file": (file.name, audio)},
        timeout=600,
    )
    spent = time.perf_counter() - start
    r.raise_for_status()
    x = r.json()
    return {"text": x["text"], "audio_s": x["duration"], "time_s": round(spent, 4)}


def texts_of(backend: str, model: str, dataset: str) -> Path:
    return WORK / "texts" / backend / model / f"{dataset}.jsonl"


def serve(model: str, backend: str) -> subprocess.Popen:
    """`wavo serve` with the model loaded, once it answers. Its log goes to a file, off the bars."""
    log = open(WORK / "serve.log", "a")
    cmd = [str(WAVO), "serve", model, "--port", str(PORT), "--backend", backend, "-y"]
    env = {k: v for k, v in os.environ.items() if k != "WAVO_API_KEY"}  # requests send no key
    server = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
    for _ in range(1800):
        if server.poll() is not None:
            sys.exit(f"wavo serve {model} stopped with code {server.returncode}: see {log.name}")

        try:
            httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return server
        except httpx.TransportError:
            time.sleep(1)

    server.terminate()
    sys.exit(f"wavo serve {model} didn't start: see {log.name}")


def transcribe(
    model: str,
    info: dict,
    dataset: str,
    lang: str,
    name: str,
    backend: str,
    lists: dict[str, list[str]] | None = None,
    variant: str = "",
) -> tuple[int, int]:
    """Every clip of a set not done yet, each saved as it comes, with its hotwords from `lists`
    into the texts of `variant`; how many failed and how many it timed."""
    file = texts_of(backend, model, dataset + variant)
    file.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in file.read_text().splitlines()} if file.exists() else set()
    told = info["family"] in ("Whisper", "Cohere", "Qwen3-ASR")
    takes_language = told and not model.endswith(".en")
    failed = 0
    with open(file, "a", encoding="utf-8") as out:
        todo = [x for x in clips(dataset) if x[0] not in done]
        language = lang if takes_language else None
        try:
            if todo:
                post(model, todo[0][1], language)  # the first call is slower: out of the times
        except httpx.HTTPStatusError:
            pass  # its clip fails below, in the count

        for id, audio, _ in tqdm(todo, desc=name, leave=False, **CLIP_BAR):
            try:
                row = post(model, audio, language, lists[id] if lists else None)
            except (httpx.HTTPStatusError, KeyError, ValueError) as e:  # this clip, not the server
                tqdm.write(f"{model} {id}: {e}")
                failed += 1
                continue

            out.write(json.dumps({"id": id} | row, ensure_ascii=False) + "\n")
            out.flush()

    return failed, len(todo) - failed


def score(model: str, dataset: str, lang: str, backend: str) -> list[dict]:
    """The rows of a set: all clips, and for Russian those without digits in the reference."""
    file = texts_of(backend, model, dataset)
    texts, audio_s, time_s = {}, 0.0, 0.0
    for line in file.read_text().splitlines():
        row = json.loads(line)
        texts[row["id"]] = row["text"]
        audio_s += row["audio_s"]
        time_s += row["time_s"]

    refs = clips(dataset)
    pairs = [(ref, texts[id]) for id, _, ref in refs if id in texts]
    row = {"model": model, "backend": backend, "dataset": dataset, "language": lang}
    row |= {"metric": "cer" if lang in BY_CHARACTER else "wer", "clips": len(pairs)}
    row["missing"] = len(refs) - len(pairs)
    row |= {"audio_s": round(audio_s, 1), "time_s": round(time_s, 2)}
    row["speed"] = round(audio_s / time_s, 1) if time_s else None
    rows = [row | {"rate": rate(pairs, lang)}]
    if lang == "ru":
        plain = [x for x in pairs if not re.search(r"\d", x[0])]
        no_digits = {
            "dataset": f"{dataset} no digits",
            "clips": len(plain),
            "rate": rate(plain, lang),
        }
        rows.append({k: v for k, v in row.items() if "_s" not in k and k != "speed"} | no_digits)

    return rows


def written(text: str) -> list[str]:
    """Words as written, case and punctuation kept, with one way to write quotes and dashes."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[«»„“”]", '"', text)
    text = re.sub("[‘’`]", "'", text)
    text = re.sub("[–—]", "-", text)
    return re.sub(r"\s*-\s+", " - ", text).split()


def as_written(dataset: str) -> dict[str, str]:
    """A FLEURS set's transcripts with their case and punctuation; LibriSpeech has neither."""
    if dataset in SPLITS:
        return {}

    folder = DATA / "fleurs" / dataset.removeprefix("fleurs-")
    with open(folder / "test.tsv", newline="", encoding="utf-8") as f:
        return {x[1]: x[2] for x in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


def against_gpu(model: str, dataset: str, lang: str) -> dict | str:
    """The Neural Engine's texts of a set and the GPU's, both against the reference, or why they
    can't be: the GPU's lack clips. On the clips within the window: how many are the same and how
    many differ only in punctuation or case, and per measure (`words` as the rate counts them,
    `written` with case and punctuation, FLEURS only) each clip's edits on the Neural Engine minus
    on the GPU (`d`), the reference's words (`n`), both sides' edits, and on how many clips the
    Neural Engine is worse and better (`lean`). Past the window, both rates."""

    def read(file: Path) -> dict[str, dict]:
        return {x["id"]: x for x in map(json.loads, file.read_text().splitlines())}

    file, refs = texts_of("gpu", model, dataset), clips(dataset)
    gpu = read(file) if file.exists() else {}
    if lacking := sum(id not in gpu for id, _, _ in refs):
        return f"the GPU's texts lack {lacking} of {len(refs)} clips: run without --backend first"

    ane, raw = read(texts_of("ane", model, dataset)), as_written(dataset)
    both = [
        (gpu[id]["audio_s"], id, ref, ane[id]["text"], gpu[id]["text"])
        for id, _, ref in refs
        if id in ane
    ]
    measures = {"words": lambda t: tokens(t, lang)} | ({"written": written} if raw else {})
    x = {"clips": 0, "same": 0, "punctuation": 0, "long": 0}
    x["measures"] = {k: {"d": [], "n": 0, "ane": 0, "gpu": 0, "lean": [0, 0]} for k in measures}
    for seconds, id, ref, a, g in both:
        if seconds > ANE_WINDOW_S:
            continue

        x["clips"] += 1
        x["same"] += a == g
        x["punctuation"] += a != g and tokens(a, lang) == tokens(g, lang)
        for k, split in measures.items():
            r = split(raw[id] if k == "written" else ref)
            ea, eg, m = edits(r, split(a)), edits(r, split(g)), x["measures"][k]
            m["d"].append(ea - eg)
            m["n"], m["ane"], m["gpu"] = m["n"] + len(r), m["ane"] + ea, m["gpu"] + eg
            if ea != eg:
                m["lean"][ea < eg] += 1

    long = [(ref, a, g) for seconds, _, ref, a, g in both if seconds > ANE_WINDOW_S]
    if long:
        x["long"] = len(long)
        x["long_ane"] = rate([(ref, a) for ref, a, _ in long], lang)
        x["long_gpu"] = rate([(ref, g) for ref, _, g in long], lang)

    return x


def pooled(sets: list[dict]) -> dict:
    """`against_gpu`'s numbers over a model's sets, without the rates past the window."""
    out = {k: sum(x[k] for x in sets) for k in ("clips", "same", "punctuation")} | {"long": 0}
    out["measures"] = {}
    for k in dict.fromkeys(k for x in sets for k in x["measures"]):
        ms = [x["measures"][k] for x in sets if k in x["measures"]]
        m = {f: sum(y[f] for y in ms) for f in ("n", "ane", "gpu")}
        m |= {
            "d": [d for y in ms for d in y["d"]],
            "lean": [sum(y["lean"][i] for y in ms) for i in (0, 1)],
        }
        out["measures"][k] = m

    return out


def held(x: dict, floor: float, leans: bool) -> tuple[list[str], list[str]]:
    """Lines on `against_gpu`'s or `pooled`'s numbers, and what fails: a rate more than `floor`
    or 3 times its noise above the GPU's, and with `leans`, a sign test below `ANE_FAILS`."""
    differ = x["clips"] - x["same"] - x["punctuation"]
    lines = [
        f"within {ANE_WINDOW_S} s, {x['clips']} clips: {differ} differ in words, "
        f"{x['punctuation']} in punctuation or case only"
    ]
    off = []
    for k, m in x["measures"].items():
        n = m["n"] or 1
        delta, noise = 100 * sum(m["d"]) / n, 100 * math.sqrt(sum(d * d for d in m["d"])) / n
        bound = max(floor, 3 * noise)
        worse, better = m["lean"]
        p = sum(math.comb(worse + better, i) for i in range(worse, worse + better + 1))
        p /= 2 ** (worse + better)
        line = f"{k}: ane {100 * m['ane'] / n:.2f}, gpu {100 * m['gpu'] / n:.2f}"
        line += f", {delta:+.2f} of {bound:.2f}; worse/better on {worse}/{better} clips"
        lines.append(line + (f", p {p:.3f}" if p < ANE_LEANS else ""))
        if delta > bound:
            off.append(f"{k} {delta:+.2f} of {bound:.2f}")
        if leans and p < ANE_FAILS:
            off.append(f"worse in {k} on {worse}/{better} clips, p {p:.3f}")

    if x["long"]:
        lines.append(f"{x['long']} longer, cut: ane {x['long_ane']:.2f}, gpu {x['long_gpu']:.2f}")

    return lines, off


def machine() -> str:
    """What a results file is named after: `mac-air-m5`, `mac-pro-m5-pro`, `linux-x86-64`."""
    if sys.platform != "darwin":
        name = f"{platform.system()} {platform.machine()}"
    else:
        cmd = ["system_profiler", "SPHardwareDataType"]
        info = subprocess.run(cmd, capture_output=True, text=True).stdout
        model, chip = re.search(r"Model Name: (.+)", info)[1], re.search(r"Chip: (.+)", info)[1]
        name = f"{model} {chip}".replace("MacBook", "Mac").replace("Apple ", "")

    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def chip() -> str:
    if sys.platform == "darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    return platform.processor() or platform.machine()


def chosen_models(args) -> dict[str, dict]:
    known = models()
    names = list(known) if args.models == "all" else args.models.split(",")
    bad = [x for x in names if x not in known]
    if bad:
        sys.exit(f"unknown model {', '.join(bad)}")

    return {x: known[x] for x in names}


def chosen_languages(args) -> list[str]:
    every = {x for m in models().values() for x in m["langs"]}
    names = every if args.languages == "all" else set(args.languages.split(","))
    if bad := sorted(names - every):
        sys.exit(f"no model takes {', '.join(bad)}")

    return sorted(names)


def key(row: dict) -> tuple[str, str | None, str]:
    """A report row's model, backend and set: rows from before backends had none."""
    return row["model"], row.get("backend"), row["dataset"]


def run(args):
    models_chosen = chosen_models(args)
    langs = chosen_languages(args)
    if args.clean:
        print("--clean deletes the saved texts of these models and starts over:")
        print("".join(f"  {x}\n" for x in models_chosen), end="")
        if input("Type yes to go on: ") != "yes":
            sys.exit("--clean not confirmed: run without it to continue, or type yes")

    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", "wavo"], cwd=REPO, check=True
    )
    rows, failed, plan, past, cached = [], 0, {}, [], set()
    backend = args.backend
    if backend == "ane":
        on = lambda k, v: v["family"] in ON_ANE and k not in OFF_ANE
        models_chosen = {k: v for k, v in models_chosen.items() if on(k, v)}

    chosen = models_chosen.items()
    for model, info in chosen:
        work = [(d, x) for x in info["langs"] if x in langs for d in sets_of(x)]
        plan[model] = [(d, x) for d, x in work if d.startswith("fleurs") or not args.fleurs]

    get_sets(list(dict.fromkeys(d.removeprefix("fleurs-") for w in plan.values() for d, _ in w)))
    total, n = sum(len(x) for x in plan.values()), 0
    width = max((len(f"{m} {d}") for m, work in plan.items() for d, _ in work), default=0)
    for model, info in chosen:
        if not plan[model]:
            continue

        if backend == "ane":  # prepares it: the Neural Engine won't load a model that isn't
            subprocess.run([str(WAVO), "pull", model], check=True, capture_output=True)

        server = serve(model, backend)
        sets = []
        try:
            for dataset, lang in plan[model]:
                if args.clean:
                    texts_of(backend, model, dataset).unlink(missing_ok=True)

                n += 1
                name = f"{n:>2}/{total} {f'{model} {dataset}':<{width}}"
                bad, timed = transcribe(model, info, dataset, lang, name, backend)
                failed += bad
                scored = score(model, dataset, lang, backend)
                if not timed:
                    cached |= {(model, backend, x["dataset"]) for x in scored}

                rows += scored
                x = next(r for r in reversed(rows) if r["dataset"] == dataset)
                rate, speed = x["rate"] or 0, x["speed"] or 0
                print(f"{name}  {x['metric']} {rate:>5.2f}  {speed:>6.1f}x  {x['clips']:>4} clips")
                if backend == "ane":
                    pad = " " * (len(name) + 2)
                    x = against_gpu(model, dataset, lang)
                    if isinstance(x, str):
                        print(f"{pad}{x}")
                        past.append(f"{model} {dataset}: {x}")
                        continue

                    lines, off = held(x, ANE_MARGIN, leans=False)
                    print("".join(f"{pad}{line}\n" for line in lines), end="")
                    past += [f"{model} {dataset}: {x}" for x in off]
                    sets.append(x)
        finally:
            server.terminate()
            server.wait()

        if sets:
            lines, off = held(pooled(sets), ANE_POOLED, leans=True)
            print(f"{model} over {len(sets)} sets:")
            print("".join(f"  {line}\n" for line in lines), end="")
            past += [f"{model}: {x}" for x in off]

    if not rows:
        sys.exit("these models take none of these languages")

    version = subprocess.run(
        [str(WAVO), "--version"], capture_output=True, text=True
    ).stdout.strip()
    name = machine()
    date = datetime.now(UTC).date().isoformat()
    report = {"wavo": version, "machine": name, "chip": chip(), "date": date}
    out = REPO / "results" / f"wer-{name}.json"
    out.parent.mkdir(exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else {"rows": []}
    stamp, now = {"wavo": old.get("wavo"), "date": old.get("date")}, {"wavo": version, "date": date}
    before = {key(x): stamp | x for x in old["rows"] if "backend" in x}
    measured = {key(x) for x in rows}
    kept = [x for k, x in before.items() if k not in measured]
    # Each row keeps the build and day its clips were timed on, and a set read back from saved
    # texts its old row's: `scores` ranks rows and groups runs by when they were measured.
    rows = [
        x | ({k: before[key(x)][k] for k in now} if key(x) in cached & before.keys() else now)
        for x in rows
    ]
    out.write_text(json.dumps(report | {"rows": kept + rows}, ensure_ascii=False, indent=2) + "\n")
    print(out)
    if failed:
        sys.exit(f"{failed} clips failed: run it again to retry them")

    if past:
        sys.exit("the Neural Engine is off the GPU (AGENTS.md):\n" + "\n".join(past))


def write_scores(args):
    """`src/hub/scores.rs`: FLEURS rates from every machine, the newest row winning a clash, and
    each model's speed as a multiple of `SPEED_BASE`'s. A run (a machine's rows of one build on one
    day) rates its models against `SPEED_BASE` when it has it, else against a model already rated:
    the one closest in speed, as a fanless laptop slows the heavy `SPEED_BASE` far more than a light
    model. Fewest steps from `SPEED_BASE` first, then the newest run. So any machine adds models
    once it runs them next to one in the table, on a set they share."""
    reports = [json.loads(x.read_text()) for x in (REPO / "results").glob("wer-*.json")]
    reports.sort(key=lambda x: x["date"])
    for report in reports:
        for row in report["rows"]:  # rows from before rows had their own
            row.setdefault("date", report["date"])
            row.setdefault("wavo", report["wavo"])

    rates = {}
    for row in sorted((x for r in reports for x in r["rows"]), key=lambda x: x["date"]):
        fleurs = row["dataset"] == f"fleurs-{row['language']}"
        if row["backend"] == "gpu" and not row["missing"] and fleurs and row["rate"] is not None:
            rates[row["model"], row["language"]] = row["rate"]

    runs = {}
    for report in reports:
        for x in report["rows"]:
            if x["backend"] == "gpu" and not x["missing"] and x.get("time_s"):
                run = runs.setdefault((report["machine"], x["wavo"], x["date"]), {})
                run.setdefault(x["model"], {})[x["dataset"]] = x

    def speed(rows: list[dict]) -> float:
        return sum(x["audio_s"] for x in rows) / sum(x["time_s"] for x in rows)

    ratios = {SPEED_BASE: 1.0}
    while True:
        found = {}
        for (_, _, day), run in runs.items():
            rated = [x for x in run if x in ratios]
            for model in (x for x in run if x not in ratios):
                for other in rated:
                    ours, theirs = run[model], run[other]
                    shared = ours.keys() & theirs.keys()
                    if not shared:
                        continue

                    x = speed([ours[d] for d in shared]) / speed([theirs[d] for d in shared])
                    option = (day, -abs(math.log(x)), ratios[other] * x)
                    found[model] = max(found.get(model, option), option)

        if not found:
            break

        ratios |= {model: x[-1] for model, x in found.items()}

    if len(ratios) == 1:
        sys.exit(f"no {SPEED_BASE} rows: speed has nothing to compare with")

    rate_rows = []
    for model in sorted({m for m, _ in rates}):
        # Past 100 the model makes up more words than were said: just "doesn't work", for apps.
        pairs = [
            f'("{lang}", {min(x, 100.0)})' for (m, lang), x in sorted(rates.items()) if m == model
        ]
        lines = [", ".join(pairs[i : i + 6]) + "," for i in range(0, len(pairs), 6)]
        rate_rows.append(f'  ("{model}", &[\n' + "\n".join(f"    {x}" for x in lines) + "\n  ]),")
    speed_rows = [f'  ("{m}", {round(x, 1)}),' for m, x in sorted(ratios.items())]
    out = REPO / "src" / "hub" / "scores.rs"
    out.write_text(SCORES.format(rates="\n".join(rate_rows), speeds="\n".join(speed_rows)))
    print(f"{out}: {len(rates)} rates, {len(speed_rows)} speeds")


# Hotwords per clip, and the language's most common words: those outside are rare.
HOTWORDS, COMMON = 100, 5000
HOTWORD_VARIANTS = ("", "+own", "+distractors")


def bare(word: str) -> str:
    """`word` without the punctuation and symbols at its ends."""
    while word and unicodedata.category(word[0])[0] in "PS":
        word = word[1:]

    while word and unicodedata.category(word[-1])[0] in "PS":
        word = word[:-1]

    return word


def rare_words(dataset: str, lang: str) -> dict[str, list[str]]:
    """Per clip, the words of its transcript as written that are rare: outside the language's
    `COMMON` most common (wordfreq), one word once normalized, letters and no digits."""
    import wordfreq

    common = {normalize(x, lang) for x in wordfreq.top_n_list(lang, COMMON)}
    raw, out = as_written(dataset), {}
    for id, _, _ in clips(dataset):
        words = []
        for word in map(bare, raw[id].split()):
            t = tokens(word, lang)
            if len(t) == 1 and t[0] not in common and t[0].isalpha() and word not in words:
                words.append(word)

        out[id] = words

    return out


def hotword_lists(dataset: str, lang: str, size: int) -> dict[str, dict[str, list[str]]]:
    """Per variant and clip its hotwords: `+own` the clip's rare words, then others' up to `size`;
    `+distractors` `size` rare words of other clips, none in its transcript. Others' words are
    drawn the same way on every run."""
    rare = rare_words(dataset, lang)
    pool = {}
    for words in rare.values():
        for word in words:
            pool.setdefault(tokens(word, lang)[0], word)

    own, distractors = {}, {}
    for id, _, ref in clips(dataset):
        heard = set(tokens(ref, lang))
        others = [pool[k] for k in sorted(pool) if k not in heard]
        random.Random(id).shuffle(others)
        own[id] = rare[id] + others[: max(0, size - len(rare[id]))]
        distractors[id] = others[:size]

    return {"": {}, "+own": own, "+distractors": distractors}


def align(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """The word pairs of a least-edits alignment, `None` on the side an insertion or a deletion
    lacks."""
    d = [[i + j if not i * j else 0 for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
    for i, x in enumerate(ref, 1):
        for j, y in enumerate(hyp, 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (x != y))

    i, j, out = len(ref), len(hyp), []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1

    return out[::-1]


def hotword_counts(ref: list[str], hyp: list[str], rare: set[str], listed: set[str]) -> dict:
    """One clip's counts: words and edits, those on the rare words (by the reference's word, an
    insertion by its own) and on the others, rare words written right, and list words written
    that the reference lacks."""
    c = dict.fromkeys(["words", "edits", "b_words", "b_edits", "u_words", "u_edits"], 0)
    c |= {"hits": 0, "false": 0}
    for r, h in align(ref, hyp):
        side = "b" if (r if r is not None else h) in rare else "u"
        c[f"{side}_edits"] += r != h
        if r is not None:
            c[f"{side}_words"] += 1
            c["hits"] += r == h and side == "b"

    c["words"], c["edits"] = len(ref), c["b_edits"] + c["u_edits"]
    c["false"] = sum(h in listed and h not in ref for h in hyp)
    return c


def percent(part: int, whole: int) -> float | None:
    """`part` of `whole` in percent, `None` of nothing."""
    return round(100 * part / whole, 2) if whole else None


def bootstrap(pairs: list[tuple[int, int, int]], rounds: int = 2000) -> tuple[float, float]:
    """The 95% interval of the change in the rate, in points, over clips of (words, edits before,
    edits after), resampled with a fixed seed."""
    rng, n, out = random.Random(0), len(pairs), []
    for _ in range(rounds):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        words = sum(x[0] for x in sample) or 1
        out.append(100 * sum(x[2] - x[1] for x in sample) / words)

    out.sort()
    return out[int(0.025 * rounds)], out[int(0.975 * rounds) - 1]


def hotword_rows(model: str, dataset: str, lang: str, backend: str, lists: dict) -> list[dict]:
    """The rows of a set: per half and variant the rates, recall, false list words and changed
    clips, and for distractors the interval of the rate's change."""
    refs = {id: tokens(ref, lang) for id, _, ref in clips(dataset)}
    rare = {
        id: {tokens(w, lang)[0] for w in words} for id, words in rare_words(dataset, lang).items()
    }
    texts = {}
    for variant in HOTWORD_VARIANTS:
        file = texts_of(backend, model, dataset + variant)
        rows = map(json.loads, file.read_text().splitlines()) if file.exists() else []
        texts[variant] = {x["id"]: tokens(x["text"], lang) for x in rows}

    # Halves by sentence, which FLEURS has read by several speakers.
    order = {}
    for id, _, ref in clips(dataset):
        order.setdefault(ref, len(order))

    half_of = {id: ("dev", "test")[order[ref] % 2] for id, _, ref in clips(dataset)}
    ids = [id for id in refs if all(id in t for t in texts.values())]
    rows = []
    for half in ("dev", "test"):
        picked = [id for id in ids if half_of[id] == half]
        per = {}
        for variant in HOTWORD_VARIANTS:
            # Without a list, false words are those of the distractors written anyway.
            listed = lists[variant or "+distractors"]
            per[variant] = {
                id: hotword_counts(
                    refs[id], texts[variant][id], rare[id], {tokens(w, lang)[0] for w in listed[id]}
                )
                for id in picked
            }

        for variant in HOTWORD_VARIANTS:
            c = {k: sum(x[k] for x in per[variant].values()) for k in per[variant][picked[0]]}
            row = {"model": model, "backend": backend, "dataset": dataset, "half": half}
            row |= {"hotwords": variant.removeprefix("+") or "none", "clips": len(picked)}
            row |= {"rare": c["b_words"], "wer": percent(c["edits"], c["words"])}
            row |= {"b_wer": percent(c["b_edits"], c["b_words"])}
            row |= {"u_wer": percent(c["u_edits"], c["u_words"])}
            row |= {"recall": percent(c["hits"], c["b_words"])}
            row["false_per_1000"] = round(1000 * c["false"] / c["words"], 2)
            row["changed"] = sum(texts[variant][id] != texts[""][id] for id in picked)
            if variant == "+distractors":
                pairs = [
                    (x["words"], per[""][id]["edits"], x["edits"]) for id, x in per[variant].items()
                ]
                row["wer_change_95"] = [round(x, 3) for x in bootstrap(pairs)]

            rows.append(row)

    return rows


def run_hotwords(args):
    models_chosen = chosen_models(args)
    langs = chosen_languages(args)
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", "wavo"], cwd=REPO, check=True
    )
    rows = []
    for model, info in models_chosen.items():
        sets = [(f"fleurs-{x}", x) for x in info["langs"] if x in langs and x in FLEURS_DIR]
        sets = [x for x in sets if x[1] not in BY_CHARACTER]
        if not sets:
            continue

        get_sets([d.removeprefix("fleurs-") for d, _ in sets])
        server = serve(model, args.backend)
        try:
            for dataset, lang in sets:
                lists = hotword_lists(dataset, lang, args.size)
                for variant in HOTWORD_VARIANTS:
                    name = f"{model} {dataset}{variant}"
                    bad, _ = transcribe(
                        model, info, dataset, lang, name, args.backend, lists[variant], variant
                    )
                    if bad:
                        sys.exit(f"{name}: {bad} clips failed: run it again to retry them")

                rows += hotword_rows(model, dataset, lang, args.backend, lists)
        finally:
            server.terminate()
            server.wait()

    if not rows:
        sys.exit("these models take none of these languages")

    print(f"{'model, set, half':<34} {'hotwords':<11} {'wer':>6} {'b-wer':>6} {'u-wer':>6}", end="")
    print(f" {'recall':>6} {'false':>5} {'changed':>7}  change, 95%")
    for x in rows:
        name = f"{x['model']} {x['dataset']} {x['half']}"
        interval = x.get("wer_change_95")
        interval = f"  {interval[0]:+.2f} to {interval[1]:+.2f}" if interval else ""
        cells = [x["wer"], x["b_wer"], x["u_wer"], x["recall"]]
        print(f"{name:<34} {x['hotwords']:<11}", "".join(f" {v or 0:>6.2f}" for v in cells), end="")
        print(f" {x['false_per_1000']:>5.2f} {x['changed']:>7}{interval}")

    version = subprocess.run([str(WAVO), "--version"], capture_output=True, text=True)
    report = {"wavo": version.stdout.strip(), "machine": machine(), "chip": chip()}
    report |= {"date": datetime.now(UTC).date().isoformat(), "size": args.size, "rows": rows}
    out = REPO / "results" / f"hotwords-{machine()}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(out)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    x = sub.add_parser("download")
    x.add_argument("--languages", default=LANGUAGES, help="comma-separated codes, or all")
    x.set_defaults(fn=download)

    x = sub.add_parser("run")
    x.add_argument("--models", default=MODELS, help="comma-separated wavo names, or all")
    x.add_argument("--languages", default=LANGUAGES, help="comma-separated codes, or all")
    x.add_argument("--backend", choices=["gpu", "ane"], default="gpu")
    x.add_argument("--fleurs", action="store_true", help="FLEURS only, without LibriSpeech")
    x.add_argument(
        "--clean", action="store_true", help="start these models and sets over: old texts go"
    )
    x.set_defaults(fn=run)

    x = sub.add_parser("scores")
    x.set_defaults(fn=write_scores)

    x = sub.add_parser("hotwords")
    x.add_argument("--models", default="parakeet-v3,gigaam-v3", help="comma-separated, or all")
    x.add_argument("--languages", default="en,ru", help="comma-separated codes, or all")
    x.add_argument("--backend", choices=["gpu", "ane"], default="gpu")
    x.add_argument("--size", type=int, default=HOTWORDS, help="terms per clip's list")
    x.set_defaults(fn=run_hotwords)

    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        sys.exit("\nstopped: run it again to continue")
    except Exception as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
