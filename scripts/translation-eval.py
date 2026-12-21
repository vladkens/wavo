#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Validate and score Wavo's small, hand-written Russian-English smoke fixture.

The paired sentences were written for this repository. They are not FLEURS,
FLORES, audio transcripts, or a translation-quality benchmark.

The ``score`` command reads prediction TSV rows with columns ``id``, ``ru``,
and ``en``. It requires exactly one non-empty prediction per fixture ID in
each direction. Scoring applies Unicode NFC, lowercases text, and collapses
whitespace. It computes corpus chrF with character n-gram orders 1 through 6,
whitespace excluded, and beta 2. Precision and recall counts are aggregated
across rows before the F-beta calculation. The combined score aggregates both
directions' counts and is not the arithmetic mean of their scores.

    scripts/translation-eval.py check [--fixture PATH]
    scripts/translation-eval.py score PREDICTIONS [--fixture PATH]
"""

import argparse
import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path


FIXTURE = Path(__file__).resolve().parent / "translation/eval-v1.tsv"
FIELDS = ("id", "ru", "en")
MAX_ORDER = 6
BETA = 2


def check(path: Path) -> None:
    rows = read_rows(path)
    for identifier, row in rows.items():
        if any(not row[field].strip() for field in FIELDS[1:]):
            raise ValueError(f"fixture row {identifier!r}: Russian and English text must be non-empty")
    print(f"{path}: {len(rows)} examples valid")


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"expected columns {', '.join(FIELDS)}")

        seen = set()
        rows = {}
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[field] is None for field in FIELDS):
                raise ValueError(f"line {line}: expected three tab-separated fields")
            identifier = row["id"]
            if not identifier or identifier in seen:
                raise ValueError(f"line {line}: missing or duplicate id {identifier!r}")
            seen.add(identifier)
            rows[identifier] = row

    if not rows:
        raise ValueError("fixture has no examples")
    return rows


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def char_counts(text: str, order: int) -> dict[str, int]:
    characters = text.replace(" ", "")
    return Counter(characters[index : index + order] for index in range(len(characters) - order + 1))


def add_counts(total: list[int], reference: str, prediction: str) -> None:
    for order in range(1, MAX_ORDER + 1):
        reference_counts = char_counts(reference, order)
        prediction_counts = char_counts(prediction, order)
        total[0] += sum((reference_counts & prediction_counts).values())
        total[1] += sum(prediction_counts.values())
        total[2] += sum(reference_counts.values())


def score_counts(total: list[int]) -> float:
    matches, prediction_ngrams, reference_ngrams = total
    precision = matches / prediction_ngrams if prediction_ngrams else 0.0
    recall = matches / reference_ngrams if reference_ngrams else 0.0
    beta_squared = BETA * BETA
    if precision + recall == 0:
        return 0.0
    return 100 * (1 + beta_squared) * precision * recall / (beta_squared * precision + recall)


def score(fixture_path: Path, predictions_path: Path) -> None:
    fixture = read_rows(fixture_path)
    predictions = read_rows(predictions_path)
    missing = fixture.keys() - predictions.keys()
    unexpected = predictions.keys() - fixture.keys()
    if missing or unexpected:
        raise ValueError(f"prediction IDs differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    totals = {"ru→en": [0, 0, 0], "en→ru": [0, 0, 0]}
    for identifier, reference in fixture.items():
        prediction = predictions[identifier]
        for direction, field in (("ru→en", "en"), ("en→ru", "ru")):
            text = prediction[field]
            if not text.strip():
                raise ValueError(f"prediction {identifier!r} has an empty {direction} value")
            add_counts(totals[direction], normalized(reference[field]), normalized(text))

    combined = [sum(totals[direction][index] for direction in totals) for index in range(3)]
    print(f"ru→en chrF: {score_counts(totals['ru→en']):.2f}")
    print(f"en→ru chrF: {score_counts(totals['en→ru']):.2f}")
    print(f"combined chrF: {score_counts(combined):.2f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="validate the example fixture")
    check_parser.add_argument("--fixture", type=Path, default=FIXTURE)
    score_parser = subparsers.add_parser("score", help="score predictions against the fixture")
    score_parser.add_argument("predictions", type=Path)
    score_parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()

    try:
        if args.command == "check":
            check(args.fixture)
        else:
            score(args.fixture, args.predictions)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
