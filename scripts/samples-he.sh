#!/bin/sh
# Usage: scripts/samples-he.sh (or make samples-he)
#
# The test clips transcribe.cpp's samples/ lacks, into 3rd/samples/ (gitignored): two utterances of
# the Google FLEURS he_il test split and one of ru_ru (CC-BY-4.0), taken from the start of their
# audio archives at a pinned revision and stored as 16 kHz mono PCM16 like transcribe.cpp's samples.
# Needs curl and ffmpeg; does nothing when the clips are there.
set -eu
rev=70bb2e84b976b7e960aa89f1c648e09c59f894dd
dir=3rd/samples
# Split, name and FLEURS utterance id: 11.3 s, 29.9 s with Latin names in it, and 9.2 s with a
# product name (hotwords).
clips="he_il:he-short:10062352599179116465 he_il:he-long:10263266185176824960
  ru_ru:ru-wild-card:10128565049419377161"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for c in $clips; do
  split=${c%%:*} rest=${c#*:}
  name=${rest%%:*} id=${rest#*:}
  [ -f "$dir/$name.wav" ] && continue
  # Each clip is in the first 12 MB of its split's archive (387 MB for he_il). Unpacking the
  # cut-off archive fails at its end, after the clip: the check below catches one still missing.
  if [ ! -f "$tmp/$split.tar" ]; then
    url=https://huggingface.co/datasets/google/fleurs/resolve/$rev/data/$split/audio/test.tar.gz
    curl -fsSL -r 0-11999999 -o "$tmp/head.tar.gz" "$url"
    gzip -dc < "$tmp/head.tar.gz" > "$tmp/$split.tar" 2> /dev/null || true
  fi

  mkdir -p "$dir" "$tmp/$split"
  tar -xf "$tmp/$split.tar" -C "$tmp/$split" "test/$id.wav" 2> /dev/null || true
  [ -f "$tmp/$split/test/$id.wav" ] || { echo "$id.wav is not in the archive's head" >&2; exit 1; }
  # A failed conversion must not leave a clip that the check above takes as done.
  ffmpeg -v error -y -i "$tmp/$split/test/$id.wav" -ar 16000 -ac 1 -c:a pcm_s16le -map_metadata -1 \
    -bitexact -f wav "$dir/.$name.wav.part"
  mv "$dir/.$name.wav.part" "$dir/$name.wav"
done
