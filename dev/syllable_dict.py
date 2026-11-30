#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          syllable_dict.py
@brief         syllable dictionary from the train note files: word -> the split the annotators use most
@author        paradigm

pyphen (hunspell / TeX patterns) splits words for typesetting: the English patterns leave "okay", "alone", "away",
"over" or "ready" in one piece and find only about half of the in-word splits of the note files. The note files of
the train split hold the splits that singers and annotators use; this script collects them per language:

    python dev/syllable_dict.py [--list dev/lists/pitchnet/train.txt] [--out dev/data/syllable_dict.json]

Words are normalised to lower case letters (apostrophes, digits and punctuation removed; the same function as
timing_baseline_ctc.py --syllables dict uses); per word the most frequent split and how often the word occurs.
Only the train split is used, so val / test stay unseen. The result is part of the repository
(dev/data/syllable_dict.json, see THIRD_PARTY_NOTICES.md).
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))

from timing_eval import Song, language_code  # noqa: E402

LANGUAGES = ("en", "de")


def dict_key(text: str) -> str:
    """ lower case letters of a word or syllable (the key of the dictionary) """
    return "".join(c for c in text.lower() if c.isalpha())


def song_words(path: str):
    """ (language, [[syllable keys of a word], ...]) of a note file; melisma notes belong to their syllable """
    song = Song(path)
    words, cur = [], None
    for syl in song.syllables:
        if syl["key"] is None:
            continue
        part = dict_key(song.syllable_text(syl))
        if syl["word_start"] or cur is None:
            if cur:
                words.append(cur)
            cur = [part]
        else:
            cur.append(part)
    if cur:
        words.append(cur)
    words = [[p for p in w if p] for w in words]
    return language_code(str(song.meta.get("#LANGUAGE", ""))), [w for w in words if w and len(w) <= 12]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default=str(ROOT / "dev" / "lists" / "pitchnet" / "train.txt"))
    ap.add_argument("--out", default=str(ROOT / "dev" / "data" / "syllable_dict.json"))
    args = ap.parse_args()
    counts = {lang: defaultdict(Counter) for lang in LANGUAGES}
    n_songs = 0
    for line in Path(args.list).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            lang, words = song_words(line.strip())
        except Exception:                               # unreadable file: left out
            continue
        if lang not in counts:
            continue
        n_songs += 1
        for w in words:
            counts[lang]["".join(w)]["-".join(w)] += 1
    out = {}
    for lang in LANGUAGES:
        out[lang] = {word: [c.most_common(1)[0][0], sum(c.values())] for word, c in sorted(counts[lang].items())}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("{0} songs: {1} -> {2}".format(n_songs, ", ".join("{0} {1} words".format(k, len(v)) for k, v in out.items()),
                                         args.out))


if __name__ == "__main__":
    main()
