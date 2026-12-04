#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          jamendo_eval.py
@brief         JamendoLyrics MultiLang as an independent internal test set of the lyrics alignment (package 4.1)
@author        paradigm

JamendoLyrics MultiLang (Durand et al., ICASSP 2023; HF dataset jamendolyrics/jamendolyrics, 79 songs: 20 English,
20 German, 20 Spanish, 19 French) has word start / end times by independent annotators. The annotations are MIT,
the audio and lyrics are Creative Commons per song (mostly non-commercial): internal evaluation only, never
committed or passed on (user decision 2026-12-01). Download (pinned revision) into dev/results/jamendo/raw:

    python -c "from huggingface_hub import snapshot_download; snapshot_download('jamendolyrics/jamendolyrics',
        repo_type='dataset', revision='de188c963fd4539bc769b3feb83582e5a9595e36', local_dir='dev/results/jamendo/raw')"

prepare writes one reference note file per song (dev/results/jamendo/songs/<song>/notes.txt next to a link to the
mp3): one note per word at the annotated word start, 1 ms beats (#BPM 15000, #GAP 0), the note ends at the word end
(at most at the next word start), pitch 0, a line break after every annotated line; then the split
dev/results/timing_eval/jamendo with timing_eval.py prepare. The rest is the usual tool chain (the lyrics are the
Jamendo lines, the syllables from the dictionary as in make_notes.py; the reference has words only, so only the
word_* / line_* metrics are meaningful; word_aae = AAE and word_p300 = PCO of the literature, means over songs):

    python dev/jamendo_eval.py prepare [--languages en,de]
    python dev/timing_baseline_ctc.py --split jamendo --syllables dict --refine rmvpe --cuenet "" --name pkg1_dict
        (vocals, RMVPE and CTC emission into the cache: package 1 without cuenet)
    python dev/cuenet.py predict --split jamendo --name combo --source dual
    python dev/cuenet.py predict --split jamendo --name kinds --source dual
    python dev/timing_baseline_ctc.py --split jamendo --syllables dict --refine rmvpe --cuenet combo_dual
    python dev/timing_eval.py evaluate --split jamendo dev/results/timing_eval/jamendo/pred/<run> -v
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JAMENDO = ROOT / "dev" / "results" / "jamendo"
LANGS = {"English": "en", "German": "de", "Spanish": "es", "French": "fr"}
BPM = 15000.0                   # 1 ms beats


def write_reference(name: str, meta: dict, raw: Path, dest: Path) -> Path:
    """ the note file of one song from its word annotations (one note per word) """
    words = [w.strip() for w in (raw / "lyrics" / (name + ".words.txt")).read_text(encoding="utf-8").splitlines()
             if w.strip()]
    with (raw / "annotations" / "words" / (name + ".csv")).open(encoding="utf-8") as f:
        ann = list(csv.DictReader(f))
    if len(words) != len(ann):
        raise SystemExit("{0}: {1} words, {2} annotations".format(name, len(words), len(ann)))
    folder = dest / name
    folder.mkdir(parents=True, exist_ok=True)
    mp3 = raw / "mp3" / (name + ".mp3")
    if mp3.stat().st_size < 1024:                       # the HF snapshot stores mp3/<song>.mp3 as a text pointer
        mp3 = (mp3.parent / mp3.read_text(encoding="utf-8").strip()).resolve()   # ../subsets/<lang>/mp3/<song>.mp3
    link = folder / mp3.name
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(mp3, link)
    out = ["#TITLE:{0}".format(meta["Title"]), "#ARTIST:{0}".format(meta["Artist"]),
           "#LANGUAGE:{0}".format(meta["Language"]), "#MP3:{0}".format(mp3.name), "#BPM:{0:g}".format(BPM),
           "#GAP:0"]
    starts = [int(round(float(a["word_start"]) * 1000.0)) for a in ann]
    for i, (w, a) in enumerate(zip(words, ann)):
        end = int(round(float(a["word_end"]) * 1000.0))
        if i + 1 < len(ann):
            end = min(end, starts[i + 1])
        line_end = a["line_end"] not in ("", "nan")
        text = w if line_end or i + 1 == len(ann) else w + " "
        out.append(": {0} {1} 0 {2}".format(starts[i], max(1, end - starts[i]), text))
        if line_end and i + 1 < len(ann):
            out.append("- {0}".format(max(end, starts[i] + 1)))
    out.append("E")
    path = folder / "notes.txt"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def cmd_prepare(args) -> None:
    raw = Path(args.raw)
    langs = set(args.languages.split(","))
    with (raw / "JamendoLyrics.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if LANGS.get(r["Language"]) in langs]
    dest = JAMENDO / "songs"
    paths = [write_reference(Path(r["Filepath"]).stem, r, raw, dest) for r in sorted(rows, key=lambda r: r["Filepath"])]
    lst = JAMENDO / "jamendo_{0}.txt".format("_".join(sorted(langs)))
    lst.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
    print("{0} reference note files -> {1}".format(len(paths), lst))
    subprocess.run([sys.executable, str(ROOT / "dev" / "timing_eval.py"), "prepare", "--split", args.split,
                    "--list", str(lst)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="reference note files and the timing_eval split")
    p.add_argument("--raw", default=str(JAMENDO / "raw"), help="the downloaded dataset")
    p.add_argument("--languages", default="en,de", help="en, de, es, fr (comma separated)")
    p.add_argument("--split", default="jamendo")
    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)


if __name__ == "__main__":
    main()
