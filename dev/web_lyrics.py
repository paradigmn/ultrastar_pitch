#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          web_lyrics.py
@brief         timing test with lyrics from the web instead of the text of the note file (use case B, real input)
@author        paradigm

The timing evaluation (timing_eval.py) takes the lyrics from the note file itself, so the text, its line breaks and
(with --syllables hyph) its syllables are an oracle. Here the lyrics come from LRCLIB (https://lrclib.net, an open
lyrics database with a public API, no key), as a user would paste them:

    python dev/web_lyrics.py fetch [--split val] [--languages en,de]
        searches every song of the split by #ARTIST / #TITLE (without bracketed additions such as "(Cover)" and
        without "feat. ..."; songs found in an earlier run are kept unless --refetch), takes the match whose duration is closest to the audio
        (title / artist similarity >= 0.8 / 0.6, duration within 20 s), writes <out>/<split>_web/ with manifest.csv
        (the found songs), lyrics/<id>.txt (cleaned: empty lines, lines without letters and section labels in
        square brackets such as "[Chorus]" removed, nothing else changed), raw/<id>.json (the chosen record) and
        cache -> ../<split>/cache (separation, emissions, cuenet and RMVPE do not depend on the text)
    python dev/timing_baseline_ctc.py --split val_web --syllables pyphen --refine rmvpe --cuenet combo_dual
    python dev/web_lyrics.py evaluate file=dev/results/timing_eval/val/pred/<run> web=dev/results/timing_eval/val_web/pred/<run>

evaluate matches the words of the reference and the prediction after normalisation (lower case, letters and digits
only) with a monotonic alignment that maximises the number of equal words and, among the alignments with that number,
minimises the time differences (so a chorus that the web lyrics have once is matched to the occurrence where the
prediction put it). Per song: ref_cov / pred_cov = share of reference / predicted words matched, word_p50 / word_p100
= share of the matched words that start within 50 / 100 ms, word_rel_p50 after removing the median error of the song,
word_all_p50 = hits / all reference words (unmatched words count as misses), plus the text independent note metrics of
timing_eval (on50_f, cen50_f, onoff_f, frame_iou). Mean over songs, paired differences against the first run.

The lyrics are copyrighted: they stay in dev/results (not part of the repository) and are used for this test only.
"""

import argparse
import csv
import difflib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))

from timing_eval import OUT_DIR, Song, boot_mean, evaluate_song, read_manifest  # noqa: E402

API = "https://lrclib.net/api/search"
USER_AGENT = "lyrics-timing-eval/0.1"
SR = 16000


# ------------------------------------------------------------------------------------------------ fetch
def norm_name(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", t)           # "(Radio Edit)", "[Live]"
    t = re.sub(r"\b(feat|ft)\b.*", " ", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def query_name(text: str) -> str:
    """ artist / title for the search: without "(Cover)", "[dev version]", "feat. ..." """
    t = re.sub(r"[\(\[].*?[\)\]]", " ", text)
    t = re.sub(r"\s(feat\.?|ft\.?|featuring)\s.*", " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip() or text


def search(params: Dict[str, str]) -> List[dict]:
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as f:
        return json.load(f)


def choose(results: List[dict], artist: str, title: str, duration: float) -> Tuple[Optional[dict], dict]:
    """ best record: title / artist similar enough, duration closest to the audio """
    best, info = None, {"candidates": len(results)}
    na, nt = norm_name(artist), norm_name(title)
    for r in results:
        if r.get("instrumental") or not (r.get("plainLyrics") or "").strip():
            continue
        st = difflib.SequenceMatcher(None, nt, norm_name(r.get("trackName") or "")).ratio()
        sa = difflib.SequenceMatcher(None, na, norm_name(r.get("artistName") or "")).ratio()
        dd = abs(float(r.get("duration") or 0.0) - duration)
        if st < 0.8 or sa < 0.6 or dd > 20.0:
            continue
        if best is None or dd < info["duration_diff"]:
            best = r
            info.update({"title_sim": round(st, 3), "artist_sim": round(sa, 3), "duration_diff": round(dd, 2)})
    return best, info


def clean_lyrics(text: str) -> List[str]:
    """ the lines a user would give the tool: no empty lines, no lines without letters, no "[Chorus]" labels """
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"[\[{].*[\]}]", line) or not any(c.isalpha() for c in line):
            continue
        out.append(line)
    return out


def cmd_fetch(args) -> None:
    src = Path(args.out) / args.split
    dst = Path(args.out) / (args.split + "_web")
    (dst / "lyrics").mkdir(parents=True, exist_ok=True)
    (dst / "raw").mkdir(exist_ok=True)
    if not (dst / "cache").exists():
        os.symlink(os.path.join("..", args.split, "cache"), dst / "cache")
    langs = set(args.languages.split(","))
    rows = [r for r in read_manifest(src) if r.get("audio") and r["language"] in langs][: args.limit or None]
    found, log = [], []
    for k, row in enumerate(rows):
        song = Song(row["path"])
        artist, title = song.meta.get("#ARTIST", ""), song.meta.get("#TITLE", "")
        duration = np.load(src / "cache" / "audio" / (row["id"] + "_mix.npy"), mmap_mode="r").shape[0] / SR
        rec, info = None, {}
        raw = dst / "raw" / (row["id"] + ".json")
        if raw.exists() and not args.refetch:            # found in an earlier run
            rec = json.loads(raw.read_text(encoding="utf-8"))
            info = {"duration_diff": round(abs(float(rec.get("duration") or 0.0) - duration), 2), "cached": 1}
        else:
            qa, qt = query_name(artist), query_name(title)
            try:
                rec, info = choose(search({"track_name": qt, "artist_name": qa}), artist, title, duration)
                if rec is None:
                    time.sleep(args.pause)
                    rec, info = choose(search({"q": qa + " " + qt}), artist, title, duration)
            except Exception as e:                      # network errors: the song is left out
                info = {"error": type(e).__name__}
            time.sleep(args.pause)
        entry = {"id": row["id"], "found": int(rec is not None), **info}
        log.append(entry)
        if rec is None:
            print("[{0}/{1}] {2} not found {3}".format(k + 1, len(rows), row["id"], info), flush=True)
            continue
        lines = clean_lyrics(rec["plainLyrics"])
        (dst / "lyrics" / (row["id"] + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        keep = {key: rec.get(key) for key in ("id", "duration", "instrumental", "plainLyrics")}
        (dst / "raw" / (row["id"] + ".json")).write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
        found.append(dict(row, lrclib_id=rec.get("id"), duration_diff=info.get("duration_diff")))
        print("[{0}/{1}] {2} found, {3} lines, duration diff {4} s".format(
            k + 1, len(rows), row["id"], len(lines), info.get("duration_diff")), flush=True)
    if found:
        with (dst / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(found[0].keys()))
            w.writeheader()
            w.writerows(found)
    keys = sorted({key for e in log for key in e})
    with (dst / "fetch_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)
    print("found {0} of {1} songs -> {2}".format(len(found), len(rows), dst))


# ------------------------------------------------------------------------------------------------ evaluate
def norm_word(text: str) -> str:
    t = unicodedata.normalize("NFC", text.lower().replace("ß", "ss"))
    return "".join(c for c in t if c.isalnum())


def words(song: Song) -> List[Tuple[str, float]]:
    """ (normalised word, start time) of every word of a note file """
    out: List[List] = []
    for s in song.syllables:
        if s["key"] is None:
            continue
        text = song.syllable_text(s)
        if s["word_start"] or not out:
            out.append([text, s["t0"]])
        else:
            out[-1][0] += text
    return [(w, t) for w, t in ((norm_word(a), b) for a, b in out) if w]


def match_words(ref: List[Tuple[str, float]], pred: List[Tuple[str, float]]) -> List[Tuple[int, int]]:
    """ monotonic alignment of equal words: most matches, then the smallest sum of time differences (capped 5 s) """
    n, m = len(ref), len(pred)
    if n == 0 or m == 0:
        return []
    big = 10 ** 7
    rt = np.array([t for _, t in ref])
    pt = np.array([t for _, t in pred])
    pidx: Dict[str, List[int]] = {}
    for j, (w, _) in enumerate(pred):
        pidx.setdefault(w, []).append(j)
    D = np.zeros((n + 1, m + 1), dtype=np.int64)
    for i in range(1, n + 1):
        cand = D[i - 1].copy()                          # skip the reference word
        js = pidx.get(ref[i - 1][0])
        if js:
            js = np.array(js)
            gain = big - np.round(np.minimum(np.abs(pt[js] - rt[i - 1]), 5.0) * 1000).astype(np.int64)
            cand[js + 1] = np.maximum(cand[js + 1], D[i - 1, js] + gain)
        D[i] = np.maximum.accumulate(cand)              # skip predicted words
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i, j - 1]:
            j -= 1
        elif D[i, j] == D[i - 1, j]:
            i -= 1
        else:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
    return pairs[::-1]


def song_metrics(ref: Song, pred: Song) -> Dict[str, float]:
    rw, pw = words(ref), words(pred)
    pairs = match_words(rw, pw)
    err = np.array([pw[j][1] - rw[i][1] for i, j in pairs])
    m = {"ref_cov": len(pairs) / max(1, len(rw)), "pred_cov": len(pairs) / max(1, len(pw)),
         "n_ref_words": len(rw), "n_pred_words": len(pw)}
    if len(err):
        a = np.abs(err)
        m["word_p50"] = float((a <= 0.05 + 1e-9).mean())
        m["word_p100"] = float((a <= 0.1 + 1e-9).mean())
        m["word_rel_p50"] = float((np.abs(err - np.median(err)) <= 0.05 + 1e-9).mean())
        m["word_all_p50"] = float((a <= 0.05 + 1e-9).sum() / max(1, len(rw)))
        m["word_all_p100"] = float((a <= 0.1 + 1e-9).sum() / max(1, len(rw)))
    full = evaluate_song(ref, pred)
    for k in ("on50_f", "cen50_f", "onoff_f", "frame_iou", "note_ratio"):
        m[k] = full[k]
    return m


KEYS = ["ref_cov", "pred_cov", "word_p50", "word_p100", "word_rel_p50", "word_all_p50", "word_all_p100", "on50_f",
        "cen50_f", "onoff_f", "frame_iou"]


def cmd_evaluate(args) -> None:
    rows = read_manifest(Path(args.out) / args.split)
    runs = [(spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)) for spec in args.runs]
    res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, path in runs:
        res[name] = {}
        for row in rows:
            p = Path(path) / (row["id"] + ".txt")
            if p.exists():
                res[name][row["id"]] = song_metrics(Song(row["path"]), Song(str(p)))
    ids = [r["id"] for r in rows if all(r["id"] in res[n] for n, _ in runs)]
    groups = {"all": ids}
    for key, vals in (("language", ("en", "de")), ("group", ("MLK", "barbeque"))):
        for v in vals:
            sel = [r["id"] for r in rows if r.get(key) == v and r["id"] in ids]
            if sel:
                groups[v] = sel
    lines = ["songs: {0} (mean over songs in %, [95 % bootstrap] for the paired difference to {1})".format(
        len(ids), runs[0][0])]
    for gname, sel in groups.items():
        lines.append("")
        lines.append("[{0}] {1} songs".format(gname, len(sel)))
        lines.append("{0:<14}".format("run") + "".join("{0:>14}".format(k) for k in KEYS))
        for name, _ in runs:
            vals = []
            for k in KEYS:
                v = [res[name][i].get(k, np.nan) for i in sel]
                vals.append("{0:>14.1f}".format(100 * np.nanmean(v)))
            lines.append("{0:<14}".format(name[:14]) + "".join(vals))
        for name, _ in runs[1:]:
            cells = []
            for k in KEYS:
                d = np.array([res[name][i].get(k, np.nan) - res[runs[0][0]][i].get(k, np.nan) for i in sel])
                d = d[~np.isnan(d)]
                if len(d) < 2:
                    cells.append("{0:>14}".format("-"))
                    continue
                mean, lo, hi = boot_mean(100 * d)
                cells.append("{0:>+6.1f}[{1:+.1f},{2:+.1f}]".format(mean, lo, hi).rjust(14))
            lines.append("{0:<14}".format(("d " + name)[:14]) + "".join(cells))
    text = "\n".join(lines)
    print(text)
    if args.save:
        Path(args.save).write_text(text + "\n", encoding="utf-8")
        with Path(args.save).with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "id"] + KEYS)
            for name, _ in runs:
                for i in ids:
                    w.writerow([name, i] + [res[name][i].get(k, "") for k in KEYS])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT_DIR))
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--split", default="val")
    f.add_argument("--languages", default="en,de")
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--pause", type=float, default=1.0, help="seconds between two requests")
    f.add_argument("--refetch", action="store_true", help="search again also for the songs found before")
    e = sub.add_parser("evaluate")
    e.add_argument("runs", nargs="+", help="NAME=PRED_DIR (the first is the reference of the paired differences)")
    e.add_argument("--split", default="val_web", help="manifest of the songs to evaluate")
    e.add_argument("--save", default="", help="write the table here (and the per song values next to it as csv)")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
