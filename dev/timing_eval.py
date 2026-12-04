#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          timing_eval.py
@brief         evaluation protocol for the automatic timing of note files (lyrics + audio -> note file)
@author        paradigm

The task: the tool gets the audio and the lyrics of a song and writes a complete note file (timing,
syllables, melisma notes, line breaks, #BPM, #GAP; pitches come from the pitch pipeline). The
community note files of the evaluation songs are the reference: their text (without any timing) is
the input, their timing the target.

prepare   reads the songs of a split (default: dev/lists/pitchnet/val.txt) and writes
          <out>/<split>/manifest.csv     id, path, mix audio, language, bpm, counts, timing scores
          <out>/<split>/lyrics/<id>.txt  plain lyrics, one line per phrase of the note file
          <out>/<split>/hyph/<id>.txt    the same with the syllables of the note file ("Lie-be")
          Duets and files that can't be read are skipped (listed in skipped.csv).
baseline  writes predictions without audio, to check the evaluation and to have a floor:
          copy           the reference itself, through the writer (must score perfectly)
          shift:<ms>     the reference shifted by <ms> (sensitivity of the metrics)
          lines_uniform  line start and end taken from the reference (oracle), the syllables spread
                         over the line by their number of letters, one note per syllable on the grid
                         of the reference, 1 beat pause
evaluate  compares a folder of predicted note files (<id>.txt) with the references and writes one
          csv row per song plus a summary (mean over songs with a bootstrap interval, per subset)
compare   paired comparison of two per-song csv files (mean difference with a bootstrap interval)
agreement pairs of community note files of the same audio file (identical size and hash) with
          different notes: their agreement (eval_agreement.csv / .txt in the output folder)

    python dev/timing_eval.py prepare [--split val]
    python dev/timing_eval.py baseline lines_uniform [--split val]
    python dev/timing_eval.py evaluate dev/results/timing_eval/val/pred/lines_uniform --name lines_uniform
    python dev/timing_eval.py compare dev/results/timing_eval/val/eval_A.csv dev/results/timing_eval/val/eval_B.csv

Matching: the text of a predicted file has to be the text of the reference (it is generated from it);
both are reduced to one character stream (all whitespace runs -> one space, melisma "~" removed) and
every syllable is keyed by the position of its first character. A word / syllable of the reference is
found in the prediction if a predicted word / syllable starts at the same character. If the streams
differ, difflib maps the positions (and the song is flagged).

Metrics per song (errors = predicted - reference start time):
  word_*      starts of all words (always matched when the text is the same)
  syl_*       starts of the syllables the prediction splits like the reference; syl_recall /
              syl_precision = share of reference / predicted syllable starts that match
  syl_end_*, syl_cen_*   the same for the end and the centre ((start + end) / 2) of these syllables; the
              centre is less sensitive to a shortened note (room for the next pitch, see the README)
  line_*      start of every reference line (first word)
  *_aae       mean absolute error [s], *_med median absolute error [s]
  *_p50 / p100 / p200 / p300 / pbeat   share within 50 / 100 / 200 / 300 ms / one beat of the reference (p300 of
              the words = PCO of the lyrics alignment literature, word_aae = its AAE; both means over songs)
  *_gt500 / gt1000   share more than 0.5 / 1 s off (gross misplacements, 2026-12-01)
  *_shift     median signed error [s] (a global offset of the song, e.g. #GAP), *_rel_* the same
              metrics after removing it (relative timing)
  on50_f, on100_f   note onset F1 (all notes incl. freestyle/rap) with 50 / 100 ms tolerance; the
              greedy matching of sorted onsets finds the same number of pairs as a bipartite matching
  cen50_f, cen100_f   note centre F1 with 50 / 100 ms tolerance (same matching as the onsets)
  onoff_f     onset (50 ms) and offset (max(50 ms, 0.2 x reference duration)) correct, F1
  onp_f       onset (50 ms) and pitch class correct after the best global transposition, F1
              (only notes with pitch, i.e. ':' and '*')
  melisma_acc share of matched syllables with the right number of notes
  on50_r_sing, on50_r_fr   onset recall (50 ms, same matching) of the reference notes with pitch (':' '*') and of
              the freestyle / rap notes ('F' 'R' 'G')
  kind_gold_f, kind_free_f, kind_rap_f   F1 of the note kinds golden ('*' 'G'), freestyle ('F') and rap ('R' 'G'):
              a hit is an onset pair (50 ms) with the kind on both sides; songs without the kind on either side
              are left out (NaN)
  gold_share  share of the predicted note time that is golden (barbeque's rule: about 1/17)
  note_ratio  number of predicted / reference notes
  frame_iou   intersection over union of the note on/off masks (10 ms)
  bpm_err_pct relative difference of the beat lengths after folding by powers of two
"""

import argparse
import csv
import difflib
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ultrastar_pitch.project_parser import ProjectParser, ProjectParserError  # noqa: E402

OUT_DIR = ROOT / "dev" / "results" / "timing_eval"
SCORES = ROOT / "dev" / "results" / "scores.csv"
SPLIT_LISTS = {s: ROOT / "dev" / "lists" / "pitchnet" / f"{s}.txt" for s in ("train", "val", "test")}

# every note line: kind, start beat, duration, pitch, text (after one separating space)
NOTE_LINE_RE = re.compile(r"^\s*(?P<kind>[:*FRG])\s+(?P<start>-?\d+)\s+(?P<length>\d+)\s+(?P<pitch>[+-]?\d+)(?P<rest>.*)$")
BREAK_RE = re.compile(r"^\s*-\s*(?P<beat>-?\d+)?")
VOICE_RE = re.compile(r"^\s*P\s*\d\s*$")
HEADER_SKIP = ("#BPM", "#GAP", "#VERSION", "#RELATIVE", "#ENCODING", "#START", "#END")
TOLS = (0.05, 0.1, 0.2, 0.3)
GROSS = (0.5, 1.0)              # *_gt500 / *_gt1000: share of errors larger than this
N_BOOT = 4000


# ------------------------------------------------------------------------------------------------ reading
def language_code(value: str) -> str:
    v = value.strip().lower()
    if v in ("english", "englisch", "en"):
        return "en"
    if v in ("german", "deutsch", "de"):
        return "de"
    return "other" if v else "unknown"


class Song:
    """ all notes of a single voice note file with times, syllables, words and lines """

    def __init__(self, path: str):
        parser = ProjectParser()
        parser.load_note_file(path)                 # also files with only freestyle / rap notes (since 2026-12-02)
        self.path = path
        self.parser = parser
        self.meta = dict(parser.meta)
        self.ms_per_beat = float(parser.ms_per_beat)
        self.gap_ms = float(parser.meta.get("#GAP", 0.0) or 0.0)
        self.bpm = float(parser.meta["#BPM"])
        self.duet = parser.is_duet
        lines = parser.file_buffer
        self.header_lines = [ln.rstrip("\n") for ln in lines[: parser.body_start]]
        notes = []
        line_idx = 0
        for raw in lines[parser.body_start:]:
            line = raw.rstrip("\n").rstrip("\r")
            stripped = line.strip()
            if not stripped:
                continue
            if stripped == "E":
                break
            if VOICE_RE.match(line):
                self.duet = True
                continue
            m = NOTE_LINE_RE.match(line)
            if m:
                rest = m.group("rest")
                text = rest[1:] if rest.startswith((" ", "\t")) else rest
                start, length = int(m.group("start")), int(m.group("length"))
                notes.append({
                    "kind": m.group("kind"), "beat": start, "length": length, "pitch": int(m.group("pitch")),
                    "text": text, "line": line_idx,
                    "t0": (self.gap_ms + start * self.ms_per_beat) / 1000.0,
                    "t1": (self.gap_ms + (start + length) * self.ms_per_beat) / 1000.0,
                })
            elif stripped.startswith("-"):
                if notes and notes[-1]["line"] == line_idx:
                    line_idx += 1
        notes.sort(key=lambda n: (n["beat"], n["t0"]))
        self.notes = notes
        self._structure()

    def _structure(self):
        """ syllables (a note without melisma "~" plus the melisma notes after it), the character
            stream of the lyrics and the word starts """
        chars: List[str] = []

        def append(text: str):
            for ch in text:
                if ch.isspace():
                    if chars and chars[-1] != " ":
                        chars.append(" ")
                else:
                    chars.append(ch)

        syllables = []
        prev_line = None
        for i, n in enumerate(self.notes):
            text = n["text"]
            if n["line"] != prev_line:
                append(" ")             # a new line always starts a new word
                prev_line = n["line"]
            stripped = text.lstrip()
            if stripped.startswith("~") and syllables:
                # melisma: continues the last syllable, a rest of the text belongs to it
                rest = stripped[1:]
                append(text[: len(text) - len(stripped)] + rest)
                syllables[-1]["notes"].append(i)
                continue
            lead = text[: len(text) - len(stripped)]
            append(lead)
            key = len(chars)
            word_start = (not chars) or chars[-1] == " "
            append(stripped)
            visible = len(chars) > key
            syllables.append({"key": key if visible else None, "word_start": word_start and visible,
                              "notes": [i], "line": n["line"], "text": stripped})
        while chars and chars[-1] == " ":
            chars.pop()
        for s in syllables:
            s["t0"] = self.notes[s["notes"][0]]["t0"]
            s["t1"] = self.notes[s["notes"][-1]]["t1"]
        self.syllables = syllables
        self.stream = "".join(chars)

    # -------------------------------------------------------------------------------------- lyrics
    def syllable_text(self, s: dict) -> str:
        """ text of a syllable incl. the letters of its melisma notes (e.g. "~d"), without the "~" """
        text = s["text"]
        for j in s["notes"][1:]:
            rest = self.notes[j]["text"].lstrip()
            text = text.rstrip() + rest[1:] if rest.startswith("~") else text + rest
        return text

    def lyrics(self, hyphenated: bool) -> List[str]:
        """ one text line per line of the note file; with hyphenated=True the syllables inside a
            word are joined by "-" """
        out: Dict[int, str] = {}
        for s in self.syllables:
            text = " ".join(self.syllable_text(s).split())
            cur = out.get(s["line"], "")
            if not text:
                continue
            if not cur:
                cur = text
            elif s["word_start"]:
                cur = cur + " " + text
            else:
                cur = cur + ("-" if hyphenated else "") + text
            out[s["line"]] = cur
        return [out[k] for k in sorted(out) if out[k].strip()]

    def mix_audio(self) -> str:
        try:
            return self.parser._main_audio()[1]
        except ProjectParserError:
            return ""


# ------------------------------------------------------------------------------------------------ writing
def write_note_file(path: Path, header_lines: Sequence[str], bpm: float, gap_ms: float,
                    notes: Sequence[dict], linebreak=None):
    """ v1 note file: header without timing keys, #BPM / #GAP, notes, a line break between lines (at the end of the
        last note of a line, or at linebreak(prev_end, start) in beats, kept inside the pause) """
    out = [ln for ln in header_lines if not ln.strip().upper().startswith(HEADER_SKIP)]
    out.append("#BPM:{0:.4f}".format(bpm))
    out.append("#GAP:" + "{0:.3f}".format(gap_ms).rstrip("0").rstrip("."))
    prev = None
    for n in notes:
        if prev is not None and n["line"] != prev["line"]:
            prev_end = prev["beat"] + prev["length"]
            beat = prev_end if linebreak is None else min(max(int(linebreak(prev_end, n["beat"])), prev_end), n["beat"])
            out.append("- {0}".format(beat))
        text = n["text"]
        out.append("{0} {1} {2} {3} {4}".format(n["kind"], n["beat"], n["length"], n["pitch"], text))
        prev = n
    out.append("E")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ prepare
def read_list(path: Path) -> List[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def load_scores() -> Dict[str, dict]:
    if not SCORES.exists():
        return {}
    with SCORES.open(encoding="utf-8") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def cmd_prepare(args):
    out = Path(args.out) / args.split
    if not args.list and args.split not in SPLIT_LISTS:
        raise SystemExit("prepare --split {0}: no list of this split, give --list".format(args.split))
    paths = read_list(Path(args.list) if args.list else SPLIT_LISTS[args.split])
    if args.limit:
        paths = paths[: args.limit]
    scores = load_scores()
    rows, skipped = [], []
    for path in paths:
        try:
            song = Song(path)
        except (ProjectParserError, OSError, ValueError) as exc:
            skipped.append({"path": path, "reason": "{0}: {1}".format(type(exc).__name__, exc)})
            continue
        if song.duet:
            skipped.append({"path": path, "reason": "duet"})
            continue
        sid = "{0:04d}".format(len(rows))
        for sub, hyph in (("lyrics", False), ("hyph", True)):
            p = out / sub / (sid + ".txt")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(song.lyrics(hyph)) + "\n", encoding="utf-8")
        sc = scores.get(path, {})
        rows.append({
            "id": sid, "path": path, "audio": song.mix_audio(),
            "language": language_code(str(song.meta.get("#LANGUAGE", ""))),
            "bpm": song.bpm, "ms_per_beat": round(song.ms_per_beat, 3),
            "n_notes": len(song.notes), "n_syllables": len(song.syllables),
            "n_words": sum(s["word_start"] for s in song.syllables),
            "n_lines": len({n["line"] for n in song.notes}),
            "melisma_notes": sum(len(s["notes"]) - 1 for s in song.syllables),
            "timing_score": sc.get("timing_score", ""), "offset_ms": sc.get("offset_ms", ""),
            "drift_ms_per_min": sc.get("drift_ms_per_min", ""),
        })
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out / "skipped.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "reason"])
        w.writeheader()
        w.writerows(skipped)
    langs = {g: sum(r["language"] == g for r in rows) for g in ("en", "de", "other", "unknown")}
    print("{0}: {1} songs ({2} skipped) -> {3}".format(args.split, len(rows), len(skipped), out))
    print("  languages", langs, " no audio", sum(not r["audio"] for r in rows))


def read_manifest(split_dir: Path) -> List[dict]:
    with (split_dir / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------ baselines
def baseline_notes(song: Song, name: str) -> Tuple[float, float, List[dict]]:
    """ (bpm, gap_ms, notes) of a baseline prediction """
    if name == "copy":
        return song.bpm, song.gap_ms, [dict(n) for n in song.notes]
    if name.startswith("shift:"):
        return song.bpm, song.gap_ms + float(name.split(":", 1)[1]), [dict(n) for n in song.notes]
    if name == "lines_uniform":
        notes = []
        by_line: Dict[int, List[dict]] = {}
        for s in song.syllables:
            by_line.setdefault(s["line"], []).append(s)
        for line, sylls in sorted(by_line.items()):
            first = song.notes[sylls[0]["notes"][0]]
            last = song.notes[sylls[-1]["notes"][-1]]
            b0, b1 = first["beat"], last["beat"] + last["length"]
            weights = np.array([max(1, len(s["text"].strip())) for s in sylls], dtype=float)
            edges = b0 + np.concatenate([[0.0], np.cumsum(weights)]) / weights.sum() * (b1 - b0)
            starts = np.round(edges[:-1]).astype(int)
            for k, s in enumerate(sylls):
                nxt = int(round(edges[k + 1]))
                length = max(1, nxt - starts[k] - 1)
                text = song.syllable_text(s)
                if k + 1 < len(sylls) and sylls[k + 1]["word_start"] and not text.endswith(" "):
                    text = text + " "
                src = song.notes[s["notes"][0]]
                notes.append({"kind": ":", "beat": int(starts[k]), "length": length, "pitch": src["pitch"],
                              "text": text, "line": line})
        return song.bpm, song.gap_ms, notes
    raise ValueError("unknown baseline " + name)


def cmd_baseline(args):
    split_dir = Path(args.out) / args.split
    dest = split_dir / "pred" / args.name.replace(":", "_")
    for row in read_manifest(split_dir):
        song = Song(row["path"])
        bpm, gap, notes = baseline_notes(song, args.name)
        write_note_file(dest / (row["id"] + ".txt"), song.header_lines, bpm, gap, notes)
    print("wrote", dest)


# ------------------------------------------------------------------------------------------------ metrics
def position_map(ref: str, pred: str) -> Dict[int, int]:
    """ character position in the reference stream -> position in the predicted stream. Literal hyphens of the
        reference ("A-i ya-i") are lost when the lyrics go through the hyphenated input (where "-" separates
        syllables); if the prediction has no hyphen, they are dropped before the matching and stay unmatched (as a
        deleted character of difflib), so difflib cannot pair a repeated chorus with the wrong repetition (2026-12-04:
        val song 0046, 83 words more than 0.5 s off with the plain matching, 7 with this one) """
    if ref == pred:
        return {i: i for i in range(len(ref))}
    if "-" in ref and "-" not in pred:
        keep = [i for i, c in enumerate(ref) if c != "-"]
        inner = position_map("".join(ref[i] for i in keep), pred)
        return {i: inner[k] for k, i in enumerate(keep) if k in inner}
    mapping = {}
    for a, b, size in difflib.SequenceMatcher(None, ref, pred, autojunk=False).get_matching_blocks():
        for k in range(size):
            mapping[a + k] = b + k
    return mapping


def err_stats(prefix: str, err: np.ndarray, beat_s: float) -> Dict[str, float]:
    out = {}
    if len(err) == 0:
        return out
    shift = float(np.median(err))
    for tag, e in (("", err), ("rel_", err - shift)):
        a = np.abs(e)
        out[prefix + tag + "aae"] = float(a.mean())
        out[prefix + tag + "med"] = float(np.median(a))
        for tol in TOLS:
            out[prefix + tag + "p{0}".format(int(tol * 1000))] = float((a <= tol + 1e-9).mean())
        out[prefix + tag + "pbeat"] = float((a <= beat_s + 1e-9).mean())
        for tol in GROSS:
            out[prefix + tag + "gt{0}".format(int(tol * 1000))] = float((a > tol + 1e-9).mean())
    out[prefix + "shift"] = shift
    return out


def greedy_match(ref: np.ndarray, est: np.ndarray, tol: float) -> List[Tuple[int, int]]:
    """ pairs (i, j) of sorted onsets with |ref - est| <= tol; maximum number of pairs """
    pairs, i, j = [], 0, 0
    while i < len(ref) and j < len(est):
        d = est[j] - ref[i]
        if abs(d) <= tol + 1e-9:
            pairs.append((i, j))
            i += 1
            j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return pairs


def f1(tp: int, n_ref: int, n_est: int) -> float:
    if n_ref == 0 and n_est == 0:
        return 1.0
    p = tp / n_est if n_est else 0.0
    r = tp / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate_song(ref: Song, pred: Song) -> Dict[str, float]:
    m: Dict[str, float] = {"text_equal": float(ref.stream == pred.stream)}
    beat_s = ref.ms_per_beat / 1000.0
    pos = position_map(ref.stream, pred.stream)
    pred_by_key = {s["key"]: s for s in pred.syllables if s["key"] is not None}

    # words: start of the first syllable of the word, in both files
    def word_starts(song: Song) -> Dict[int, float]:
        return {s["key"]: s["t0"] for s in song.syllables if s["word_start"]}

    pw = word_starts(pred)
    rw = word_starts(ref)
    w_err = [pw[pos[k]] - t for k, t in rw.items() if k in pos and pos[k] in pw]
    m["word_found"] = len(w_err) / max(1, len(rw))
    m.update(err_stats("word_", np.array(w_err), beat_s))

    # syllables with the same split
    s_err, e_err, c_err, same_count, n_match = [], [], [], 0, 0
    for s in ref.syllables:
        if s["key"] is None or s["key"] not in pos:
            continue
        p = pred_by_key.get(pos[s["key"]])
        if p is None:
            continue
        n_match += 1
        s_err.append(p["t0"] - s["t0"])
        e_err.append(p["t1"] - s["t1"])
        c_err.append((p["t0"] + p["t1"] - s["t0"] - s["t1"]) / 2)
        same_count += int(len(p["notes"]) == len(s["notes"]))
    n_ref_keys = sum(s["key"] is not None for s in ref.syllables)
    n_pred_keys = len(pred_by_key)
    m["syl_recall"] = n_match / max(1, n_ref_keys)
    m["syl_precision"] = n_match / max(1, n_pred_keys)
    m["melisma_acc"] = same_count / max(1, n_match)
    m.update(err_stats("syl_", np.array(s_err), beat_s))
    m.update(err_stats("syl_end_", np.array(e_err), beat_s))
    m.update(err_stats("syl_cen_", np.array(c_err), beat_s))

    # lines: first word of every reference line
    first_of_line: Dict[int, dict] = {}
    for s in ref.syllables:
        if s["word_start"] and s["line"] not in first_of_line:
            first_of_line[s["line"]] = s
    l_err = [pw[pos[s["key"]]] - s["t0"] for s in first_of_line.values() if s["key"] in pos and pos[s["key"]] in pw]
    m.update(err_stats("line_", np.array(l_err), beat_s))

    # notes
    r_on = np.array([n["t0"] for n in ref.notes])
    e_on = np.array([n["t0"] for n in pred.notes])
    for tol in (0.05, 0.1):
        m["on{0}_f".format(int(tol * 1000))] = f1(len(greedy_match(r_on, e_on, tol)), len(r_on), len(e_on))
    r_cen = np.array([(n["t0"] + n["t1"]) / 2 for n in ref.notes])
    e_cen = np.array([(n["t0"] + n["t1"]) / 2 for n in pred.notes])
    for tol in (0.05, 0.1):
        m["cen{0}_f".format(int(tol * 1000))] = f1(len(greedy_match(np.sort(r_cen), np.sort(e_cen), tol)),
                                                   len(r_cen), len(e_cen))
    pairs = greedy_match(r_on, e_on, 0.05)
    off_ok = 0
    for i, j in pairs:
        rn, en = ref.notes[i], pred.notes[j]
        off_ok += int(abs(en["t1"] - rn["t1"]) <= max(0.05, 0.2 * (rn["t1"] - rn["t0"])) + 1e-9)
    m["onoff_f"] = f1(off_ok, len(r_on), len(e_on))
    pitched = [(i, j) for i, j in pairs if ref.notes[i]["kind"] in ":*" and pred.notes[j]["kind"] in ":*"]
    if pitched:
        diffs = np.array([(pred.notes[j]["pitch"] - ref.notes[i]["pitch"]) % 12 for i, j in pitched])
        tp = int(np.bincount(diffs, minlength=12).max())
    else:
        tp = 0
    m["onp_f"] = f1(tp, sum(n["kind"] in ":*" for n in ref.notes), sum(n["kind"] in ":*" for n in pred.notes))
    m["note_ratio"] = len(pred.notes) / max(1, len(ref.notes))

    # note kinds
    matched_ref = {i for i, _ in pairs}
    sing = [i for i, n in enumerate(ref.notes) if n["kind"] in ":*"]
    fr = [i for i, n in enumerate(ref.notes) if n["kind"] in "FRG"]
    m["on50_r_sing"] = sum(i in matched_ref for i in sing) / len(sing) if sing else float("nan")
    m["on50_r_fr"] = sum(i in matched_ref for i in fr) / len(fr) if fr else float("nan")
    for name, kinds in (("gold", "*G"), ("free", "F"), ("rap", "RG")):
        n_ref = sum(n["kind"] in kinds for n in ref.notes)
        n_est = sum(n["kind"] in kinds for n in pred.notes)
        tp = sum(ref.notes[i]["kind"] in kinds and pred.notes[j]["kind"] in kinds for i, j in pairs)
        m["kind_{0}_f".format(name)] = f1(tp, n_ref, n_est) if n_ref or n_est else float("nan")
    dur = sum(n["t1"] - n["t0"] for n in pred.notes)
    m["gold_share"] = sum(n["t1"] - n["t0"] for n in pred.notes if n["kind"] in "*G") / dur if dur > 0 else 0.0

    # frames
    end = max([n["t1"] for n in ref.notes] + [n["t1"] for n in pred.notes] + [0.0])
    nf = int(math.ceil(end / 0.01)) + 1
    masks = []
    for song in (ref, pred):
        mask = np.zeros(nf, dtype=bool)
        for n in song.notes:
            a, b = int(round(n["t0"] / 0.01)), int(round(n["t1"] / 0.01))
            mask[max(0, a):max(0, b)] = True
        masks.append(mask)
    union = (masks[0] | masks[1]).sum()
    m["frame_iou"] = float((masks[0] & masks[1]).sum() / union) if union else 1.0

    ratio = math.log2(ref.ms_per_beat / pred.ms_per_beat)
    m["bpm_err_pct"] = (2 ** abs(ratio - round(ratio)) - 1) * 100
    return m


SUMMARY_KEYS = ["word_aae", "word_med", "word_p50", "word_p100", "word_p300", "word_pbeat", "word_gt500",
                "word_gt1000", "word_rel_aae", "word_rel_p50", "word_rel_p100", "word_rel_gt500", "word_shift",
                "syl_rel_gt500", "syl_rel_gt1000", "line_gt500", "syl_recall", "syl_precision", "syl_aae", "syl_p50", "syl_p100",
                "syl_rel_p50", "syl_end_p100", "syl_end_shift", "syl_cen_p50", "syl_cen_p100", "syl_cen_rel_p50",
                "line_aae", "line_p100", "on50_f", "on100_f", "cen50_f", "cen100_f", "onoff_f", "onp_f", "melisma_acc",
                "note_ratio", "frame_iou", "bpm_err_pct", "on50_r_sing", "on50_r_fr", "kind_gold_f", "kind_free_f",
                "kind_rap_f", "gold_share"]


def boot_mean(values: np.ndarray, n: int = N_BOOT, seed: int = 0) -> Tuple[float, float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def subsets(rows: List[dict]) -> List[Tuple[str, List[dict]]]:
    out = [("all", rows)]
    for lang in ("en", "de"):
        out.append(("lang=" + lang, [r for r in rows if r["language"] == lang]))
    clean = [r for r in rows if r.get("timing_score") not in ("", None) and float(r["timing_score"]) >= 0.8]
    out.append(("timing_score>=0.8", clean))
    if rows and "pair_kind" in rows[0]:
        for kind in ("other_grid", "same_grid"):
            out.append(("pair=" + kind, [r for r in rows if r["pair_kind"] == kind]))
    return out


def cmd_evaluate(args):
    split_dir = Path(args.out) / args.split
    pred_dir = Path(args.pred)
    name = args.name or pred_dir.name
    if len(name) > 200:                             # eval_<name>.csv must stay below 255 characters
        import hashlib
        name = name[:180] + "_" + hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
    manifest = read_manifest(split_dir)
    rows, failed = [], []
    for row in manifest:
        ref = Song(row["path"])
        p = pred_dir / (row["id"] + ".txt")
        try:
            pred = Song(str(p))
        except (ProjectParserError, OSError, ValueError) as exc:
            failed.append((row["id"], "{0}: {1}".format(type(exc).__name__, exc)))
            continue
        metrics = evaluate_song(ref, pred)
        rows.append({**{k: row[k] for k in ("id", "language", "timing_score")}, **metrics})
    write_report(rows, failed, name, args.split, split_dir, args.verbose)


def write_report(rows: List[dict], failed: list, name: str, title: str, out_dir: Path, verbose: bool):
    """ per song csv and summary text (mean over songs with bootstrap intervals, per subset) """
    keys = sorted({k for r in rows for k in r})
    head = [k for k in ("id", "language", "timing_score", "pair_kind", "ref", "pred") if k in keys]
    out_csv = out_dir / "eval_{0}.csv".format(name)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head + [k for k in keys if k not in head])
        w.writeheader()
        w.writerows(rows)
    lines = ["timing evaluation '{0}' on {1}: {2} songs, {3} failed, {4} with different text".format(
        name, title, len(rows), len(failed), sum(r["text_equal"] < 1 for r in rows))]
    for sid, msg in failed[:10]:
        lines.append("  failed {0}: {1}".format(sid, msg[:100]))
    for label, sub in subsets(rows):
        if not sub:
            continue
        lines.append("")
        lines.append("[{0}] n={1}  (mean over songs [95 % bootstrap])".format(label, len(sub)))
        for k in SUMMARY_KEYS:
            vals = np.array([float(r.get(k, float("nan"))) for r in sub])
            mean, lo, hi = boot_mean(vals)
            scale = 1000.0 if k.endswith(("_aae", "_med", "_shift")) else (1.0 if k.endswith(("ratio", "pct")) else 100.0)
            unit = "ms" if scale == 1000.0 else ("" if scale == 1.0 else "%")
            lines.append("  {0:14s} {1:8.2f} [{2:8.2f} .. {3:8.2f}] {4}".format(k, mean * scale, lo * scale, hi * scale, unit))
    text = "\n".join(lines)
    (out_dir / "eval_{0}.txt".format(name)).write_text(text + "\n", encoding="utf-8")
    print(text if verbose else "\n".join(lines[: 2 + len(SUMMARY_KEYS) + 2]))
    print("->", out_csv)


# ------------------------------------------------------------------------------------------------ agreement
def _signature(path: str) -> Tuple[str, Optional[str], bool]:
    """ (path, audio signature of the mix, duet) of a note file, None if unreadable """
    sys.path.insert(0, str(ROOT / "dev"))
    from select_training_data import audio_signature  # noqa: E402
    try:
        song = Song(path)
    except Exception:  # unreadable files simply take no part
        return path, None, False
    audio = song.mix_audio()
    return path, (audio_signature(audio) if audio else None), song.duet


def cmd_agreement(args):
    """ two note files of the same audio file (identical size and hash), but with different notes:
        how well do two community timings agree? One pair per audio file, the first file (sorted by
        path) is the reference. pair_kind other_grid = different #BPM or #GAP (probably timed
        independently), same_grid = same #BPM and #GAP (probably an edit of the same file) """
    from multiprocessing import Pool
    songs_dir = Path(args.songs)
    paths = [str((songs_dir / ln.strip()).resolve()) for ln in (songs_dir / "index.txt").read_text(
        encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    with Pool(args.workers) as pool:
        sigs = pool.map(_signature, paths, chunksize=32)
    groups: Dict[str, List[str]] = {}
    for path, sig, duet in sigs:
        if sig and not duet:
            groups.setdefault(sig, []).append(path)
    scores = load_scores()
    rows, n_identical, n_text = [], 0, 0
    for sig, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        songs = [Song(p) for p in sorted(members)]
        bodies = {}
        for s in songs:
            body = tuple((round(n["t0"], 4), round(n["t1"], 4), n["pitch"], n["text"]) for n in s.notes)
            bodies.setdefault(body, s)
        uniq = list(bodies.values())
        if len(uniq) < 2:
            n_identical += 1
            continue
        ref, pred = uniq[0], uniq[1]
        if difflib.SequenceMatcher(None, ref.stream, pred.stream, autojunk=False).ratio() < args.min_text:
            n_text += 1
            continue
        same = abs(ref.bpm - pred.bpm) < 1e-6 and abs(ref.gap_ms - pred.gap_ms) < 1e-6
        rows.append({"id": "{0:04d}".format(len(rows)),
                     "language": language_code(str(ref.meta.get("#LANGUAGE", ""))),
                     "timing_score": scores.get(ref.path, {}).get("timing_score", ""),
                     "pair_kind": "same_grid" if same else "other_grid",
                     "ref": ref.path, "pred": pred.path, **evaluate_song(ref, pred)})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("audio files with several note files: {0}, identical notes {1}, text too different {2}, pairs {3}".format(
        sum(len(m) > 1 for m in groups.values()), n_identical, n_text, len(rows)))
    write_report(rows, [], "agreement", "pairs of community files of the same audio", out_dir, args.verbose)


def cmd_compare(args):
    def load(p):
        with open(p, encoding="utf-8") as f:
            return {r["id"]: r for r in csv.DictReader(f)}
    a, b = load(args.a), load(args.b)
    ids = sorted(set(a) & set(b))
    if args.lang:
        ids = [i for i in ids if a[i].get("language") == args.lang]
    print("paired songs:", len(ids), " (B - A, mean over songs [95 % bootstrap])")
    for k in args.keys.split(","):
        d = np.array([float(b[i][k]) - float(a[i][k]) for i in ids if a[i].get(k) not in ("", None) and b[i].get(k) not in ("", None)])
        mean, lo, hi = boot_mean(d)
        print("  {0:14s} {1:+9.4f} [{2:+9.4f} .. {3:+9.4f}]  better/worse/equal {4}/{5}/{6}".format(
            k, mean, lo, hi, int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())))


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=str(OUT_DIR))
    common.add_argument("--split", default="val",
                        help="train, val, test or another prepared split (e.g. jamendo; prepare then needs --list)")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", parents=[common])
    p.add_argument("--list", help="other song list instead of the split list")
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("baseline", parents=[common])
    p.add_argument("name", help="copy, shift:<ms> or lines_uniform")
    p = sub.add_parser("evaluate", parents=[common])
    p.add_argument("pred", help="folder with <id>.txt predictions")
    p.add_argument("--name")
    p.add_argument("-v", "--verbose", action="store_true", help="print all subsets")
    p = sub.add_parser("compare", parents=[common])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--keys", default="word_p100,word_rel_p50,syl_p100,on50_f,frame_iou")
    p.add_argument("--lang", default="", help="only the songs of this language (en, de, other)")
    p = sub.add_parser("agreement", parents=[common])
    p.add_argument("--songs", default=str(ROOT / "songs"), help="song folder with index.txt")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-text", type=float, default=0.9, help="minimum similarity of the two texts")
    p.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "baseline": cmd_baseline, "evaluate": cmd_evaluate, "compare": cmd_compare,
     "agreement": cmd_agreement}[args.cmd](args)


if __name__ == "__main__":
    main()
