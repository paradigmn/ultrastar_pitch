#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          dali_data.py
@brief         DALI v2.0 as extra training data for the CTC aligner (package 4.3, test of its value)
@author        paradigm

DALI (Meseguer-Brocal et al., ISMIR 2018; https://github.com/gabolsgabs/DALI) has note, word, line and paragraph
annotations of 7,756 songs from karaoke community files, automatically aligned to a YouTube video per song. Licence:
CC BY-NC-SA 4.0, "non-commercial research use only" (COPYRIGHT.txt of the repo); the audio is not part of the
dataset. Everything stays in dev/results/dali/ (gitignored); never commit or pass on annotations or audio.

The annotation files are Python pickles; they are read with a restricted unpickler that only allows the four
globals they use (DALI.Annotations.Annotations, numpy dtype / scalar, _codecs.encode), so no code of the files runs.

select    every DALI song with its YouTube id, language and NCC score; status per song:
            excluded   same normalised title as a song of our val / test lists, the timing val / test splits, the
                       evaluation songs or JamendoLyrics (title only, any artist: conservative)
            in_train   same artist + title as a song of our train selection (no new song, left out)
            candidate  everything else (also songs of our collection outside the selection: their DALI version is
                       aligned to its own audio)
          -> dev/results/dali/selection.csv
notes     one UltraStar note file per candidate (dev/results/dali/songs/<dali id>/notes.txt): the DALI notes with
          1 ms beats (#BPM 15000, #GAP 0), pitch = MIDI - 60 of the note frequency, "~" notes as they are (melisma),
          a space after the last note of a word, a line break after every DALI line; #MP3 is set by download
download  the audio of the candidates with yt-dlp (best audio stream, no re-encoding) into the song folder, sets
          #MP3; failures -> dev/results/dali/download_errors.csv (resumable); stops all requests as soon as YouTube
          answers with a bot check or a rate limit
process   per downloaded song into dev/results/dali/cache/ (id dali_<dali id>): the vocals separated as the tool does it
          (htdemucs_vocals.onnx, 16 kHz mono int16; --trt: TensorRT fp16, NaN set to 0, see FiniteSeparator), the mix
          (ffmpeg 16 kHz mono int16, for the bleed augmentation),
          labels.npz (offset 0) and the RMVPE track (as cuenet.py rmvpe); then a check of the DALI timing with a CTC
          model (--model, default the fine-tuned a0_cv9): forced alignment of the DALI syllables (timing_baseline_ctc
          .align, as "CTC alone"), compared with the DALI starts of words and lines -> one row per song in
          dev/results/dali/check.csv (resumable). The pitch-based timing score of label_quality.py is no usable filter
          here (2026-12-02, 13 test songs: 1 passes, while their vocal energy fits the notes in most of them).
filter    songs whose words are more than 0.5 s off in at most --max-gross % and whose median signed word error is at
          most --max-shift ms (defaults 15 % / 150 ms: 239 of our 249 val songs pass with a0_cv9) -> cache.csv (id,
          path, split train, timing_score = share of words within 0.3 s) for ctc_finetune.py prepare --source dali;
          leakage guards: only songs still "candidate" in selection.csv, no song whose word 8-grams overlap one
          protected song (protected_paths + JamendoLyrics) by >= --max-overlap (0.3; catches title variants such as
          "ß" vs "ss" or typos), one song per YouTube video (DALI has a few songs twice) -> filter_dropped.csv
status    counts per step
cache     (older variant, kept for reference) the songs of a label_quality.py scores.csv with timing_score >=
          --min-timing and |drift| <= --max-drift into the cache

    python dev/dali_data.py select
    python dev/dali_data.py notes
    python dev/dali_data.py download --workers 3
    python dev/dali_data.py process
    python dev/dali_data.py filter
    python dev/ctc_finetune.py prepare --source dali
"""

import argparse
import csv
import gzip
import io
import math
import os
import pickle
import re
import subprocess
import sys
import threading
import time
import unicodedata
import wave
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DALI_ZIP = ROOT / ".claude" / "datasets" / "DALI_v2.0.zip"
OUT = ROOT / "dev" / "results" / "dali"
SONGS = OUT / "songs"
CACHE = OUT / "cache"
BPM = 15000                     # 1 ms beats (UltraStar beats are quarter beats: 4 * 15000 per minute)
YOUTUBE = "https://www.youtube.com/watch?v="
SR = 16000


# --------------------------------------------------------------------------- #
# reading the DALI pickles safely
# --------------------------------------------------------------------------- #
class Annotations:
    """ stand-in for DALI.Annotations.Annotations (the pickles only set its attributes) """


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("DALI.Annotations", "Annotations"):
            return Annotations
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "scalar":
            from numpy._core.multiarray import scalar
            return scalar
        if (module, name) == ("_codecs", "encode"):
            import _codecs
            return _codecs.encode
        raise pickle.UnpicklingError("forbidden global {0}.{1}".format(module, name))


def read_dali(zip_path: Path = DALI_ZIP, keep=None):
    """ yield the Annotations of every song of the zip (only the ids in keep, if given) """
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".gz") or "/." in name:
                continue
            if keep is not None and Path(name).name[:-3] not in keep:
                continue
            yield _SafeUnpickler(io.BytesIO(gzip.decompress(z.read(name))), encoding="latin1").load()


# --------------------------------------------------------------------------- #
# select
# --------------------------------------------------------------------------- #
TRANSLIT = str.maketrans({"ß": "ss", "ẞ": "ss", "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe", "ø": "o", "Ø": "o",
                          "ł": "l", "Ł": "l", "đ": "d", "Đ": "d"})   # letters without an NFKD decomposition


def ascii_lower(s: str) -> str:
    return unicodedata.normalize("NFKD", (s or "").translate(TRANSLIT)).encode("ascii", "ignore").decode().lower()


def norm(s: str) -> str:
    """ artist / title key: ascii, lower case, without brackets, "feat." parts and non-alphanumerics """
    s = ascii_lower(s)
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"\b(feat|ft)\b.*", " ", s)
    s = s.replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", "", s)


def header(path: str):
    """ (artist, title) of a note file, None if missing """
    try:
        raw = open(path, "rb").read(4000)
    except OSError:
        return None
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("cp1252", "replace")
    a = re.search(r"^#ARTIST:(.*)$", txt, re.M | re.I)
    t = re.search(r"^#TITLE:(.*)$", txt, re.M | re.I)
    return (a.group(1).strip(), t.group(1).strip()) if a and t else None


def read_text(path) -> str:
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


NOTE_RE = re.compile(r"^[:*FRG]\s+-?\d+\s+\d+\s+-?\d+ ?(.*)$")
NGRAM = 8


def text_grams(text: str, n: int = NGRAM) -> set:
    """ word n-grams of a lyrics text (ascii, lower case, without apostrophes) """
    w = re.findall(r"[a-z0-9]+", ascii_lower(text).replace("'", ""))
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def note_grams(path, n: int = NGRAM) -> set:
    """ word n-grams of the lyrics of a note file (syllables joined, a line break as a word border) """
    try:
        lines = read_text(path).splitlines()
    except OSError:
        return set()
    parts = []
    for ln in lines:
        m = NOTE_RE.match(ln)
        if m:
            parts.append(m.group(1))
        elif ln.startswith("-"):
            parts.append(" ")
    return text_grams("".join(parts).replace("~", ""), n)


def protected_paths() -> list:
    """ note files of every song that must not reach the training: our val / test, the timing val / test splits and
        the evaluation songs """
    paths = []
    for name in ("val.txt", "test.txt"):
        paths += [x.strip() for x in open(ROOT / "dev" / "lists" / "pitchnet" / name, encoding="utf-8") if x.strip()]
    for name in ("rmvpe_batch_songs.txt", "rmvpe_batch_songs_2021plus.txt"):
        p = ROOT / "dev" / "lists" / name
        if p.exists():
            paths += [x.strip() for x in open(p, encoding="utf-8") if x.strip() and not x.startswith("#")]
    for split in ("val", "test"):
        m = ROOT / "dev" / "results" / "timing_eval" / split / "manifest.csv"
        if m.exists():
            paths += [r["path"] for r in csv.DictReader(open(m, encoding="utf-8")) if r.get("path")]
    return list(dict.fromkeys(paths))


JAMENDO = ROOT / "dev" / "results" / "jamendo" / "raw"


def protected_titles() -> set:
    """ normalised titles of the protected songs (protected_paths) and of JamendoLyrics """
    titles = set()
    for p in protected_paths():
        h = header(p)
        if h:
            titles.add(norm(h[1]))
    jam = JAMENDO / "JamendoLyrics.csv"
    if jam.exists():
        titles |= {norm(r["Title"]) for r in csv.DictReader(open(jam, encoding="utf-8"))}
    titles.discard("")
    return titles


def protected_grams() -> tuple:
    """ ({word n-gram: indices of the protected songs containing it}, number of protected songs): the note files of
        protected_paths and the JamendoLyrics lyrics; catches title variants the title key misses """
    sets = [note_grams(p) for p in protected_paths()]
    sets += [text_grams(read_text(f)) for f in sorted((JAMENDO / "lyrics").glob("*.txt")) if not f.name.endswith(".words.txt")]
    index = defaultdict(set)
    for k, g in enumerate(sets):
        for x in g:
            index[x].add(k)
    return index, sum(1 for g in sets if g)


def cmd_select(args):
    titles = protected_titles()
    train = set()
    for p in open(ROOT / "dev" / "lists" / "pitchnet" / "train.txt", encoding="utf-8"):
        h = header(p.strip())
        if h:
            train.add((norm(h[0]), norm(h[1])))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in read_dali():
        i = e.info
        a = e.annotations["annot"]
        lang = ((i.get("metadata") or {}).get("language") or "").lower()
        key = (norm(i["artist"]), norm(i["title"]))
        status = "excluded" if key[1] in titles else ("in_train" if key in train else "candidate")
        line_s = sum(max(0.0, float(x["time"][1]) - float(x["time"][0])) for x in a["lines"])
        rows.append({"id": i["id"], "youtube": i["audio"].get("url") or "", "language": lang, "status": status,
                     "ncc": "{0:.4f}".format(float(i["scores"]["NCC"])), "n_lines": len(a["lines"]),
                     "line_s": "{0:.1f}".format(line_s), "artist": i["artist"], "title": i["title"]})
    rows.sort(key=lambda r: r["id"])
    with open(OUT / "selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = Counter((r["status"], r["language"] if r["language"] in ("english", "german") else "other") for r in rows)
    print("protected titles", len(titles), "train keys", len(train))
    for k in sorted(c):
        print(k, c[k])


def read_selection(status=None) -> list:
    with open(OUT / "selection.csv", newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if status is None or r["status"] == status]


# --------------------------------------------------------------------------- #
# notes
# --------------------------------------------------------------------------- #
def note_lines(e) -> list:
    """ [[(t0, t1, text, pitch, word index)], ...] per DALI line, notes sorted by time; None if notes or words lack
        their parent index and can't be placed by time """
    a = e.annotations["annot"]
    notes, words = a["notes"], a["words"]
    w_t = np.array([[float(w["time"][0]), float(w["time"][1])] for w in words]) if words else np.zeros((0, 2))
    out = defaultdict(list)
    for n in notes:
        t0, t1 = float(n["time"][0]), float(n["time"][1])
        wi = n.get("index")
        if wi is None:                                  # ~2 % of the songs: place the note in the word by time
            hit = np.where((w_t[:, 0] <= t0 + 1e-3) & (t0 < w_t[:, 1]))[0] if len(w_t) else []
            if len(hit) == 0:
                return None
            wi = int(hit[0])
        if not 0 <= wi < len(words) or words[wi].get("index") is None:
            return None
        f = float(n["freq"][0]) if n.get("freq") is not None else 0.0
        pitch = int(round(69.0 + 12.0 * math.log2(f / 440.0))) - 60 if f > 0 else 0
        out[int(words[wi]["index"])].append((t0, t1, str(n["text"]), pitch, wi))
    return [sorted(out[k]) for k in sorted(out)]


def write_notes(e, folder: Path, audio_name: str = "") -> bool:
    lines = note_lines(e)
    if not lines:
        return False
    i = e.info
    lang = ((i.get("metadata") or {}).get("language") or "").capitalize()
    out = ["#TITLE:{0}".format(i["title"]), "#ARTIST:{0}".format(i["artist"]), "#LANGUAGE:{0}".format(lang)]
    if audio_name:
        out.append("#MP3:{0}".format(audio_name))
    out += ["#BPM:{0:g}".format(BPM), "#GAP:0"]
    flat = [(li, k, n) for li, ln in enumerate(lines) for k, n in enumerate(ln)]
    starts = [int(round(n[0] * 1000.0)) for _, _, n in flat]
    last_end = 0                                     # DALI times can be slightly negative; notes start at >= 0
    for j, (li, k, n) in enumerate(flat):
        t0, t1, text, pitch, wi = n
        start = max(starts[j], last_end)
        end = int(round(t1 * 1000.0))
        if j + 1 < len(flat):
            end = min(end, max(starts[j + 1], start + 1))
        end = max(end, start + 1)
        nxt = flat[j + 1] if j + 1 < len(flat) else None
        word_end = nxt is None or nxt[0] != li or nxt[2][4] != wi
        text = text.strip() + (" " if word_end and nxt is not None and nxt[0] == li else "")
        if not text.strip():
            text = "~" + text
        out.append(": {0} {1} {2} {3}".format(start, end - start, pitch, text))
        last_end = end
        if nxt is not None and nxt[0] != li:
            out.append("- {0}".format(end))
    out.append("E")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "notes.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    return True


def cmd_notes(args):
    cand = {r["id"]: r for r in read_selection("candidate")}
    done, failed = 0, 0
    for e in read_dali(keep=set(cand)):
        folder = SONGS / e.info["id"]
        audio = next((p.name for p in folder.glob("audio.*") if not p.name.endswith(".part")), "") if folder.exists() else ""
        if write_notes(e, folder, audio):
            done += 1
        else:
            failed += 1
    print("note files written {0}, failed {1}".format(done, failed))


# --------------------------------------------------------------------------- #
# download
# --------------------------------------------------------------------------- #
def set_audio(folder: Path, name: str):
    """ put #MP3:<name> into the note file (before #BPM) """
    p = folder / "notes.txt"
    lines = [x for x in p.read_text(encoding="utf-8").splitlines() if not x.startswith("#MP3:")]
    k = next(i for i, x in enumerate(lines) if x.startswith("#BPM:"))
    lines.insert(k, "#MP3:{0}".format(name))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


STOP = threading.Event()          # set when YouTube starts to block (bot check, rate limit): no further requests
BLOCKED = ("not a bot", "429", "Too Many Requests", "rate-limit", "rate limit")


def download_one(r: dict, ytdlp: str, sleep_s: float) -> tuple:
    if STOP.is_set():
        return r["id"], "stopped", ""
    folder = SONGS / r["id"]
    have = [p for p in folder.glob("audio.*") if not p.name.endswith((".part", ".ytdl"))]
    if have:
        return r["id"], "have", ""
    cmd = [ytdlp, "-f", "bestaudio/best", "--no-playlist", "--no-progress", "--retries", "3",
           "-o", str(folder / "audio.%(ext)s"), "--print", "after_move:filepath", YOUTUBE + r["youtube"]]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    time.sleep(sleep_s)
    files = [x for x in folder.glob("audio.*") if not x.name.endswith((".part", ".ytdl"))]
    if p.returncode != 0 or not files:
        err = (p.stderr.strip().splitlines() or ["exit {0}".format(p.returncode)])[-1]
        if any(b in p.stderr for b in BLOCKED):
            STOP.set()
            return r["id"], "blocked", err[:300]
        return r["id"], "error", err[:300]
    set_audio(folder, files[0].name)
    return r["id"], "ok", ""


def cmd_download(args):
    ytdlp = args.ytdlp or "yt-dlp"
    rows = [r for r in read_selection("candidate") if (SONGS / r["id"] / "notes.txt").exists()]
    if args.languages:
        langs = set(args.languages.split(","))
        rows = [r for r in rows if r["language"] in langs]
    if args.limit:
        rows = rows[: args.limit]
    err_path = OUT / "download_errors.csv"
    failed = set()
    if err_path.exists() and not args.retry_errors:
        failed = {r["id"] for r in csv.DictReader(open(err_path, encoding="utf-8"))}
    todo = [r for r in rows if r["id"] not in failed]
    print("{0} songs, {1} skipped as failed before".format(len(todo), len(rows) - len(todo)), flush=True)
    c = Counter()
    t = time.time()
    new_err = open(err_path, "a", newline="", encoding="utf-8")
    w = csv.writer(new_err)
    if err_path.stat().st_size == 0:
        w.writerow(["id", "youtube", "error"])
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_one, r, ytdlp, args.sleep): r for r in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                sid, st, err = fut.result()
            except Exception as exc:                    # timeout or the like
                sid, st, err = r["id"], "error", repr(exc)[:300]
            c[st] += 1
            if st == "blocked" and c["blocked"] == 1:
                print("YouTube blocks the requests, stopping:", err, flush=True)
            if st == "error":
                w.writerow([sid, r["youtube"], err])
                new_err.flush()
            if k % 50 == 0:
                print("{0}/{1} {2} {3:.0f} s".format(k, len(todo), dict(c), time.time() - t), flush=True)
    new_err.close()
    print("done", dict(c))
    with open(OUT / "songs.txt", "w", encoding="utf-8") as f:
        for r in read_selection("candidate"):
            folder = SONGS / r["id"]
            if (folder / "notes.txt").exists() and any(not p.name.endswith((".part", ".ytdl")) for p in folder.glob("audio.*")):
                f.write(str(folder / "notes.txt") + "\n")


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
def read_wav16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getsampwidth() != 2:
            raise ValueError("{0}: {1} Hz, {2} bytes".format(path, w.getframerate(), w.getsampwidth()))
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1).astype(np.int16)
    return x


def decode_mix(path: Path, n: int) -> np.ndarray:
    """ the audio as the tool decodes it (ffmpeg, 16 kHz, mono, int16), cut / padded to the vocals length n """
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    m = np.frombuffer(raw, dtype=np.int16)
    out = np.zeros(n, dtype=np.int16)
    out[: min(n, len(m))] = m[:n]
    return out


def cmd_cache(args):
    sys.path.insert(0, str(ROOT))
    from ultrastar_pitch import rmvpe
    with open(OUT / "scores.csv", newline="", encoding="utf-8") as f:
        scores = list(csv.DictReader(f))
    CACHE.mkdir(parents=True, exist_ok=True)

    def fnum(r, k):
        try:
            return float(r[k])
        except (KeyError, ValueError):
            return float("nan")
    keep = [r for r in scores if r["status"] == "ok" and fnum(r, "timing_score") >= args.min_timing
            and abs(fnum(r, "drift_ms_per_min")) <= args.max_drift]
    print("{0} of {1} scored songs pass (timing_score >= {2}, |drift| <= {3})".format(
        len(keep), len(scores), args.min_timing, args.max_drift), flush=True)
    model = rmvpe.Rmvpe(gpu=args.device != "cpu")
    rows, t = [], time.time()
    for k, r in enumerate(keep, 1):
        folder = Path(r["path"]).parent
        sid = "dali_" + folder.name
        vfiles = sorted(folder.glob("vocals*.wav"))
        if not vfiles:
            continue
        if not (CACHE / (sid + ".rmvpe.npz")).exists():
            x = read_wav16(vfiles[0])
            audio = [p for p in folder.glob("audio.*") if not p.name.endswith((".part", ".ytdl"))]
            if not audio:
                continue
            np.save(CACHE / (sid + ".vocals.npy"), x)
            np.save(CACHE / (sid + ".mix.npy"), decode_mix(audio[0], len(x)))
            np.savez(CACHE / (sid + ".labels.npz"), offset_s=np.float64(fnum(r, "offset_ms") / 1000.0))
            f0, conf = rmvpe.decode_salience(model.salience(x.astype(np.float32) / 32768.0), threshold=0.15)
            midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
            np.savez_compressed(CACHE / (sid + ".rmvpe.npz"), midi=midi.astype(np.float16), conf=conf.astype(np.float16))
        rows.append({"id": sid, "path": r["path"], "split": "train", "timing_score": r["timing_score"]})
        if k % 100 == 0:
            print("{0}/{1} {2:.0f} s".format(k, len(keep), time.time() - t), flush=True)
    with open(OUT / "cache.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "path", "split", "timing_score"])
        w.writeheader()
        w.writerows(rows)
    print("cached {0} songs -> {1}".format(len(rows), OUT / "cache.csv"))


CHECK_FIELDS = ["id", "language", "duration_s", "n_words", "n_lines", "word_p300", "word_gt500", "word_shift_ms",
                "word_medae_ms", "line_p300", "line_gt500", "seconds", "status"]


def check_song(song, times) -> dict:
    """ DALI word / line starts against the CTC alignment (times per syllable of song.syllables) """
    syl = song.syllables
    ref = np.array([song.notes[x["notes"][0]]["t0"] for x in syl])
    pred = np.array([t[0] for t in times])
    word = np.array([bool(x.get("word_start")) for x in syl])
    first = np.array([k == 0 or syl[k]["line"] != syl[k - 1]["line"] for k in range(len(syl))])
    dw = pred[word] - ref[word]
    dl = pred[first] - ref[first]
    return {"n_words": int(word.sum()), "n_lines": int(first.sum()),
            "word_p300": round(float(np.mean(np.abs(dw) <= 0.3)), 4),
            "word_gt500": round(float(np.mean(np.abs(dw) > 0.5)), 4),
            "word_shift_ms": round(1000 * float(np.median(dw)), 1),
            "word_medae_ms": round(1000 * float(np.median(np.abs(dw))), 1),
            "line_p300": round(float(np.mean(np.abs(dl) <= 0.3)), 4),
            "line_gt500": round(float(np.mean(np.abs(dl) > 0.5)), 4)}


class FiniteSeparator:
    """ The TensorRT fp16 engine of htdemucs_vocals.onnx returns NaN in exact digital silence (all-zero audio), which
        ffmpeg turns into full-scale samples in the 16 kHz vocals (2026-12-05: 14 of the 1,544 DALI songs processed
        before this fix, 1.7-10.8 s each, all in silent passages; CUDA fp32 gives finite values there). This wrapper
        sets non-finite samples of the vocal stem to 0; everything else is passed to the separator unchanged. """

    def __init__(self, separator):
        self._separator = separator

    def __getattr__(self, name):
        return getattr(self._separator, name)

    def separate(self, wav, progress=None):
        return np.nan_to_num(self._separator.separate(wav, progress), nan=0.0, posinf=0.0, neginf=0.0)


def cmd_process(args):
    import logging
    logging.disable(logging.WARNING)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "dev"))
    import torch
    from ultrastar_pitch.project_parser import ProjectParser
    from ultrastar_pitch.vocal_separator import VocalSeparator
    from ultrastar_pitch import rmvpe
    import ctc_models
    import timing_baseline_ctc as tb
    from timing_eval import Song
    if torch.cuda.is_available() and args.torch_mem > 0:     # share the GPU with a training
        torch.cuda.set_per_process_memory_fraction(args.torch_mem, 0)
    CACHE.mkdir(parents=True, exist_ok=True)
    ort_cuda = ("CUDAExecutionProvider", {"gpu_mem_limit": int(args.ort_mem_gb * 2 ** 30),
                                          "arena_extend_strategy": "kSameAsRequested"})
    providers = [ort_cuda, "CPUExecutionProvider"]
    if args.trt:                                        # TensorRT fp16 (needs tensorrt_libs on LD_LIBRARY_PATH)
        (OUT / "trt_cache").mkdir(parents=True, exist_ok=True)
        providers.insert(0, ("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                           "trt_engine_cache_path": str(OUT / "trt_cache"),
                                                           "trt_max_workspace_size": 3 * 2 ** 30}))
    sep = VocalSeparator(str(ROOT / "models" / "htdemucs_vocals.onnx"), providers=providers)
    if args.trt and "TensorrtExecutionProvider" not in sep._session.get_providers():
        raise SystemExit("TensorRT requested but not active: {0}".format(sep._session.get_providers()))
    if args.trt:
        sep = FiniteSeparator(sep)
    rm = rmvpe.Rmvpe(gpu=True)
    model = ctc_models.CTCModel(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    check = OUT / "check.csv"
    done = set()
    if check.exists():
        done = {r["id"] for r in csv.DictReader(open(check, encoding="utf-8"))}
    sel = {r["id"]: r for r in read_selection("candidate")}
    todo = []
    for did in sel:
        folder = SONGS / did
        if did in done or not (folder / "notes.txt").exists():
            continue
        if any(not x.name.endswith((".part", ".ytdl")) for x in folder.glob("audio.*")):
            todo.append(did)
    if args.limit:
        todo = todo[: args.limit]
    print("{0} songs to process ({1} done before)".format(len(todo), len(done)), flush=True)
    new = not check.exists()
    out = open(check, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=CHECK_FIELDS)
    if new:
        w.writeheader()
    t_all = time.time()
    for k, did in enumerate(todo, 1):
        t = time.time()
        folder = SONGS / did
        sid = "dali_" + did
        row = {"id": did, "language": sel[did]["language"], "status": "ok"}
        try:
            parser = ProjectParser()
            parser.load_note_file(str(folder / "notes.txt"))
            parser.vocals_sample_rate = SR
            x = np.asarray(parser.load_audio(SR, separator=sep, use_vocals_file=False))
            if x.dtype != np.int16:
                raise TypeError("vocals as {0}, expected int16".format(x.dtype))
            audio = [a for a in folder.glob("audio.*") if not a.name.endswith((".part", ".ytdl"))][0]
            np.save(CACHE / (sid + ".vocals.npy"), x)
            np.save(CACHE / (sid + ".mix.npy"), decode_mix(audio, len(x)))
            np.savez(CACHE / (sid + ".labels.npz"), offset_s=np.float64(0.0))
            v = x.astype(np.float32) / 32768.0
            f0, conf = rmvpe.decode_salience(rm.salience(v), threshold=0.15)
            midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
            np.savez_compressed(CACHE / (sid + ".rmvpe.npz"), midi=midi.astype(np.float16), conf=conf.astype(np.float16))
            em = model.emission(v)
            song = Song(str(folder / "notes.txt"))
            sylls = [{"text": x2["text"], "word_start": bool(x2.get("word_start")), "line": x2["line"]}
                     for x2 in song.syllables]
            times = tb.align(em, sylls, args.model)
            row.update(check_song(song, times))
            row["duration_s"] = round(len(x) / SR, 1)
        except Exception as exc:                        # noqa: BLE001 (one bad song must not stop the run)
            row["status"] = "error: " + repr(exc)[:200]
        row["seconds"] = round(time.time() - t, 1)
        w.writerow(row)
        out.flush()
        if k % 25 == 0 or k == len(todo):
            print("{0}/{1} {2:.1f} s/song".format(k, len(todo), (time.time() - t_all) / k), flush=True)
    out.close()


def cmd_filter(args):
    sel = {r["id"]: r for r in read_selection()}
    rows = [r for r in csv.DictReader(open(OUT / "check.csv", encoding="utf-8")) if r["status"] == "ok"]
    keep = [r for r in rows if 100 * float(r["word_gt500"]) <= args.max_gross
            and abs(float(r["word_shift_ms"])) <= args.max_shift and (CACHE / ("dali_" + r["id"] + ".rmvpe.npz")).exists()]
    n_timing = len(keep)
    # leakage guards: the selection status (title key) and the lyrics overlap with every protected song
    index, n_prot = protected_grams()
    dropped, seen_yt, out = [], set(), []
    for r in sorted(keep, key=lambda r: r["id"]):
        if sel.get(r["id"], {}).get("status") != "candidate":
            dropped.append((r["id"], "selection status " + sel.get(r["id"], {}).get("status", "missing"), ""))
            continue
        g = note_grams(SONGS / r["id"] / "notes.txt")
        hits = Counter(k for x in g for k in index.get(x, ()))
        overlap = hits.most_common(1)[0][1] / len(g) if hits else 0.0
        if overlap >= args.max_overlap:
            dropped.append((r["id"], "lyrics overlap", "{0:.3f}".format(overlap)))
            continue
        yt = sel[r["id"]]["youtube"]
        if yt and yt in seen_yt:                     # DALI has a few songs twice (title variants, same video)
            dropped.append((r["id"], "same video as another song", yt))
            continue
        seen_yt.add(yt)
        out.append(r)
    with open(OUT / "filter_dropped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "reason", "value"])
        w.writerows(dropped)
    print("{0} protected songs with lyrics; after the timing check {1}, dropped {2}".format(
        n_prot, n_timing, dict(Counter(d[1].split(" missing")[0] if d[1].startswith("selection") else d[1] for d in dropped))))
    keep = out
    with open(OUT / "cache.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "path", "split", "timing_score"])
        w.writeheader()
        for r in keep:
            w.writerow({"id": "dali_" + r["id"], "path": str(SONGS / r["id"] / "notes.txt"), "split": "train",
                        "timing_score": r["word_p300"]})
    lang = Counter(r["language"] if r["language"] in ("english", "german") else "other" for r in keep)
    print("{0} of {1} checked songs pass (words > 0.5 s off <= {2} %, |median word error| <= {3} ms): {4}".format(
        len(keep), len(rows), args.max_gross, args.max_shift, dict(lang)))


def cmd_status(args):
    sel = read_selection()
    print("selection", Counter(r["status"] for r in sel))
    cand = [r for r in sel if r["status"] == "candidate"]
    notes = sum((SONGS / r["id"] / "notes.txt").exists() for r in cand)
    audio = sum(any(not p.name.endswith((".part", ".ytdl")) for p in (SONGS / r["id"]).glob("audio.*")) for r in cand)
    print("candidates {0}, note files {1}, audio {2}".format(len(cand), notes, audio))
    if (OUT / "download_errors.csv").exists():
        errs = list(csv.DictReader(open(OUT / "download_errors.csv", encoding="utf-8")))
        kinds = Counter(re.sub(r"\[youtube\] [\w-]+: ", "", e["error"])[:60] for e in errs)
        print("download errors", len(errs), kinds.most_common(8))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    sub.add_parser("notes")
    d = sub.add_parser("download")
    d.add_argument("--workers", type=int, default=3)
    d.add_argument("--sleep", type=float, default=1.0, help="pause per worker after every song (s)")
    d.add_argument("--languages", default="", help="e.g. english,german (default: all)")
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--retry-errors", action="store_true")
    d.add_argument("--ytdlp", default="", help="path of the yt-dlp executable (default: yt-dlp on PATH)")
    c = sub.add_parser("cache")
    c.add_argument("--min-timing", type=float, default=0.5)
    c.add_argument("--max-drift", type=float, default=20.0)
    c.add_argument("--device", default="cuda")
    pc = sub.add_parser("process")
    pc.add_argument("--model", default="hf:" + str(ROOT / "dev" / "results" / "ctc_aligner" / "ft" / "runs" / "a0_cv9" / "best"))
    pc.add_argument("--limit", type=int, default=0)
    pc.add_argument("--ort-mem-gb", type=float, default=2.0, help="GPU memory limit of the separation (onnxruntime)")
    pc.add_argument("--torch-mem", type=float, default=0.12, help="GPU memory share of the CTC emission (torch)")
    pc.add_argument("--trt", action="store_true", help="separation with TensorRT fp16 (engine cached in "
                    "dev/results/dali/trt_cache; ~4x faster on the RTX 5000; vocals within 50 dB SNR of fp32 CUDA "
                    "except in exact digital silence, where fp16 gives NaN, set to 0 here)")
    fl = sub.add_parser("filter")
    fl.add_argument("--max-gross", type=float, default=15.0, help="max. %% of words more than 0.5 s off")
    fl.add_argument("--max-shift", type=float, default=150.0, help="max. |median signed word error| in ms")
    fl.add_argument("--max-overlap", type=float, default=0.3,
                    help="max. share of a song's word 8-grams found in one protected song (val / test / evaluation)")
    sub.add_parser("status")
    args = ap.parse_args()
    {"select": cmd_select, "notes": cmd_notes, "download": cmd_download, "cache": cmd_cache, "process": cmd_process,
     "filter": cmd_filter, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
