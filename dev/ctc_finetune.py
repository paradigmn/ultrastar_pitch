#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          ctc_finetune.py
@brief         fine-tune a wav2vec2 CTC model on the separated vocals of the training songs (package 4.3, model A)
@author        paradigm

One character CTC model for all languages of the song collection (English, German and the others written in Latin
letters), fine-tuned from a pretrained wav2vec2 CTC checkpoint on the HTDemucs vocals of the pitchnet cache
(dev/pitchnet_data.py; train split of dev/lists/pitchnet/selection.csv, never the val / test songs). The text and the
times come from the note files (timing_eval.Song, all note kinds), shifted by the offset of the cache labels
(offset_ms of label_quality.py), as for cuenet.

  prepare  python dev/ctc_finetune.py prepare
           line index of the train and val songs (times, normalised text, flags) -> dev/results/ctc_aligner/ft/
  train    python dev/ctc_finetune.py train --name a0 --init hf_w2v_en [--epochs 6]
           -> dev/results/ctc_aligner/ft/runs/<name>/: log.txt, history.json, best/ and last/ (Hugging Face folders,
           usable as --model hf:<folder> in timing_baseline_ctc.py)
  score    python dev/ctc_finetune.py score <folder> [...] [--out x.jsonl]
           val loss per character and greedy CER per language (en / de / other / all) on all val windows

Vocabulary: blank <pad> (0), word separator | (1), apostrophe, a-z, ä ö ü ß, <unk>; normalised with
ctc_models.ModelInfo.normalise, the same function the alignment uses (lower case, other letters folded to their base
letter). The output head is initialised from the head of the start model (same character, else ä/ö/ü/ß from a/o/u/s).

Training windows (new every epoch): the lines of a song are cut into random groups of consecutive lines (target
length 3-22 s, at most --max-s), so every line is seen once per epoch, alone or with its neighbours and the gaps between
them. A window starts and ends inside the gaps around its group (at most halfway to the next annotated note, at most
0.6 s before the first and 0.8 s after the last note), so the audio of other notes stays out. Lines are never put
into a window, and windows never span a gap, when the text cannot match the audio: lines with digits, with letters
outside the Latin alphabet or with no letters at all; gaps with more than --sung-gap s of RMVPE-voiced vocals
(unannotated singing, backing vocals) or longer than --max-gap s. A few windows (--empty) come from long gaps
without voiced frames and have an empty target (blank only). Input: the vocals, with probability --bleed-p some of the
accompaniment added back (separation bleed), normalised per window like the feature extractor (zero mean, unit
variance). Loss: CTC per character (sum over the batch / number of target characters); fp16 autocast with a grad
scaler (Turing GPU: no bf16); the convolutional feature encoder stays frozen.

--gap-token (ablation): one more output <star> for unannotated singing. Windows may then span sung gaps; such a gap is
written "*" in the target instead of the word separator, and some sung gaps (> 1 s voiced) are windows of their own with
the target "*". Here a gap counts as sung by the voiced runs that begin after the end of the line before (sung_new), so
a held last note that the file ends early is no unannotated singing. ctc_models.model_info takes <star> as the star
token of the model, so the alignment puts it between the lines (as for MMS), where it can absorb singing that the
lyrics leave out.

--onset-ce W (ablation, after Cheng 2025): W times a frame cross entropy at the annotated syllable onsets is added to
the CTC loss: -log of the probability of the syllable's first letter within +-1 frame of its onset (the index keeps
the onset and the character position of every syllable, `line_onsets`), so the letters are emitted where the files
start the syllables instead of anywhere inside them.

--pitch-ce W (ablation, after Huang et al. 2022, who add a pitch target to the CTC aligner, weight 0.5): a second
linear head on the last hidden states predicts per output frame the pitch class of the annotated note (12 classes,
octave folded, the cleaned pitchnet labels of the cache: transposition applied, note edges unlabelled) or "no note"
(class 12, the frames farther than the pitchnet unvoiced gap from every note); frames between are ignored. W times its
cross entropy (mean over the labelled frames) is added to the CTC loss. The head only shapes the shared layers during
training: it is not saved with the model, so the aligner and its size stay the same.

--bleed-snr LO,HI and --ramp-p P (weak / masked vocals, 2026-12-04: on val, lines whose vocals lie more than 5 dB
below the accompaniment hold a quarter of the words and almost half of the gross errors): instead of adding up to 30 %
of the accompaniment (mix - vocals), a window chosen with --bleed-p gets the accompaniment at the gain that puts the
vocals LO..HI dB (uniform) above it, at most at the level of the original mix; before that, with probability P, the
vocals of the window are faded in or out over --ramp-db dB (linear in dB, random direction), like a quiet start.
Without these options the windows are the same as before.

--second-p P and --second-db LO,HI (plan A4, 2026-12-11, second-voice augmentation; on val, lines with backing vocals
at least as loud as the lead hold 10 % of the words and 42.5 % of the gross errors of model A): with probability P a
window gets the vocals of another training song added (the same length, read from the start of a random training
window of that song), at LO..HI dB (uniform) relative to the energy of the window's own vocals; the target stays the
window's own lyrics. Before the accompaniment of --bleed-p. Without --second-p (default 0) the windows are the same
as before. --second-source same (plan A4b, 2026-12-11: in the listening audit half of the real gross errors had a
second voice of the same song) takes the vocals from another training window of the same song that does not overlap
the window (same singer, key and production; usually other words); --second-source other (default) is A4.
"""

import argparse
import csv
import json
import logging
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import ctc_models  # noqa: E402

CACHE = ROOT / "dev" / "results" / "pitchnet_cache"
LISTS = ROOT / "dev" / "lists" / "pitchnet"
OUT = ROOT / "dev" / "results" / "ctc_aligner" / "ft"
# training sources: song list (id, path, split, timing_score) and cache folder (<id>.vocals / mix / labels / rmvpe)
SOURCES = {"ours": (LISTS / "selection.csv", CACHE),
           "dali": (ROOT / "dev" / "results" / "dali" / "cache.csv", ROOT / "dev" / "results" / "dali" / "cache")}
SR = 16000
HOP = 320
RMVPE_HOP_S = 0.01
LABEL_HOP_S = 0.01               # pitchnet labels.npz: one label per 10 ms frame, centred at k * 10 ms
N_PITCH = 13                     # --pitch-ce: pitch classes 0-11 and "no note" (12)
FRAME_CENTRE_S = 0.0125          # centre of the first wav2vec2 frame (receptive field 400 samples, hop 320)

LABELS = ["<pad>", "|", "'"] + list("abcdefghijklmnopqrstuvwxyz") + list("äöüß") + ["<unk>"]
STAR = "<star>"                 # --gap-token: unannotated singing (written "*" in the target strings)
BLANK, SEP = 0, 1
FALLBACK = {"ä": "a", "ö": "o", "ü": "u", "ß": "s"}
INFO = ctc_models.ModelInfo("ft", "", LABELS, BLANK, SEP, None, HOP, "lower", True, "")


def vocab(gap_token: bool) -> list:
    return LABELS[:-1] + [STAR, "<unk>"] if gap_token else list(LABELS)


# --------------------------------------------------------------------------- #
# text
# --------------------------------------------------------------------------- #
def line_target(text: str) -> tuple:
    """ (normalised words joined by '|', ok): ok is False when the text cannot match the audio (digits, letters that
        the normalisation drops, e.g. kana or Cyrillic, or no letters at all) """
    if re.search(r"\d", text):
        return "", False
    words, kept, letters = [], 0, 0
    for w in text.split():
        letters += sum(c.isalpha() for c in w)
        n = INFO.normalise(w)
        kept += sum(c.isalpha() for c in n)
        if n:
            words.append(n)
    if not words or kept < 0.8 * letters:
        return "|".join(words), False
    return "|".join(words), True


def encode(target: str, index: dict) -> list:
    return [index[STAR] if c == "*" else index.get(c, index["<unk>"]) for c in target]


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #
def song_lines(path: str, offset_s: float) -> tuple:
    """ ([(t0, t1, text)], language, duet) of a note file: one entry per line with its first note start and last note
        end (all note kinds), times shifted by offset_s """
    from timing_eval import Song
    song = Song(path)
    lines = {}
    for s in song.syllables:
        if s["key"] is None and not s["text"].strip():
            continue
        t0 = song.notes[s["notes"][0]]["t0"] + offset_s
        t1 = max(song.notes[j]["t1"] for j in s["notes"]) + offset_s
        cur = lines.setdefault(s["line"], [t0, t1])
        cur[0], cur[1] = min(cur[0], t0), max(cur[1], t1)
    texts = song.lyrics(hyphenated=False)
    keys = sorted(lines)
    # lyrics() drops lines without text; keep only the lines with a text entry, in the same order
    with_text = []
    for k in keys:
        words = [" ".join(song.syllable_text(s).split()) for s in song.syllables if s["line"] == k]
        if any(w for w in words):
            with_text.append(k)
    if len(with_text) != len(texts):
        raise RuntimeError("line count mismatch")
    out = [(lines[k][0], lines[k][1], t, line_onsets(song, k, offset_s)) for k, t in zip(with_text, texts)]
    out.sort(key=lambda x: x[0])
    return out, str(song.meta.get("#LANGUAGE", "")).strip().lower(), song.duet


def line_onsets(song, line: int, offset_s: float) -> tuple:
    """ (target, [(onset s, character position in target)]) of one line built from its syllables: the same words as
        line_target of the line text (checked by the caller), plus where the first letter of every syllable lands """
    words = []                                  # [normalised word, [(time, position in the word)]]
    cur, cur_on = "", []

    def flush():
        nonlocal cur, cur_on
        if cur:
            words.append((cur, cur_on))
        cur, cur_on = "", []

    for s in song.syllables:
        if s["line"] != line:
            continue
        text = " ".join(song.syllable_text(s).split())
        if not text:
            continue
        if s["word_start"]:
            flush()
        for k, piece in enumerate(text.split(" ")):
            if k > 0:
                flush()
            n = INFO.normalise(piece)
            if k == 0 and n:
                cur_on.append((song.notes[s["notes"][0]]["t0"] + offset_s, len(cur)))
            cur += n
    flush()
    target, onsets = "", []
    for w, ons in words:
        if target:
            target += "|"
        onsets.extend((t, len(target) + p) for t, p in ons)
        target += w
    return target, onsets


def voiced_seconds(midi: np.ndarray, a: float, b: float) -> float:
    if b <= a:
        return 0.0
    lo, hi = int(a / RMVPE_HOP_S), int(b / RMVPE_HOP_S)
    return float((midi[max(0, lo):max(0, hi)] > 0).sum()) * RMVPE_HOP_S


def new_voiced_seconds(midi: np.ndarray, a: float, b: float, after: float) -> float:
    """ voiced seconds in [a, b) of the voiced runs that begin after the time `after` (new singing, not the held end of
        the note before) """
    lo, hi = max(0, int(after / RMVPE_HOP_S)), max(0, int(b / RMVPE_HOP_S))
    if hi <= lo:
        return 0.0
    v = midi[lo:hi] > 0
    if not v.any():
        return 0.0
    first_unvoiced = int(np.argmax(~v)) if (~v).any() else len(v)
    v[:first_unvoiced] = False                  # the run that is still going at `after`
    start = max(0, int(a / RMVPE_HOP_S) - lo)
    return float(v[start:].sum()) * RMVPE_HOP_S


def lang_group(lang: str) -> str:
    from timing_eval import language_code
    return language_code(lang)


def cmd_prepare(args):
    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    src_csv, cache = SOURCES[args.source]
    with open(src_csv, newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if (cache / (r["id"] + ".labels.npz")).exists()]
    for split in (("train", "val") if args.source == "ours" else ("train",)):
        songs, stats = [], {"songs": 0, "duet": 0, "failed": 0, "lines": 0, "bad_lines": 0, "onset_mismatch": 0}
        for r in rows:
            if r["split"] != split:
                continue
            sid = r["id"]
            try:
                with np.load(cache / (sid + ".labels.npz")) as z:
                    offset_s = float(z["offset_s"])
                lines, lang, duet = song_lines(r["path"], offset_s)
            except Exception:
                stats["failed"] += 1
                continue
            if duet:
                stats["duet"] += 1
                continue
            n = len(np.load(cache / (sid + ".vocals.npy"), mmap_mode="r"))
            with np.load(cache / (sid + ".rmvpe.npz")) as z:
                midi = z["midi"].astype(np.float32)
            dur = n / SR
            lines = [ln for ln in lines if ln[0] >= 0.0 and ln[1] <= dur and ln[1] > ln[0]]
            if not lines:
                continue
            t = np.array([(a, b) for a, b, _, _ in lines], dtype=np.float64)
            targets, ok = zip(*[line_target(x) for _, _, x, _ in lines])
            onsets = []                         # per line [k, 2] (onset s, position), empty if the targets differ
            for (_, _, _, (tg, ons)), target in zip(lines, targets):
                same = tg == target
                stats["onset_mismatch"] += int(not same)
                onsets.append(np.array(ons if same else [], dtype=np.float64).reshape(-1, 2))
            # gap before line i (i >= 1): voiced seconds of the vocals between the lines, outside the note tails
            sung = np.zeros(len(lines), dtype=np.float32)
            sung_new = np.zeros(len(lines), dtype=np.float32)
            for i in range(1, len(lines)):
                sung[i] = voiced_seconds(midi, t[i - 1, 1] + 0.4, t[i, 0] - 0.1)
                sung_new[i] = new_voiced_seconds(midi, t[i - 1, 1] + 0.4, t[i, 0] - 0.1, t[i - 1, 1])
            songs.append({"id": sid, "lang": lang_group(lang), "n": n, "t": t, "target": list(targets),
                          "ok": np.array(ok, dtype=bool), "sung": sung, "sung_new": sung_new, "on": onsets,
                          "timing_score": float(r.get("timing_score") or "nan")})
            if args.source != "ours":                   # songs of another source keep their cache folder
                songs[-1]["cache"] = str(cache)
            stats["songs"] += 1
            stats["lines"] += len(lines)
            stats["bad_lines"] += int((~np.array(ok)).sum())
        name = split if args.source == "ours" else args.source
        tmp = OUT / "index_{0}.pkl.tmp".format(name)
        with open(tmp, "wb") as f:
            pickle.dump(songs, f)
        tmp.replace(OUT / "index_{0}.pkl".format(name))
        hours = {}
        for s in songs:
            ok = s["ok"]
            hours[s["lang"]] = hours.get(s["lang"], 0.0) + float((s["t"][ok, 1] - s["t"][ok, 0]).sum()) / 3600
        print(split, stats, {k: round(v, 1) for k, v in sorted(hours.items())}, flush=True)


def load_index(split: str, min_timing: float = 0.0) -> list:
    with open(OUT / "index_{0}.pkl".format(split), "rb") as f:
        songs = pickle.load(f)
    return [s for s in songs if not (s["timing_score"] < min_timing)]


# --------------------------------------------------------------------------- #
# windows
# --------------------------------------------------------------------------- #
def song_windows(s: dict, rng, max_s=24.0, sung_gap=0.5, max_gap=6.0, empty_p=0.03, gap_token=False,
                 onsets=False) -> list:
    """ random windows (start_s, end_s, target) of one song for one epoch, see the module doc; gap_token: windows may
        span a sung gap, which gets the target "*" (unannotated singing) instead of the word separator, and some sung
        gaps are windows of their own with the target "*"; onsets: (start_s, end_s, target, [(onset s after the window
        start, character position in the target)]) """
    t, ok, sung = s["t"], s["ok"], s["sung"]
    star_gap = s["sung_new"] if gap_token else sung    # new singing in the gap (not the held end of a note)
    dur = s["n"] / SR
    n = len(t)
    # may line i-1 and line i share a window? (both usable, gap neither sung nor too long)
    joinable = np.zeros(n, dtype=bool)
    for i in range(1, n):
        gap = t[i, 0] - t[i - 1, 1]
        joinable[i] = ok[i] and ok[i - 1] and (gap_token or sung[i] <= sung_gap) and gap <= max_gap
    # earliest start / latest end around each line (halfway to the neighbouring notes of any line)
    lo = np.maximum(t[:, 0] - 0.6, 0.0)
    hi = np.minimum(t[:, 1] + 0.8, dur)
    prev_end = np.maximum.accumulate(t[:, 1])
    for i in range(1, n):
        mid = 0.5 * (prev_end[i - 1] + t[i, 0])
        lo[i] = max(lo[i], mid)
        if sung[i] > sung_gap:                  # singing in the gap: stay close to the notes
            lo[i] = max(lo[i], t[i, 0] - 0.15)
    next_start = np.minimum.accumulate(t[::-1, 0])[::-1]
    for i in range(n - 1):
        mid = 0.5 * (t[i, 1] + next_start[i + 1])
        hi[i] = min(hi[i], mid)
        if sung[i + 1] > sung_gap:
            hi[i] = min(hi[i], t[i, 1] + 0.4)
    out = []
    i = 0
    while i < n:
        if not ok[i]:
            i += 1
            continue
        goal = rng.uniform(3.0, 22.0)
        j = i
        while j + 1 < n and joinable[j + 1] and (t[j + 1, 1] - t[i, 0]) <= min(goal, max_s - 1.0):
            j += 1
        if t[j, 1] < t[i, 0] or (t[j, 1] - t[i, 0]) > max_s - 0.2:
            i = j + 1                           # a single line longer than the window limit
            continue
        a_lo, a_hi = lo[i], max(lo[i], t[i, 0] - 0.05)
        b_lo, b_hi = min(hi[j], t[j, 1] + 0.05), hi[j]
        start = rng.uniform(a_lo, a_hi) if a_hi > a_lo else a_lo
        end = rng.uniform(b_lo, b_hi) if b_hi > b_lo else b_hi
        end = min(end, start + max_s)
        if end - start > 0.5:
            parts = [s["target"][i]]
            offsets = [0]
            for k in range(i + 1, j + 1):
                parts.append("*" if star_gap[k] > sung_gap else "|")
                offsets.append(sum(len(x) for x in parts))
                parts.append(s["target"][k])
            if onsets:
                ons = [(float(tt) - start, int(off + pos)) for k, off in zip(range(i, j + 1), offsets)
                       for tt, pos in s["on"][k] if start <= tt < end]
                out.append((start, end, "".join(parts), ons))
            else:
                out.append((start, end, "".join(parts)))
        i = j + 1
    if gap_token:                               # sung gaps alone: target "*"
        for i in range(1, n):
            a, b = t[i - 1, 1] + 0.4, t[i, 0] - 0.1
            if star_gap[i] > 1.0 and b - a > 1.0 and rng.random() < 0.3:
                out.append((a, min(b, a + max_s), "*", []) if onsets else (a, min(b, a + max_s), "*"))
    # windows without singing from long quiet gaps (target: blank only)
    if empty_p > 0:
        for i in range(1, n):
            gap = t[i, 0] - t[i - 1, 1]
            if gap > 3.0 and sung[i] < 0.1 and rng.random() < empty_p * 10:
                a, b = t[i - 1, 1] + 0.8, t[i, 0] - 0.3
                if b - a > 1.5:
                    length = min(b - a, rng.uniform(1.5, 8.0))
                    start = rng.uniform(a, b - length)
                    out.append((start, start + length, "", []) if onsets else (start, start + length, ""))
    return out


class Windows(Dataset):
    """ audio [N] float32 normalised and target ids of a window list [(song index, start_s, end_s, target)] """

    def __init__(self, songs, windows, labels, bleed_p=0.3, aug=True, seed=0, pitch=False, bleed_snr=None,
                 ramp_p=0.0, ramp_db=15.0, second_p=0.0, second_db=(-10.0, 3.0), second_source="other"):
        self.songs, self.windows, self.bleed_p, self.aug, self.seed = songs, windows, bleed_p, aug, seed
        self.bleed_snr, self.ramp_p, self.ramp_db = bleed_snr, ramp_p, ramp_db
        self.second_p, self.second_db, self.second_source = second_p, second_db, second_source
        self.by_song = {}
        if second_p > 0 and second_source == "same":
            for j, w in enumerate(windows):
                self.by_song.setdefault(w[0], []).append(j)
        self.index = {c: i for i, c in enumerate(labels)}
        self.rng = None
        self.pitch = pitch
        self.pitch_cache = {}

    def pitch_target(self, si: int, a: float, n_samples: int) -> np.ndarray:
        """ pitch class 0-11 / no note 12 / ignore -100 per output frame of a window starting at a (s) """
        sid = self.songs[si]["id"]
        if sid not in self.pitch_cache:
            if len(self.pitch_cache) > 64:
                self.pitch_cache.clear()
            cache = Path(self.songs[si].get("cache", CACHE))
            with np.load(cache / (sid + ".labels.npz")) as z:
                lab, voi = z["labels"].astype(np.int64), z["voicing"].astype(np.int64)
            self.pitch_cache[sid] = np.where(lab >= 0, lab, np.where(voi == 0, N_PITCH - 1, -100))
        full = self.pitch_cache[sid]
        n_frames = n_samples // HOP + 1
        k = np.floor((a + np.arange(n_frames) * (HOP / SR) + FRAME_CENTRE_S) / LABEL_HOP_S + 0.5).astype(np.int64)
        out = np.full(n_frames, -100, dtype=np.int64)
        inside = (k >= 0) & (k < len(full))
        out[inside] = full[k[inside]]
        return out

    def add_second(self, v: np.ndarray, si: int, k_self: int = -1) -> np.ndarray:
        """ v plus the vocals of another training song at --second-db relative to v (plan A4) """
        if self.second_source == "same":
            a0 = self.windows[k_self][1]
            b0 = self.windows[k_self][2]
            cand = [j for j in self.by_song.get(si, []) if self.windows[j][2] <= a0 or self.windows[j][1] >= b0]
            if not cand:
                return v
            sj, a2 = self.windows[cand[int(self.rng.integers(len(cand)))]][:2]
        else:
            for _ in range(10):
                sj, a2 = self.windows[int(self.rng.integers(len(self.windows)))][:2]
                if sj != si:
                    break
            else:
                return v
        sid2 = self.songs[sj]["id"]
        cache2 = Path(self.songs[sj].get("cache", CACHE))
        lo2 = int(a2 * SR)
        w = np.load(cache2 / (sid2 + ".vocals.npy"), mmap_mode="r")[lo2:lo2 + len(v)].astype(np.float32) / 32768.0
        if len(w) < len(v):
            w = np.concatenate([w, np.zeros(len(v) - len(w), dtype=np.float32)])
        ev, ew = float(np.mean(v * v)), float(np.mean(w * w))
        if ev < 1e-8 or ew < 1e-8:
            return v
        rel = float(self.rng.uniform(*self.second_db))
        return v + math.sqrt(ev / ew * 10.0 ** (rel / 10.0)) * w

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, k):
        if self.rng is None:
            self.rng = np.random.default_rng([self.seed, os.getpid(), k])
        si, a, b, target = self.windows[k][:4]
        sid = self.songs[si]["id"]
        cache = Path(self.songs[si].get("cache", CACHE))
        lo, hi = int(a * SR), int(b * SR)
        v = np.load(cache / (sid + ".vocals.npy"), mmap_mode="r")[lo:hi].astype(np.float32) / 32768.0
        if self.aug and self.second_p > 0 and self.rng.random() < self.second_p:
            v = self.add_second(v, si, k)
        if self.aug and self.rng.random() < self.bleed_p:
            m = np.load(cache / (sid + ".mix.npy"), mmap_mode="r")[lo:hi].astype(np.float32) / 32768.0
            n = min(len(v), len(m))
            if self.bleed_snr is None:
                v = v[:n] + float(self.rng.uniform(0.0, 0.3)) * (m[:n] - v[:n])
            else:
                acc = m[:n] - v[:n]
                v = v[:n]
                if self.ramp_p > 0 and self.rng.random() < self.ramp_p:
                    ramp = np.linspace(-float(self.rng.uniform(0.0, self.ramp_db)), 0.0, n, dtype=np.float32)
                    if self.rng.random() < 0.5:
                        ramp = ramp[::-1]
                    v = v * (10.0 ** (ramp / 20.0))
                snr = float(self.rng.uniform(*self.bleed_snr))
                ev, ea = float(np.mean(v * v)) + 1e-9, float(np.mean(acc * acc)) + 1e-9
                gain = min(1.0, math.sqrt(ev / (ea * 10.0 ** (snr / 10.0))))
                v = v + gain * acc
        v = (v - v.mean()) / np.sqrt(v.var() + 1e-7)
        ids = encode(target, self.index)
        on = np.zeros((0, 2), dtype=np.int64)
        if len(self.windows[k]) > 4 and self.windows[k][4]:
            on = np.array([(int(np.floor(dt / (HOP / SR) + 0.5)), ids[pos]) for dt, pos in self.windows[k][4]
                           if pos < len(ids)], dtype=np.int64).reshape(-1, 2)
        pt = self.pitch_target(si, a, len(v)) if self.pitch else np.zeros(0, dtype=np.int64)
        return (torch.from_numpy(v.astype(np.float32)), torch.tensor(ids, dtype=torch.long), torch.from_numpy(on),
                torch.from_numpy(pt))


def collate(batch):
    """ (audio [B, N], lengths, targets concatenated, target lengths, onsets [K, 3]: batch row, frame, character,
        pitch targets [B, F] padded with -100 (F = 0 without --pitch-ce)) """
    lens = torch.tensor([len(x) for x, _, _, _ in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(lens.max()))
    for i, (a, _, _, _) in enumerate(batch):
        x[i, :len(a)] = a
    tl = torch.tensor([len(y) for _, y, _, _ in batch], dtype=torch.long)
    y = torch.cat([y for _, y, _, _ in batch]) if int(tl.sum()) else torch.zeros(0, dtype=torch.long)
    on = [torch.cat([torch.full((len(o), 1), i, dtype=torch.long), o], dim=1) for i, (_, _, o, _) in enumerate(batch)]
    pf = max(len(p) for _, _, _, p in batch)
    pitch = torch.full((len(batch), pf), -100, dtype=torch.long)
    for i, (_, _, _, p) in enumerate(batch):
        pitch[i, :len(p)] = p
    return x, lens, y, tl, torch.cat(on) if on else torch.zeros((0, 3), dtype=torch.long), pitch


def make_batches(windows, budget_s, rng, pool=256) -> list:
    """ index batches: windows of similar length, padded duration <= budget_s """
    order = rng.permutation(len(windows))
    batches = []
    for p in range(0, len(order), pool):
        part = sorted(order[p:p + pool], key=lambda k: windows[k][2] - windows[k][1])
        cur, longest = [], 0.0
        for k in part:
            d = windows[k][2] - windows[k][1]
            if cur and max(longest, d) * (len(cur) + 1) > budget_s:
                batches.append(cur)
                cur, longest = [], 0.0
            cur.append(int(k))
            longest = max(longest, d)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def build_model(init: str, device: str, labels: list):
    """ Wav2Vec2ForCTC from the start model with the head resized to labels (rows copied by character) """
    from transformers import AutoModelForCTC
    info = ctc_models.model_info(init)
    if not info.spec.startswith("hf:"):
        raise SystemExit("--init needs a Hugging Face model (hf_w2v_en, cv9_de, hf:<repo|folder>)")
    src, rev = ctc_models._hf_source(info.spec)
    model = AutoModelForCTC.from_pretrained(src, revision=rev, attn_implementation="sdpa")
    old = model.lm_head
    old_index = info.index
    full = None
    if info.columns is not None:
        raise SystemExit("start models with a column subset are not supported")
    new = torch.nn.Linear(old.in_features, len(labels))
    with torch.no_grad():
        letters = [old_index[c] for c in old_index if len(c) == 1 and c.isalpha()]
        mean_w, mean_b = old.weight[letters].mean(0), old.bias[letters].mean()
        for i, c in enumerate(labels):
            if i == BLANK:
                src_i = info.blank
            elif i == SEP:
                src_i = info.sep
            else:
                cc = c.upper() if info.case == "upper" else c
                src_i = old_index.get(cc)
                if src_i is None and c in FALLBACK:
                    fc = FALLBACK[c].upper() if info.case == "upper" else FALLBACK[c]
                    src_i = old_index.get(fc)
            if src_i is None:
                new.weight[i] = mean_w
                new.bias[i] = mean_b - 2.0
            else:
                new.weight[i] = old.weight[src_i]
                new.bias[i] = old.bias[src_i]
    model.lm_head = new
    model.config.vocab_size = len(labels)
    model.config.pad_token_id = BLANK
    model.config.ctc_zero_infinity = True
    if hasattr(model.config, "blank_token_id"):
        model.config.blank_token_id = BLANK
    model.freeze_feature_encoder()
    del full
    return model.to(device)


def save_folder(model, folder: Path, meta: dict, labels: list):
    """ model + tokenizer + feature extractor -> a folder that ctc_models.model_info('hf:<folder>') reads """
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True)
    voc = {c: i for i, c in enumerate(labels)}
    (folder / "vocab.json").write_text(json.dumps(voc, ensure_ascii=False), encoding="utf-8")
    tok = Wav2Vec2CTCTokenizer(str(folder / "vocab.json"), unk_token="<unk>", pad_token="<pad>",
                               word_delimiter_token="|", do_lower_case=False)
    tok.save_pretrained(folder)
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=False)
    fe.save_pretrained(folder)
    (folder / "train_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def ctc_batch_loss(model, x, lens, y, tl, device, pitch_head=None):
    """ (CTC loss summed over the batch, log probabilities, output lengths[, pitch logits [B, T, N_PITCH]]) """
    out_lens = model._get_feat_extract_output_lengths(lens.to(device))
    pitch_logits = None
    if pitch_head is None:
        logits = model(input_values=x.to(device)).logits
    else:                                       # the steps of Wav2Vec2ForCTC.forward, plus the pitch head
        hidden = model.dropout(model.wav2vec2(x.to(device))[0])
        logits = model.lm_head(hidden)
        pitch_logits = pitch_head(hidden)
    logp = torch.log_softmax(logits.float(), dim=-1)
    out_lens = torch.clamp(out_lens, max=logp.shape[1])
    loss = F.ctc_loss(logp.transpose(0, 1), y.to(device), out_lens, tl.to(device), blank=BLANK, reduction="sum",
                      zero_infinity=True)
    if pitch_head is None:
        return loss, logp, out_lens
    return loss, logp, out_lens, pitch_logits


def pitch_ce(pitch_logits, target, out_lens) -> tuple:
    """ (mean cross entropy over the labelled frames, accuracy) of the pitch head; frames past the output length of a
        window are ignored """
    T = min(pitch_logits.shape[1], target.shape[1])
    lg, tg = pitch_logits[:, :T].float(), target[:, :T].clone()
    tg[torch.arange(T, device=tg.device)[None, :] >= out_lens[:, None]] = -100
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), ignore_index=-100)
    m = tg >= 0
    acc = (lg.argmax(-1)[m] == tg[m]).float().mean() if bool(m.any()) else torch.zeros((), device=lg.device)
    return ce, acc


def onset_ce(logp, on) -> torch.Tensor:
    """ mean over the syllable onsets of -log of the probability of the syllable's first letter within +-1 frame of the
        annotated onset (logp [B, T, V] float32, on [K, 3]: batch row, frame, character) """
    b, f, c = on[:, 0], on[:, 1], on[:, 2]
    T = logp.shape[1]
    near = torch.stack([logp[b, torch.clamp(f + d, 0, T - 1), c] for d in (-1, 0, 1)], dim=1)
    return -torch.clamp(torch.logsumexp(near, dim=1), max=0.0).mean()


def greedy(logp, out_lens, labels) -> list:
    ids = logp.argmax(-1).cpu().numpy()
    texts = []
    for row, n in zip(ids, out_lens.cpu().numpy()):
        prev, chars = -1, []
        for k in row[:n]:
            if k != prev and k != BLANK:
                chars.append("*" if labels[k] == STAR else labels[k])
            prev = k
        texts.append("".join(chars))
    return texts


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def evaluate(model, loader, device, labels) -> dict:
    model.eval()
    tot, chars, errs, ref_chars = 0.0, 0, 0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for x, lens, y, tl, _, _ in loader:
            loss, logp, out_lens = ctc_batch_loss(model, x, lens, y, tl, device)
            tot += float(loss)
            chars += int(tl.sum())
            hyp = greedy(logp, out_lens, labels)
            off = 0
            for h, n in zip(hyp, tl.tolist()):
                ref = "".join("*" if labels[k] == STAR else labels[k] for k in y[off:off + n].tolist())
                off += n
                errs += edit_distance(h, ref)
                ref_chars += len(ref)
    model.train()
    return {"loss": tot / max(1, chars), "cer": errs / max(1, ref_chars)}


def cmd_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = OUT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(text):
        line = "{0} {1}".format(time.strftime("%H:%M:%S"), text)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say("args " + json.dumps(vars(args)))
    bleed_snr = tuple(float(x) for x in args.bleed_snr.split(",")) if args.bleed_snr else None
    labels = vocab(args.gap_token)
    train = load_index("train", args.min_timing)
    for extra in filter(None, args.extra.split(",")):   # more training songs from another source (index_<name>.pkl)
        more = load_index(extra, args.min_timing)
        say("extra source {0}: {1} songs".format(extra, len(more)))
        train += more
    if args.subset:                                     # only the training songs listed (ids of selection.csv)
        keep = {ln.strip() for ln in Path(args.subset).read_text().splitlines() if ln.strip()}
        train = [s for s in train if s["id"] in keep]
        say("subset {0}: {1} training songs".format(args.subset, len(train)))
    val = load_index("val")
    if args.limit:
        train = train[:args.limit]
    rng = np.random.default_rng(args.seed)
    vrng = np.random.default_rng(12345)
    val_windows = [(si, a, b, txt) for si, s in enumerate(val)
                   for a, b, txt in song_windows(s, vrng, args.max_s, args.sung_gap, args.max_gap, 0.0, args.gap_token)]
    if args.val_windows and len(val_windows) > args.val_windows:
        pick = np.sort(vrng.choice(len(val_windows), args.val_windows, replace=False))
        val_windows = [val_windows[k] for k in pick]
    val_ds = Windows(val, val_windows, labels, aug=False)
    val_loader = DataLoader(val_ds, batch_sampler=make_batches(val_windows, args.budget, np.random.default_rng(0)),
                            collate_fn=collate, num_workers=args.workers)
    say("train songs {0}, val songs {1}, val windows {2} ({3:.1f} h)".format(
        len(train), len(val), len(val_windows), sum(b - a for _, a, b, _ in val_windows) / 3600))

    model = build_model(args.init, device, labels)
    model.config.mask_time_prob = args.mask_time_prob
    model.config.layerdrop = args.layerdrop
    model.train()
    pitch_head = None
    if args.pitch_ce > 0:                       # training only, not saved with the model
        torch.manual_seed(args.seed)
        pitch_head = torch.nn.Linear(model.config.hidden_size, N_PITCH).to(device)
    head = [p for n, p in model.named_parameters() if n.startswith("lm_head") and p.requires_grad]
    if pitch_head is not None:
        head += list(pitch_head.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("lm_head") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * args.head_lr_mult}],
                            weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    # windows per epoch -> steps for the schedule (estimated from the first epoch's windows)
    epoch_windows = [(si, a, b, txt, *ons) for si, s in enumerate(train)
                     for a, b, txt, *ons in song_windows(s, rng, args.max_s, args.sung_gap, args.max_gap,
                                                         args.empty, args.gap_token, args.onset_ce > 0)]
    steps_per_epoch = len(make_batches(epoch_windows, args.budget, np.random.default_rng(0)))
    total = args.steps or steps_per_epoch * args.epochs
    say("windows per epoch {0} ({1:.1f} h), steps per epoch ~{2}, total steps {3}".format(
        len(epoch_windows), sum(w[2] - w[1] for w in epoch_windows) / 3600, steps_per_epoch, total))

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        p = min(1.0, (step - args.warmup) / max(1, total - args.warmup))
        return args.final_lr + (1 - args.final_lr) * 0.5 * (1 + math.cos(math.pi * p))

    history = []
    best = float("inf")
    v0 = evaluate(model, val_loader, device, labels)
    say("step 0 val loss {loss:.4f} cer {cer:.4f}".format(**v0))
    history.append({"step": 0, **{"val_" + k: v for k, v in v0.items()}})
    step, epoch, t_start = 0, 0, time.time()
    run_loss, run_chars, seen_s, run_ce, run_ce_n = 0.0, 0, 0.0, 0.0, 0
    run_pce, run_pacc, run_pce_n = 0.0, 0.0, 0
    while step < total:
        if epoch > 0:
            epoch_windows = [(si, a, b, txt, *ons) for si, s in enumerate(train)
                             for a, b, txt, *ons in song_windows(s, rng, args.max_s, args.sung_gap, args.max_gap,
                                                                 args.empty, args.gap_token, args.onset_ce > 0)]
        ds = Windows(train, epoch_windows, labels, bleed_p=args.bleed_p, seed=args.seed * 1000 + epoch,
                     pitch=args.pitch_ce > 0, bleed_snr=bleed_snr, ramp_p=args.ramp_p, ramp_db=args.ramp_db,
                     second_p=args.second_p, second_db=tuple(float(x) for x in args.second_db.split(",")),
                     second_source=args.second_source)
        loader = DataLoader(ds, batch_sampler=make_batches(epoch_windows, args.budget, rng), collate_fn=collate,
                            num_workers=args.workers, persistent_workers=False, prefetch_factor=4)
        for x, lens, y, tl, on, pt in loader:
            if step >= total:
                break
            for k, g in enumerate(opt.param_groups):
                g["lr"] = (args.lr if k == 0 else args.lr * args.head_lr_mult) * lr_at(step)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                res = ctc_batch_loss(model, x, lens, y, tl, device, pitch_head)
            loss, logp, out_lens = res[:3]
            n_chars = max(1, int(tl.sum()))
            objective = loss / n_chars
            if pitch_head is not None:
                pce, pacc = pitch_ce(res[3], pt.to(device), out_lens)
                objective = objective + args.pitch_ce * pce
                run_pce += float(pce.detach())
                run_pacc += float(pacc)
                run_pce_n += 1
            if args.onset_ce > 0 and len(on):
                ce = onset_ce(logp, on.to(device))
                objective = objective + args.onset_ce * ce
                run_ce += float(ce.detach())
                run_ce_n += 1
            scaler.scale(objective).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(pitch_head.parameters())
                                                                            if pitch_head is not None else []), args.clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            run_loss += float(loss.detach())
            run_chars += n_chars
            seen_s += float(lens.sum()) / SR
            step += 1
            if step % args.log_every == 0:
                el = time.time() - t_start
                say("step {0} epoch {1} loss {2:.4f} gnorm {3:.2f} lr {4:.2e} audio/s {5:.0f} mem {6:.1f} GB{7}{8}".format(
                    step, epoch, run_loss / run_chars, float(gn), opt.param_groups[0]["lr"], seen_s / el,
                    torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0,
                    " onset ce {0:.3f}".format(run_ce / run_ce_n) if run_ce_n else "",
                    " pitch ce {0:.3f} acc {1:.3f}".format(run_pce / run_pce_n, run_pacc / run_pce_n)
                    if run_pce_n else ""))
                run_loss, run_chars, run_ce, run_ce_n = 0.0, 0, 0.0, 0
                run_pce, run_pacc, run_pce_n = 0.0, 0.0, 0
            if step % args.eval_every == 0 or step == total:
                v = evaluate(model, val_loader, device, labels)
                rec = {"step": step, "epoch": epoch, "elapsed_s": round(time.time() - t_start),
                       **{"val_" + k: val for k, val in v.items()}}
                history.append(rec)
                (run / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
                meta = {"args": vars(args), "step": step, "val": v}
                if v["loss"] < best:
                    best = v["loss"]
                    save_folder(model, run / "best", meta, labels)
                if args.snapshots_from and step >= args.snapshots_from:   # weights for averaging (SWA), opt-in
                    (run / "snap").mkdir(exist_ok=True)
                    torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()},
                               run / "snap" / "step{0:06d}.pt".format(step))
                say("step {0} val loss {1:.4f} cer {2:.4f}{3}".format(step, v["loss"], v["cer"],
                                                                     " (best)" if v["loss"] <= best else ""))
        epoch += 1
    save_folder(model, run / "last", {"args": vars(args), "step": step}, labels)
    if pitch_head is not None:                  # for inspection only; the aligner does not use it
        torch.save(pitch_head.state_dict(), run / "last" / "pitch_head.pt")
    say("done, best val loss {0:.4f}".format(best))


def cmd_score(args):
    """ val loss and greedy CER per language of saved model folders, on all val windows (fixed seed) """
    from transformers import AutoModelForCTC
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = load_index("val")
    for folder in args.folders:
        labels = [c for c in ctc_models.model_info("hf:" + folder).labels]
        gap = STAR in labels
        vrng = np.random.default_rng(12345)
        windows = [(si, a, b, txt) for si, s in enumerate(val)
                   for a, b, txt in song_windows(s, vrng, 24.0, 0.5, 6.0, 0.0, gap)]
        model = AutoModelForCTC.from_pretrained(folder, attn_implementation="sdpa").to(device).eval()
        res = {}
        for lang in ("en", "de", "other", "all"):
            w = [x for x in windows if lang == "all" or val[x[0]]["lang"] == lang]
            loader = DataLoader(Windows(val, w, labels, aug=False),
                                batch_sampler=make_batches(w, 240.0, np.random.default_rng(0)), collate_fn=collate,
                                num_workers=args.workers)
            res[lang] = evaluate(model, loader, device, labels)
        print(folder, " ".join("{0} {1:.4f}/{2:.4f}".format(k, v["loss"], v["cer"]) for k, v in res.items()),
              flush=True)
        if args.out:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps({"folder": folder, **res}) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--source", default="ours", choices=sorted(SOURCES),
                    help="ours: index_train / index_val of the pitchnet cache; dali: index_dali (dali_data.py cache)")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--init", default="hf_w2v_en")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--steps", type=int, default=0, help="total steps (overrides --epochs)")
    t.add_argument("--extra", default="", help="more training songs: comma separated sources of prepare --source "
                   "(index_<source>.pkl), e.g. dali")
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--head-lr-mult", type=float, default=5.0)
    t.add_argument("--final-lr", type=float, default=0.05, help="final lr as a fraction of the peak")
    t.add_argument("--warmup", type=int, default=500)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--budget", type=float, default=240.0, help="padded seconds of audio per batch")
    t.add_argument("--max-s", type=float, default=24.0)
    t.add_argument("--sung-gap", type=float, default=0.5)
    t.add_argument("--max-gap", type=float, default=6.0)
    t.add_argument("--empty", type=float, default=0.03)
    t.add_argument("--bleed-p", type=float, default=0.3)
    t.add_argument("--bleed-snr", default="", help="LO,HI dB of the vocals above the added accompaniment (instead of "
                   "0-30 %% of it; at most the original mix)")
    t.add_argument("--ramp-p", type=float, default=0.0, help="share of the bleed windows with faded vocals")
    t.add_argument("--ramp-db", type=float, default=15.0, help="largest fade of --ramp-p in dB")
    t.add_argument("--second-p", type=float, default=0.0,
                   help="share of the windows with the vocals of another training song added (plan A4; 0 = off)")
    t.add_argument("--second-db", default="-10,3", help="LO,HI dB of the added vocals relative to the window's own")
    t.add_argument("--second-source", default="other", choices=["other", "same"],
                   help="other: another training song (A4); same: another window of the same song (A4b)")
    t.add_argument("--gap-token", action="store_true", help="token <star> for unannotated singing in the gaps")
    t.add_argument("--onset-ce", type=float, default=0.0,
                   help="weight of the frame cross entropy of the first letter at the syllable onsets (ablation)")
    t.add_argument("--pitch-ce", type=float, default=0.0,
                   help="weight of the frame cross entropy of a pitch-class head (training only; ablation)")
    t.add_argument("--min-timing", type=float, default=0.5, help="skip songs with a lower timing_score")
    t.add_argument("--mask-time-prob", type=float, default=0.05)
    t.add_argument("--layerdrop", type=float, default=0.05)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--val-windows", type=int, default=1500)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--subset", default="", help="file with the selection.csv ids of the training songs to use "
                   "(plan A6: half-split models for out-of-fold emissions)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--snapshots-from", type=int, default=0,
                   help="from this step on, also save the weights at every evaluation in <run>/snap/ (for weight "
                        "averaging; 0 = off)")
    sc = sub.add_parser("score")
    sc.add_argument("folders", nargs="+")
    sc.add_argument("--out", default="")
    sc.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
