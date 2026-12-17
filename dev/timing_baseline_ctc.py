#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          timing_baseline_ctc.py
@brief         baseline for the automatic timing: forced alignment of the lyrics with a CTC model
@author        paradigm

Paket 1 of the timing plan (dev/timing_eval.py is the evaluation). For every song of a prepared split:
  1. audio: the saved vocals (vocals.wav next to the note file, else separated with HTDemucs into a
     cache, never written into the song folder) or the mix
  2. syllables: from the hyphenated lyrics (the split of the note file, an oracle), from pyphen
     (hunspell hyphenation of the language) or one syllable per word
  3. character posteriors of a CTC model (torchaudio bundles: MMS_FA multilingual, WAV2VEC2 base
     960h English, VoxPopuli base German; "auto" = English / German model by #LANGUAGE, else MMS),
     cached per song; forced alignment of all characters of the song (torchaudio.functional.forced_align)
  4. one note per syllable from its first character; the note ends one beat before the next syllable
     of the line, or TAIL_S after its last character when the next syllable is far away
  5. a fixed grid (--beat-ms, default 42 ms = median beat of the style reference files), #GAP = first note,
     pitch 0 (the pitch pipeline is not part of this baseline)

    python dev/timing_baseline_ctc.py --model auto --audio vocals --syllables hyph [--limit 5] [--device cuda]

With --refine rmvpe and --cuenet <run> (package 3 / 5), start and end of the notes come from the cuenet
probabilities: --joint SIGMA,WINDOW assigns the syllables jointly to the cuenet onsets (Viterbi, joint_starts),
--mel-thr adds melisma notes at cuenet onsets inside a syllable (cuenet_melisma), --bridge-ms bridges short
inactive gaps. Defaults (val, 2026-11-28): --joint 250,500 --mel-thr 0.3 --mel-step 1 --mel-max-step 4
--mel-max-gap-ms 100 --grid tempo --grid-beat-ms 25 (BPM and GAP from the tempo of the cuenet onsets, estimate_grid)
--align-act 2 (cuenet activity in the CTC alignment) --line-gap 1 (close_line_gaps) --pause style --pause-lo 10
--pause-hi 90 --pause-extend voiced (pause_convention) --linebreak rules (barbeque's rules from note_hygiene)
--kinds off,0.5,band:0.3 --kinds-net kinds_dual (freestyle and golden notes from the kind outputs of the cuenet run
kinds, note_kinds); the earlier variants need --joint none, --mel-thr 0, --mel-max-step 0, --grid fixed,
--align-act 0, --line-gap 0, --pause off, --linebreak end or --kinds off.
--align-onset 4 (with --cuenet, default since 2026-11-29; 0: torchaudio forced_align as before) adds
4 * log(onset probability) at the first frame of every syllable to the CTC alignment (own Viterbi ctc_viterbi),
so syllables start at cuenet note starts; best weight on val.
--align-loud W (opt-in, 2026-11-29): vocal loudness relative to the lead level for the letters; no gain on val.
--numbers expand|keep (2026-11-29, default expand): with --syllables pyphen / words, digits in English / German
lyrics become words (expand_numbers), so they get characters for the alignment and notes.
--syllables dict (2026-11-29): syllables from the dictionary of the train note files (dev/syllable_dict.py), pyphen
for unknown words. --pitch-split MS (2026-11-29, opt-in): also split notes at stable pitch changes (pitch_split);
no gain against the files.
--rap-song 0.7 (default since 2026-12-01, user decision "rap notes instead of freestyle in rap songs"): a song whose
freestyle notes take at least 70 % of the note time gets 'R' instead of 'F' (no val song reaches it).
--line-gap-max-move 1 (default since 2026-11-29; 0: as before): close_line_gaps only moves a side of at most one
syllable (web lyrics often hold two phrases in one line; better on file text and web text).
    python dev/timing_eval.py evaluate dev/results/timing_eval/val/pred/ctc_auto_vocals_hyph

--model / --model-map (2026-12-01, package 4.1): any CTC model of dev/ctc_models.py (registry name, hf:<repo>[@rev],
hf:<folder> or onnx:<file>); the emission cache is emission_<model>_<audio> with a meta.json of the model, the frame
hop comes from the model (no fixed 20 ms). --model-map de=cv9_de replaces the model of a language in --model auto.

Model licences (only for evaluation, nothing of this goes into the package):
  MMS_FA: CC-BY-NC 4.0 (Meta), WAV2VEC2_ASR_BASE_960H: MIT (fairseq) / LibriSpeech CC BY 4.0,
  VOXPOPULI_ASR_BASE_10K_DE: CC BY-NC 4.0 (VoxPopuli); pyphen: LGPL/GPL/MPL, hunspell dictionaries.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dev"))

from timing_eval import OUT_DIR, Song, read_manifest, write_note_file  # noqa: E402
from ultrastar_pitch.project_parser import ProjectParser  # noqa: E402
import ctc_models  # noqa: E402
from ctc_models import CHUNK_S, PAD_S, SR, CTCModel, ModelInfo, model_info  # noqa: E402,F401

HOP = 320                       # frame of the torchaudio models (20 ms); the alignment uses the hop of each model
TAIL_S = 0.3                    # note length after the last character when the next syllable is far
FAR_S = 1.0                     # "far": more than this between the last character and the next syllable
MODELS = ctc_models.REGISTRY     # registry names of dev/ctc_models.py (plus hf:..., onnx:... specs)
AUTO_MODELS = {"en": "w2v_en", "de": "vox_de"}      # --model auto; other languages: mms
PYPHEN_LANG = {"en": "en_US", "de": "de_DE"}


# ------------------------------------------------------------------------------------------------ numbers
EN_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
           "seventeen eighteen nineteen").split()
EN_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
          "twelve": "twelfth"}
DE_ONES = ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn "
           "siebzehn achtzehn neunzehn").split()
DE_TENS = "- - zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()


def en_number(n: int) -> str:
    """ English cardinal, words separated by spaces (no "and") """
    if n < 20:
        return EN_ONES[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])
    if n < 1000:
        return EN_ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + en_number(n % 100))
    for value, word in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= value:
            return en_number(n // value) + " " + word + ("" if n % value == 0 else " " + en_number(n % value))
    return str(n)


def en_year(n: int) -> str:
    """ 1999 -> nineteen ninety nine, 1905 -> nineteen oh five, 1900 -> nineteen hundred, 2012 -> twenty twelve """
    hi, lo = divmod(n, 100)
    if lo == 0:
        return en_number(hi) + " hundred"
    return en_number(hi) + " " + ("oh " + EN_ONES[lo] if lo < 10 else en_number(lo))


def en_ordinal(n: int) -> str:
    words = en_number(n).split()
    last = words[-1]
    last = EN_ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words[:-1] + [last])


def de_number(n: int, final: bool = True) -> str:
    """ German cardinal as one word (einundzwanzig, zweihundertdrei), millions as separate words """
    if n == 1:
        return "eins" if final else "ein"
    if n < 20:
        return DE_ONES[n]
    if n < 100:
        o = n % 10
        return DE_TENS[n // 10] if o == 0 else ("ein" if o == 1 else DE_ONES[o]) + "und" + DE_TENS[n // 10]
    if n < 1000:
        return ("" if n // 100 == 1 else DE_ONES[n // 100]) + "hundert" + ("" if n % 100 == 0 else de_number(n % 100))
    if n < 10 ** 6:
        return (("" if n // 1000 == 1 else de_number(n // 1000, False)) + "tausend" +
                ("" if n % 1000 == 0 else de_number(n % 1000)))
    m, rest = divmod(n, 10 ** 6)
    return ("eine Million" if m == 1 else de_number(m, False) + " Millionen") + ("" if rest == 0 else " " + de_number(rest))


def de_year(n: int) -> str:
    """ 1999 -> neunzehnhundertneunundneunzig """
    hi, lo = divmod(n, 100)
    return de_number(hi) + "hundert" + ("" if lo == 0 else de_number(lo))


def expand_numbers(line: str, language: str) -> str:
    """ digits in English / German lyrics as words, so that the CTC models (letters only) can align them and every
        syllable gets a note: thousands separators, English ordinals (1st, 22nd), percent, decimals, years
        (1100 - 1999 and in English 2010 - 2099), a leading zero digit by digit; digits inside words (v1, 4ever) and
        other languages stay """
    if language not in ("en", "de") or not any(c.isdigit() for c in line):
        return line
    en = language == "en"
    num, year = (en_number, en_year) if en else (de_number, de_year)

    def cardinal(digits: str) -> str:
        if len(digits) > 1 and digits.startswith("0"):
            return " ".join((EN_ONES if en else DE_ONES)[int(d)] for d in digits)
        n = int(digits)
        if len(digits) == 4 and (1100 <= n <= 1999 or (en and 2010 <= n <= 2099)):
            return year(n)
        return num(n)

    sep = "," if en else "."
    t = re.sub(r"(?<![\w.,])(\d{1,3}(?:" + re.escape(sep) + r"\d{3})+)(?![\d])",
               lambda m: m.group(1).replace(sep, ""), line)
    t = re.sub(r"(?<=\d)[/:\-](?=\d)", " ", t)                    # 24/7, 9:30, 9-5
    if en:
        t = re.sub(r"(?<![A-Za-z\d])(\d+)(st|nd|rd|th)\b", lambda m: en_ordinal(int(m.group(1))), t, flags=re.I)
    t = re.sub(r"(?<![A-Za-z\d])(\d+)\s?%", lambda m: cardinal(m.group(1)) + (" percent" if en else " Prozent"), t)
    dec = r"(?<![A-Za-z\d])(\d+)" + (r"\." if en else ",") + r"(\d+)(?![A-Za-z\d])"
    t = re.sub(dec, lambda m: cardinal(m.group(1)) + (" point " if en else " Komma ") +
               " ".join((EN_ONES if en else DE_ONES)[int(d)] for d in m.group(2)), t)

    def plain(m) -> str:
        if not en and m.group(1) == "1" and re.match(r"\s+[^\W\d_]", m.string[m.end():]):
            return "ein"                                # "1 Mann": ein / eine / einen, "ein" is the closest
        return cardinal(m.group(1))
    t = re.sub(r"(?<![A-Za-z\d])(\d+)(?![A-Za-z\d])", plain, t)
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------------------------------------ lyrics
SYL_DICT_PATH = ROOT / "dev" / "data" / "syllable_dict.json"
_SYL_DICT: Dict[str, dict] = {}


def syllable_dict(language: str) -> dict:
    """ word -> [split, count] from the train note files (dev/syllable_dict.py), loaded once """
    if not _SYL_DICT:
        if not SYL_DICT_PATH.exists():
            raise SystemExit("{0} is missing: python dev/syllable_dict.py builds it".format(SYL_DICT_PATH))
        _SYL_DICT.update(json.loads(SYL_DICT_PATH.read_text(encoding="utf-8")))
    return _SYL_DICT.get(language, {})


def dict_split(word: str, split: str) -> List[str]:
    """ the split "o-kay" of the letters applied to the word as written ("Okay," -> "O", "kay,") """
    cuts, k = set(), 0
    for part in split.split("-")[:-1]:
        k += len(part)
        cuts.add(k)
    parts, cur, letters = [], "", 0
    for c in word:
        if c.isalpha():
            if letters in cuts and cur:
                parts.append(cur)
                cur = ""
            letters += 1
        cur += c
    parts.append(cur)
    return parts


def read_syllables(path: Path, mode: str, language: str, numbers: bool = True) -> List[dict]:
    """ syllables of a lyrics file: text, word_start, line; numbers: digits as words (expand_numbers, only for the
        modes pyphen / words, the syllables of hyph are given); pyphen: a word with a hyphen between letters is
        split only there (pre-hyphenated lyrics, "Lie-be"); dict: like pyphen, but words of the syllable dictionary
        of the train note files (dev/syllable_dict.py) get the split the annotators use most """
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if numbers and mode != "hyph":
        lines = [expand_numbers(ln, language) for ln in lines]
    hyph, sdict = None, {}
    if mode in ("pyphen", "dict"):
        import pyphen
        hyph = pyphen.Pyphen(lang=PYPHEN_LANG.get(language, "en_US"))
    if mode == "dict":
        sdict = syllable_dict(language)
    out = []
    for li, line in enumerate(lines):
        for word in line.split():
            if mode == "hyph":
                parts = [p for p in word.split("-") if p] or [word]
            elif mode in ("pyphen", "dict") and re.search(r"[^\W\d_]-[^\W\d_]", word):
                parts = [p for p in word.split("-") if p] or [word]     # pre-hyphenated ("Lie-be") has priority
            elif mode == "dict" and "".join(c for c in word.lower() if c.isalpha()) in sdict:
                parts = dict_split(word, sdict["".join(c for c in word.lower() if c.isalpha())][0])
            elif mode in ("pyphen", "dict"):
                parts = [p for p in hyph.inserted(word).split("-") if p] or [word]
            else:
                parts = [word]
            for k, part in enumerate(parts):
                out.append({"text": part, "word_start": k == 0, "line": li})
    return out


def normalise(text: str, model) -> str:
    """ the characters of a syllable the model (name or ModelInfo) knows (ModelInfo.normalise) """
    return model_info(model).normalise(text)


# ------------------------------------------------------------------------------------------------ audio
def load_audio(row: dict, kind: str, cache: Path, separator_path: Optional[str]) -> np.ndarray:
    """ float32 mono 16 kHz; the vocals come from vocals.wav or a separation cached as npy """
    cache.mkdir(parents=True, exist_ok=True)
    cpath = cache / "{0}_{1}.npy".format(row["id"], kind)
    if cpath.exists():
        return np.load(cpath).astype(np.float32) / 32768.0
    parser = ProjectParser()
    parser.load_note_file(row["path"])
    if kind == "mix":
        samples = parser.load_main_audio(SR)
    elif parser.has_vocal_audio(True):
        samples = parser.load_audio(SR, use_vocals_file=True)
    else:
        from ultrastar_pitch.vocal_separator import VocalSeparator
        sep = VocalSeparator(separator_path)
        samples = parser.load_audio(SR, separator=sep, use_vocals_file=False)
    samples = np.asarray(samples, dtype=np.int16)
    np.save(cpath, samples)
    return samples.astype(np.float32) / 32768.0


def frame_db(audio: np.ndarray, hop: int = 160) -> np.ndarray:
    """ loudness in dB of 10 ms frames (16 kHz audio) """
    n = len(audio) // hop
    return 10.0 * np.log10(np.mean(audio[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-10)


# ------------------------------------------------------------------------------------------------ model
# CTCModel (emission of a whole song in padded chunks) and the model registry live in dev/ctc_models.py


def ctc_viterbi(emission: np.ndarray, targets: List[int], entry_mask: Optional[np.ndarray] = None,
                entry_bonus: Optional[np.ndarray] = None, blank: int = 0) -> List[Tuple[int, int]]:
    """ CTC forced alignment (Viterbi over blank, t1, blank, t2, ..., blank; the same topology as
        torchaudio.functional.forced_align): [start, end) frames of every target; entry_mask [n_targets] marks the
        targets whose first frame gets entry_bonus[frame] added (e.g. the first character of a syllable and the
        cuenet onset probability); blank: the emission column of the CTC blank """
    T, S = emission.shape[0], len(targets)
    n = 2 * S + 1
    ext = np.full(n, blank, dtype=np.int64)
    ext[1::2] = targets
    skip = np.zeros(n, dtype=bool)                      # s - 2 -> s allowed: a token different from the one before
    skip[3::2] = np.asarray(targets[1:]) != np.asarray(targets[:-1])
    bonus_state = np.zeros(n, dtype=bool)
    if entry_mask is not None and entry_bonus is not None:
        bonus_state[1::2] = entry_mask
    em = emission.astype(np.float64)
    neg = -1e30
    score = np.full(n, neg)
    score[0] = em[0, ext[0]]
    if n > 1:
        score[1] = em[0, ext[1]] + (entry_bonus[0] if bonus_state[1] else 0.0)
    back = np.zeros((T, n), dtype=np.int8)
    for t in range(1, T):
        one = np.concatenate([[neg], score[:-1]])
        two = np.where(skip, np.concatenate([[neg, neg], score[:-2]]), neg)
        enter = np.maximum(one, two)
        if entry_bonus is not None:
            enter = enter + np.where(bonus_state, entry_bonus[t], 0.0)
        choice = np.where(score >= enter, 0, np.where(one >= two, 1, 2)).astype(np.int8)
        score = np.maximum(score, enter) + em[t, ext]
        back[t] = choice
    s = n - 1 if n == 1 or score[n - 1] >= score[n - 2] else n - 2
    states = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(back[t, s])
    spans = [(-1, -1)] * S
    for t, st in enumerate(states):
        if st % 2 == 1:
            j = st // 2
            spans[j] = (t if spans[j][0] < 0 else spans[j][0], t + 1)
    return spans


def align(emission: np.ndarray, sylls: List[dict], model, index: Optional[Dict[str, int]] = None,
          act: Optional[np.ndarray] = None,
          act_weight: float = 0.0, act_floor: float = 0.05, act_dilate_s: float = 0.1, onset: Optional[np.ndarray] = None,
          onset_weight: float = 0.0, onset_floor: float = 0.02, onset_dilate_s: float = 0.04,
          onset_shift_s: float = 0.0, loud: Optional[np.ndarray] = None, loud_weight: float = 0.0,
          loud_mid_db: float = -9.0, loud_scale_db: float = 3.0, loud_dilate_s: float = 0.1) -> List[Tuple[float, float]]:
    """ (start, end) in seconds of every syllable, None for syllables without known characters; act: the cuenet
        activity (10 ms frames), which adds act_weight * log(max(activity, act_floor)) to the letter tokens (not to
        blank, word separator and star), after a maximum filter of +-act_dilate_s, so letters avoid passages where
        cuenet hears no singing; onset: the cuenet onset probability (10 ms frames): the first character of every
        syllable gets onset_weight * log(max(onset, onset_floor)) at its first frame (maximum filter +-onset_dilate_s,
        the onset taken onset_shift_s later), so syllables start where cuenet hears a note start (own Viterbi
        ctc_viterbi instead of torchaudio's forced_align); loud: the vocal loudness in dB (10 ms frames, frame_db):
        relative to the median of the frames with activity >= 0.5 (the lead level) and after a maximum filter of
        +-loud_dilate_s, the letter tokens get loud_weight * log(sigmoid((rel - loud_mid_db) / loud_scale_db)), so
        letters avoid quiet singing (backing vocals, which the files usually leave out); model: name or ModelInfo
        (blank, word separator, star, frame hop; index is ignored, it comes from the model) """
    import torch
    import torchaudio.functional as F
    info = model_info(model)
    index = info.index
    step = info.hop / SR / 0.01                     # cuenet frames per CTC frame
    special = [info.blank, info.sep, info.star]
    if act is not None and act_weight > 0:
        d = int(round(act_dilate_s / 0.01))
        a = act.astype(np.float64)
        if d > 0:
            pad = np.pad(a, d, mode="edge")
            a = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * d + 1), axis=1)
        idx = np.minimum((np.arange(emission.shape[0]) * step).astype(int), len(a) - 1)
        pen = act_weight * np.log(np.maximum(a[idx], act_floor))
        letters = np.ones(emission.shape[1], bool)
        for k in special:
            if k is not None:
                letters[k] = False
        emission = emission.copy()
        emission[:, letters] += pen[:, None].astype(emission.dtype)
    if loud is not None and loud_weight > 0:
        lv = loud.astype(np.float64)
        sung = act[:len(lv)] >= 0.5 if act is not None else np.zeros(0, bool)
        lead = float(np.median(lv[:len(sung)][sung])) if sung.any() else float(np.median(lv))
        rel = lv - lead
        d = int(round(loud_dilate_s / 0.01))
        if d > 0:
            pad = np.pad(rel, d, mode="edge")
            rel = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * d + 1), axis=1)
        idx = np.minimum((np.arange(emission.shape[0]) * step).astype(int), len(rel) - 1)
        z = (rel[idx] - loud_mid_db) / loud_scale_db
        pen = loud_weight * -np.logaddexp(0.0, -z)          # log(sigmoid(z))
        letters = np.ones(emission.shape[1], bool)
        for k in special:
            if k is not None:
                letters[k] = False
        emission = emission.copy()
        emission[:, letters] += pen[:, None].astype(emission.dtype)
    targets, owner = [], []
    sep = info.sep
    star = info.star
    prev_line = None
    for si, s in enumerate(sylls):
        if s["line"] != prev_line:
            if star is not None:
                targets.append(star)
                owner.append(-1)
            prev_line = s["line"]
        elif s["word_start"] and sep is not None and targets and owner[-1] != -1:
            targets.append(sep)
            owner.append(-1)
        for c in info.normalise(s["text"]):
            if c in index:
                targets.append(index[c])
                owner.append(si)
    if star is not None:
        targets.append(star)
        owner.append(-1)
    if onset is not None and onset_weight > 0:
        d = int(round(onset_dilate_s / 0.01))
        o = onset.astype(np.float64)
        if d > 0:
            pad = np.pad(o, d, mode="edge")
            o = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * d + 1), axis=1)
        idx = np.clip((np.arange(emission.shape[0]) * step).astype(int) + int(round(onset_shift_s / 0.01)), 0, len(o) - 1)
        bonus = onset_weight * np.log(np.maximum(o[idx], onset_floor))
        first = np.zeros(len(targets), dtype=bool)
        seen = set()
        for j, si in enumerate(owner):
            if si >= 0 and si not in seen:
                first[j] = True
                seen.add(si)
        frames = ctc_viterbi(emission, targets, first, bonus, blank=info.blank)
    else:
        em = torch.from_numpy(emission)[None]
        tg = torch.tensor([targets], dtype=torch.int32)
        labels, scores = F.forced_align(em, tg, blank=info.blank)
        spans = F.merge_tokens(labels[0], scores[0].exp(), blank=info.blank)
        if len(spans) != len(targets):
            raise RuntimeError("alignment returned {0} spans for {1} targets".format(len(spans), len(targets)))
        frames = [(sp.start, sp.end) for sp in spans]
    times: List[Optional[Tuple[float, float]]] = [None] * len(sylls)
    for (f0, f1), si in zip(frames, owner):
        if si < 0:
            continue
        t0, t1 = f0 * info.hop / SR, f1 * info.hop / SR
        if times[si] is None:
            times[si] = (t0, t1)
        else:
            times[si] = (times[si][0], t1)
    # syllables without characters (numbers, punctuation): directly after the previous one
    last = 0.0
    for i, t in enumerate(times):
        if t is None:
            times[i] = (last, last)
        last = times[i][1]
    return times


def close_line_gaps(sylls: List[dict], times: List[Tuple[float, float]], max_gap_s: float,
                    max_move: int = 0) -> List[Tuple[float, float]]:
    """ inside a line, the CTC times of two neighbouring syllables must not leave a gap of more than max_gap_s (the
        files have such gaps in 0.05 % of the in-line gaps); otherwise the smaller side of the line (in syllables,
        usually one syllable that CTC pulled across a pause) moves next to the other side, with syllables of at most
        0.25 s and 50 ms gaps. The joint assignment to the cuenet onsets then places them. max_move > 0: a gap is
        only closed when its smaller side has at most max_move syllables (lyrics from the web often hold two sung
        phrases in one line, with a real pause between two long sides) """
    times = list(times)
    lines: Dict[int, List[int]] = {}
    for i, s in enumerate(sylls):
        lines.setdefault(s["line"], []).append(i)
    for idx in lines.values():
        for _ in range(5):
            gaps = [(times[idx[k + 1]][0] - times[idx[k]][1], k) for k in range(len(idx) - 1)]
            big = [(g, k) for g, k in gaps if g > max_gap_s and
                   (max_move <= 0 or min(k + 1, len(idx) - k - 1) <= max_move)]
            if not big:
                break
            g, k = max(big)
            head, tail = idx[:k + 1], idx[k + 1:]
            if len(head) <= len(tail):                  # move the head right before the tail
                t = times[tail[0]][0] - 0.05
                for i in reversed(head):
                    d = min(max(times[i][1] - times[i][0], 0.08), 0.25)
                    times[i] = (t - d, t)
                    t -= d + 0.05
            else:                                       # move the tail right after the head
                t = times[head[-1]][1] + 0.05
                for i in tail:
                    d = min(max(times[i][1] - times[i][0], 0.08), 0.25)
                    times[i] = (t, t + d)
                    t += d + 0.05
    return times


def anchor_lines(sylls: List[dict], times: List[Tuple[float, float]], act: np.ndarray, window_s: float = 3.0,
                 min_pause_s: float = 0.3, bonus: float = 0.2, cost_per_s: float = 0.1,
                 min_shift_s: float = 0.0) -> List[Tuple[float, float]]:
    """ shift whole lines onto sung phrases of cuenet (activity >= 0.5 after at least min_pause_s below): per line
        the candidates are no shift and the shifts that put its first syllable on a phrase start within +-window_s;
        a candidate scores the mean activity at the CTC times of the line's syllables, + bonus when the line starts at a
        phrase start, - cost_per_s per second of shift; a Viterbi pass keeps the lines in order without overlap """
    on = act >= 0.5
    n = len(act)
    starts, last_on, i = [], -10 ** 9, 0
    while i < n:
        if on[i]:
            if i - last_on >= int(round(min_pause_s / 0.01)):
                starts.append(i * 0.01)
            while i < n and on[i]:
                i += 1
            last_on = i
        else:
            i += 1
    ps = np.array(starts)
    lines: Dict[int, List[int]] = {}
    for k, s in enumerate(sylls):
        lines.setdefault(s["line"], []).append(k)
    order = list(lines.values())

    def fit(idx, d):
        v = []
        for k in idx:
            a = int(round((times[k][0] + d) / 0.01))
            b = int(round((times[k][1] + d) / 0.01))
            if a < 0 or a >= n:
                v.append(0.0)
                continue
            v.append(float(act[a:max(a + 1, min(n, b + 1))].mean()))
        return float(np.mean(v)) if v else 0.0

    cands, scores = [], []
    for idx in order:
        t0 = times[idx[0]][0]
        ds = [0.0] + [float(x - t0) for x in ps[(ps >= t0 - window_s) & (ps <= t0 + window_s)]
                      if abs(x - t0) >= min_shift_s]             # smaller shifts: left to the joint assignment
        sc = []
        for d in ds:
            at_start = bool(len(ps)) and float(np.min(np.abs(ps - (t0 + d)))) <= 0.05
            sc.append(fit(idx, d) + (bonus if at_start else 0.0) - cost_per_s * abs(d))
        cands.append(ds)
        scores.append(np.array(sc))
    best = [scores[0]]
    back = [np.zeros(len(scores[0]), int)]
    for li in range(1, len(order)):
        prev_end = [times[order[li - 1][-1]][1] + d for d in cands[li - 1]]
        cur = np.full(len(cands[li]), -np.inf)
        arg = np.zeros(len(cands[li]), int)
        for a, d in enumerate(cands[li]):
            st = times[order[li][0]][0] + d
            for b, pe in enumerate(prev_end):
                if (st >= pe - 0.05 or (d == 0.0 and cands[li - 1][b] == 0.0)) and best[-1][b] + scores[li][a] > cur[a]:
                    cur[a], arg[a] = best[-1][b] + scores[li][a], b
        if not np.isfinite(cur).any():
            cur[0], arg[0] = float(np.max(best[-1])) + scores[li][0], int(np.argmax(best[-1]))
        best.append(cur)
        back.append(arg)
    k = int(np.argmax(best[-1]))
    shift = [0.0] * len(order)
    for li in range(len(order) - 1, -1, -1):
        shift[li] = cands[li][k]
        k = int(back[li][k])
    out = list(times)
    for idx, d in zip(order, shift):
        for k2 in idx:
            out[k2] = (times[k2][0] + d, times[k2][1] + d)
    return out


# ------------------------------------------------------------------------------------------------ rmvpe
def rmvpe_track(row: dict, audio_kind: str, split_dir: Path, separator: str) -> Tuple[np.ndarray, np.ndarray]:
    """ (midi per 10 ms frame, 0 = unvoiced; confidence), cached """
    from ultrastar_pitch import rmvpe
    cache = split_dir / "cache" / "rmvpe_{0}".format(audio_kind)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (row["id"] + ".npz")
    if path.exists():
        d = np.load(path)
        return d["midi"].astype(np.float32), d["conf"].astype(np.float32)
    global _RMVPE
    if _RMVPE is None:
        _RMVPE = rmvpe.Rmvpe(gpu=True)
    audio = load_audio(row, audio_kind, split_dir / "cache" / "audio", separator)
    sal = _RMVPE.salience(audio)
    f0, conf = rmvpe.decode_salience(sal, threshold=VOICED_CONF)
    midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
    np.savez_compressed(path, midi=midi.astype(np.float32), conf=conf.astype(np.float16))
    return midi.astype(np.float32), conf.astype(np.float32)


_RMVPE = None
VOICED_CONF = 0.15              # RMVPE voicing threshold (decode_salience default)
FRAME = 0.01
BRIDGE_S = 0.06                 # unvoiced gaps up to this length (consonants) stay inside a note
MEL_MIN_S = 0.15                # a melisma note is held at least this long
MEL_STEP = 1.0                  # semitones between the medians of two melisma notes
ONSET_WINDOW_S = 0.1            # cuenet refinement: search window around the CTC start ...
ONSET_MIN_P = 0.2               # ... and the onset probability needed to move it
MEL_SMOOTH = 15                 # median filter of the pitch before the split (frames, odd)
MEL_MAX_STEP = 4.0              # cuenet melisma notes: largest pitch step in semitones ...
MEL_MAX_GAP_S = 0.1             # ... longest inactive gap before the note ...
MEL_MIN_NOTE_S = 0.05           # ... and shortest note (cuenet_melisma)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """ [start, end) of the True runs """
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def joint_starts(times: List[Tuple[float, float]], probs: np.ndarray, sigma_s: float, window_s: float,
                 min_p: float = ONSET_MIN_P) -> List[float]:
    """ start of every syllable by a joint (Viterbi) assignment of the syllables to the onset peaks of cuenet.py:
        the candidates of a syllable are the peaks (>= min_p, 50 ms non-maximum suppression) within +-window_s
        of its CTC start, scored log p - 0.5 ((t - ctc) / sigma_s)^2, plus keeping the CTC start (score
        log(min_p / 2)); the starts must increase by at least 30 ms and a peak serves only one syllable """
    on = probs[1]
    T = len(on)
    pk = [k for k in range(1, T - 1) if on[k] >= min_p and on[k] >= on[k - 1] and on[k] > on[k + 1]]
    peaks: List[int] = []
    for k in pk:
        if peaks and k - peaks[-1] < 5:
            if on[k] > on[peaks[-1]]:
                peaks[-1] = k
            continue
        peaks.append(k)
    pt = np.array(peaks, dtype=np.float64) * FRAME
    pp = np.log(np.maximum(on[np.array(peaks, dtype=int)], 1e-6)) if peaks else np.zeros(0)
    keep_score = float(np.log(min_p / 2.0))
    cands, scores = [], []
    for t0, _ in times:
        lo, hi = np.searchsorted(pt, t0 - window_s), np.searchsorted(pt, t0 + window_s, side="right")
        c = [(t0, -1)] + [(float(pt[j]), j) for j in range(lo, hi)]
        s = [keep_score] + [float(pp[j] - 0.5 * ((pt[j] - t0) / sigma_s) ** 2) for j in range(lo, hi)]
        cands.append(c)
        scores.append(np.array(s))
    best = [scores[0].copy()]
    back = [np.full(len(scores[0]), -1)]
    for i in range(1, len(times)):
        cur = np.full(len(cands[i]), -np.inf)
        arg = np.full(len(cands[i]), -1)
        for a, (ta, ja) in enumerate(cands[i]):
            for b, (tb, jb) in enumerate(cands[i - 1]):
                if best[-1][b] == -np.inf:
                    continue
                if ja >= 0 and jb >= 0 and ja <= jb:
                    continue
                if ta < tb + 0.03 and not (ja < 0 or jb < 0):
                    continue
                v = best[-1][b] + scores[i][a]
                if v > cur[a]:
                    cur[a], arg[a] = v, b
        if not np.isfinite(cur).any():              # no consistent choice: keep the CTC start
            cur[0], arg[0] = float(np.max(best[-1])) + scores[i][0], int(np.argmax(best[-1]))
        best.append(cur)
        back.append(arg)
    k = int(np.argmax(best[-1]))
    out = [0.0] * len(times)
    for i in range(len(times) - 1, -1, -1):
        out[i] = cands[i][k][0]
        k = int(back[i][k]) if i > 0 else k
    return out


def onset_times(sylls: List[dict], times: List[Tuple[float, float]], probs: np.ndarray,
                window_s: float = ONSET_WINDOW_S, min_p: float = ONSET_MIN_P,
                bridge_s: float = 0.0, joint: Optional[Tuple[float, ...]] = None) -> List[Tuple[float, float]]:
    """ (start, end) per syllable from the frame probabilities of cuenet.py [3, T] (activity, onset,
        offset): the start moves to the frame within +-window_s with the largest onset probability, weighted
        by a Gaussian of the distance (sigma window_s / 2), if that probability reaches min_p; the end is
        the end of the active run (activity >= 0.5) that begins within 100 ms of the start (or the next
        start, whichever comes first); inactive gaps up to bridge_s before the next start continue the run;
        joint = (sigma_s, window_s[, min_p]): the starts come from joint_starts instead """
    act, on = probs[0], probs[1]
    n = len(on)
    w = int(round(window_s / FRAME))
    bridge = int(round(bridge_s / FRAME))
    offs = np.arange(-w, w + 1)
    weight = np.exp(-0.5 * (offs / (w / 2.0)) ** 2)
    starts = joint_starts(times, probs, joint[0], joint[1], joint[2] if len(joint) > 2 else min_p) if joint else []
    for t0, _ in ([] if joint else times):
        c = int(round(t0 / FRAME))
        idx = c + offs
        ok = (idx >= 0) & (idx < n)
        if not ok.any():
            starts.append(t0)
            continue
        score = np.where(ok, on[np.clip(idx, 0, n - 1)], 0.0) * weight
        k = int(np.argmax(score))
        starts.append(idx[k] * FRAME if on[np.clip(idx[k], 0, n - 1)] >= min_p else t0)
    for i in range(1, len(starts)):                 # keep the order of the syllables
        starts[i] = max(starts[i], starts[i - 1] + FRAME)
    out = []
    for i, start in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else times[i][1] + 3.0
        k = int(round(start / FRAME)) + 3
        stop = min(n, int(round(nxt / FRAME)))
        # the active run that begins within the first 100 ms of the syllable
        while k < min(stop, int(round(start / FRAME)) + 10) and act[k] < 0.5:
            k += 1
        while k < stop and act[k] >= 0.5:
            k += 1
        while bridge > 0 and k < stop:              # bridge short inactive gaps inside the syllable
            j = k
            while j < min(stop, k + bridge + 1) and act[j] < 0.5:
                j += 1
            if j >= stop or act[j] < 0.5:
                break
            k = j
            while k < stop and act[k] >= 0.5:
                k += 1
        out.append((start, max(start + 3 * FRAME, min(k * FRAME, nxt))))
    return out


def song_tuning(midi: np.ndarray) -> float:
    """ tuning offset of a song in semitones (-0.5 .. 0.5): circular mean of the voiced RMVPE frames """
    v = midi[midi > 0]
    return float(np.angle(np.mean(np.exp(2j * np.pi * v))) / (2 * np.pi)) if len(v) else 0.0


def cuenet_melisma(probs: np.ndarray, midi: np.ndarray, start: float, end: float, nxt: float, thr: float,
                   step: float, max_step: float = MEL_MAX_STEP, max_gap_s: float = MEL_MAX_GAP_S,
                   tune: float = 0.0) -> List[Tuple[float, float]]:
    """ notes of one syllable from the cuenet probabilities [3, T]: the first note is (start, end) of onset_times;
        every onset peak >= thr between 60 ms after the start and 30 ms before the next syllable is a candidate for
        a melisma note, which ends at the next peak or where the activity falls below 0.5. A candidate stays a note
        of its own when its pitch step to the note before (RMVPE medians without the first and last 20 ms, rounded
        to semitones after removing the song tuning `tune`) is step .. max_step semitones, the inactive gap before
        it is shorter than max_gap_s, both notes last at least MEL_MIN_NOTE_S and at least half of it is voiced
        (2026-11-28, val: 35 % of these candidates are melisma notes of the files, 27 % with a plain step >= 1 rule).
        Otherwise it joins the note before when the gap is shorter than max_gap_s, else it is dropped.
        max_step 0: the plain rule (a step of at least `step` semitones, no other condition; step 0: no check) """
    act, on = probs[0], probs[1]
    a, stop = int(round(start / FRAME)), min(len(on) - 1, int(round(nxt / FRAME)))
    peaks = []
    for k in range(a + 6, stop - 3):
        if on[k] >= thr and on[k] >= on[k - 1] and on[k] > on[k + 1]:
            if peaks and k - peaks[-1] < 5:                 # non-maximum suppression within 50 ms
                if on[k] > on[peaks[-1]]:
                    peaks[-1] = k
                continue
            peaks.append(k)
    if not peaks:
        return [(start, end)]
    notes = [[a, int(round(end / FRAME))]]
    for i, k in enumerate(peaks):
        limit = peaks[i + 1] if i + 1 < len(peaks) else stop
        notes[-1][1] = min(notes[-1][1], k)                 # a peak inside the running note cuts it
        e = k + 3
        while e < limit and act[e] >= 0.5:
            e += 1
        notes.append([k, min(max(e, k + 3), limit)])
    notes = [n for n in notes if n[1] - n[0] >= 3] or [[a, int(round(end / FRAME))]]

    def med(n):
        m = midi[n[0]:n[1]]
        m = m[m > 0]
        return float(np.median(m)) if len(m) else None

    def core(n):                                        # (median, voiced share) without the first / last 20 ms
        c = midi[n[0] + 2:max(n[0] + 3, n[1] - 2)]
        v = c[c > 0]
        return (float(np.median(v)) if len(v) >= 3 else None), len(v) / max(1, len(c))

    if max_step > 0:
        min_len = int(round(MEL_MIN_NOTE_S / FRAME))
        max_gap = int(round(max_gap_s / FRAME))
        merged = [notes[0]]
        for n in notes[1:]:
            prev = merged[-1]
            gap = int((act[prev[1]:n[0]] < 0.5).sum()) if n[0] > prev[1] else 0
            (mp, _), (mc, vc) = core(prev), core(n)
            st = abs(round(mc - tune) - round(mp - tune)) if mp is not None and mc is not None else -1
            if (step <= st <= max_step and gap < max_gap and prev[1] - prev[0] >= min_len
                    and n[1] - n[0] >= min_len and vc >= 0.5):
                merged.append(n)
            elif gap < max_gap:
                merged[-1] = [prev[0], n[1]]
        notes = merged
    elif step > 0:
        merged = [notes[0]]
        for n in notes[1:]:
            p0, p1 = med(merged[-1]), med(n)
            if p0 is None or p1 is None or abs(p1 - p0) < step:
                merged[-1] = [merged[-1][0], n[1]]
            else:
                merged.append(n)
        notes = merged
    return [(n0 * FRAME, n1 * FRAME) for n0, n1 in notes]


def pitch_split(midi: np.ndarray, start: float, end: float, tune: float, plateau_s: float, smooth_s: float = 0.15,
                min_step: float = 1.0, max_step: float = 4.0) -> List[Tuple[float, float]]:
    """ one note split where the sung pitch moves to another semitone and stays there (2026-11-29): the RMVPE
        track without the song tuning, averaged over smooth_s (voiced frames only, removes most of a vibrato) and
        rounded; runs of one semitone of at least plateau_s are plateaus; between two plateaus that differ by
        min_step .. max_step semitones the note is cut in the middle of the transition. Independent of the cuenet
        onsets, so it also finds pitch changes without a new attack (legato) """
    a, b = int(round(start / FRAME)), int(round(end / FRAME))
    p = max(1, int(round(plateau_s / FRAME)))
    if b - a < 2 * p:
        return [(start, end)]
    c = midi[a:b].astype(np.float64)
    v = c > 0
    w = max(1, int(round(smooth_s / FRAME)))
    cs = np.concatenate([[0.0], np.cumsum(np.where(v, c - tune, 0.0))])
    cn = np.concatenate([[0], np.cumsum(v)])
    lo = np.clip(np.arange(len(c)) - w // 2, 0, len(c))
    hi = np.clip(np.arange(len(c)) + w - w // 2, 0, len(c))
    cnt = cn[hi] - cn[lo]
    ok = v & (cnt >= max(1, w // 2))
    q = np.where(ok, np.round((cs[hi] - cs[lo]) / np.maximum(cnt, 1)), np.nan)
    plateaus, k = [], 0
    while k < len(q):
        if np.isnan(q[k]):
            k += 1
            continue
        e = k
        while e < len(q) and q[e] == q[k]:
            e += 1
        if e - k >= p:
            plateaus.append((k, e, q[k]))
        k = e
    cuts = []
    for (k0, e0, q0), (k1, e1, q1) in zip(plateaus, plateaus[1:]):
        if min_step <= abs(q1 - q0) <= max_step:
            cuts.append(a + (e0 + k1) // 2)
    if not cuts:
        return [(start, end)]
    bounds = [start] + [cut * FRAME for cut in cuts] + [end]
    return list(zip(bounds[:-1], bounds[1:]))


def refine_segments(sylls: List[dict], times: List[Tuple[float, float]], midi: np.ndarray, beat_s: float,
                    melisma: bool, snap: bool, onset: Optional[np.ndarray] = None, bridge_s: float = 0.0,
                    mel_thr: float = 0.0, mel_step: float = 1.0, joint: Optional[Tuple[float, ...]] = None,
                    mel_max_step: float = MEL_MAX_STEP, mel_max_gap_s: float = MEL_MAX_GAP_S,
                    split_plateau_s: float = 0.0, split_smooth_s: float = 0.15,
                    split_max_step: float = 4.0) -> List[List[Tuple[float, float, int]]]:
    """ per syllable the notes (t0, t1, pitch relative to C4) from the RMVPE track: the note ends
        where the voiced run that starts the syllable ends (short gaps bridged, never later than one
        beat before the next syllable of the line); with melisma=True the run is split where the
        pitch moves to another semitone and stays there for MEL_MIN_S; with snap=True the start moves
        to the beginning of the voiced run if it lies within -60 .. +100 ms; onset: the probabilities of
        cuenet.py, which then give start and end of every syllable (onset_times) instead; with mel_thr > 0 the
        melisma notes come from the cuenet onsets inside the syllable (cuenet_melisma); split_plateau_s > 0: every
        note is then also split at stable pitch changes (pitch_split) """
    voiced = midi > 0
    if onset is not None:
        out = []
        spans = onset_times(sylls, times, onset, bridge_s=bridge_s, joint=joint)
        tune = song_tuning(midi)
        for i, (start, end) in enumerate(spans):
            nxt = spans[i + 1][0] if i + 1 < len(spans) else end
            if mel_thr > 0:
                notes = cuenet_melisma(onset, midi, start, end, nxt, mel_thr, mel_step, mel_max_step, mel_max_gap_s,
                                       tune)
            else:
                notes = split_melisma(midi, start, end) if melisma else [(start, end)]
            if split_plateau_s > 0:
                notes = [part for a, b in notes for part in pitch_split(midi, a, b, tune, split_plateau_s,
                                                                        split_smooth_s, 1.0, split_max_step)]
            segs = []
            for a, b in notes:
                m = midi[int(round(a / FRAME)):int(round(b / FRAME))]
                m = m[m > 0]
                segs.append((a, b, int(round(float(np.median(m)))) - 60 if len(m) else 0))
            out.append(segs)
        return out
    bridge = int(round(BRIDGE_S / FRAME))
    filled = voiced.copy()
    for a, b in _runs(~voiced):
        if b - a <= bridge and a > 0 and b < len(voiced):
            filled[a:b] = True
    n = len(midi)
    out = []
    for i, (t0, t1) in enumerate(times):
        # never later than one beat before the next syllable (also across a line break)
        limit = times[i + 1][0] - beat_s if i + 1 < len(sylls) else t1 + 3.0
        start = t0
        f0i = int(round(t0 / FRAME))
        if snap and 0 <= f0i < n:
            lo, hi = max(0, f0i - 6), min(n, f0i + 10)
            onsets = [k for k in range(lo + 1, hi) if filled[k] and not filled[k - 1]]
            if onsets:
                start = min(onsets, key=lambda k: abs(k - f0i)) * FRAME
        fi = int(round(start / FRAME))
        li = int(round(limit / FRAME))
        seg_end = None
        if 0 <= fi < n:
            k = fi
            # the voiced run that starts within the first 100 ms of the syllable
            while k < min(n, fi + 10) and not filled[k]:
                k += 1
            if k < n and filled[k]:
                while k < n and filled[k]:
                    k += 1
                seg_end = k * FRAME
        if seg_end is None:
            end = min(limit, t1 + TAIL_S)
        else:
            end = min(seg_end, limit)
        end = max(end, start + beat_s)
        notes = [(start, end)]
        if melisma:
            notes = split_melisma(midi, start, end)
        segs = []
        for a, b in notes:
            m = midi[int(round(a / FRAME)):int(round(b / FRAME))]
            m = m[m > 0]
            pitch = int(round(float(np.median(m)))) - 60 if len(m) else 0
            segs.append((a, b, pitch))
        out.append(segs)
    return out


def split_melisma(midi: np.ndarray, start: float, end: float) -> List[Tuple[float, float]]:
    """ split [start, end) at sustained semitone changes of the pitch """
    a, b = int(round(start / FRAME)), int(round(end / FRAME))
    seg = midi[a:b].astype(np.float64)
    min_len = int(round(MEL_MIN_S / FRAME))
    if len(seg) < 2 * min_len or (seg > 0).sum() < 2 * min_len:
        return [(start, end)]
    # fill unvoiced frames with the last voiced value, smooth with a median filter of 70 ms
    filled = seg.copy()
    last = next((v for v in seg if v > 0), 0.0)
    for k in range(len(filled)):
        if filled[k] > 0:
            last = filled[k]
        else:
            filled[k] = last
    h = MEL_SMOOTH // 2
    pad = np.pad(filled, h, mode="edge")
    smooth = np.array([np.median(pad[k:k + MEL_SMOOTH]) for k in range(len(filled))])
    q = np.round(smooth)
    # runs of the same semitone, short runs join their longer neighbour
    bounds = [0] + [k for k in range(1, len(q)) if q[k] != q[k - 1]] + [len(q)]
    runs = [[bounds[k], bounds[k + 1], q[bounds[k]]] for k in range(len(bounds) - 1)]
    changed = True
    while changed and len(runs) > 1:
        changed = False
        k = min(range(len(runs)), key=lambda j: runs[j][1] - runs[j][0])
        if runs[k][1] - runs[k][0] < min_len:
            j = k - 1 if k > 0 and (k == len(runs) - 1 or runs[k - 1][1] - runs[k - 1][0] >= runs[k + 1][1] - runs[k + 1][0]) else k + 1
            lo, hi = min(j, k), max(j, k)
            keep = runs[j][2]
            runs[lo:hi + 1] = [[runs[lo][0], runs[hi][1], keep]]
            changed = True
    # neighbours closer than MEL_STEP (by median of the real pitch) are one note
    merged = [runs[0]]
    for r in runs[1:]:
        prev = merged[-1]
        if abs(np.median(smooth[r[0]:r[1]]) - np.median(smooth[prev[0]:prev[1]])) < MEL_STEP:
            prev[1] = r[1]
        else:
            merged.append(r)
    return [(start + r[0] * FRAME, start + r[1] * FRAME) for r in merged]


# ------------------------------------------------------------------------------------------------ notes
def default_segments(sylls: List[dict], times: List[Tuple[float, float]], beat_s: float) -> List[List[Tuple[float, float, int]]]:
    """ one note per syllable: ends one beat before the next syllable of the line, or TAIL_S after
        its last character when the next syllable is far away """
    out = []
    for i, (t0, t1) in enumerate(times):
        same_line = i + 1 < len(sylls) and sylls[i + 1]["line"] == sylls[i]["line"]
        if same_line and times[i + 1][0] - t1 < FAR_S:
            end = times[i + 1][0] - beat_s
        else:
            end = t1 + TAIL_S
        out.append([(t0, end, 0)])
    return out


def estimate_grid(on: np.ndarray, beat_target_ms: float = 50.0, prior_ms: float = 500.0) -> Tuple[float, float, float]:
    """ (UltraStar beat in ms, grid phase in ms, beat period in ms) from the cuenet onset probability (10 ms frames):
        the autocorrelation with a log-normal tempo prior (500 ms, one octave) picks the beat period, a comb over
        the whole song refines period (+-3 %) and phase; the UltraStar beat is the period divided by the power of
        two that brings it closest to beat_target_ms. 2026-11-28, val: the beat matches the #BPM of the files
        within 1 % (octave invariant) in 70 % of the songs, 87 % of the songs whose notes follow a musical grid """
    e = on.astype(np.float64) - float(on.mean())
    n = len(e)
    f = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    lags = np.arange(20, min(150, n - 1))
    w = np.exp(-0.5 * np.log2(lags * 10.0 / prior_ms) ** 2)
    lag = float(lags[int(np.argmax(ac[lags] * w))])
    best = (-1.0, lag, 0.0)
    for period in lag * np.linspace(0.97, 1.03, 121):
        k = np.arange(0, n / period)
        phases = np.arange(0, period, 0.5)
        idx = np.round(phases[:, None] + k[None, :] * period).astype(int)
        vals = np.where(idx < n, on[np.minimum(idx, n - 1)], np.nan)
        s = np.nanmean(vals, axis=1)
        j = int(np.argmax(s))
        if s[j] > best[0]:
            best = (float(s[j]), float(period), float(phases[j]))
    period_ms, phase_ms = best[1] * 10.0, best[2] * 10.0
    div = 2.0 ** round(math.log2(period_ms / beat_target_ms))
    return period_ms / div, phase_ms, period_ms


# gap (ms) between a note and the next note of the same line, percentiles 10 / 25 / 50 / 75 / 90 per inter-onset
# interval (upper bin edge in s), from the 4783 training files (pitchnet split, 1.7 M in-line pairs, 2026-11-28);
# STYLE: only the files of the style reference (a subset of the training files chosen by the user, 325 k pairs)
PAUSE_PCTS = (10, 25, 50, 75, 90)
PAUSE_TABLE_ALL = [(0.1, (0, 38, 44, 48, 49)), (0.15, (37, 48, 60, 68, 73)), (0.2, (40, 48, 76, 88, 97)),
                   (0.25, (52, 59, 100, 117, 122)), (0.3, (53, 68, 109, 135, 150)), (0.4, (48, 79, 122, 164, 194)),
                   (0.5, (56, 100, 150, 207, 242)), (0.7, (58, 93, 161, 250, 319)), (1, (58, 100, 188, 344, 495)),
                   (1.5, (53, 90, 206, 517, 762)), (99, (50, 75, 182, 593, 1221))]
PAUSE_TABLE_STYLE = [(0.1, (0, 0, 0, 38, 45)), (0.15, (0, 36, 43, 62, 71)), (0.2, (37, 49, 80, 89, 97)),
                     (0.25, (41, 60, 83, 115, 120)), (0.3, (43, 71, 94, 125, 147)), (0.4, (59, 82, 112, 158, 188)),
                     (0.5, (67, 100, 125, 188, 231)), (0.7, (75, 101, 154, 231, 300)), (1, (75, 112, 189, 354, 486)),
                     (1.5, (75, 103, 199, 547, 757)), (99, (63, 96, 194, 724, 1224))]


def pause_gap(table, ioi: float, pct: int) -> float:
    """ gap in s of the given percentile for an inter-onset interval ioi (s) """
    j = PAUSE_PCTS.index(pct)
    for edge, vals in table:
        if ioi < edge:
            return vals[j] / 1000.0
    return table[-1][1][j] / 1000.0


def pause_convention(sylls: List[dict], segments: List[List[Tuple[float, float, int]]], table, lo_pct: int, hi_pct: int,
                     voiced: Optional[np.ndarray] = None) -> List[List[Tuple[float, float, int]]]:
    """ gaps between neighbouring notes of a line within the percentiles lo_pct .. hi_pct of the files for their
        inter-onset interval: a shorter gap shortens the note (it keeps at least 30 ms), a longer gap lengthens it;
        with voiced (RMVPE voiced flags at 10 ms) a note is only lengthened through voiced frames """
    flat = [(si, k) for si, segs in enumerate(segments) for k in range(len(segs))]
    out = [list(segs) for segs in segments]
    for n, (si, k) in enumerate(flat[:-1]):
        sj, kj = flat[n + 1]
        if sylls[si]["line"] != sylls[sj]["line"]:
            continue
        t0, t1, pitch = out[si][k]
        nxt = out[sj][kj][0]
        ioi, gap = nxt - t0, nxt - t1
        if ioi <= 0:
            continue
        g_lo = pause_gap(table, ioi, lo_pct) if lo_pct else -1.0
        g_hi = pause_gap(table, ioi, hi_pct) if hi_pct else 1e9
        if gap < g_lo:
            t1 = max(t0 + 0.03, nxt - g_lo)
        elif gap > g_hi:
            target = nxt - g_hi
            if voiced is not None:
                e = int(round(t1 / FRAME))
                stop = int(round(target / FRAME))
                while e < min(stop, len(voiced)) and voiced[e]:
                    e += 1
                target = max(t1, e * FRAME)
            t1 = target
        out[si][k] = (t0, t1, pitch)
    return out


LINEBREAK_REF_BEAT_MS = 43.0    # median beat of the style reference files, for --linebreak rules-time


def linebreak_rule(kind: str, beat_ms: float):
    """ line break position (prev_end, start) -> beat: None (end of the last note of the line); "rules": barbeque's
        rules (ultrastar_pitch.note_hygiene.optimal_linebreak, adapted from ultrastar-scripts, MIT), time based (in
        pairs of beats for beats under 30.4 ms, which the style check of note_hygiene accepts); "rules-time": the same rules in beats of LINEBREAK_REF_BEAT_MS, converted to the beats of the file
        (the rules count beats, our default grid has beats of about 25 ms) """
    if kind == "end":
        return None
    from ultrastar_pitch.note_hygiene import optimal_linebreak
    if kind == "rules":
        return lambda prev_end, start: optimal_linebreak(prev_end, start, beat_ms, time_based=True)
    scale = beat_ms / LINEBREAK_REF_BEAT_MS

    def rule(prev_end, start):
        pause = int(round((start - prev_end) * scale))
        off = optimal_linebreak(0, pause, LINEBREAK_REF_BEAT_MS)
        return prev_end + int(round(off / scale))
    return rule


GOLD_BAND = (0.04, 0.10)        # golden share of the note time for --kinds band:P, inside 1/34 .. 2/17


def note_kinds(segments: List[List[Tuple[float, float, int]]], probs: np.ndarray, rap_thr: float, free_thr: float,
               gold: str) -> List[List[str]]:
    """ kind of every note from the note kind outputs of cuenet (probs rows 3 / 4 / 5 = golden / freestyle / rap,
        mean over the frames of the note): rap ('R') or freestyle ('F') above their threshold (the more probable
        one); golden (never a freestyle note):
          "share:S"  the notes with the highest golden probability until S of the note time (barbeque: 1/17 = 0.059)
          "band:P"   the notes with a golden probability >= P, but at least GOLD_BAND[0] and at most GOLD_BAND[1]
                     of the note time (in the order of share:S; barbeque's rule accepts 1/34 .. 2/17 of the beats)
          "thr:P"    every note with a golden probability >= P
          "pitch:S"  the highest notes (relative to the song median, the longer first at equal pitch) until S of the
                     note time (the best simple predictor in the train files)
          "off"      none
        a golden rap note is 'G' """
    kinds = [[":"] * len(segs) for segs in segments]
    if probs is None or probs.shape[0] < 6:
        return kinds
    n = probs.shape[1]
    flat = []
    for si, segs in enumerate(segments):
        for k, (t0, t1, _pitch) in enumerate(segs):
            lo = min(n - 1, max(0, int(round(t0 / FRAME))))
            hi = max(lo + 1, min(n, int(round(t1 / FRAME))))
            pg, pf, pr = (float(probs[c, lo:hi].mean()) for c in (3, 4, 5))
            if pr >= rap_thr and (pr >= pf or pf < free_thr):
                kinds[si][k] = "R"
            elif pf >= free_thr:
                kinds[si][k] = "F"
            flat.append((pg, t1 - t0, si, k))
    if gold.startswith("thr:"):
        g = float(gold[4:])
        chosen = [(si, k) for pg, _d, si, k in flat if pg >= g and kinds[si][k] != "F"]
    elif gold.startswith(("share:", "pitch:", "band:")):
        share = float(gold[gold.index(":") + 1:])
        total = sum(d for _pg, d, _si, _k in flat)
        if gold.startswith("band:"):                     # threshold P, the share clamped to the rule's band
            above = sum(d for pg, d, si, k in flat if pg >= share and kinds[si][k] != "F")
            share = min(GOLD_BAND[1], max(GOLD_BAND[0], above / total if total > 0 else 0.0))
        if gold.startswith("pitch:"):                    # highest notes relative to the song, longer first
            med = float(np.median([segments[si][k][2] for _pg, _d, si, k in flat])) if flat else 0.0
            flat = [(segments[si][k][2] - med + 0.1 * min(d, 1.0), d, si, k) for _pg, d, si, k in flat]
        chosen, acc = [], 0.0
        for pg, d, si, k in sorted(flat, reverse=True):
            if acc >= share * total or (not gold.startswith("pitch:") and pg < 0.05):
                break
            if kinds[si][k] == "F":                      # freestyle notes give no points, golden makes no sense
                continue
            chosen.append((si, k))
            acc += d
    else:
        chosen = []
    for si, k in chosen:
        kinds[si][k] = "G" if kinds[si][k] == "R" else "*"
    return kinds


def rap_song(segments: List[List[Tuple[float, float, int]]], kinds: List[List[str]], share: float) -> List[List[str]]:
    """ a song whose freestyle notes take at least share of the note time is a rap song: its freestyle notes become
        rap notes ('R'; user decision 2026-12-01). In the 5032 selection files, songs with at least 70 % unpitched
        note time are mostly written with 'R' (5 of 6), songs with 50 % half and half """
    total = sum(t1 - t0 for segs in segments for t0, t1, _p in segs)
    free = sum(t1 - t0 for segs, ks in zip(segments, kinds) for (t0, t1, _p), k in zip(segs, ks) if k == "F")
    if share <= 0 or total <= 0 or free / total < share:
        return kinds
    return [["R" if k == "F" else k for k in ks] for ks in kinds]


def make_notes(sylls: List[dict], segments: List[List[Tuple[float, float, int]]], beat_ms: float,
               gap_ms: Optional[float] = None, kinds: Optional[List[List[str]]] = None) -> Tuple[float, List[dict]]:
    """ (gap_ms, notes) on a fixed grid; the notes after the first one of a syllable are "~"; gap_ms None: the
        first note; else the grid phase, moved by whole beats to the last grid point at or before the first note
        (as in the community files, the first note starts at beat 0 or just after); kinds: the kind of every
        note (note_kinds), default ':' """
    first = segments[0][0][0] * 1000.0
    if gap_ms is None:
        gap_ms = float(round(first))
    else:
        gap_ms += math.floor((first - gap_ms) / beat_ms) * beat_ms
        gap_ms = float(round(gap_ms))               # whole ms, the grid moves by less than 0.5 ms
    notes, prev_end = [], None
    for si, (s, segs) in enumerate(zip(sylls, segments)):
        for k, (t0, t1, pitch) in enumerate(segs):
            b0 = int(round((t0 * 1000.0 - gap_ms) / beat_ms))
            b1 = int(round((t1 * 1000.0 - gap_ms) / beat_ms))
            if prev_end is not None:
                b0 = max(b0, prev_end)
            b1 = max(b1, b0 + 1)
            if k == 0:
                text = s["text"]
                if s["word_start"] and notes and notes[-1]["line"] == s["line"]:
                    text = " " + text
            else:
                text = "~"
            kind = ":" if kinds is None else kinds[si][k]
            notes.append({"kind": kind, "beat": b0, "length": b1 - b0, "pitch": pitch, "text": text, "line": s["line"]})
            prev_end = b1
    return gap_ms, notes


def label_index(name) -> Dict[str, int]:
    """ label -> emission column of a model, without loading the weights """
    return model_info(name).index


def model_for(language: str, choice: str, mapping: Optional[Dict[str, str]] = None) -> str:
    """ the CTC model of a song: choice, or with choice auto the model of its language (AUTO_MODELS, updated by
        mapping, e.g. {"de": "cv9_de"}; key "other" for all other languages; default mms) """
    if choice != "auto":
        return choice
    table = dict(AUTO_MODELS)
    table.update(mapping or {})
    return table.get(language, table.get("other", "mms"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="auto",
                    help="auto (default: by #LANGUAGE, en w2v_en, de vox_de, others mms), a registry name of "
                         "dev/ctc_models.py ({0}), hf:<repo>[@rev], hf:<folder> or onnx:<file>".format(
                             ", ".join(sorted(MODELS))))
    ap.add_argument("--model-map", default="",
                    help="with --model auto: LANG=MODEL,... replaces the model of a language (other = all languages "
                         "but en / de), e.g. de=cv9_de")
    ap.add_argument("--fp16", action="store_true", help="CTC emission in float16 (GPU only)")
    ap.add_argument("--audio", default="vocals", choices=["vocals", "mix"])
    ap.add_argument("--syllables", default="hyph", choices=["hyph", "pyphen", "dict", "words"])
    ap.add_argument("--beat-ms", type=float, default=42.0)
    ap.add_argument("--refine", default="none",
                    help="none, or rmvpe with the options +melisma and/or +snap, e.g. rmvpe+melisma")
    ap.add_argument("--cuenet", default="",
                    help="cuenet.py run (<name> = <name>_vocals, or <name>_<source>) whose cached probabilities (cuenet.py predict) give the start and end "
                         "of the syllables (with --refine rmvpe..., +snap is then ignored)")
    ap.add_argument("--bridge-ms", type=float, default=0.0,
                    help="with --cuenet: inactive gaps up to this length inside a syllable do not end its note")
    ap.add_argument("--mel-thr", type=float, default=0.3,
                    help="with --cuenet: onset peaks of at least this probability inside a syllable are melisma candidates "
                         "(melisma notes on by default: user decision 2026-11-28; 0: off)")
    ap.add_argument("--mel-step", type=float, default=1.0,
                    help="with --mel-thr: a melisma note needs at least this RMVPE pitch difference to the note before (0: no check)")
    ap.add_argument("--mel-max-step", type=float, default=MEL_MAX_STEP,
                    help="with --mel-thr: largest pitch step of a melisma note (semitones; 0: the plain rule of --mel-step only)")
    ap.add_argument("--mel-max-gap-ms", type=float, default=1000 * MEL_MAX_GAP_S,
                    help="with --mel-thr: longest inactive gap before a melisma note")
    ap.add_argument("--joint", default="250,500",
                    help="with --cuenet: SIGMA_MS,WINDOW_MS[,MIN_P] of the joint assignment of the syllables to the cuenet onsets "
                         "(joint_starts, default 250,500); none: the local snap of +-100 ms")
    ap.add_argument("--grid", default="tempo", choices=["fixed", "tempo", "ref"],
                    help="fixed: --beat-ms from the first note; tempo (default, user decision 2026-11-28): BPM and GAP from "
                         "the tempo of the cuenet onsets (estimate_grid; without --cuenet: fixed); ref: BPM and GAP of the "
                         "reference file (oracle, evaluation only)")
    ap.add_argument("--grid-beat-ms", type=float, default=25.0,
                    help="with --grid tempo: target length of an UltraStar beat (the tempo period / a power of two)")
    ap.add_argument("--snap-div", type=float, default=0.0,
                    help="with --grid tempo: note starts within --snap-tol-ms of the grid of the tempo period / SNAP_DIV move onto it (0: off)")
    ap.add_argument("--snap-tol-ms", type=float, default=30.0)
    ap.add_argument("--ctc-temp", type=float, default=1.0,
                    help="temperature of the CTC log posteriors before the alignment: log_softmax(emission / T), exact "
                         "from the cached log posteriors (default 1: unchanged; C2, 2026-12-13). The per-frame "
                         "normalisation cancels in the Viterbi, so T equals multiplying --align-act and --align-onset "
                         "by T (checked: identical outputs)")
    ap.add_argument("--align-act", type=float, default=2.0,
                    help="with --cuenet: weight of the cuenet activity in the CTC alignment (default 2; 0: off)")
    ap.add_argument("--align-dilate-ms", type=float, default=100.0,
                    help="with --align-act: maximum filter of the activity before it enters the alignment")
    ap.add_argument("--align-onset", type=float, default=4.0,
                    help="with --cuenet: weight of the cuenet onset probability at the first frame of every syllable "
                         "in the CTC alignment (own Viterbi; default 4; 0: off, torchaudio forced_align)")
    ap.add_argument("--align-onset-dilate-ms", type=float, default=40.0,
                    help="with --align-onset: maximum filter of the onset probability")
    ap.add_argument("--align-onset-shift-ms", type=float, default=0.0,
                    help="with --align-onset: the onset probability is read this much later than the CTC frame")
    ap.add_argument("--align-loud", type=float, default=0.0,
                    help="with --cuenet: weight of the vocal loudness relative to the lead level for the letters in the "
                         "CTC alignment (0: off)")
    ap.add_argument("--align-loud-mid", type=float, default=-9.0,
                    help="with --align-loud: relative loudness in dB where the letters pay log(1/2) * weight")
    ap.add_argument("--align-loud-scale", type=float, default=3.0, help="with --align-loud: slope in dB")
    ap.add_argument("--line-gap", type=float, default=None,
                    help="largest gap in seconds between the CTC times of two syllables of a line (close_line_gaps; "
                         "default 1 with --cuenet, else off; 0: off)")
    ap.add_argument("--pitch-split", type=float, default=0.0,
                    help="with --cuenet: also split notes where the pitch moves to another semitone and stays there "
                         "at least this many ms (pitch_split; 0: off)")
    ap.add_argument("--pitch-split-smooth", type=float, default=150.0, help="with --pitch-split: averaging window in ms")
    ap.add_argument("--pitch-split-max-step", type=float, default=4.0,
                    help="with --pitch-split: largest step in semitones")
    ap.add_argument("--numbers", default="expand", choices=["expand", "keep"],
                    help="with --syllables pyphen / words: digits in English / German lyrics as words (default) or kept")
    ap.add_argument("--line-gap-max-move", type=int, default=1,
                    help="with --line-gap: close a gap only when the smaller side of the line has at most this many "
                         "syllables (default 1; 0: always)")
    ap.add_argument("--anchor", default="",
                    help="with --cuenet: WINDOW_S,BONUS,COST_PER_S[,MIN_SHIFT_S] of the shift of whole lines onto cuenet phrases (anchor_lines)")
    ap.add_argument("--pause", default="style", choices=["off", "style", "all"],
                    help="with --cuenet: pause convention between the notes of a line from the percentiles of the files "
                         "(default style: the files of the style reference; all: all training files; off)")
    ap.add_argument("--pause-lo", type=int, default=10, choices=[0, 10, 25, 50],
                    help="with --pause: smallest gap = this percentile of the files (0: no lower limit)")
    ap.add_argument("--pause-hi", type=int, default=90, choices=[0, 50, 75, 90],
                    help="with --pause: largest gap = this percentile of the files (0: no upper limit)")
    ap.add_argument("--pause-extend", default="voiced", choices=["voiced", "always"],
                    help="with --pause: lengthen notes only through frames that RMVPE hears as voiced (default) or always")
    ap.add_argument("--linebreak", default="rules", choices=["end", "rules", "rules-time"],
                    help="line break position: rules (default): barbeque's rules (note_hygiene.optimal_linebreak, time based: "
                         "pairs of beats for beats under 30.4 ms); end: end of the last note of a line; "
                         "rules-time: the rules in beats of exactly 43 ms, converted")
    ap.add_argument("--kinds-net", default=None,
                    help="cuenet run (cache name) whose note kind outputs set the note kinds; the timing stays with "
                         "--cuenet; default with --kinds: kinds_dual; same: the --cuenet run")
    ap.add_argument("--kinds", default=None,
                    help="note kinds from a cuenet run with note kind outputs: RAP_THR,FREE_THR,GOLD (thresholds or off; "
                         "GOLD = share:S, band:P, pitch:S, thr:P or off; note_kinds); default with --cuenet: "
                         "off,0.5,band:0.3 (no rap, freestyle >= 0.5, golden band:0.3); off: all notes normal")
    ap.add_argument("--rap-song", type=float, default=0.7,
                    help="with --kinds: a song whose freestyle notes take at least this share of the note time gets rap "
                         "notes 'R' instead (rap_song; user decision 2026-12-01, threshold from the selection files; "
                         "0: off)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--separator", default=str(ROOT / "models" / "htdemucs_vocals.onnx"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name")
    args = ap.parse_args()
    split_dir = Path(args.out) / args.split
    model_map = dict(kv.split("=", 1) for kv in args.model_map.split(",") if kv)
    for m in set(model_map.values()) | ({args.model} - {"auto"}):
        for part in ctc_models.mix_parts(m):
            model_info(part)                            # unknown names fail here, before any work
    def short(spec: str) -> str:
        """ run name part of a model: registry names as they are, onnx:<dir>/<x>.onnx -> onnx-<x>, hf:<repo>[@rev] ->
            hf-<last part> (a local folder: hf-<parent>-<folder>), mix:<a>+<b> -> mix-<a>+<b> (2026-12-02: the full
            specs made names longer than 255) """
        if spec.startswith("mix:"):
            return "mix-" + "+".join(short(x) for x in ctc_models.mix_parts(spec))
        if spec.startswith("hf:") and spec.endswith(ctc_models.FP16W):   # hf-<run>-<folder>+fp16w for local folders
            return short(spec[: -len(ctc_models.FP16W)]) + ctc_models.FP16W
        if spec.startswith("onnx:"):
            return "onnx-" + Path(spec[5:]).name[: -len(".onnx")] if spec.endswith(".onnx") else "onnx-" + Path(spec[5:]).name
        if spec.startswith("hf:"):
            parts = spec[3:].split("@")[0].rstrip("/").split("/")
            if Path(spec[3:]).is_dir():             # local folder (ctc_finetune.py runs/<name>/best): two parts
                return "hf-" + "-".join(parts[-2:])
            return "hf-" + parts[-1]
        return spec

    model_tag = re.sub(r"[^A-Za-z0-9.+_-]+", "_", short(args.model)) + "".join(
        "_{0}-{1}".format(k, re.sub(r"[^A-Za-z0-9.+_-]+", "_", short(v))) for k, v in sorted(model_map.items()))
    if args.fp16:
        model_tag += "_fp16"
    name = args.name or "ctc_{0}_{1}_{2}{3}{4}".format(model_tag, args.audio, args.syllables,
                                                        "" if args.refine == "none" else "_" + args.refine.replace("+", "_"),
                                                        "_cuenet_" + args.cuenet if args.cuenet else "")
    if args.cuenet and args.pitch_split > 0 and not args.name:
        name += "_psplit{0:g}_{1:g}_{2:g}".format(args.pitch_split, args.pitch_split_smooth, args.pitch_split_max_step)
    if args.numbers == "keep" and args.syllables != "hyph" and not args.name:
        name += "_numkeep"
    if args.cuenet and args.bridge_ms and not args.name:
        name += "_bridge{0:g}".format(args.bridge_ms)
    if args.cuenet and args.mel_thr and not args.name:
        name += "_mel{0:g}_step{1:g}".format(args.mel_thr, args.mel_step)
        if args.mel_max_step > 0:
            name += "-{0:g}_gap{1:g}".format(args.mel_max_step, args.mel_max_gap_ms)
    if args.line_gap is None:
        args.line_gap = 1.0 if args.cuenet else 0.0
    if args.kinds is None:
        args.kinds = "off,0.5,band:0.3" if args.cuenet else "off"
    if args.kinds_net is None:
        args.kinds_net = "kinds_dual" if args.kinds != "off" else "same"
    if args.kinds_net == "same":
        args.kinds_net = ""
    if args.cuenet and args.align_act > 0 and not args.name:
        name += "_act{0:g}_{1:g}".format(args.align_act, args.align_dilate_ms)
    if args.cuenet and args.align_onset > 0 and not args.name:
        name += "_aon{0:g}_{1:g}".format(args.align_onset, args.align_onset_dilate_ms) + (
            "_s{0:g}".format(args.align_onset_shift_ms) if args.align_onset_shift_ms else "")
    if args.cuenet and args.align_loud > 0 and not args.name:
        name += "_loud{0:g}_{1:g}_{2:g}".format(args.align_loud, args.align_loud_mid, args.align_loud_scale)
    if args.cuenet and args.anchor and not args.name:
        name += "_anchor" + args.anchor.replace(",", "_")
    if args.cuenet and args.pause != "off" and not args.name:
        name += "_pause{0}{1}-{2}{3}".format(args.pause, args.pause_lo, args.pause_hi,
                                                         "v" if args.pause_extend == "voiced" else "")
    if args.linebreak != "rules" and not args.name:
        name += "_lb" + args.linebreak
    if args.cuenet and args.kinds != "off" and not args.name:
        name += "_kinds" + args.kinds.replace(",", "_").replace(":", "")
        if args.kinds_net:
            name += "_from_" + args.kinds_net
    if args.cuenet and args.kinds != "off" and args.rap_song != 0.7 and not args.name:
        name += "_rapsong{0:g}".format(args.rap_song)
    if args.line_gap > 0 and not args.name:
        name += "_linegap{0:g}".format(args.line_gap)
        if args.line_gap_max_move > 0:
            name += "_mm{0}".format(args.line_gap_max_move)
    if args.grid == "tempo" and not args.cuenet:
        args.grid = "fixed"
    if args.grid != "fixed" and not args.name:
        name += "_grid" + args.grid
        if args.grid == "tempo" and args.grid_beat_ms != 25.0:
            name += "{0:g}".format(args.grid_beat_ms)
        if args.grid == "tempo" and args.snap_div > 0:
            name += "_snap{0:g}_{1:g}".format(args.snap_div, args.snap_tol_ms)
    elif args.beat_ms != 42.0 and not args.name:
        name += "_beat{0:g}".format(args.beat_ms)
    if args.joint == "none":
        args.joint = ""
    if args.cuenet and args.joint and not args.name:
        name += "_joint" + args.joint.replace(",", "_")
    if args.ctc_temp != 1.0 and not args.name:
        name += "_temp{0:g}".format(args.ctc_temp)
    joint = None
    if args.joint:
        vals = [float(v) for v in args.joint.split(",")]
        joint = (vals[0] / 1000.0, vals[1] / 1000.0) + tuple(vals[2:3])
    if len(name) > 200:                             # file names (and eval_<name>.csv) must stay below 255 characters
        import hashlib
        name = name[:180] + "_" + hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
    dest = split_dir / "pred" / name
    rows = read_manifest(split_dir)[: args.limit or None]
    models: Dict[str, CTCModel] = {}
    log = []
    for k, row in enumerate(rows):
        if not row.get("audio"):                         # no audio file next to the note file
            print("[{0}/{1}] {2} skipped: no audio".format(k + 1, len(rows), row["id"]), flush=True)
            continue
        mname = model_for(row["language"], args.model, model_map)
        info = model_info(mname)
        t_em = 0.0

        def get_emission(part: str) -> np.ndarray:
            pinfo = model_info(part)
            ecache = split_dir / "cache" / "emission_{0}{1}_{2}".format(pinfo.cache_name, "_fp16" if args.fp16 else "",
                                                                        args.audio)

            def compute():
                nonlocal t_em
                if part not in models:
                    models[part] = CTCModel(part, args.device, fp16=args.fp16)
                audio = load_audio(row, args.audio, split_dir / "cache" / "audio", args.separator)
                t = time.time()
                em = models[part].emission(audio)
                t_em += time.time() - t
                return em

            return ctc_models.cached_emission(pinfo, ecache, row["id"], compute)

        if mname.startswith("mix:"):                    # log-linear mixture of several models (ctc_models.mix_emission)
            parts = ctc_models.mix_parts(mname)
            emission = ctc_models.mix_emission(info, [(info if k == 0 else model_info(pt), get_emission(pt))
                                                      for k, pt in enumerate(parts)])
        else:
            emission = get_emission(mname)
        if args.ctc_temp != 1.0:                        # temperature of the CTC posteriors (C2)
            z = emission.astype(np.float32) / args.ctc_temp
            m = z.max(axis=1, keepdims=True)
            emission = z - (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))
        lyr = split_dir / ("hyph" if args.syllables == "hyph" else "lyrics") / (row["id"] + ".txt")
        sylls = read_syllables(lyr, args.syllables, row["language"], args.numbers == "expand")
        onset = None
        if args.cuenet:
            odir = split_dir / "cache" / "cuenet_{0}".format(args.cuenet)
            if not odir.exists():                       # run name without the source: the vocals
                odir = split_dir / "cache" / "cuenet_{0}_vocals".format(args.cuenet)
            onset = np.load(odir / (row["id"] + ".npy")).astype(np.float32)
        kind_probs = onset
        loud = None
        if args.cuenet and args.align_loud > 0:
            loud = frame_db(load_audio(row, args.audio, split_dir / "cache" / "audio", args.separator))
        if args.kinds_net:                              # note kinds from another cuenet run (rows 3 / 4 / 5)
            kind_probs = np.load(split_dir / "cache" / "cuenet_{0}".format(args.kinds_net) /
                                 (row["id"] + ".npy")).astype(np.float32)
        t = time.time()
        times = align(emission, sylls, info,
                      act=onset[0] if onset is not None and args.align_act > 0 else None,
                      act_weight=args.align_act, act_dilate_s=args.align_dilate_ms / 1000.0,
                      onset=onset[1] if onset is not None else None, onset_weight=args.align_onset,
                      onset_dilate_s=args.align_onset_dilate_ms / 1000.0,
                      onset_shift_s=args.align_onset_shift_ms / 1000.0, loud=loud, loud_weight=args.align_loud,
                      loud_mid_db=args.align_loud_mid, loud_scale_db=args.align_loud_scale)
        t_al = time.time() - t
        if args.line_gap > 0:
            times = close_line_gaps(sylls, times, args.line_gap, args.line_gap_max_move)
        if args.anchor and onset is not None:
            vals = [float(v) for v in args.anchor.split(",")] + [0.0]
            times = anchor_lines(sylls, times, onset[0], window_s=vals[0], bonus=vals[1], cost_per_s=vals[2],
                                 min_shift_s=vals[3])
        if args.refine == "none":
            segments = default_segments(sylls, times, args.beat_ms / 1000.0)
        else:
            midi, _ = rmvpe_track(row, args.audio, split_dir, args.separator)
            segments = refine_segments(sylls, times, midi, args.beat_ms / 1000.0,
                                       melisma="melisma" in args.refine, snap="snap" in args.refine, onset=onset,
                                       bridge_s=args.bridge_ms / 1000.0, mel_thr=args.mel_thr,
                                       mel_step=args.mel_step, joint=joint, mel_max_step=args.mel_max_step,
                                       mel_max_gap_s=args.mel_max_gap_ms / 1000.0,
                                       split_plateau_s=args.pitch_split / 1000.0,
                                       split_smooth_s=args.pitch_split_smooth / 1000.0,
                                       split_max_step=args.pitch_split_max_step)
        if args.pause != "off" and args.cuenet:
            table = PAUSE_TABLE_STYLE if args.pause == "style" else PAUSE_TABLE_ALL
            segments = pause_convention(sylls, segments, table, args.pause_lo, args.pause_hi,
                                        voiced=(midi > 0) if args.pause_extend == "voiced" else None)
        ref = Song(row["path"])
        if args.grid == "ref":                          # oracle: the grid of the reference file
            beat_ms, gap_ms = ref.ms_per_beat, ref.gap_ms
        elif args.grid == "tempo" and onset is not None:
            beat_ms, gap_ms, period_ms = estimate_grid(onset[1], args.grid_beat_ms)
            if args.snap_div > 0:                       # pull note starts onto the musical grid
                step = period_ms / args.snap_div / 1000.0
                ph = gap_ms / 1000.0
                tol = args.snap_tol_ms / 1000.0
                snapped = []
                for segs in segments:
                    out_segs = []
                    for t0, t1, pitch in segs:
                        g = ph + round((t0 - ph) / step) * step
                        if abs(g - t0) <= tol and g < t1 - 0.02:
                            t0 = g
                        out_segs.append((t0, t1, pitch))
                    snapped.append(out_segs)
                segments = snapped
        else:
            beat_ms, gap_ms = args.beat_ms, None
        kinds = None
        if kind_probs is not None and kind_probs.shape[0] >= 6 and args.kinds != "off":
            rap_thr, free_thr, gold = args.kinds.split(",")
            thr = lambda x: float("inf") if x == "off" else float(x)
            kinds = note_kinds(segments, kind_probs, thr(rap_thr), thr(free_thr), gold)
            kinds = rap_song(segments, kinds, args.rap_song)
        gap_ms, notes = make_notes(sylls, segments, beat_ms, gap_ms, kinds)
        write_note_file(dest / (row["id"] + ".txt"), ref.header_lines, 15000.0 / beat_ms, gap_ms, notes,
                        linebreak=linebreak_rule(args.linebreak, beat_ms))
        log.append({"id": row["id"], "model": mname, "emission_s": round(t_em, 2), "align_s": round(t_al, 2),
                    "frames": emission.shape[0], "syllables": len(sylls)})
        print("[{0}/{1}] {2} {3} em {4:.1f}s align {5:.1f}s".format(k + 1, len(rows), row["id"], mname, t_em, t_al), flush=True)
    with (dest / "_run.json").open("w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "songs": log}, f, indent=1)
    print("wrote", dest)


if __name__ == "__main__":
    main()
