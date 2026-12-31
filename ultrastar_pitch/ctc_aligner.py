#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          ctc_aligner.py
@brief         forced alignment of lyrics to sung vocals with a character CTC model (automatic timing)
@author        paradigm

The CTC model (ctc_lyrics_2026_12_14.onnx with its sidecar .onnx.json, release models-v3: a wav2vec2-base fine-tuned
for sung lyrics, one model for English, German and other languages in Latin letters) gives per 20 ms frame the log
probabilities of the characters. A Viterbi pass places all characters of the lyrics in order (CTC topology); two
terms from cuenet help it: letters avoid frames where cuenet hears no singing (activity), and the first character of
every syllable prefers frames where cuenet hears a note start (onset). Lines whose syllables are torn apart by more
than a second are closed again (close_line_gaps). Ported from dev/timing_baseline_ctc.py and dev/ctc_models.py with
the defaults evaluated on the validation songs (--align-act 2 --align-onset 4 --line-gap 1 --line-gap-max-move 1).

Two additions of version 2.2.0 (align with wildcard and skip_cost; lyrics_match.py uses them):
  - a wildcard before, between and after the lines takes up what is sung but not in the lyrics (ad-libs, a repeat that
    is not written out). Without it the letters of the lyrics have to cover all singing, which pulled lines away from
    their place. With it cuenet's activity counts half as much. On the 249 validation songs the words more than half a
    second off went from 2.07 to 1.44 % (vocals separated with Demucs, as in the versions 2.1 and 2.2);
  - a line can be left out at a cost per letter, for lyrics with lines that are not sung in the recording.
"""

import json
import logging
import unicodedata
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .lyrics import LyricsError
from .onnx_providers import CPU, configure_session_options, make_session, release_memory

logger = logging.getLogger(__name__)

SR = 16000
CHUNK_S = 30.0                  # emission in chunks of 30 s (attention is quadratic in time) ...
PAD_S = 2.0                     # ... with 2 s of context on both sides
CUENET_FRAME_S = 0.01           # cuenet frames
# inputs shorter than this run on the CPU when the model runs on the graphics card. With CUDA and 128 frames or fewer (under
# 41,360 samples; the kernel of the positional convolution of wav2vec2 is 128 frames wide) one call takes about 14.4 GiB of
# GPU memory, with 129 frames or more 10 MiB (measured 2026-12-17, onnxruntime 1.31.1, 16 GiB GPU; the last chunk of a song
# can be that short); on the CPU these inputs take a fraction of a second
MIN_GPU_SAMPLES = 48000
# weights of the cuenet terms: activity (without and with the wildcard) and onset
ACT_WEIGHT, ACT_WEIGHT_WILDCARD, ACT_FLOOR, ACT_DILATE_S = 2.0, 1.0, 0.05, 0.1
ONSET_WEIGHT, ONSET_FLOOR, ONSET_DILATE_S = 4.0, 0.02, 0.04
WILDCARD_COST = 1.0             # a frame of the wildcard costs what the blank costs there, but at most this
SKIP_COST = 9.0                 # cost per letter of leaving out a line
GIVEN_START_S = 1.0             # a line whose start is given in the lyrics starts at most this far from it ...
NOT_HERE_COST = 1e3             # ... else every frame costs this


def log_softmax(x: np.ndarray) -> np.ndarray:
    """ log softmax over the last axis, in the dtype of x """
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class CtcModel:
    """ the CTC model: emission(audio) -> log posteriors [frames, characters] of a whole song """

    def __init__(self, model_path: str, providers: Optional[Sequence] = None, num_threads: int = 0):
        """ reads the sidecar <model_path>.json; the onnx session is created with the first emission """
        with open(model_path + ".json", encoding="utf-8") as file:
            meta = json.load(file)
        self.labels: List[str] = list(meta["labels"])
        self.blank: int = int(meta["blank"])
        self.sep: Optional[int] = meta.get("sep")
        self.star: Optional[int] = meta.get("star")
        self.hop: int = int(meta["hop"])
        self.case: str = meta["case"]
        self.fold: bool = bool(meta.get("fold", True))
        self.columns = meta.get("columns")
        self.normalize = bool(meta.get("normalize", False))
        self.input_rank = int(meta.get("input_rank", 2))
        self.index: Dict[str, int] = {c: i for i, c in enumerate(self.labels)}
        special = {self.blank, self.sep, self.star}
        self.letters = frozenset(c for i, c in enumerate(self.labels)
                                 if i not in special and len(c) == 1 and (c.isalpha() or c == "'"))
        self.model_path = model_path
        self._providers = list(providers or [CPU])
        self._num_threads = num_threads
        self._session = None
        self._cpu_session = None
        self._input = None

    def _load(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        configure_session_options(options, num_threads=self._num_threads)
        self._session = make_session(self.model_path, options, self._providers)
        self._input = self._session.get_inputs()[0].name
        logger.info("CTC model %s on %s", self.model_path, self._session.get_providers())

    def release(self) -> None:
        """ drop the ONNX session weights while keeping the loaded JSON alphabet/labels """
        self._session = None
        self._cpu_session = None
        self._input = None
        release_memory()

    def normalise(self, text: str) -> str:
        """ the characters of a syllable the model knows: apostrophe variants -> ', the case of the model, letters
            outside the vocabulary -> their base letter (NFKD without combining marks; ß -> ss) if fold, else dropped """
        vocab = self.letters
        t = text.replace("’", "'").replace("`", "'")
        t = t.upper() if self.case == "upper" else t.lower()
        out = []
        for c in unicodedata.normalize("NFC", t):
            if c in vocab:
                out.append(c)
            elif self.fold:
                if c in "ßẞ":
                    c = "SS" if self.case == "upper" else "ss"
                out.extend(b for b in unicodedata.normalize("NFKD", c) if b in vocab)
        return "".join(out)

    def _session_for(self, n_samples: int):
        """ the session for an input of n_samples: short inputs on the CPU if the model runs on the graphics card """
        if self._session is None:
            self._load()
        if n_samples >= MIN_GPU_SAMPLES or self._session.get_providers() == [CPU]:
            return self._session
        if self._cpu_session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            configure_session_options(options, num_threads=self._num_threads)
            self._cpu_session = make_session(self.model_path, options, [CPU])
            logger.info("CTC model: short inputs on the CPU")
        return self._cpu_session

    def _forward(self, x: np.ndarray) -> np.ndarray:
        session = self._session_for(len(x))
        if self.normalize:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        x = x.reshape((1,) * (self.input_rank - 1) + (-1,)).astype(np.float32)
        logits = session.run(None, {self._input: x})[0]
        return log_softmax(logits[0].astype(np.float32))

    def emission(self, audio: np.ndarray, round_float16: bool = True,
                 progress: Optional[Callable[[int, int], None]] = None,
                 chunk_s: Optional[float] = None) -> np.ndarray:
        """ log posteriors [len(audio) // hop, labels] of a song (16 kHz mono float in -1 .. 1), computed in padded
            chunks; round_float16 rounds them to float16 (and back), as the caches of the development pipeline;
            progress(done, total) is called after every chunk and may raise an exception to abort """
        hop = self.hop
        n_frames = len(audio) // hop
        # initialise to blank-only log posteriors so any unfilled tail frame is treated as blank (not p=1 for all tokens)
        out = np.full((n_frames, len(self.labels)), -20.0, dtype=np.float32)
        out[:, self.blank] = 0.0
        chunk, pad = int((CHUNK_S if chunk_s is None else chunk_s) * SR), int(PAD_S * SR)
        for start in range(0, len(audio), chunk):
            a = max(0, start - pad)
            b = min(len(audio), start + chunk + pad)
            em = self._forward(np.ascontiguousarray(audio[a:b], dtype=np.float32))
            if abs(em.shape[0] - (b - a) // hop) > 2:
                raise RuntimeError("CTC model: {0} frames for {1} samples, hop {2} expects {3}".format(
                    em.shape[0], b - a, hop, (b - a) // hop))
            if self.columns is not None:
                em = em[:, self.columns]
            f0 = (start - a) // hop
            n = min(chunk // hop, n_frames - start // hop, em.shape[0] - f0)
            if n > 0:
                out[start // hop: start // hop + n] = em[f0: f0 + n]
            if progress is not None:
                progress(min(start + chunk, len(audio)), len(audio))
        if round_float16:
            out = out.astype(np.float16).astype(np.float32)
        return out


def ctc_viterbi(emission: np.ndarray, targets: List[int], entry_mask: Optional[np.ndarray] = None,
                entry_bonus: Optional[np.ndarray] = None, blank: int = 0,
                jumps: Sequence[Tuple[int, int, float]] = ()) -> List[Tuple[int, int]]:
    """ CTC forced alignment (Viterbi over blank, t1, blank, t2, ..., blank; the topology of
        torchaudio.functional.forced_align): [start, end) frames of every target; entry_mask [n_targets] marks the
        targets whose first frame gets entry_bonus[frame] added (the first character of a syllable and the cuenet
        onset probability); blank: the emission column of the CTC blank; jumps: (from target, to target, cost), the
        path may leave out the targets between the two, they get (-1, -1) (every target is reached by one jump at most) """
    T, S = emission.shape[0], len(targets)
    n = 2 * S + 1
    ext = np.full(n, blank, dtype=np.int64)
    ext[1::2] = targets
    skip = np.zeros(n, dtype=bool)                      # s - 2 -> s allowed: a token different from the one before
    skip[3::2] = np.asarray(targets[1:]) != np.asarray(targets[:-1])
    bonus_state = np.zeros(n, dtype=bool)
    if entry_mask is not None and entry_bonus is not None:
        bonus_state[1::2] = entry_mask
    jump_from = np.array([2 * a + 1 for a, _, _ in jumps], dtype=np.int64)
    jump_to = np.array([2 * b + 1 for _, b, _ in jumps], dtype=np.int64)
    jump_cost = np.array([c for _, _, c in jumps], dtype=np.float64)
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
        source = np.where(one >= two, 1, 2)
        if len(jump_to):
            jumped = score[jump_from] - jump_cost
            better = jumped > enter[jump_to]
            enter[jump_to[better]] = jumped[better]
            source[jump_to[better]] = 3
        back[t] = np.where(score >= enter, 0, source)
        score = np.maximum(score, enter) + em[t, ext]
    s = n - 1 if n == 1 or score[n - 1] >= score[n - 2] else n - 2
    if score[s] <= neg / 2:
        raise LyricsError("the audio is too short for these lyrics ({0} frames, {1} letters)".format(T, S))
    origin = dict(zip(jump_to.tolist(), jump_from.tolist()))
    states = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        step = int(back[t, s])
        s = origin[s] if step == 3 else s - step
    spans = [(-1, -1)] * S
    for t, st in enumerate(states):
        if st % 2 == 1:
            j = st // 2
            spans[j] = (t if spans[j][0] < 0 else spans[j][0], t + 1)
    return spans


def _max_filter(x: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
        return x
    pad = np.pad(x, d, mode="edge")
    return np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * d + 1), axis=1)


def log_cue(p: np.ndarray, floor: float, dilate_s: float, n_frames: int, hop: int) -> np.ndarray:
    """ a cuenet probability (10 ms frames) for the n_frames frames of the emission: maximum within +-dilate_s, at
        least floor, as logarithm """
    x = _max_filter(p.astype(np.float64), int(round(dilate_s / CUENET_FRAME_S)))
    idx = np.minimum((np.arange(n_frames) * (hop / SR / CUENET_FRAME_S)).astype(int), len(x) - 1)
    return np.log(np.maximum(x[idx], floor))


def letter_columns(model: CtcModel, n_columns: int, star: Optional[int] = None) -> np.ndarray:
    """ mask of the emission columns that are letters (not blank, word separator or wildcard) """
    letters = np.ones(n_columns, bool)
    for k in (model.blank, model.sep, star):
        if k is not None:
            letters[k] = False
    return letters


class Graph(NamedTuple):
    """ what the path search gets (build_graph) """
    emission: np.ndarray        # [frames, columns] with the activity term, more columns: wildcard, given starts
    targets: List[int]          # the column of every letter, word separator and wildcard in the order of the lyrics
    owner: List[int]            # the syllable of every target, -1 for word separators and wildcards
    stars: List[int]            # the targets that are wildcards: before, between and after the lines
    lines: List[int]            # the numbers of the lines in their order
    first: np.ndarray           # [targets] True for the first letter of a syllable: its first frame gets the ...
    bonus: np.ndarray           # ... [frames] onset term
    given: Sequence[Tuple[int, float]] = ()     # (target, start in s) of the words whose start is in the lyrics


def build_graph(emission: np.ndarray, sylls: Sequence[dict], model: CtcModel, act: np.ndarray, onset: np.ndarray,
                act_weight: float = ACT_WEIGHT, act_floor: float = ACT_FLOOR, act_dilate_s: float = ACT_DILATE_S,
                onset_weight: float = ONSET_WEIGHT, onset_floor: float = ONSET_FLOOR,
                onset_dilate_s: float = ONSET_DILATE_S, wildcard: Optional[float] = None) -> Graph:
    """ the letters of the lyrics as targets of the path search and the emission with the terms from cuenet; the
        arguments are those of align """
    index = model.index
    sep, star = model.sep, model.star
    if wildcard is not None:
        star = emission.shape[1]
        emission = np.concatenate([emission, np.maximum(emission[:, [model.blank]], -wildcard)], axis=1)
    if act_weight > 0:
        pen = act_weight * log_cue(act, act_floor, act_dilate_s, len(emission), model.hop)
        emission = emission.copy()
        emission[:, letter_columns(model, emission.shape[1], star)] += pen[:, None].astype(emission.dtype)
    targets, owner = [], []
    stars, lines = [], []                               # position of every wildcard, number of every line
    given, start = [], None                             # see Graph
    prev_line = None
    for si, s in enumerate(sylls):
        if s["line"] != prev_line:
            if star is not None:
                stars.append(len(targets))
                targets.append(star)
                owner.append(-1)
            prev_line = s["line"]
            lines.append(prev_line)
        elif s["word_start"] and sep is not None and targets and owner[-1] != -1:
            targets.append(sep)
            owner.append(-1)
        start = s.get("start", start)
        for c in model.normalise(s["text"]):
            if c in index:
                if start is not None:
                    given.append((len(targets), start))
                    start = None
                targets.append(index[c])
                owner.append(si)
    if star is not None:
        stars.append(len(targets))
        targets.append(star)
        owner.append(-1)
    # the first letter of a word whose start is given has a column of its own that is only open near this time
    columns = [emission]
    for j, start in given:
        away = np.abs(np.arange(len(emission)) * model.hop / SR - start) > GIVEN_START_S
        columns.append(emission[:, targets[j], None] - np.where(away, NOT_HERE_COST, 0.0)[:, None])
        targets[j] = emission.shape[1] + len(columns) - 2
    if given:
        emission = np.concatenate(columns, axis=1, dtype=emission.dtype)
    bonus = onset_weight * log_cue(onset, onset_floor, onset_dilate_s, len(emission), model.hop)
    first = np.zeros(len(targets), dtype=bool)
    seen = set()
    for j, si in enumerate(owner):
        if si >= 0 and si not in seen:
            first[j] = True
            seen.add(si)
    return Graph(emission, targets, owner, stars, lines, first, bonus, given)


def align(emission: np.ndarray, sylls: List[dict], model: CtcModel, act: np.ndarray, onset: np.ndarray,
          act_weight: float = ACT_WEIGHT, act_floor: float = ACT_FLOOR, act_dilate_s: float = ACT_DILATE_S,
          onset_weight: float = ONSET_WEIGHT, onset_floor: float = ONSET_FLOOR, onset_dilate_s: float = ONSET_DILATE_S,
          wildcard: Optional[float] = None, skip_cost: Optional[float] = None) -> List[Optional[Tuple[float, float]]]:
    """ (start, end) in seconds of every syllable. act: the cuenet activity (10 ms frames), which adds
        act_weight * log(max(activity, act_floor)) to the letter tokens (not to blank and word separator), after a
        maximum filter of +-act_dilate_s, so letters avoid passages where cuenet hears no singing; onset: the cuenet
        onset probability: the first character of every syllable gets onset_weight * log(max(onset, onset_floor))
        at its first frame (maximum filter +-onset_dilate_s), so syllables start where cuenet hears a note start.
        Syllables without known characters (punctuation) are put directly after the previous one.
        wildcard: a token before, between and after the lines whose frames cost at most this much (WILDCARD_COST), None
        for none; skip_cost (only with the wildcard): a line may be left out at this cost per letter (SKIP_COST), its
        syllables get None instead of a time. A syllable with a "start" (lyrics.syllables) starts at most GIVEN_START_S
        from it, and its line is not left out """
    graph = build_graph(emission, sylls, model, act, onset, act_weight, act_floor, act_dilate_s, onset_weight,
                        onset_floor, onset_dilate_s, wildcard)
    owner, stars, lines = graph.owner, graph.stars, graph.lines
    jumps = []
    if skip_cost is not None:
        for a, b in zip(stars[:-1], stars[1:]):
            if not any(a < j < b for j, _ in graph.given):
                jumps.append((a, b, skip_cost * sum(si >= 0 for si in owner[a + 1:b])))
    frames = ctc_viterbi(graph.emission, graph.targets, graph.first, graph.bonus, blank=model.blank, jumps=jumps)
    for j, start in graph.given:
        if abs(frames[j][0] * model.hop / SR - start) > GIVEN_START_S + 0.1:
            raise LyricsError("the text at @{0}:{1:04.1f} does not fit there: check the times in the lyrics".format(
                int(start) // 60, start % 60))
    left_out = {line for line, a, b in zip(lines, stars[:-1], stars[1:])
                if any(si >= 0 for si in owner[a + 1:b]) and all(f0 < 0 for f0, _ in frames[a + 1:b])}
    times: List[Optional[Tuple[float, float]]] = [None] * len(sylls)
    for (f0, f1), si in zip(frames, owner):
        if si < 0 or f0 < 0:
            continue
        t0, t1 = f0 * model.hop / SR, f1 * model.hop / SR
        if times[si] is None:
            times[si] = (t0, t1)
        else:
            times[si] = (times[si][0], t1)
    last = 0.0
    for i, t in enumerate(times):
        if sylls[i]["line"] in left_out:
            continue
        if t is None:
            times[i] = (last, last)
        last = times[i][1]
    return times


def close_line_gaps(sylls: List[dict], times: List[Tuple[float, float]], max_gap_s: float = 1.0,
                    max_move: int = 1) -> List[Tuple[float, float]]:
    """ inside a line, the CTC times of two neighbouring syllables must not leave a gap of more than max_gap_s (the
        files have such gaps in 0.05 % of the in-line gaps); otherwise the smaller side of the line (usually one
        syllable that CTC pulled across a pause) moves next to the other side, with syllables of at most 0.25 s and
        50 ms gaps; only a side of at most max_move syllables moves (lyrics from the web often hold two sung phrases
        in one line, with a real pause between two long sides). A syllable with a given start never moves, and a pause
        in front of it is real """
    times = list(times)
    lines: Dict[int, List[int]] = {}
    for i, s in enumerate(sylls):
        lines.setdefault(s["line"], []).append(i)

    def move_before(head: List[int], start: float) -> None:
        t = start - 0.05
        for i in reversed(head):
            d = min(max(times[i][1] - times[i][0], 0.08), 0.25)
            times[i] = (t - d, t)
            t -= d + 0.05

    for idx in lines.values():
        given = {i for i in idx if "start" in sylls[i]}
        if given:                       # syllables without letters at the begin have no place of their own (align)
            n = next((k for k, i in enumerate(idx) if times[i][1] > times[i][0]), 0)
            if times[idx[n]][0] - times[idx[0]][0] > 0.13 * n:
                move_before(idx[:n], times[idx[n]][0])
        for _ in range(5):
            big = []
            for k in range(len(idx) - 1):
                gap, side = times[idx[k + 1]][0] - times[idx[k]][1], min(idx[:k + 1], idx[k + 1:], key=len)
                if gap > max_gap_s and (max_move <= 0 or len(side) <= max_move) and not given & {idx[k + 1], *side}:
                    big.append((gap, k))
            if not big:
                break
            _, k = max(big)
            head, tail = idx[:k + 1], idx[k + 1:]
            if len(head) <= len(tail):                  # move the head right before the tail
                move_before(head, times[tail[0]][0])
            else:                                       # move the tail right after the head
                t = times[head[-1]][1] + 0.05
                for i in tail:
                    d = min(max(times[i][1] - times[i][0], 0.08), 0.25)
                    times[i] = (t, t + d)
                    t += d + 0.05
    return times
