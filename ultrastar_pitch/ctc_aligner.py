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
"""

import json
import logging
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SR = 16000
CHUNK_S = 30.0                  # emission in chunks of 30 s (attention is quadratic in time) ...
PAD_S = 2.0                     # ... with 2 s of context on both sides
CUENET_FRAME_S = 0.01           # cuenet frames
# inputs shorter than this run on the CPU when the model runs on CUDA: with 128 frames or fewer (under 41,360 samples;
# the kernel of the positional convolution of wav2vec2 is 128 frames wide) one call takes about 14.4 GiB of GPU memory,
# with 129 frames or more 10 MiB (measured 2026-12-17, onnxruntime 1.31.1, 16 GiB GPU; the last chunk of a song can be
# that short); on the CPU these inputs take a fraction of a second
MIN_GPU_SAMPLES = 48000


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
        self._providers = list(providers or ["CPUExecutionProvider"])
        self._num_threads = num_threads
        self._session = None
        self._cpu_session = None
        self._input = None

    def _load(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if self._num_threads > 0:
            options.intra_op_num_threads = self._num_threads
        self._session = ort.InferenceSession(self.model_path, options, providers=self._providers)
        self._input = self._session.get_inputs()[0].name
        logger.info("CTC model %s on %s", self.model_path, self._session.get_providers())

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
        """ the session for an input of n_samples: short inputs on the CPU if the model runs on CUDA """
        if self._session is None:
            self._load()
        if n_samples >= MIN_GPU_SAMPLES or "CUDAExecutionProvider" not in self._session.get_providers():
            return self._session
        if self._cpu_session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.log_severity_level = 3
            if self._num_threads > 0:
                options.intra_op_num_threads = self._num_threads
            self._cpu_session = ort.InferenceSession(self.model_path, options, providers=["CPUExecutionProvider"])
            logger.info("CTC model: short inputs on the CPU")
        return self._cpu_session

    def _forward(self, x: np.ndarray) -> np.ndarray:
        session = self._session_for(len(x))
        if self.normalize:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        x = x.reshape((1,) * (self.input_rank - 1) + (-1,)).astype(np.float32)
        logits = session.run(None, {self._input: x})[0]
        return log_softmax(logits[0].astype(np.float32))

    def emission(self, audio: np.ndarray, round_float16: bool = True) -> np.ndarray:
        """ log posteriors [len(audio) // hop, labels] of a song (16 kHz mono float in -1 .. 1), computed in padded
            chunks; round_float16 rounds them to float16 (and back), as the caches of the development pipeline """
        hop = self.hop
        n_frames = len(audio) // hop
        out = np.zeros((n_frames, len(self.labels)), dtype=np.float32)
        chunk, pad = int(CHUNK_S * SR), int(PAD_S * SR)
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
        if round_float16:
            out = out.astype(np.float16).astype(np.float32)
        return out


def ctc_viterbi(emission: np.ndarray, targets: List[int], entry_mask: Optional[np.ndarray] = None,
                entry_bonus: Optional[np.ndarray] = None, blank: int = 0) -> List[Tuple[int, int]]:
    """ CTC forced alignment (Viterbi over blank, t1, blank, t2, ..., blank; the topology of
        torchaudio.functional.forced_align): [start, end) frames of every target; entry_mask [n_targets] marks the
        targets whose first frame gets entry_bonus[frame] added (the first character of a syllable and the cuenet
        onset probability); blank: the emission column of the CTC blank """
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


def _max_filter(x: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
        return x
    pad = np.pad(x, d, mode="edge")
    return np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * d + 1), axis=1)


def align(emission: np.ndarray, sylls: List[dict], model: CtcModel, act: np.ndarray, onset: np.ndarray,
          act_weight: float = 2.0, act_floor: float = 0.05, act_dilate_s: float = 0.1, onset_weight: float = 4.0,
          onset_floor: float = 0.02, onset_dilate_s: float = 0.04) -> List[Tuple[float, float]]:
    """ (start, end) in seconds of every syllable. act: the cuenet activity (10 ms frames), which adds
        act_weight * log(max(activity, act_floor)) to the letter tokens (not to blank and word separator), after a
        maximum filter of +-act_dilate_s, so letters avoid passages where cuenet hears no singing; onset: the cuenet
        onset probability: the first character of every syllable gets onset_weight * log(max(onset, onset_floor))
        at its first frame (maximum filter +-onset_dilate_s), so syllables start where cuenet hears a note start.
        Syllables without known characters (punctuation) are put directly after the previous one """
    index = model.index
    step = model.hop / SR / CUENET_FRAME_S              # cuenet frames per CTC frame
    special = [model.blank, model.sep, model.star]
    if act_weight > 0:
        a = _max_filter(act.astype(np.float64), int(round(act_dilate_s / CUENET_FRAME_S)))
        idx = np.minimum((np.arange(emission.shape[0]) * step).astype(int), len(a) - 1)
        pen = act_weight * np.log(np.maximum(a[idx], act_floor))
        letters = np.ones(emission.shape[1], bool)
        for k in special:
            if k is not None:
                letters[k] = False
        emission = emission.copy()
        emission[:, letters] += pen[:, None].astype(emission.dtype)
    targets, owner = [], []
    sep, star = model.sep, model.star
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
        for c in model.normalise(s["text"]):
            if c in index:
                targets.append(index[c])
                owner.append(si)
    if star is not None:
        targets.append(star)
        owner.append(-1)
    o = _max_filter(onset.astype(np.float64), int(round(onset_dilate_s / CUENET_FRAME_S)))
    idx = np.clip((np.arange(emission.shape[0]) * step).astype(int), 0, len(o) - 1)
    bonus = onset_weight * np.log(np.maximum(o[idx], onset_floor))
    first = np.zeros(len(targets), dtype=bool)
    seen = set()
    for j, si in enumerate(owner):
        if si >= 0 and si not in seen:
            first[j] = True
            seen.add(si)
    frames = ctc_viterbi(emission, targets, first, bonus, blank=model.blank)
    times: List[Optional[Tuple[float, float]]] = [None] * len(sylls)
    for (f0, f1), si in zip(frames, owner):
        if si < 0:
            continue
        t0, t1 = f0 * model.hop / SR, f1 * model.hop / SR
        if times[si] is None:
            times[si] = (t0, t1)
        else:
            times[si] = (times[si][0], t1)
    last = 0.0
    for i, t in enumerate(times):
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
        in one line, with a real pause between two long sides) """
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
