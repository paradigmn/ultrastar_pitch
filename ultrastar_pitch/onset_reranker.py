#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          onset_reranker.py
@brief         start of every syllable: joint choice among the cuenet onset peaks near its CTC start
@author        paradigm

The CTC alignment places a syllable roughly; its start is then chosen among the candidates "keep the CTC start" and
the cuenet onset peaks (probability >= 0.2, 50 ms apart) within +-0.5 s, jointly for all syllables by a Viterbi pass
(the starts keep their order, at least 30 ms apart, a peak serves one syllable). A candidate is scored either by the
heuristic log p - 0.5 ((t - ctc) / 0.25 s)^2 (joint_starts) or by the learned reranker: a small MLP (30 features ->
64 -> 64 -> 1, binaries/onset_reranker_2026_12_13.npz, trained on out-of-fold features of the training songs,
dev/results plan A6) whose log sigmoid is the score. On 288 independent songs the learned scores put 0.78 points
more words within 50 ms of the annotation. Ported from dev/timing_baseline_ctc.py (joint_starts) and the A6 scripts.
"""

import os
import sys
from typing import List, Optional, Tuple

import numpy as np

FRAME = 0.01
ONSET_MIN_P = 0.2
RERANKER_NAME = "onset_reranker_2026_12_13.npz"
FEATURES = ["is_keep", "dt", "abs_dt", "dt_rel_dur", "logp", "logp_rel_best", "rank", "heuristic",
            "act_t", "act_before", "act_after", "offset_near", "voiced_t", "voiced_before", "voiced_after",
            "voicing_onset_dist", "has_voicing_onset", "d_prev_ctc", "d_next_ctc", "closer_prev", "closer_next",
            "ctc_dur", "gap_prev", "gap_next", "word_start", "line_start", "line_end", "n_peaks",
            "logp_at_ctc", "act_at_ctc"]


def reranker_path() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, RERANKER_NAME)   # pylint: disable=protected-access
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "binaries", RERANKER_NAME)


class Reranker:
    """ the learned candidate score (numpy MLP) """

    def __init__(self, path: Optional[str] = None):
        z = np.load(path or reranker_path())
        if [str(f) for f in z["features"]] != FEATURES:
            raise ValueError("the feature list of {0} differs from this version".format(path or reranker_path()))
        self.params = {k: z[k] for k in z.files if k != "features"}

    def scores(self, X: np.ndarray) -> np.ndarray:
        """ log sigmoid of the network output for every candidate row of X """
        P = self.params
        h = np.maximum(((X.astype(np.float32) - P["mu"]) / P["sd"]) @ P["w0"].T + P["b0"], 0)
        h = np.maximum(h @ P["w1"].T + P["b1"], 0)
        z = (h @ P["w2"].T + P["b2"])[:, 0]
        return (-np.logaddexp(0.0, -z)).astype(np.float64)


def peaks_of(probs: np.ndarray, min_p: float):
    """ the onset peaks (>= min_p, 50 ms non-maximum suppression): times (s) and log probabilities """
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
    return pt, pp


def candidates(c: np.ndarray, pt: np.ndarray, window_s: float):
    """ per syllable the candidates: (t, peak index or -1 for the CTC start) """
    out = []
    for t0 in c:
        lo, hi = np.searchsorted(pt, t0 - window_s), np.searchsorted(pt, t0 + window_s, side="right")
        out.append([(float(t0), -1)] + [(float(pt[j]), j) for j in range(lo, hi)])
    return out


def viterbi(cands, scores) -> List[float]:
    """ the joint choice: starts in order, at least 30 ms apart, every peak used once """
    best = [np.asarray(scores[0], dtype=np.float64).copy()]
    back = [np.full(len(scores[0]), -1)]
    for i in range(1, len(cands)):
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
        if not np.isfinite(cur).any():                  # no consistent choice: keep the CTC start
            cur[0], arg[0] = float(np.max(best[-1])) + scores[i][0], int(np.argmax(best[-1]))
        best.append(cur)
        back.append(arg)
    k = int(np.argmax(best[-1]))
    out = [0.0] * len(cands)
    for i in range(len(cands) - 1, -1, -1):
        out[i] = cands[i][k][0]
        k = int(back[i][k]) if i > 0 else k
    return out


def features(c, e, cands, pt, pp, probs, midi, sylls, sigma_s, min_p) -> np.ndarray:
    """ one row per candidate (FEATURES), the candidates of all syllables in order """
    act, on = probs[0], probs[1]
    off = probs[2] if len(probs) > 2 else np.zeros_like(on)
    T = len(on)
    n10 = int(round(0.1 / FRAME))
    voiced = (np.asarray(midi) > 0).astype(np.float64)
    V = len(voiced)
    cs_act = np.concatenate([[0.0], np.cumsum(act)])
    cs_v = np.concatenate([[0.0], np.cumsum(voiced)])
    v_on = np.flatnonzero((voiced[1:] > 0) & (voiced[:-1] == 0)) + 1 if V > 1 else np.zeros(0, dtype=int)
    v_on_t = v_on * FRAME
    keep = float(np.log(min_p / 2.0))
    n = len(c)
    rows = []

    def mean(cs, lo, hi, size):
        lo, hi = max(0, lo), min(size, hi)
        return (cs[hi] - cs[lo]) / (hi - lo) if hi > lo else 0.0

    for i, cc in enumerate(cands):
        dur = float(np.clip(e[i] - c[i], 0.0, 5.0))
        gp = float(np.clip(c[i] - c[i - 1], 0.0, 5.0)) if i > 0 else 5.0
        gn = float(np.clip(c[i + 1] - c[i], 0.0, 5.0)) if i + 1 < n else 5.0
        ws = float(bool(sylls[i]["word_start"]))
        ls = float(i == 0 or sylls[i]["line"] != sylls[i - 1]["line"])
        le = float(i + 1 == n or sylls[i]["line"] != sylls[i + 1]["line"])
        fc = int(np.clip(round(c[i] / FRAME), 0, T - 1))
        lp_c = float(np.log(max(on[fc], 1e-6)))
        n_pk = len(cc) - 1
        lps = []
        for t, j in cc:
            f = int(np.clip(round(t / FRAME), 0, T - 1))
            lps.append(float(pp[j]) if j >= 0 else float(np.log(max(on[f], 1e-6))))
        best_pk = max(lps[1:]) if n_pk else keep
        order = np.argsort(-np.array(lps), kind="stable")
        rank = np.empty(len(lps))
        rank[order] = np.arange(len(lps))
        for k, (t, j) in enumerate(cc):
            dt = t - c[i]
            f = int(np.clip(round(t / FRAME), 0, T - 1))
            heur = keep if j < 0 else float(pp[j] - 0.5 * (dt / sigma_s) ** 2)
            fv = min(f, V - 1) if V else 0
            if len(v_on_t):
                q = int(np.argmin(np.abs(v_on_t - t)))
                vd = float(v_on_t[q] - t)
                has_v = float(abs(vd) <= 0.3)
                vd = float(np.clip(vd, -0.3, 0.3))
            else:
                vd, has_v = 0.3, 0.0
            dp = float(np.clip(t - c[i - 1], -5.0, 5.0)) if i > 0 else 5.0
            dn = float(np.clip(c[i + 1] - t, -5.0, 5.0)) if i + 1 < n else 5.0
            rows.append([
                float(j < 0), dt, abs(dt), float(np.clip(dt / max(dur, 0.05), -10.0, 10.0)), lps[k], lps[k] - best_pk,
                float(rank[k]), heur, float(act[f]), mean(cs_act, f - n10, f, T), mean(cs_act, f, f + n10, T),
                float(off[max(0, f - 2):f + 3].max()), float(voiced[fv]) if V else 0.0,
                mean(cs_v, fv - n10, fv, V) if V else 0.0, mean(cs_v, fv, fv + n10, V) if V else 0.0, vd, has_v,
                dp, dn, float(i > 0 and abs(t - c[i - 1]) < abs(dt)), float(i + 1 < n and abs(t - c[i + 1]) < abs(dt)),
                dur, gp, gn, ws, ls, le, float(n_pk), lp_c, float(act[fc])])
    return np.array(rows, dtype=np.float32).reshape(-1, len(FEATURES))


def joint_starts(times: List[Tuple[float, float]], probs: np.ndarray, sigma_s: float = 0.25, window_s: float = 0.5,
                 min_p: float = ONSET_MIN_P, midi: Optional[np.ndarray] = None, sylls: Optional[List[dict]] = None,
                 reranker: Optional[Reranker] = None) -> List[float]:
    """ start of every syllable: the joint choice among its candidates (module docstring); scored by the reranker
        if given (it needs midi, the RMVPE track, and the syllables), else by the heuristic """
    c = np.array([t0 for t0, _ in times], dtype=np.float64)
    pt, pp = peaks_of(probs, min_p)
    cands = candidates(c, pt, window_s)
    if reranker is not None:
        e = np.array([t1 for _, t1 in times], dtype=np.float64)
        X = features(c, e, cands, pt, pp, probs, midi, sylls, sigma_s, min_p)
        s_all, scores, k = reranker.scores(X), [], 0
        for cc in cands:
            scores.append(s_all[k:k + len(cc)])
            k += len(cc)
        return viterbi(cands, scores)
    keep = float(np.log(min_p / 2.0))
    scores = [np.array([keep] + [float(pp[j] - 0.5 * ((t - t0) / sigma_s) ** 2) for t, j in cc[1:]])
              for t0, cc in zip(c, cands)]
    return viterbi(cands, scores)
