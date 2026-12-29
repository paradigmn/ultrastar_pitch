#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          onset_reranker.py
@brief         start of every syllable: joint choice among the cuenet onset peaks near its CTC start
@author        paradigm

The CTC alignment places a syllable roughly; its start is then chosen among the candidates "keep the CTC start" and
the cuenet onset peaks (probability >= 0.2, 50 ms apart) within +-0.5 s, jointly for all syllables by a Viterbi pass
(the starts keep their order, at least 30 ms apart, a peak serves one syllable). A candidate is scored either by the
heuristic log p - 0.5 ((t - ctc) / 0.25 s)^2 (joint_starts) or by the learned reranker:
  - Reranker V2 (default, binaries/onset_reranker_v2_2026_12_29.onnx): 2-seed 1D-CNN + MLP ensemble over a
    +-150 ms (31 x 9) local CueNet + RMVPE + grouped-CTC patch, 6 phonetic onset classes and the 30 V1 scalars;
  - legacy V1 (.npz): numpy MLP over the 30 scalar features.
"""

import os
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np

FRAME = 0.01
ONSET_MIN_P = 0.2
RERANKER_NAME = "onset_reranker_v2_2026_12_29.onnx"
PATCH_HALF = 15                 # +-150 ms => 31 frames at 10 ms
_VOWELS = set("aeiouyäöüáàâéèêëíìîïóòôúùû")
_PLOSIVES = set("pbtdkgcq")
_FRICATIVES = set("fvszxhjß")
_NASALS = set("mn")
_LIQUIDS = set("lrw")
FEATURES = ["is_keep", "dt", "abs_dt", "dt_rel_dur", "logp", "logp_rel_best", "rank", "heuristic",
            "act_t", "act_before", "act_after", "offset_near", "voiced_t", "voiced_before", "voiced_after",
            "voicing_onset_dist", "has_voicing_onset", "d_prev_ctc", "d_next_ctc", "closer_prev", "closer_next",
            "ctc_dur", "gap_prev", "gap_next", "word_start", "line_start", "line_end", "n_peaks",
            "logp_at_ctc", "act_at_ctc"]


def reranker_path() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, RERANKER_NAME)   # pylint: disable=protected-access
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "binaries", RERANKER_NAME)


def phonetic_class(text: str) -> np.ndarray:
    """ 6-dim one-hot phonetic class of a syllable's leading letter """
    out = np.zeros(6, dtype=np.float32)
    ch = ""
    for c in str(text).strip().lower():
        if c.isalpha():
            ch = c
            break
    if not ch:
        out[5] = 1.0
    elif ch in _VOWELS:
        out[0] = 1.0
    elif ch in _PLOSIVES:
        out[1] = 1.0
    elif ch in _FRICATIVES:
        out[2] = 1.0
    elif ch in _NASALS:
        out[3] = 1.0
    elif ch in _LIQUIDS:
        out[4] = 1.0
    else:
        out[5] = 1.0
    return out


def grouped_ctc_10ms(emission: Optional[np.ndarray], labels: Optional[Sequence[str]],
                     n_frames_10ms: int) -> np.ndarray:
    """ map [T2, V] 20 ms CTC log posteriors -> [4, T10] grouped [blank, sep, vowel, consonant] scaled to [-1, 0] """
    out = np.tile(np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32), (n_frames_10ms, 1))
    if emission is None or labels is None or len(emission) == 0:
        return out.T
    groups = np.zeros(len(labels), dtype=int)
    for i, c in enumerate(labels):
        groups[i] = 0 if c in ("-", "*") else 1 if c == "|" else 2 if c.lower() in _VOWELS else 3
    em = np.asarray(emission, dtype=np.float32)
    p = np.exp(em)
    zero_f = np.all(em == 0, axis=1)
    if zero_f.any():
        p[zero_f] = 0.0
        p[zero_f, 0] = 1.0
    g4 = np.stack(
        [p[:, groups == g].sum(axis=1) if (groups == g).any() else np.zeros(len(p), np.float32) for g in range(4)],
        axis=1,
    )
    lp = np.clip(np.log(np.maximum(g4, 1e-12)), -12.0, 0.0) / 12.0
    idx = np.maximum(0, (np.arange(n_frames_10ms) - 1) // 2)        # 20f + 12.5 ms alignment
    ok = idx < len(lp)
    out[ok] = lp[idx[ok]]
    return out.T


def build_9ch_track(probs: np.ndarray, midi: Optional[np.ndarray], emission: Optional[np.ndarray] = None,
                    labels: Optional[Sequence[str]] = None) -> np.ndarray:
    """ combine CueNet [3, T], RMVPE [2, T], grouped CTC [4, T] -> [9, T] float32 track """
    T = probs.shape[1]
    cu3 = np.zeros((3, T), dtype=np.float32)
    cu3[:min(3, len(probs))] = probs[:min(3, len(probs))].astype(np.float32)
    rm_v = np.zeros(T, dtype=np.float32)
    rm_dm = np.zeros(T, dtype=np.float32)
    if midi is not None and len(midi) > 0:
        L = min(T, len(midi))
        m = np.asarray(midi[:L], dtype=np.float32)
        rm_v[:L] = (m > 0).astype(np.float32)
        if L > 1:
            both = (m[1:] > 0) & (m[:-1] > 0)
            rm_dm[1:L] = np.where(both, np.clip((m[1:] - m[:-1]) / 6.0, -1.0, 1.0), 0.0)
    ctc4 = grouped_ctc_10ms(emission, labels, T)
    return np.concatenate([cu3, rm_v[None], rm_dm[None], ctc4], axis=0)


def extract_patches(track: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """ extract [M, 9, 31] float32 local temporal patches around candidate times_s (seconds) """
    T = track.shape[1]
    if len(times_s) == 0:
        return np.zeros((0, 9, 2 * PATCH_HALF + 1), dtype=np.float32)
    padded = np.pad(track, [(0, 0), (PATCH_HALF, PATCH_HALF)], mode="edge")
    centers = np.clip(np.rint(times_s * 100.0).astype(int), 0, max(0, T - 1)) + PATCH_HALF
    offs = np.arange(-PATCH_HALF, PATCH_HALF + 1)
    idx = centers[:, None] + offs[None, :]
    return padded[:, idx].transpose(1, 0, 2).astype(np.float32)


class Reranker:
    """ the learned candidate score (V2 ONNX 1D-CNN+MLP ensemble, or legacy V1 numpy MLP .npz) """

    def __init__(self, path: Optional[str] = None):
        model_path = path or reranker_path()
        self.model_path = model_path
        if str(model_path).lower().endswith(".onnx"):
            import onnxruntime as rt
            options = rt.SessionOptions()
            options.intra_op_num_threads = 1
            options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = rt.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
            self.is_v2 = True
            self.params = {}
        else:
            z = np.load(model_path)
            if [str(f) for f in z["features"]] != FEATURES:
                raise ValueError("the feature list of {0} differs from this version".format(model_path))
            self.params = {k: z[k] for k in z.files if k != "features"}
            self.sess = None
            self.is_v2 = False

    def scores(self, X: np.ndarray) -> np.ndarray:
        """ log sigmoid of the legacy V1 network output for every candidate row of X [M, 30] """
        if self.is_v2:
            raise ValueError("V2 ONNX reranker requires patches and 36-dim scalars via scores_v2()")
        P = self.params
        h = np.maximum(((X.astype(np.float32) - P["mu"]) / P["sd"]) @ P["w0"].T + P["b0"], 0)
        h = np.maximum(h @ P["w1"].T + P["b1"], 0)
        z = (h @ P["w2"].T + P["b2"])[:, 0]
        return (-np.logaddexp(0.0, -z)).astype(np.float64)

    def scores_v2(self, patches: np.ndarray, scalars: np.ndarray) -> np.ndarray:
        """ mean log sigmoid of the V2 2-seed 1D-CNN+MLP ensemble for patches [M, 9, 31] and scalars [M, 36] """
        if len(scalars) == 0:
            return np.zeros(0, dtype=np.float64)
        out = self.sess.run(None, {
            "patch": np.asarray(patches, dtype=np.float32),
            "scalar": np.asarray(scalars, dtype=np.float32),
        })[0]
        return out.astype(np.float64)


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
    """ the joint choice: starts strictly in order, at least 30 ms apart (10 ms fallback for tight CTC
        syllables), every peak used at most once even across 'keep CTC' (-1) gaps """
    n = len(cands)
    if n == 0:
        return []
    best = [np.asarray(scores[0], dtype=np.float64).copy()]
    back = [np.full(len(scores[0]), -1, dtype=int)]
    max_pk = [np.array([j for _, j in cands[0]], dtype=int)]
    for i in range(1, n):
        cur = np.full(len(cands[i]), -np.inf)
        arg = np.full(len(cands[i]), -1, dtype=int)
        mpk = np.full(len(cands[i]), -1, dtype=int)
        for a, (ta, ja) in enumerate(cands[i]):
            for b, (tb, jb) in enumerate(cands[i - 1]):
                if best[-1][b] == -np.inf:
                    continue
                prev_mp = max_pk[-1][b]
                if ja >= 0 and prev_mp >= 0 and ja <= prev_mp:
                    continue
                if ta < tb + 0.03:
                    continue
                v = best[-1][b] + scores[i][a]
                if v > cur[a]:
                    cur[a], arg[a], mpk[a] = v, b, max(prev_mp, ja)
        if not np.isfinite(cur).any():
            for a, (ta, ja) in enumerate(cands[i]):
                for b, (tb, jb) in enumerate(cands[i - 1]):
                    if best[-1][b] == -np.inf:
                        continue
                    prev_mp = max_pk[-1][b]
                    if ja >= 0 and prev_mp >= 0 and ja <= prev_mp:
                        continue
                    if ta < tb + 0.01:
                        continue
                    v = best[-1][b] + scores[i][a]
                    if v > cur[a]:
                        cur[a], arg[a], mpk[a] = v, b, max(prev_mp, ja)
        if not np.isfinite(cur).any():
            b0 = int(np.argmax(best[-1]))
            cur = best[-1][b0] + np.asarray(scores[i], dtype=np.float64)
            arg[:] = b0
            mpk[:] = np.maximum(max_pk[-1][b0], np.array([j for _, j in cands[i]], dtype=int))
        best.append(cur)
        back.append(arg)
        max_pk.append(mpk)
    k = int(np.argmax(best[-1]))
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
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
                 reranker: Optional[Reranker] = None, emission: Optional[np.ndarray] = None,
                 ctc_labels: Optional[Sequence[str]] = None) -> List[float]:
    """ start of every syllable: the joint choice among its candidates (module docstring); scored by the reranker
        if given (it needs midi, the RMVPE track, and the syllables; V2 also uses CTC emission and labels),
        else by the heuristic """
    c = np.array([t0 for t0, _ in times], dtype=np.float64)
    pt, pp = peaks_of(probs, min_p)
    cands = candidates(c, pt, window_s)
    if reranker is not None:
        e = np.array([t1 for _, t1 in times], dtype=np.float64)
        X1 = features(c, e, cands, pt, pp, probs, midi, sylls, sigma_s, min_p)
        if getattr(reranker, "is_v2", False):
            ph = (
                np.stack([phonetic_class(s["text"]) for s in sylls], axis=0)
                if sylls else np.zeros((0, 6), dtype=np.float32)
            )
            i_all = np.array([i for i, cc in enumerate(cands) for _ in cc], dtype=np.int32)
            t_all = np.array([t for cc in cands for t, _ in cc], dtype=np.float64)
            X = np.concatenate([X1.astype(np.float32), ph[i_all]], axis=1)
            track = build_9ch_track(probs, midi, emission, ctc_labels)
            P = extract_patches(track, t_all)
            s_all = reranker.scores_v2(P, X)
        else:
            s_all = reranker.scores(X1)
        scores, k = [], 0
        for cc in cands:
            scores.append(s_all[k:k + len(cc)])
            k += len(cc)
        return viterbi(cands, scores)
    keep = float(np.log(min_p / 2.0))
    scores = [np.array([keep] + [float(pp[j] - 0.5 * ((t - t0) / sigma_s) ** 2) for t, j in cc[1:]])
              for t0, cc in zip(c, cands)]
    return viterbi(cands, scores)
