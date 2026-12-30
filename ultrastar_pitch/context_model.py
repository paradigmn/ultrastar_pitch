#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          context_model.py
@brief         note context network: corrects the pitch class scores of a song from its neighbouring notes
@author        paradigm

Small bidirectional GRUs over the notes of a song (four networks of hidden size 128 in
context_v2_ensemble_2026_12_29.onnx, stored in float16 with float32 compute, ~25-30 ms per song on CPU;
legacy V1 models with hidden size 96 remain supported automatically). Per note, V2 sees separate max-normalised
log scores of the frame model and RMVPE on mix and vocals (repeating mix inputs when vocals are absent),
normalised repetition-pooled scores, the circularly equivariant key log prior (72 circular features), and 22
scalar cues (pause bin, log duration, phrase start, has_vocals, mix/vocals voicing, entropy, frame stability,
octave-register mean and std, cross-source disagreements and repetition count). Each network adds a residual
correction to the base postprocessing scores (repetition pooling + soft key prior); the ensemble averages the
four log-softmax outputs.

Trained with dev/results/audit_2026-12-27/scripts/q2_context_v2.py on the outputs of the multiscale frame model
(pitchnet_2026_12_29, with tuning correction, RMVPE weights 0.18 mix / 0.20 vocals, and 168 badly misaligned
training songs realigned): two networks on the mix (seeds 0, 1) and two on mix and mix+vocals (seeds 0, 1),
with suspected four-vote label errors (notes >= 0.05 s) ignored in the loss. The V2 inputs must come from
pitchnet_2026_12_29; legacy V1 context ensembles expect pitchnet_2026_12_12.
"""

import logging
import os
import sys
from typing import Optional, Sequence

import numpy as np
import onnxruntime as rt

MODEL_NAME = "context_v2_ensemble_2026_12_29.onnx"
LOGGER = logging.getLogger(__name__)

# pause before a note: < 0.05 s, 0.05 - 0.15, 0.15 - 0.4, 0.4 - 1.0, >= 1.0 s or a phrase break (or a jump back)
GAP_EDGES = [0.0, 0.05, 0.15, 0.4, 1.0]
V2_W_MIX = 0.18
V2_W_VOC = 0.20
V2_V_MIX = 0.50
V2_K_PRIOR = 0.20


def gap_bins(beats: Sequence[float], lengths: Sequence[float], durations: Sequence[float], phrases: Sequence[int]):
    """ (bin of the pause before every note [n], phrase start [n]); the seconds per beat come from the note
        lengths (beats) and durations (seconds), no start times needed """
    beats, lengths, durations = (np.asarray(x, dtype=np.float64) for x in (beats, lengths, durations))
    ok = lengths > 0
    spb = float(np.median(durations[ok] / lengths[ok])) if ok.any() else 0.0
    gap = np.full(len(beats), np.inf)
    gap[1:] = (beats[1:] - beats[:-1] - lengths[:-1]) * spb
    b = np.searchsorted(GAP_EDGES[1:], gap, side="right")
    brk = np.zeros(len(beats), dtype=bool)
    brk[1:] = np.asarray(phrases)[1:] != np.asarray(phrases)[:-1]
    b[brk | (gap < -1e-6)] = len(GAP_EDGES) - 1        # phrase break, or a jump back (second voice)
    return np.minimum(b, len(GAP_EDGES) - 1), brk


def note_features(scores: np.ndarray, pooled: np.ndarray, key_logprior: np.ndarray, durations: Sequence[float],
                  beats: Sequence[float], lengths: Sequence[float], phrases: Sequence[int]):
    """ inputs of the network per note: circular part [n, 36] (scores - max, key log prior, pooled - max; they
        rotate together with the pitch classes) and the other part [n, 7] (pause bin one hot, log length in
        seconds, phrase start) """
    scores, pooled, key_logprior = (np.asarray(x, dtype=np.float64) for x in (scores, pooled, key_logprior))
    gap, brk = gap_bins(beats, lengths, durations, phrases)
    circ = np.concatenate([scores - scores.max(axis=1, keepdims=True), key_logprior,
                           pooled - pooled.max(axis=1, keepdims=True)], axis=1)
    other = np.concatenate([np.eye(len(GAP_EDGES))[gap], np.log(np.asarray(durations, dtype=np.float64) + 1e-3)[:, None],
                            brk[:, None]], axis=1)
    return circ.astype(np.float32), other.astype(np.float32)


def note_features_v2(pn_m, pn_v, rm_m, rm_v, vm, vv, em, ev, sm, sv, rmm, rsm, rmv, rsv,
                     durations: Sequence[float], beats: Sequence[float], lengths: Sequence[float],
                     phrases: Sequence[int], texts: Sequence[str], vocals_mode: bool,
                     rep_pool_fn, key_prior_fn):
    """ transposition-equivariant ContextNetV2 features: (circ [N, 72], other [N, 22], base [N, 12],
        combined E [N, 12], detected key int) """
    Em = V2_W_MIX * rm_m + (1.0 - V2_W_MIX) * pn_m
    if vocals_mode:
        Ev = V2_W_VOC * rm_v + (1.0 - V2_W_VOC) * pn_v
        E = (1.0 - V2_V_MIX) * Em + V2_V_MIX * Ev
        pm_u, pv_u, rm_u, rv_u = pn_m, pn_v, rm_m, rm_v
        has_v = 1.0
    else:
        E = Em
        pm_u, pv_u, rm_u, rv_u = pn_m, pn_m, rm_m, rm_m
        vv, ev, sv, rmv, rsv = vm, em, sm, rmm, rsm
        has_v = 0.0

    Erep, counts = rep_pool_fn(E, phrases=phrases, texts=texts, beats=beats, lengths=lengths)
    log_cnt = np.log1p(counts).astype(np.float32)
    key, key_logprior = key_prior_fn(Erep)
    base = Erep + V2_K_PRIOR * key_logprior

    def norm12(x):
        return x - x.max(axis=1, keepdims=True)

    def prob12(x):
        p = np.exp(x - x.max(axis=1, keepdims=True))
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

    key_2d = np.broadcast_to(key_logprior[None], (len(E), 12))
    circ = np.concatenate([
        norm12(pm_u), norm12(pv_u), norm12(rm_u), norm12(rv_u), norm12(Erep), key_2d,
    ], axis=1).astype(np.float32)

    _, base_other = note_features(E, Erep, key_2d, durations, beats, lengths, phrases)
    p_pm, p_pv, p_rm, p_rv = prob12(pm_u), prob12(pv_u), prob12(rm_u), prob12(rv_u)
    dis_pr_m = (1.0 - (p_pm * p_rm).sum(axis=1)).astype(np.float32)
    dis_pr_v = (1.0 - (p_pv * p_rv).sum(axis=1)).astype(np.float32)
    dis_mv = (1.0 - (p_pm * p_pv).sum(axis=1)).astype(np.float32)
    extra = np.column_stack([
        np.full(len(E), has_v, dtype=np.float32),
        vm, vv, em, ev, sm, sv, rmm, rsm, rmv, rsv,
        dis_pr_m, dis_pr_v, dis_mv, log_cnt,
    ]).astype(np.float32)
    other = np.concatenate([base_other.astype(np.float32), extra], axis=1)
    return circ, other, base.astype(np.float32), E, key


def default_model_path() -> str:
    """ the packaged network (binaries/, or the PyInstaller folder) """
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, MODEL_NAME)   # pylint: disable=protected-access
    return os.path.join(os.path.dirname(__file__), "binaries", MODEL_NAME)


class ContextModel:
    """ the note context network on the CPU (it is tiny) """

    def __init__(self, model: Optional[str] = None):
        options = rt.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model_path = model or default_model_path()
        self.sess = rt.InferenceSession(self.model_path, options, providers=["CPUExecutionProvider"])
        self.is_v2 = self.sess.get_inputs()[0].shape[-1] == 72

    def correct_v2(self, circ: np.ndarray, other: np.ndarray, base: np.ndarray) -> np.ndarray:
        """ corrected scores [n, 12] of one song using the 72-channel ContextNetV2 ensemble """
        base = np.asarray(base, dtype=np.float64)
        if not len(base):
            return base
        out = self.sess.run(None, {
            "circ": np.asarray(circ, dtype=np.float32)[None],
            "other": np.asarray(other, dtype=np.float32)[None],
            "base": base.astype(np.float32)[None],
        })
        return out[0][0].astype(np.float64)

    def correct(self, scores: np.ndarray, pooled: np.ndarray, key_logprior: np.ndarray, decided: np.ndarray,
                durations: Sequence[float], beats: Sequence[float], lengths: Sequence[float],
                phrases: Sequence[int]) -> np.ndarray:
        """ corrected scores [n, 12] of one song. scores: combined log scores of the pitch models per note,
            pooled: after the repetition pooling, key_logprior: log prior of the detected key per note,
            decided: what the postprocessing decides without the network (pooled + weight * key_logprior);
            durations in seconds, beats / lengths / phrases from ProjectParser.note_context() """
        decided = np.asarray(decided, dtype=np.float64)
        if not len(decided):
            return decided
        circ, other = note_features(scores, pooled, key_logprior, durations, beats, lengths, phrases)
        out = self.sess.run(None, {"circ": circ[None], "other": other[None], "base": decided.astype(np.float32)[None]})
        return out[0][0].astype(np.float64)
