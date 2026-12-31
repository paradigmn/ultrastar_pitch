#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          line_confidence.py
@brief         which lines of the automatic timing may be in the wrong place
@author        paradigm

The alignment places every line somewhere, whether it hears it well or not. line_risks estimates for each line how likely
one of its words is more than half a second off, from seven observations: how much worse the song fits if a word of the
line starts somewhere else (at least 0.5 s and at least 3 s away), how clearly its letters are heard, how much cuenet
hears singing there, whether it is sung as fast as its repeats, and the pauses before and inside the line. A logistic
regression turns them into the risk.

Its weights come from 2,000 HTDemucs out-of-fold training songs (networks that did not hear these songs), 600 of them with
two lines of another song planted in the lyrics, fitted on post-close_line_gaps line times. RISK_LIMIT (0.33) lists 5 % of
the lines of the other 1,400 normal training songs. With SC-Former and Reranker V2 on the 249 validation songs, 3.5 % of the
lines are listed: they hold 70.5 % of all words that are more than half a second off, and 64.1 % of them contain such a
word (web lyrics, 188 songs: 4.3 % listed, 66.1 % held, 53.2 % precision; planted foreign lines, exact lyrics: 93.6 %
listed). On the 288 independent holdout songs, 3.5 % of the lines are listed and hold 50.9 % of the misplaced words (58.9 %
precision), which remains short of the 60 % recall target. Often wrong without being listed: a line with a pause of a second
or more inside.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .ctc_aligner import ACT_WEIGHT, ACT_WEIGHT_WILDCARD, CUENET_FRAME_S, SR, WILDCARD_COST, CtcModel, Graph, build_graph

NEAR_S, FAR_S = 0.5, 3.0        # distances of the other places that a word is compared with
NO_PATH = -1e30
FEATURES = ("lead_near",        # score of the best path minus that of the best one with a word >= NEAR_S away (log), for
                                # the word of the line with the smallest value
            "lead_far",         # the same for >= FAR_S
            "letters",          # mean log probability of the letters, each at its best frame inside its syllable
            "activity",         # mean cuenet activity
            "tempo",            # difference to the median of the lines with the same text (log of the time per letter)
            "pause_before",     # seconds since the line before
            "pause_inside")     # longest pause between two syllables of the line
# feature: smallest and largest value that counts, weight of the value, weight of its square
# refitted on 1,400 OOF + 600 planted-line training songs using post-close_line_gaps times (verified on val + holdout)
WEIGHTS = {
    "lead_near": (-2.5, 7.0, -0.6088, -0.1744),
    "lead_far": (-1.5, 7.0, 0.04901, -0.03985),
    "letters": (-12.0, 0.0, -0.1552, 0.1071),
    "activity": (0.4, 0.8, 1.071, -3.045),
    "tempo": (0.0, 0.5, 3.549, -2.315),
    "pause_before": (0.0, 3.0, -1.475, 0.3611),
    "pause_inside": (0.0, 1.5, 1.053, 0.1823),
}
BIAS = 0.4915
RISK_LIMIT = 0.33               # lines with a higher risk are reported


def start_scores(graph: Graph, blank: int) -> Tuple[List[int], np.ndarray]:
    """ (the syllables that begin the words, [frames, words]): the score of the best of all paths of ctc_viterbi on which
        the first letter of the word begins in this frame (a forward and a backward pass), NO_PATH if there is none """
    n = 2 * len(graph.targets) + 1
    ext = np.full(n, blank, dtype=np.int64)
    ext[1::2] = graph.targets
    skip = np.zeros(n, dtype=bool)
    skip[3::2] = np.asarray(graph.targets[1:]) != np.asarray(graph.targets[:-1])
    entry_bonus = np.zeros(n)
    entry_bonus[1::2] = graph.first                     # times the bonus of the frame
    begins = [j for j, i in enumerate(graph.owner) if i >= 0 and (j == 0 or graph.owner[j - 1] < 0)]
    at = 2 * np.array(begins, dtype=np.int64) + 1       # the states of the first letters
    emission, bonus = graph.emission.astype(np.float64), graph.bonus
    frames = len(emission)
    out = np.empty((frames, len(at)), dtype=np.float32)
    one, two = np.full(n, NO_PATH), np.full(n, NO_PATH)
    # forward: the best path that enters the state in this frame
    score = np.full(n, NO_PATH)
    score[0] = emission[0, ext[0]]
    if n > 1:
        score[1] = emission[0, ext[1]] + entry_bonus[1] * bonus[0]
    out[0] = score[at]
    for t in range(1, frames):
        one[1:] = score[:-1]
        two[2:] = np.where(skip[2:], score[:-2], NO_PATH)
        enter = np.maximum(one, two) + entry_bonus * bonus[t]
        here = emission[t, ext]
        out[t] = enter[at] + here[at]
        score = np.maximum(score, enter) + here
    # backward: the best rest of the path after this frame
    rest = np.full(n, NO_PATH)
    rest[max(0, n - 2):] = 0.0
    out[-1] += rest[at]
    one[:], two[:] = NO_PATH, NO_PATH
    for t in range(frames - 2, -1, -1):
        stay = rest + emission[t + 1, ext]
        enter = stay + entry_bonus * bonus[t + 1]
        one[:-1] = enter[1:]
        two[:-2] = np.where(skip[2:], enter[2:], NO_PATH)
        rest = np.maximum(stay, np.maximum(one, two))
        out[t] += rest[at]
    return [graph.owner[j] for j in begins], np.maximum(out, NO_PATH, out=out)


def lead(scores: np.ndarray, frame: int, distance: int) -> float:
    """ how much better the best start less than distance frames from frame is than the best one farther away, on a
        logarithmic scale that keeps the sign (negative: another place would fit better) """
    a, b = max(0, frame - distance + 1), min(len(scores), frame + distance)
    outside = max(scores[:a].max(initial=NO_PATH), scores[b:].max(initial=NO_PATH))
    ahead = np.clip(scores[a:b].max(initial=NO_PATH) - outside, -1e3, 1e3)
    return float(np.sign(ahead) * np.log1p(abs(ahead)))


def line_features(emission: np.ndarray, sylls: Sequence[dict], times: Sequence[Tuple[float, float]], model: CtcModel,
                  act: np.ndarray, onset: np.ndarray, wildcard: bool = True) -> Tuple[List[int], np.ndarray]:
    """ (numbers of the lines with letters, [lines, FEATURES]); times: (start, end) of every syllable after
        close_line_gaps, act, onset: the cuenet probabilities, wildcard: match alignment graph """
    graph = build_graph(
        emission, sylls, model, act, onset,
        act_weight=ACT_WEIGHT_WILDCARD if wildcard else ACT_WEIGHT,
        wildcard=WILDCARD_COST if wildcard else 0.0,
    )
    hop_s = model.hop / SR
    leads: Dict[int, List[Tuple[float, float]]] = {}
    words, scores = start_scores(graph, model.blank)
    for i, column in zip(words, scores.T):
        frame = int(round(times[i][0] / hop_s))
        leads.setdefault(sylls[i]["line"], []).append(
            (lead(column, frame, int(round(NEAR_S / hop_s))), lead(column, frame, int(round(FAR_S / hop_s)))))
    members: Dict[int, List[int]] = {}
    for i, s in enumerate(sylls):
        members.setdefault(s["line"], []).append(i)
    rows, tempo, same = [], [], {}
    end = 0.0                                           # of the line before
    for line, idx in members.items():
        t0, t1 = times[idx[0]][0], times[idx[-1]][1]
        letters = []
        for i in idx:
            a = int(round(times[i][0] / hop_s))
            b = max(a + 1, int(round(times[i][1] / hop_s)))
            letters += [(c, emission[a:b, model.index[c]].max(initial=-20.0))
                        for c in model.normalise(sylls[i]["text"]) if c in model.index]
        if letters:
            a = min(int(t0 / CUENET_FRAME_S), len(act) - 1)
            same.setdefault("".join(c for c, _ in letters), []).append(len(rows))
            tempo.append(np.log(max(t1 - t0, 0.05) / len(letters)))
            rows.append([
                *np.min(leads[line], axis=0),
                np.mean([p for _, p in letters]),
                act[a:max(a + 1, int(t1 / CUENET_FRAME_S))].mean(),
                0.0,
                t0 - end,
                max([times[j][0] - times[i][1] for i, j in zip(idx[:-1], idx[1:])], default=0.0)])
        end = t1
    X = np.array(rows, dtype=np.float64).reshape(-1, len(FEATURES))
    for ks in same.values():
        values = np.array([tempo[k] for k in ks])
        X[ks, FEATURES.index("tempo")] = np.abs(values - np.median(values))
    return list(leads), X


def risk_of(X: np.ndarray) -> np.ndarray:
    """ the risk (0 .. 1) of every row of line_features """
    low, high, linear, square = np.array([WEIGHTS[name] for name in FEATURES]).T
    X = np.clip(X, low, high)
    return 1.0 / (1.0 + np.exp(-(X @ linear + X ** 2 @ square + BIAS)))


def line_risks(emission: np.ndarray, sylls: Sequence[dict], times: Sequence[Tuple[float, float]], model: CtcModel,
               act: np.ndarray, onset: np.ndarray, wildcard: bool = True) -> Dict[int, float]:
    """ line -> how likely a word of it is more than half a second off; the arguments are those of line_features. Lines
        without letters are not judged """
    lines, X = line_features(emission, sylls, times, model, act, onset, wildcard=wildcard)
    return dict(zip(lines, risk_of(X).tolist())) if lines else {}
