#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          lyrics_match.py
@brief         lyrics that differ from the singing: leave out lines that are not sung, add repeats (automatic timing)
@author        paradigm

Lyrics from the web rarely have exactly the lines of the recording: a chorus is written once and sung three times, a
verse belongs to another version of the song. A forced alignment has to place every letter somewhere, so such a line
pushes its neighbours away. match_lyrics therefore
  1. aligns the lyrics with the wildcard and lets the alignment leave out a line that hardly fits (ctc_aligner.align);
  2. looks at every passage with singing that no line covers: there a second pass may put any line of the lyrics, as
     often as it fits (find_repeats). A line has to beat the wildcard clearly, a line that follows the one before it in
     the lyrics more easily than any other one, so whole choruses come back in one piece.
Every line that was left out or added is reported, the result is meant to be checked. A start given by the user
("@1:23.5 Where is it", lyrics.syllables) keeps a word within a second of it, and its line is never left out.

Measured on 188 validation songs with lyrics from the web against the note files of the community, vocals separated with
Demucs as in the versions 2.1 and 2.2 (hit rate: words within 100 ms, missing and additional words count as errors):
79.2 -> 81.8 %, German songs 76.7 -> 82.6 %, words more than half a second off 3.2 -> 1.2 % (including the gain of the
wildcard alone, 79.8 %). With the complete text of the note files (249 songs) it costs 0.1 points, 0.4 % of the lines
are left out.
"""

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .ctc_aligner import (ACT_DILATE_S, ACT_FLOOR, ACT_WEIGHT_WILDCARD, CUENET_FRAME_S, ONSET_DILATE_S, ONSET_FLOOR,
                          SKIP_COST, SR, WILDCARD_COST, CtcModel, align, letter_columns, log_cue)
from .lyrics import LyricsError

# find_repeats: the wildcard costs more than in the alignment (a passage with singing should find its line), and so
# does the start of a line
REPEAT_WILDCARD_COST = 3.0
LINE_COST = 10.0                # any line of the lyrics
NEXT_LINE_COST = 3.0            # the line that follows in the lyrics on the one just added
REPEAT_ONSET_WEIGHT = 1.0
MIN_LETTERS = 4                 # shorter lines ("oh") fit everywhere
MIN_VOICE_S = 1.0               # passages with less singing are not searched ...
MIN_GAP_FRAMES = 25             # ... nor shorter ones (CTC frames, 0.5 s)
GAP_MARGIN_FRAMES = 3           # distance to the lines around the passage
VOICE_ACT = 0.5                 # cuenet activity that counts as singing


class LyricsMatch(NamedTuple):
    sylls: List[dict]                           # the syllables as sung, the lines numbered in this order
    times: List[Tuple[float, float]]            # (start, end) of every syllable in seconds
    left_out: List[Tuple[float, str]]           # (end of the line before it in seconds, text) of the lines not sung
    added: List[Tuple[float, str]]              # (start in seconds, text) of the repeats
    added_lines: Sequence[int] = ()             # their numbers in sylls


def line_text(sylls: Sequence[dict]) -> str:
    """ the words of a line from its syllables """
    return "".join((" " if s["word_start"] and k else "") + s["text"] for k, s in enumerate(sylls))


def _lines(sylls: Sequence[dict]) -> Dict[int, List[int]]:
    """ line -> its syllables, in the order of the lyrics """
    lines: Dict[int, List[int]] = {}
    for i, s in enumerate(sylls):
        lines.setdefault(s["line"], []).append(i)
    return lines


class _Loop:
    """ the states of the second pass: for every line letter, blank, letter, blank, ...; all lines one after the other """

    def __init__(self, sylls: Sequence[dict], lines: Dict[int, List[int]], model: CtcModel):
        columns, owner, first, start, end, self.lines = [], [], [], [], [], []
        for line, members in lines.items():
            tokens = []
            for i in members:
                if sylls[i]["word_start"] and model.sep is not None and tokens and tokens[-1][1] >= 0:
                    tokens.append((model.sep, -1))
                tokens += [(model.index[c], i) for c in model.normalise(sylls[i]["text"]) if c in model.index]
            if sum(i >= 0 for _, i in tokens) < MIN_LETTERS:
                continue
            start.append(len(columns))
            seen = set()
            for column, i in tokens:
                columns += [column, model.blank]
                owner += [i, -1]
                first += [i >= 0 and i not in seen, False]
                seen.add(i)
            end.append(len(columns) - 1)
            self.lines.append(line)
        self.columns = np.array(columns, dtype=np.int64)
        self.owner = np.array(owner, dtype=np.int64)
        self.first = np.array(first, dtype=bool)                # first letter of a syllable: gets the onset bonus
        self.start = np.array(start, dtype=np.int64)
        self.end = np.array(end, dtype=np.int64)
        # the blank between two different letters may be left out
        self.skip = np.zeros(len(columns), dtype=bool)
        self.skip[2:] = self.columns[2:] != self.columns[:-2]
        self.skip[1::2] = False
        self.skip[self.start] = False

    def path(self, emission: np.ndarray, wildcard: np.ndarray, bonus: np.ndarray) -> np.ndarray:
        """ the best sequence of lines and wildcard for a passage: the state per frame, len(columns) = wildcard """
        size, hub, neg = len(self.columns), len(self.columns), -1e30
        start, end = self.start, self.end
        exits = np.stack([end - 1, end], axis=1).ravel()        # a line ends in its last letter or the blank after it
        score, wild = np.full(size, neg), wildcard[0]
        back = np.zeros((len(emission), size), dtype=np.int8)
        wild_from = np.full(len(emission), hub, dtype=np.int64)
        for t in range(1, len(emission)):
            one = np.concatenate([[neg], score[:-1]])
            two = np.where(self.skip, np.concatenate([[neg, neg], score[:-2]]), neg)
            enter = np.maximum(one, two)
            source = np.where(one >= two, 1, 2)
            # the first letter of a line: from the wildcard, or directly from the end of the line before it
            enter[start], source[start] = wild - LINE_COST, 3
            for code, state in ((4, end[:-1] - 1), (5, end[:-1])):
                follow, target = score[state] - NEXT_LINE_COST, start[1:]
                better = follow > enter[target]
                enter[target[better]], source[target[better]] = follow[better], code
            enter = enter + np.where(self.first, bonus[t], 0.0)
            leave = int(exits[np.argmax(score[exits])])
            new_wild = max(wild, score[leave]) + wildcard[t]
            wild_from[t] = leave if score[leave] > wild else hub
            back[t] = np.where(score >= enter, 0, source)
            score = np.maximum(score, enter) + emission[t, self.columns]
            wild = new_wild
        leave = int(exits[np.argmax(score[exits])])
        state = leave if score[leave] > wild else hub
        states = np.zeros(len(emission), dtype=np.int64)
        for t in range(len(emission) - 1, -1, -1):
            states[t] = state
            if state == hub:
                state = int(wild_from[t])
                continue
            code = int(back[t, state])
            if code <= 2:
                state -= code
            elif code == 3:
                state = hub
            else:                                               # the end of the line before
                state = int(end[np.searchsorted(start, state) - 1]) - (code == 4)
        return states


def find_repeats(emission: np.ndarray, sylls: Sequence[dict], times: Sequence[Optional[Tuple[float, float]]],
                 model: CtcModel, act: np.ndarray, onset: np.ndarray) -> List[Tuple[int, List[Tuple[float, float]]]]:
    """ lines of the lyrics that are sung once more in the passages between the aligned lines (times: from align, None
        for a line that was left out): (line, times of its syllables) in the order of the song """
    hop_s = model.hop / SR
    n_frames = len(emission)
    lines = _lines(sylls)
    loop = _Loop(sylls, lines, model)
    if not loop.lines:
        return []
    em = emission.astype(np.float64)
    wildcard = np.maximum(em[:, model.blank], -REPEAT_WILDCARD_COST)
    pen = ACT_WEIGHT_WILDCARD * log_cue(act, ACT_FLOOR, ACT_DILATE_S, n_frames, model.hop)
    em[:, letter_columns(model, em.shape[1], model.star)] += pen[:, None]
    bonus = REPEAT_ONSET_WEIGHT * log_cue(onset, ONSET_FLOOR, ONSET_DILATE_S, n_frames, model.hop)
    # the passages between the aligned lines, before the first and after the last one
    kept = [(times[m[0]][0], times[m[-1]][1]) for m in lines.values() if times[m[0]] is not None]
    left = [0] + [int(np.ceil(b / hop_s)) + GAP_MARGIN_FRAMES for _, b in kept]
    right = [int(a / hop_s) - GAP_MARGIN_FRAMES for a, _ in kept] + [n_frames]
    out = []
    for f0, f1 in zip(left, right):
        cue = act[int(f0 * hop_s / CUENET_FRAME_S):int(f1 * hop_s / CUENET_FRAME_S)]
        if f1 - f0 < MIN_GAP_FRAMES or (cue >= VOICE_ACT).sum() * CUENET_FRAME_S < MIN_VOICE_S:
            continue
        states = loop.path(em[f0:f1], wildcard[f0:f1], bonus[f0:f1])
        runs, run = [], None                                    # split the path into lines
        for t, state in enumerate(states):
            if state == len(loop.columns):
                run = None
                continue
            k = int(np.searchsorted(loop.start, state, side="right")) - 1
            if run is None or k != run[0] or state < run[1][-1][1]:
                run = (k, [])
                runs.append(run)
            run[1].append((f0 + t, int(state)))
        for k, path in runs:
            spans: Dict[int, List[int]] = {}
            for t, state in path:
                i = int(loop.owner[state])
                if i >= 0:
                    spans.setdefault(i, [t, t])[1] = t
            last, found = path[0][0] * hop_s, []
            for i in lines[loop.lines[k]]:
                if i in spans:
                    found.append((spans[i][0] * hop_s, (spans[i][1] + 1) * hop_s))
                    last = found[-1][1]
                else:                                           # no known letters: directly after the one before
                    found.append((last, last))
            out.append((loop.lines[k], found))
    return out


def match_lyrics(emission: np.ndarray, sylls: List[dict], model: CtcModel, act: np.ndarray, onset: np.ndarray,
                 wildcard: bool = True, exact: bool = False) -> LyricsMatch:
    """ the lyrics (syllables from lyrics.syllables) as they are sung. exact: every line exactly once and in the order
        of the lyrics (nothing left out, nothing added); wildcard=False: also without the wildcard, the alignment of
        version 2.1.0. act, onset: the cuenet probabilities """
    if not wildcard:
        return LyricsMatch(sylls, align(emission, sylls, model, act, onset), [], [])
    times = align(emission, sylls, model, act, onset, act_weight=ACT_WEIGHT_WILDCARD, wildcard=WILDCARD_COST,
                  skip_cost=None if exact else SKIP_COST)
    if exact:
        return LyricsMatch(sylls, times, [], [])
    lines = _lines(sylls)
    sung, left_out, last = [], [], 0.0
    for members in lines.values():
        if times[members[0]] is None:
            left_out.append((last, line_text([sylls[i] for i in members])))
            continue
        sung.append((members, [times[i] for i in members]))
        last = sung[-1][1][-1][1]
    repeats = [(lines[line], found) for line, found in find_repeats(emission, sylls, times, model, act, onset)]
    added = [(found[0][0], line_text([sylls[i] for i in members])) for members, found in repeats]
    if not sung and not repeats:
        raise LyricsError("no line of the lyrics fits the singing: are they the lyrics of this song?")
    new_sylls, new_times, added_lines = [], [], []
    for k, (members, found, repeat) in enumerate(sorted(
            [(*x, False) for x in sung] + [(*x, True) for x in repeats], key=lambda x: x[1][0][0])):
        new_sylls += [dict(sylls[i], line=k) for i in members]
        new_times += found
        if repeat:
            added_lines.append(k)
            for s in new_sylls[-len(members):]:
                s.pop("start", None)                    # it is the start of the written line
    return LyricsMatch(new_sylls, new_times, left_out, added, added_lines)
