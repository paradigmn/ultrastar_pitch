#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          note_timing.py
@brief         from aligned syllables to the notes of an UltraStar file (automatic timing)
@author        paradigm

After the CTC alignment every syllable has a rough start and end. This module makes the notes:
  1. start: the joint choice among the cuenet onset peaks (onset_reranker.py); end: the end of the active run of
     cuenet that begins in the first 100 ms of the syllable (onset_times);
  2. melisma notes ("~"): cuenet onset peaks inside a syllable with a pitch step of 1 - 4 semitones in the RMVPE
     track (cuenet_melisma); the pitch of every note is the RMVPE median (replaced later by the pitch detection);
  3. the pauses between the notes of a line follow the percentiles of the community files (pause_convention);
  4. #BPM and #GAP from the tempo of the cuenet onsets (estimate_grid), notes on that grid (make_notes);
  5. golden and freestyle notes from the note kind outputs of cuenet (note_kinds, rap_song);
  6. line breaks by barbeque-squared's rules (note_hygiene.optimal_linebreak).
Ported from dev/timing_baseline_ctc.py with the defaults evaluated on the validation songs (--refine rmvpe
--cuenet combo_dual --joint 250,500 --mel-thr 0.3 --mel-step 1 --mel-max-step 4 --mel-max-gap-ms 100 --grid tempo
--grid-beat-ms 25 --pause style --pause-lo 10 --pause-hi 90 --pause-extend voiced --kinds off,0.5,band:0.3
--rap-song 0.7 --linebreak rules).
"""

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .note_hygiene import optimal_linebreak
from .onset_reranker import ONSET_MIN_P, Reranker, joint_starts

FRAME = 0.01
MEL_MAX_STEP = 4.0              # melisma notes: largest pitch step in semitones ...
MEL_MAX_GAP_S = 0.1             # ... longest inactive gap before the note ...
MEL_MIN_NOTE_S = 0.05           # ... and shortest note
HEADER_SKIP = ("#BPM", "#GAP", "#VERSION", "#RELATIVE", "#ENCODING", "#START", "#END")

Segments = List[List[Tuple[float, float, int]]]


def onset_times(sylls: List[dict], times: List[Tuple[float, float]], probs: np.ndarray, midi: np.ndarray,
                reranker: Optional[Reranker] = None, sigma_s: float = 0.25, window_s: float = 0.5,
                min_p: float = ONSET_MIN_P, emission: Optional[np.ndarray] = None,
                ctc_labels: Optional[Sequence[str]] = None) -> List[Tuple[float, float]]:
    """ (start, end) per syllable from the cuenet probabilities [3, T] (activity, onset, offset): the start from the
        joint choice among the onset peaks (joint_starts); the end is the end of the active run (activity >= 0.5)
        that begins within 100 ms of the start (or the next start, whichever comes first) """
    act, on = probs[0], probs[1]
    n = len(on)
    starts = joint_starts(
        times, probs, sigma_s, window_s, min_p,
        midi=midi, sylls=sylls, reranker=reranker, emission=emission, ctc_labels=ctc_labels,
    )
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
        out.append((start, max(start + 3 * FRAME, min(k * FRAME, nxt))))
    return out


def song_tuning(midi: np.ndarray) -> float:
    """ tuning offset of a song in semitones (-0.5 .. 0.5): circular mean of the voiced RMVPE frames """
    v = midi[midi > 0]
    return float(np.angle(np.mean(np.exp(2j * np.pi * v))) / (2 * np.pi)) if len(v) else 0.0


def cuenet_melisma(probs: np.ndarray, midi: np.ndarray, start: float, end: float, nxt: float, thr: float = 0.3,
                   step: float = 1.0, max_step: float = MEL_MAX_STEP, max_gap_s: float = MEL_MAX_GAP_S,
                   tune: float = 0.0) -> List[Tuple[float, float]]:
    """ notes of one syllable: the first note is (start, end) of onset_times; every onset peak >= thr between 60 ms
        after the start and 30 ms before the next syllable is a candidate for a melisma note, which ends at the next
        peak or where the activity falls below 0.5. A candidate stays a note of its own when its pitch step to the
        note before (RMVPE medians without the first and last 20 ms, rounded to semitones after removing the song
        tuning `tune`) is step .. max_step semitones, the inactive gap before it is shorter than max_gap_s, both
        notes last at least MEL_MIN_NOTE_S and at least half of it is voiced; otherwise it joins the note before when
        the gap is shorter than max_gap_s, else it is dropped """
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

    def core(n):                                        # (median, voiced share) without the first / last 20 ms
        c = midi[n[0] + 2:max(n[0] + 3, n[1] - 2)]
        v = c[c > 0]
        return (float(np.median(v)) if len(v) >= 3 else None), len(v) / max(1, len(c))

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
    return [(n0 * FRAME, n1 * FRAME) for n0, n1 in merged]


def refine_segments(sylls: List[dict], times: List[Tuple[float, float]], midi: np.ndarray, probs: np.ndarray,
                    reranker: Optional[Reranker] = None, emission: Optional[np.ndarray] = None,
                    ctc_labels: Optional[Sequence[str]] = None) -> Segments:
    """ per syllable the notes (t0, t1, pitch relative to C4 = RMVPE median, 0 if unvoiced): start and end from
        onset_times, melisma notes from cuenet_melisma """
    out = []
    spans = onset_times(sylls, times, probs, midi, reranker, emission=emission, ctc_labels=ctc_labels)
    tune = song_tuning(midi)
    for i, (start, end) in enumerate(spans):
        nxt = spans[i + 1][0] if i + 1 < len(spans) else end + 0.03
        notes = cuenet_melisma(probs, midi, start, end, nxt, tune=tune)
        segs = []
        for a, b in notes:
            m = midi[int(round(a / FRAME)):int(round(b / FRAME))]
            m = m[m > 0]
            segs.append((a, b, int(round(float(np.median(m)))) - 60 if len(m) else 0))
        out.append(segs)
    return out


def estimate_grid(on: np.ndarray, beat_target_ms: float = 25.0, prior_ms: float = 500.0) -> Tuple[float, float, float]:
    """ (UltraStar beat in ms, grid phase in ms, beat period in ms) from the cuenet onset probability (10 ms frames):
        the autocorrelation with a log-normal tempo prior (500 ms, one octave) picks the beat period, a comb over
        the whole song refines period (+-3 %) and phase; the UltraStar beat is the period divided by the power of
        two that brings it closest to beat_target_ms """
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
# interval (upper bin edge in s), from the files of the style reference (a subset of the training note files, 325 k
# pairs of notes, 2026-11-28)
PAUSE_PCTS = (10, 25, 50, 75, 90)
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


def pause_convention(sylls: List[dict], segments: Segments, voiced: Optional[np.ndarray] = None,
                     table=PAUSE_TABLE_STYLE, lo_pct: int = 10, hi_pct: int = 90) -> Segments:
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


GOLD_BAND = (0.04, 0.10)        # golden share of the note time, inside 1/34 .. 2/17 (barbeque's rule)


def note_kinds(segments: Segments, probs: Optional[np.ndarray], rap_thr: float = float("inf"),
               free_thr: float = 0.5, gold: str = "band:0.3", rap_share: float = 0.7) -> List[List[str]]:
    """ kind of every note from the note kind outputs of cuenet (probs rows 3 / 4 / 5 = golden / freestyle / rap,
        mean over the frames of the note): rap ('R') or freestyle ('F') above their threshold (the more probable
        one); if freestyle notes reach rap_share of the song time, they become rap ('R') before golden selection so
        100 %-rap songs can still receive golden rap ('G') notes; golden (never a freestyle note, share computed
        over scored non-'F' time only): "band:P", "share:S", "thr:P" or "off" """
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
    if rap_share > 0:
        kinds = rap_song(segments, kinds, share=rap_share)
    if gold.startswith("thr:"):
        g = float(gold[4:])
        chosen = [(si, k) for pg, _d, si, k in flat if pg >= g and kinds[si][k] != "F"]
    elif gold.startswith(("share:", "band:")):
        share = float(gold[gold.index(":") + 1:])
        scored_total = sum(d for _pg, d, si, k in flat if kinds[si][k] != "F")
        if gold.startswith("band:"):                     # threshold P, the share clamped to the rule's band
            above = sum(d for pg, d, si, k in flat if pg >= share and kinds[si][k] != "F")
            share = min(GOLD_BAND[1], max(GOLD_BAND[0], above / scored_total if scored_total > 0 else 0.0))
        chosen, acc = [], 0.0
        for pg, d, si, k in sorted(flat, reverse=True):
            if acc >= share * scored_total or pg < 0.05:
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


def rap_song(segments: Segments, kinds: List[List[str]], share: float = 0.7) -> List[List[str]]:
    """ a song whose freestyle notes take at least share of the note time is a rap song: its freestyle notes become
        rap notes ('R'); in the community files, songs with at least 70 % unpitched note time mostly use 'R' """
    total = sum(t1 - t0 for segs in segments for t0, t1, _p in segs)
    free = sum(t1 - t0 for segs, ks in zip(segments, kinds) for (t0, t1, _p), k in zip(segs, ks) if k == "F")
    if share <= 0 or total <= 0 or free / total < share:
        return kinds
    return [["R" if k == "F" else k for k in ks] for ks in kinds]


def make_notes(sylls: List[dict], segments: Segments, beat_ms: float, gap_ms: float,
               kinds: Optional[List[List[str]]] = None) -> Tuple[float, List[dict]]:
    """ (gap_ms, notes) on the grid of beat_ms: the grid phase gap_ms moves by whole beats to the last grid point at
        or before the first note (the first note starts at beat 0 or just after); the notes after the first one of a
        syllable are "~"; kinds: the kind of every note (note_kinds), default ':' """
    first = segments[0][0][0] * 1000.0
    gap_ms += math.floor((first - gap_ms) / beat_ms) * beat_ms
    gap_ms = float(round(gap_ms))                   # whole ms, the grid moves by less than 0.5 ms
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


def render_note_file(header_lines: Sequence[str], beat_ms: float, gap_ms: float, notes: Sequence[dict]) -> str:
    """ text of a note file (format version 1): the header without timing keys, #BPM / #GAP, the notes, a line break
        between two lines by barbeque-squared's rules (time based, inside the pause), E """
    out = [ln for ln in header_lines if not ln.strip().upper().startswith(HEADER_SKIP)]
    out.append("#BPM:{0:.4f}".format(15000.0 / beat_ms))
    out.append("#GAP:" + "{0:.3f}".format(gap_ms).rstrip("0").rstrip("."))
    prev = None
    for n in notes:
        if prev is not None and n["line"] != prev["line"]:
            prev_end = prev["beat"] + prev["length"]
            rule = optimal_linebreak(prev_end, n["beat"], beat_ms, time_based=True)
            out.append("- {0}".format(min(max(int(rule), prev_end), n["beat"])))
        out.append("{0} {1} {2} {3} {4}".format(n["kind"], n["beat"], n["length"], n["pitch"], n["text"]))
        prev = n
    out.append("E")
    return "\n".join(out) + "\n"
