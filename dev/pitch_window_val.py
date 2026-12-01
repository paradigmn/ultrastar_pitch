#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          pitch_window_val.py
@brief         val experiment: pitch scores pooled over windows wider / narrower than the annotated note
@author        paradigm

Val experiment: does pooling the pitch scores over a window wider than the annotated note help?
Computes per song (mix, like the default pipeline) the frame model log probs, the RMVPE salience (timing check
offset and tuning as in DetectionPipeline.note_scores) once, then pools them over modified note windows.
Also stores the RMVPE f0 of the vocals in the gaps between notes (is the previous note still held?).
Output: dev/results/pitch_window_val.npz (per note arrays), the report: python dev/pitch_window_val.py report
(dev/results/pitch_window_val.txt). Needs the audio and RMVPE caches of timing_eval.py / timing_baseline_ctc.py."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dev"))
from timing_eval import read_manifest
from ultrastar_pitch.project_parser import ProjectParser
from ultrastar_pitch.detection_pipeline import DetectionPipeline
from ultrastar_pitch import AudioPreprocessor, PitchClassifier, StochasticPostprocessor
from ultrastar_pitch import rmvpe as R, timing_check

SPLIT = ROOT / "dev/results/timing_eval/val"
OUT = ROOT / "dev" / "results" / "pitch_window_val.npz"
# (start extension, end extension) in ms; positive = wider; "g" suffix = limited to the gap to the neighbour
VARIANTS = [(0, 0), (-20, -20), (20, 20), (40, 40), (60, 60), (100, 100), (0, 20), (0, 40), (0, 60), (0, 100),
            (20, 0), (40, 0), (0, -20), (-20, 0), ("g", 40), ("g", 100), ("g", 200), ("gs", 100)]


def windows(seg, variant):
    seg = seg.copy()
    a, b = variant
    if a in ("g", "gs"):            # extend the end into the following gap (and the start into the gap before)
        nxt = np.append(seg[1:, 0], np.inf)
        prv = np.insert(seg[:-1, 1], 0, -np.inf)
        ext = b / 1000.0
        new_end = np.minimum(seg[:, 1] + ext, np.maximum(nxt, seg[:, 1]))
        if a == "gs":
            seg[:, 0] = np.maximum(seg[:, 0] - ext, np.minimum(prv, seg[:, 0]))
        seg[:, 1] = new_end
        return seg
    seg[:, 0] -= a / 1000.0
    seg[:, 1] += b / 1000.0
    short = seg[:, 1] <= seg[:, 0] + 0.01
    mid = seg.mean(axis=1)
    seg[short, 0], seg[short, 1] = mid[short] - 0.005, mid[short] + 0.005
    return seg


def main():
    pipe = DetectionPipeline(ProjectParser(), AudioPreprocessor(stride=128), PitchClassifier(), StochasticPostprocessor())
    rm = pipe._get_rmvpe()
    w = pipe.ensemble_weights()[0]
    pc = pipe.pitch_classifier
    res = {k: [] for k in ["song", "ref", "dur", "gap_next", "gap_midi_prev", "gap_voiced", "gap_match_cur",
                           "gap_match_next"] + ["v%d" % i for i in range(len(VARIANTS))]}
    rows = read_manifest(SPLIT)
    for k, row in enumerate(rows):
        p = ProjectParser()
        p.load_note_file(row["path"])
        seg = np.asarray(p.note_segments(), dtype=np.float64)
        order = np.argsort(seg[:, 0], kind="stable")
        ref = np.asarray(p.dump_pitches())
        mix = np.load(SPLIT / "cache/audio/{0}_mix.npy".format(row["id"]))
        sal = pipe.salience(rm, mix)
        check = timing_check.check_timing(sal.max(axis=1), seg.tolist(), correct=True)
        seg = seg + check.applied_s
        tuning = pipe.estimate_tuning(sal, seg.tolist())
        logprob, _ = pc.predict_frames(mix, pipe.frame_tuning(tuning))
        s = seg[order]
        for i, var in enumerate(VARIANTS):
            win = windows(s, var)
            sc = w * np.log(R.chroma_per_note(sal, win, tuning.offset_cents) + 1e-9) + \
                (1 - w) * pc.frame_scores_per_note(logprob, win)
            res["v%d" % i].append(sc.argmax(axis=1))
        r = ref[order]
        res["song"].append(np.full(len(s), k))
        res["ref"].append(r % 12)
        res["dur"].append(s[:, 1] - s[:, 0])
        gap = np.append(s[1:, 0] - s[:-1, 1], np.inf)
        res["gap_next"].append(gap)
        # vocals f0 in the gap after the note (only gaps of 30 .. 500 ms): voiced share, class = this / next note
        z = np.load(SPLIT / "cache/rmvpe_vocals/{0}.npz".format(row["id"]))
        midi = z["midi"]
        cls = np.where(midi > 0, np.rint(midi - tuning.offset_cents / 100.0) % 12, -1)
        voiced, mcur, mnext = (np.full(len(s), np.nan) for _ in range(3))
        for j in range(len(s) - 1):
            if 0.03 <= gap[j] <= 0.5:
                a, b = int(round(s[j, 1] * 100)), int(round(s[j + 1, 0] * 100))
                c = cls[a:b]
                if len(c) == 0:
                    continue
                v = c >= 0
                voiced[j] = v.mean()
                if v.any():
                    mcur[j] = (c[v] == r[j] % 12).mean()
                    mnext[j] = (c[v] == r[j + 1] % 12).mean()
        res["gap_voiced"].append(voiced)
        res["gap_match_cur"].append(mcur)
        res["gap_match_next"].append(mnext)
        res["gap_midi_prev"].append(np.zeros(len(s)))
        print(k, row["id"], len(s), "{0:+.0f} ms".format(check.applied_s * 1000), flush=True)
    np.savez_compressed(OUT, variants=np.array([str(v) for v in VARIANTS]),
                        **{k: np.concatenate(v) for k, v in res.items()})


def report():
    z = np.load(OUT)
    names = list(z["variants"])
    song, ref, dur, gap = z["song"], z["ref"], z["dur"], z["gap_next"]
    songs = np.unique(song)
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(songs), size=(2000, len(songs)))
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 99)]


    def song_mean(x, mask=None):
        m = np.ones(len(x), bool) if mask is None else mask
        s = np.bincount(song[m], weights=x[m], minlength=len(songs))
        c = np.bincount(song[m], minlength=len(songs))
        return s, c


    print("notes", len(ref), "songs", len(songs))
    print("duration bins (s):", [(a, b, int(((dur >= a) & (dur < b)).sum())) for a, b in bins])
    base = z["v0"] == ref
    print("%-14s %7s %16s  " % ("variant (ms)", "acc", "diff [95%]") + " ".join("%14s" % ("%g-%g" % b) for b in bins))
    for i, n in enumerate(names):
        ok = z["v%d" % i] == ref
        d = ok.astype(float) - base
        s, c = song_mean(d)
        per = s / np.maximum(c, 1)
        bs = per[B].mean(axis=1)
        cells = []
        for a, b in bins:
            m = (dur >= a) & (dur < b)
            cells.append("%5.1f (%+5.2f)" % (100 * ok[m].mean(), 100 * d[m].mean()))
        print("%-14s %6.2f  %+5.2f [%+5.2f..%+5.2f]  " % (n, 100 * ok.mean(), 100 * per.mean(), 100 * np.percentile(bs, 2.5),
                                                       100 * np.percentile(bs, 97.5)) + " ".join("%14s" % x for x in cells))

    print("\nvocals f0 in the gap after a note (gaps 30 .. 500 ms, tuning corrected pitch class)")
    v, mc, mn = z["gap_voiced"], z["gap_match_cur"], z["gap_match_next"]
    ok = ~np.isnan(v)
    print("gaps", ok.sum(), "voiced share %.1f %%" % (100 * np.nanmean(v)))
    for lo, hi in [(0.03, 0.06), (0.06, 0.1), (0.1, 0.2), (0.2, 0.5)]:
        m = ok & (gap >= lo) & (gap < hi)
        mm = m & ~np.isnan(mc)
        print("  gap %3.0f-%3.0f ms: n %6d voiced %5.1f %%; voiced frames = class of this note %5.1f %%, of next note %5.1f %%"
              % (lo * 1000, hi * 1000, m.sum(), 100 * v[m].mean(), 100 * mc[mm].mean(), 100 * mn[mm].mean()))
    for a, b in bins:
        m = ok & (dur >= a) & (dur < b)
        mm = m & ~np.isnan(mc)
        print("  note %3.0f-%4.0f ms: n %6d voiced %5.1f %%; this %5.1f %%, next %5.1f %%"
              % (a * 1000, min(b, 9.99) * 1000, m.sum(), 100 * v[m].mean(), 100 * mc[mm].mean(), 100 * mn[mm].mean()))


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else main()
