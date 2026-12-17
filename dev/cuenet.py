#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          cuenet.py
@brief         cuenet: note onset / offset / activity model for the automatic timing (package 3 of the timing plan)
@author        paradigm

A small frame model (10 ms) that learns where the community files put their notes: onset, offset and "a note
is active" per frame, from the songs and labels of the pitchnet_2026 cache (dev/pitchnet_data.py: 16 kHz mix and
vocals, note times already shifted by offset_ms of label_quality.py, same train / val split as timing_eval.py).
The targets follow the annotation convention of the files (notes are often shorter than the sung sound, so a
singer has time for the next pitch), not the acoustic note boundaries: the model is meant to write files in
that style.

  train    python dev/cuenet.py train --name base [--epochs 20] [--calib]
           writes dev/results/cuenet_runs/<name>/: log.txt, history.json, best.pt (best val onset F1 at 50 ms)
  kinds    python dev/cuenet.py kinds
           writes <id>.kinds.npz next to the pitchnet cache: all notes incl. freestyle / rap and their kinds, for
           train --kinds (note kind outputs golden / freestyle / rap)
  rmvpe    python dev/cuenet.py rmvpe
           writes <id>.rmvpe.npz next to the pitchnet cache: RMVPE midi (0 = unvoiced) and confidence per 10 ms
           frame of the cached vocals, for train --pitch
  ctc      python dev/cuenet.py ctc
           writes <id>.ctc.npz next to the pitchnet cache: grouped CTC log posteriors per 20 ms frame of the cached
           vocals, for train --ctc
  analyze  python dev/cuenet.py analyze --name base
           onset recall per note category (word start, syllable, melisma, legato, duration) and false positives
  predict  python dev/cuenet.py predict --name base [--source vocals] [--split val]
           note files (text "x", 5 ms grid, pitch = RMVPE median) for timing_eval.py evaluate:
           dev/results/timing_eval/<split>/pred/cuenet_<name>_<source>/

Input: log power of two STFTs of the waveform (2048 points on a semitone filterbank 36 .. 107 for pitch changes,
512 points on 64 mel bands for attacks), computed on the GPU. Net: two 1-d convolutions over time, a two layer
bidirectional GRU, three logits per frame. Loss: binary cross entropy of the activity and of soft onset / offset
targets (Gaussian, sigma --sigma frames, peak frames weighted by --pos-weight). Decoding: peaks of the onset
probability above a threshold (at least 50 ms apart); a note ends at the next onset or where the activity falls
below 0.5 (offset peak if one comes first). --calib: after half of the epochs the label time of every training
song is re-estimated (shift -60 .. +60 ms that maximises the onset likelihood of the current model).
--pitch: four more input channels per frame from the RMVPE track of the vocals (pitch_features: voiced, confidence,
pitch relative to the local median, pitch step), meant for the melisma notes (97 % of them change the pitch); the
cached track is <id>.rmvpe.npz (train / val of the cache) or rmvpe_vocals/<id>.npz (timing_eval splits).
--ctc: four more input channels from the CTC emission of the vocals (the model timing_baseline_ctc.py --model auto
picks by #LANGUAGE): log posteriors of blank, word separator, vowels and the other characters (ctc_features), so
the model sees where phones begin; the cached features are <id>.ctc.npz (train / val of the cache) or the emission
cache emission_<model>_vocals/<id>.npy of timing_baseline_ctc.py (timing_eval splits).
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pitchnet_model import FB, N_FFT_USED  # noqa: E402  (semitone filterbank 36 .. 107)

CACHE = ROOT / "dev" / "results" / "pitchnet_cache"
LISTS = ROOT / "dev" / "lists" / "pitchnet"
RUNS = ROOT / "dev" / "results" / "cuenet_runs"
SR, HOP = 16000, 160
FRAME_S = HOP / SR
CROP_S = 8.0
CROP = int(CROP_S * SR)
N_FRAMES = CROP // HOP + 1
N_MEL = 64


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_selection(split: str, limit: int = 0) -> list:
    with open(LISTS / "selection.csv", newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == split and (CACHE / (r["id"] + ".labels.npz")).exists()]
    return rows[:limit] if limit else rows


def load_segments(sid: str, all_notes: bool = False) -> np.ndarray:
    """ note (start, end) in s of a cached song: the singable notes (':' '*') of the pitchnet cache, or with
        all_notes all notes incl. freestyle and rap (cmd_kinds) """
    if all_notes:
        with np.load(CACHE / (sid + ".kinds.npz")) as z:
            return z["segments"].astype(np.float64)
    with np.load(CACHE / (sid + ".labels.npz")) as z:
        return z["segments"].astype(np.float64)


KIND_CODES = {":": 0, "*": 1, "F": 2, "R": 3, "G": 4}
KIND_HEADS = ("gold", "free", "rap")            # extra outputs with --kinds: '*' 'G' / 'F' / 'R' 'G'


def load_kinds(sid: str) -> np.ndarray:
    with np.load(CACHE / (sid + ".kinds.npz")) as z:
        return z["kinds"].astype(np.int64)


def kind_targets(segments: np.ndarray, kinds: np.ndarray, n_frames: int) -> np.ndarray:
    """ [4, T]: golden, freestyle, rap (1 inside a note of that kind, 0 inside other notes) and the mask of the
        frames inside notes (the kind is a property of a note; frames outside notes do not count) """
    y = np.zeros((4, n_frames), dtype=np.float32)
    for (start, end), k in zip(segments, kinds):
        lo, hi = max(0, int(np.ceil(start / FRAME_S))), max(0, min(n_frames, int(np.ceil(end / FRAME_S))))
        if hi <= lo:
            continue
        y[3, lo:hi] = 1.0
        y[0, lo:hi] = float(k in (1, 4))
        y[1, lo:hi] = float(k == 2)
        y[2, lo:hi] = float(k in (3, 4))
    return y


def frame_targets(segments: np.ndarray, n_frames: int, sigma: float, shift_s: float = 0.0):
    """ (activity [T] 0/1, onset [T] soft, offset [T] soft) for frames centred at t * 10 ms """
    act = np.zeros(n_frames, dtype=np.float32)
    on = np.zeros(n_frames, dtype=np.float32)
    off = np.zeros(n_frames, dtype=np.float32)
    seg = segments + shift_s
    radius = int(np.ceil(3 * sigma)) if sigma > 0 else 0
    offs = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offs / sigma) ** 2) if sigma > 0 else np.ones(1)
    for start, end in seg:
        a, b = start / FRAME_S, end / FRAME_S
        lo, hi = int(np.ceil(a)), int(np.ceil(b))
        act[max(0, lo):max(0, min(n_frames, hi))] = 1.0
        for pos, target in ((a, on), (b, off)):
            c = int(round(pos))
            idx = c + offs
            ok = (idx >= 0) & (idx < n_frames)
            target[idx[ok]] = np.maximum(target[idx[ok]], kernel[ok])
    return act, on, off


N_PITCH = 4                     # pitch_features channels
PITCH_MARGIN = 60               # frames of context the features need on each side (local median window)


def load_pitch(path: Path) -> tuple:
    """ (midi [T], 0 = unvoiced; confidence [T]) of a cached RMVPE track """
    with np.load(path) as z:
        return z["midi"].astype(np.float32), z["conf"].astype(np.float32)


def pitch_features(midi: np.ndarray, conf: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """ [N_PITCH, hi - lo] input channels for the frames lo .. hi - 1 of a song (outside the track: zeros):
        voiced (0 / 1), RMVPE confidence, pitch relative to the median of the voiced frames within +-0.5 s (semitones
        / 12, clipped to +-1), pitch step = mean of the next 4 voiced frames - mean of the 4 frames before (/ 6,
        clipped to +-1; 0 unless all 8 frames are voiced) """
    n = len(midi)
    a, b = max(0, lo - PITCH_MARGIN), min(n, hi + PITCH_MARGIN)
    m = np.zeros(hi - lo + 2 * PITCH_MARGIN, dtype=np.float32)
    c = np.zeros_like(m)
    off = a - (lo - PITCH_MARGIN)
    if b > a:
        m[off:off + b - a] = midi[a:b]
        c[off:off + b - a] = conf[a:b]
    v = (m > 0).astype(np.float32)
    # local median of the voiced frames (window 101 frames, coarse: every 10th frame, then interpolated)
    w = 50
    L = len(m)
    centres = np.arange(0, L, 10)
    med = np.zeros(len(centres), dtype=np.float32)
    for i, t in enumerate(centres):
        seg = m[max(0, t - w):t + w + 1]
        seg = seg[seg > 0]
        med[i] = np.median(seg) if len(seg) else 0.0
    med_f = np.interp(np.arange(L), centres, med).astype(np.float32)
    rel = np.where((m > 0) & (med_f > 0), np.clip((m - med_f) / 12.0, -1.0, 1.0), 0.0)
    k = 4
    cs = np.concatenate([[0.0], np.cumsum(m * v)])
    cv = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(L)
    nxt_lo, nxt_hi = idx, np.minimum(L, idx + k)
    prv_lo, prv_hi = np.maximum(0, idx - k), idx
    nv, pv = cv[nxt_hi] - cv[nxt_lo], cv[prv_hi] - cv[prv_lo]
    ok = (nv == k) & (pv == k)
    step = np.where(ok, ((cs[nxt_hi] - cs[nxt_lo]) - (cs[prv_hi] - cs[prv_lo])) / k, 0.0)
    step = np.clip(step / 6.0, -1.0, 1.0)
    out = np.stack([v, c, rel, step]).astype(np.float32)
    return out[:, PITCH_MARGIN:PITCH_MARGIN + hi - lo]


N_CTC = 4                       # ctc_features channels: blank, word separator, vowel, consonant
CTC_FLOOR = -12.0               # floor of the grouped log posteriors
VOWELS = set("aeiouyäöüáàâéèêíìîóòôúùû")


def ctc_groups(emission: np.ndarray, labels: list) -> np.ndarray:
    """ [T, N_CTC] log posteriors of the label groups (blank incl. the MMS star, word separator '|', vowels, other
        characters) from a CTC emission [T, labels] (log posteriors, 20 ms frames); the same groups for every CTC
        model (MMS has no word separator: that channel stays at the floor) """
    groups = np.zeros(len(labels), dtype=int)
    for i, c in enumerate(labels):
        groups[i] = 0 if c in ("-", "*") else 1 if c == "|" else 2 if c.lower() in VOWELS else 3
    p = np.exp(emission.astype(np.float32))
    p[np.all(emission == 0, axis=1)] = np.eye(len(labels))[0]      # frames CTCModel.emission left unfilled (last one)
    out = np.stack([p[:, groups == g].sum(axis=1) if (groups == g).any() else np.zeros(len(p)) for g in range(N_CTC)], 1)
    return np.clip(np.log(np.maximum(out, 1e-12)), CTC_FLOOR, 0.0).astype(np.float32)


def load_ctc(path: Path) -> np.ndarray:
    """ the grouped CTC log posteriors [T (20 ms), N_CTC] of a cached song """
    with np.load(path) as z:
        return z["logp"].astype(np.float32)


def ctc_features(logp: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """ [N_CTC, hi - lo] input channels for the 10 ms frames lo .. hi - 1: the grouped CTC log posteriors / -CTC_FLOOR
        of the 20 ms emission frame whose centre is nearest (wav2vec2 frame t centred at about 20 t + 12.5 ms,
        cuenet frame i at 10 i ms); outside the emission a certain blank """
    idx = np.maximum(0, (np.arange(lo, hi) - 1) // 2)
    out = np.tile(np.array([0.0] + [CTC_FLOOR] * (N_CTC - 1), dtype=np.float32), (hi - lo, 1))
    ok = idx < len(logp)
    out[ok] = logp[idx[ok]]
    return (out.T / -CTC_FLOOR).astype(np.float32)


class SongCrops(Dataset):
    """ random crops of the cached songs with notes; remix / gain / polarity augmentation as pitchnet_train """

    def __init__(self, rows, crops_per_song=4, sigma=1.0, aug=True, seed=0, shifts=None, dual=False, kinds=False,
                 pitch=False, ctc=False):
        self.rows, self.crops_per_song, self.sigma, self.aug, self.seed = rows, crops_per_song, sigma, aug, seed
        self.dual, self.kinds, self.pitch, self.ctc = dual, kinds, pitch, ctc
        self.segments = [load_segments(r["id"], all_notes=kinds) for r in rows]
        self.kind_codes = [load_kinds(r["id"]) for r in rows] if kinds else None
        self.shifts = shifts if shifts is not None else np.zeros(len(rows))
        self.rng = None

    def __len__(self):
        return len(self.rows) * self.crops_per_song

    def __getitem__(self, index):
        if self.rng is None:
            self.rng = np.random.default_rng([self.seed, os.getpid(), index])
        rng = self.rng
        k = index % len(self.rows)
        sid, seg = self.rows[k]["id"], self.segments[k]
        mix = np.load(CACHE / (sid + ".mix.npy"), mmap_mode="r")
        vocals = np.load(CACHE / (sid + ".vocals.npy"), mmap_mode="r")
        n = min(len(mix), len(vocals))
        # crops around a random note (the song parts without singing are seen at the crop borders)
        centre = int(seg[rng.integers(len(seg)), 0] * SR) if len(seg) else n // 2
        start = int(np.clip(centre - rng.integers(CROP), 0, max(0, n - CROP)))
        start -= start % HOP                         # crop frames stay on the song's frame grid
        v = vocals[start:start + CROP].astype(np.float32) / 32768.0
        m = mix[start:start + CROP].astype(np.float32) / 32768.0
        if self.dual:
            # two channels (vocals, mix); the vocals get some of the accompaniment now and then (separation bleed)
            bleed = 0.0 if rng.random() < 0.7 else float(rng.uniform(0.0, 0.3))
            x = np.stack([v + bleed * (m - v), m])
            x = x * 10 ** (rng.uniform(-6, 6) / 20)
            if rng.random() < 0.5:
                x = -x
            if x.shape[1] < CROP:
                x = np.pad(x, ((0, 0), (0, CROP - x.shape[1])))
        elif self.aug:
            u = rng.random()
            gain_acc = 1.0 if u < 0.4 else 0.0 if u < 0.8 else float(rng.uniform(0.0, 1.5))
            x = v + gain_acc * (m - v)
            x = x * 10 ** (rng.uniform(-6, 6) / 20)
            if rng.random() < 0.5:
                x = -x
        else:
            x = v
        if x.shape[-1] < CROP:
            x = np.pad(x, (0, CROP - len(x)))
        act, on, off = frame_targets(seg - start / SR, N_FRAMES, self.sigma, self.shifts[k])
        y = np.stack([act, on, off])
        if self.kinds:
            y = np.concatenate([y, kind_targets(seg - start / SR + self.shifts[k], self.kind_codes[k], N_FRAMES)])
        out = [torch.from_numpy(np.ascontiguousarray(x))]
        if self.pitch:
            midi, conf = load_pitch(CACHE / (sid + ".rmvpe.npz"))
            out.append(torch.from_numpy(pitch_features(midi, conf, start // HOP, start // HOP + N_FRAMES)))
        if self.ctc:
            out.append(torch.from_numpy(ctc_features(load_ctc(CACHE / (sid + ".ctc.npz")), start // HOP,
                                                     start // HOP + N_FRAMES)))
        return tuple(out) + (torch.from_numpy(y),)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def mel_filterbank(n_fft=512, n_mel=N_MEL, fmin=50.0, fmax=8000.0) -> np.ndarray:
    """ triangular mel filters [n_fft // 2 + 1, n_mel] (HTK mel scale) """
    def mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    freqs = np.arange(n_fft // 2 + 1) * SR / n_fft
    pts = hz(np.linspace(mel(fmin), mel(fmax), n_mel + 2))
    fb = np.zeros((n_fft // 2 + 1, n_mel), dtype=np.float32)
    for k in range(n_mel):
        lo, c, hi = pts[k], pts[k + 1], pts[k + 2]
        fb[:, k] = np.maximum(0.0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    return fb


class CueNet(nn.Module):
    """ waveform [B, N] -> logits [B, 3, T] (activity, onset, offset), T = N // HOP + 1 """

    def __init__(self, ch=128, hidden=96, layers=2, stem2d=0, dual=False, kinds=False, pitch=False, ctc=False):
        super().__init__()
        self.stem2d, self.dual, self.pitch, self.ctc = stem2d, dual, pitch, ctc
        self.n_out = 3 + (len(KIND_HEADS) if kinds else 0)
        self.register_buffer("win_long", torch.hann_window(2048))
        self.register_buffer("win_short", torch.hann_window(512))
        self.register_buffer("fb_long", torch.from_numpy(FB[:, :N_FFT_USED].T.copy()))
        self.register_buffer("fb_short", torch.from_numpy(mel_filterbank()))
        n_in = self.fb_long.shape[1] + N_MEL
        self.norm = nn.BatchNorm1d(n_in)
        n_conv = n_in
        if dual:            # input [B, 2, N] = (vocals, mix): the features of the mix are appended
            self.norm_mix = nn.BatchNorm1d(n_in)
            n_conv += n_in
        if stem2d:
            # 2-d convolutions over (semitone bin, frame) of the semitone spectrogram: local patterns such as a
            # pitch step or glide look the same in every register (transposition equivariant), then pooled to
            # semitones and flattened
            c = stem2d
            self.stem = nn.Sequential(
                nn.Conv2d(1, c, (7, 3), padding=(3, 1)), nn.GELU(), nn.BatchNorm2d(c),
                nn.Conv2d(c, c, (7, 3), padding=(3, 1)), nn.GELU(), nn.BatchNorm2d(c),
                nn.MaxPool2d((3, 1)),
                nn.Conv2d(c, 8, (3, 5), padding=(1, 2)), nn.GELU(), nn.BatchNorm2d(8))
            n_conv += 8 * (self.fb_long.shape[1] // 3)
        if pitch:           # pitch_features of the RMVPE track [B, N_PITCH, T]
            self.norm_pitch = nn.BatchNorm1d(N_PITCH)
            n_conv += N_PITCH
        if ctc:             # ctc_features of the CTC emission [B, N_CTC, T]
            self.norm_ctc = nn.BatchNorm1d(N_CTC)
            n_conv += N_CTC
        self.conv = nn.Sequential(
            nn.Conv1d(n_conv, ch, 5, padding=2), nn.GELU(), nn.BatchNorm1d(ch),
            nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.GELU(), nn.BatchNorm1d(ch))
        self.rnn = nn.GRU(ch, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, self.n_out)

    def features(self, x):
        long = torch.stft(x, 2048, HOP, 2048, self.win_long, center=True, pad_mode="reflect", return_complex=True)
        short = torch.stft(x, 512, HOP, 512, self.win_short, center=True, pad_mode="reflect", return_complex=True)
        pl = long[:, :N_FFT_USED].abs().pow(2).transpose(1, 2) @ self.fb_long       # [B, T, 216]
        ps = short.abs().pow(2).transpose(1, 2) @ self.fb_short                     # [B, T, 64]
        f = torch.cat([torch.log(pl + 1e-8), torch.log(ps + 1e-8)], dim=2)
        return f.transpose(1, 2)                                                     # [B, F, T]

    def forward(self, x, pf=None, cf=None):
        mix = None
        if self.dual:
            x, mix = x[:, 0], x[:, 1]
        f = self.norm(self.features(x))
        parts = [f]
        if mix is not None:
            parts.append(self.norm_mix(self.features(mix)))
        if self.stem2d:
            st = self.stem(f[:, None, :self.fb_long.shape[1]])                  # [B, 8, 72, T] of the vocals
            parts.append(st.flatten(1, 2))
        if self.pitch:
            parts.append(self.norm_pitch(pf[..., :f.shape[-1]]))
        if self.ctc:
            parts.append(self.norm_ctc(cf[..., :f.shape[-1]]))
        f = torch.cat(parts, dim=1)
        h = self.conv(f)
        h, _ = self.rnn(h.transpose(1, 2))
        return self.head(h).transpose(1, 2)


def loss_fn(logits, y, pos_weight, kind_weight=1.0, kind_pos_weight=3.0):
    act = F.binary_cross_entropy_with_logits(logits[:, 0], y[:, 0])
    w = 1.0 + (pos_weight - 1.0) * y[:, 1:3]                      # weight the frames near a boundary
    bnd = F.binary_cross_entropy_with_logits(logits[:, 1:3], y[:, 1:3], weight=w)
    total = act + 2.0 * bnd
    if logits.shape[1] > 3:                                       # note kinds, only on the frames inside notes
        mask = y[:, 6:7]
        wk = mask * (1.0 + (kind_pos_weight - 1.0) * y[:, 3:6])
        kind = (F.binary_cross_entropy_with_logits(logits[:, 3:6], y[:, 3:6], reduction="none") * wk).sum() / (
            wk.sum().clamp(min=1.0))
        total = total + kind_weight * kind
    return total, act.item(), bnd.item()


@torch.no_grad()
def song_probs(net, audio: np.ndarray, device, chunk_s=60, margin_s=5, pitch=None, ctc=None) -> np.ndarray:
    """ sigmoid outputs [3 (+ 3 note kinds), T] of a whole song (int16 or float; [N], or [2, N] = vocals, mix for a dual
        model), in overlapping chunks; pitch = (midi, confidence) of the RMVPE track for a --pitch model, ctc = the
        grouped CTC log posteriors (ctc_groups) of the vocals for a --ctc model """
    if getattr(net, "pitch", False) and pitch is None:
        raise ValueError("this cuenet model needs the RMVPE track of the vocals (pitch)")
    if getattr(net, "ctc", False) and ctc is None:
        raise ValueError("this cuenet model needs the CTC emission of the vocals (ctc)")
    x = audio.astype(np.float32) / (32768.0 if audio.dtype == np.int16 else 1.0)
    n = x.shape[-1]
    T = n // HOP + 1
    out = np.zeros((getattr(net, "n_out", 3), T), dtype=np.float32)
    chunk, margin = int(chunk_s * SR), int(margin_s * SR)
    pos = 0
    while pos < n:
        s, e = max(0, pos - margin), min(n, pos + chunk + margin)
        xt = torch.from_numpy(np.ascontiguousarray(x[..., s:e])).to(device)[None]
        pf = None
        if getattr(net, "pitch", False):
            pf = torch.from_numpy(pitch_features(pitch[0], pitch[1], s // HOP, s // HOP + (e - s) // HOP + 1)).to(device)[None]
        cf = None
        if getattr(net, "ctc", False):
            cf = torch.from_numpy(ctc_features(ctc, s // HOP, s // HOP + (e - s) // HOP + 1)).to(device)[None]
        p = torch.sigmoid(net(xt, pf, cf))[0].cpu().numpy()
        f0, f1 = (pos - s) // HOP, (min(n, pos + chunk) - s) // HOP
        out[:, pos // HOP:pos // HOP + (f1 - f0)] = p[:, f0:f1]
        pos += chunk
    out[:, -1] = out[:, -2] if T > 1 else out[:, -1]
    return out


# --------------------------------------------------------------------------- #
# decoding and metrics
# --------------------------------------------------------------------------- #
def decode(probs: np.ndarray, thr=0.4, min_gap=5, act_thr=0.5, min_len=3) -> np.ndarray:
    """ notes [n, 2] (start, end in s) from the frame probabilities [3, T] """
    act, on, off = probs[:3]
    T = len(on)
    peaks = [t for t in range(1, T - 1) if on[t] >= thr and on[t] >= on[t - 1] and on[t] > on[t + 1]]
    keep = []
    for t in peaks:                                  # non-maximum suppression within min_gap frames
        if keep and t - keep[-1] < min_gap:
            if on[t] > on[keep[-1]]:
                keep[-1] = t
            continue
        keep.append(t)
    notes = []
    for i, t in enumerate(keep):
        limit = keep[i + 1] if i + 1 < len(keep) else T
        end = t + min_len
        while end < limit and act[end] >= act_thr and not (off[end] >= thr and off[end] >= off[end - 1]
                                                             and end + 1 < T and off[end] > off[end + 1]):
            end += 1
        end = min(max(end, t + min_len), limit)
        notes.append((t * FRAME_S, end * FRAME_S))
    return np.array(notes, dtype=np.float64).reshape(-1, 2)


def match_f1(ref: np.ndarray, est: np.ndarray, tol: float) -> tuple:
    """ greedy matching of sorted times (= maximum matching for a fixed window): (tp, n_ref, n_est) """
    i = j = tp = 0
    while i < len(ref) and j < len(est):
        d = est[j] - ref[i]
        if abs(d) <= tol + 1e-9:
            tp, i, j = tp + 1, i + 1, j + 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return tp, len(ref), len(est)


def f1(tp, nr, ne):
    return 2 * tp / max(1, nr + ne)


def cached_audio(sid: str, source: str) -> np.ndarray:
    """ the cached song as the model input: "vocals" / "mix" [N], "dual" [2, N] (vocals, mix), "mixmix" [2, N]
        (the mix in both channels: a dual model without separation) """
    def get(kind):
        return np.asarray(np.load(CACHE / "{0}.{1}.npy".format(sid, kind), mmap_mode="r"))
    if source in ("vocals", "mix"):
        return get(source)
    v, m = get("vocals"), get("mix")
    n = min(len(v), len(m))
    return np.stack([v[:n] if source == "dual" else m[:n], m[:n]])


def cached_aux(net, sid: str) -> dict:
    """ the side inputs of a cached song for song_probs: RMVPE track (--pitch) and grouped CTC emission (--ctc) """
    return {"pitch": load_pitch(CACHE / (sid + ".rmvpe.npz")) if getattr(net, "pitch", False) else None,
            "ctc": load_ctc(CACHE / (sid + ".ctc.npz")) if getattr(net, "ctc", False) else None}


def evaluate(net, rows, device, source="vocals", thr=0.4, probs_cache=None) -> dict:
    """ mean over songs of onset / centre F1 (50 ms) and onset+offset F1 against the cached (shifted) labels (a
        model with note kinds: against all notes, plus the F1 of the kinds of the reference notes, mean probability
        of a kind over the frames of the note >= 0.5, pooled over all songs) """
    net.eval()
    kinds = getattr(net, "n_out", 3) > 3
    res = {"on50": [], "cen50": [], "onoff": [], "frame_iou": []}
    kc = np.zeros((len(KIND_HEADS), 3))                           # tp, n_ref, n_est per kind
    for r in rows:
        if probs_cache is not None and r["id"] in probs_cache:
            p = probs_cache[r["id"]]
        else:
            p = song_probs(net, cached_audio(r["id"], source), device, **cached_aux(net, r["id"]))
            if probs_cache is not None:
                probs_cache[r["id"]] = p
        ref = load_segments(r["id"], all_notes=kinds)
        est = decode(p, thr)
        if kinds:
            codes = load_kinds(r["id"])
            for (a, b), c in zip(ref, codes):
                lo, hi = int(np.ceil(a / FRAME_S)), max(int(np.ceil(a / FRAME_S)) + 1, int(np.ceil(b / FRAME_S)))
                pk = p[3:6, lo:hi].mean(axis=1) if lo < p.shape[1] else np.zeros(3)
                truth = (c in (1, 4), c == 2, c in (3, 4))
                for h in range(len(KIND_HEADS)):
                    kc[h] += (truth[h] and pk[h] >= 0.5, truth[h], pk[h] >= 0.5)
        res["on50"].append(f1(*match_f1(ref[:, 0], est[:, 0], 0.05)))
        res["cen50"].append(f1(*match_f1(np.sort(ref.mean(1)), np.sort(est.mean(1)), 0.05)))
        # onset within 50 ms and offset within max(50 ms, 20 % of the reference duration)
        tp, i, j = 0, 0, 0
        while i < len(ref) and j < len(est):
            d = est[j, 0] - ref[i, 0]
            if abs(d) <= 0.05 + 1e-9:
                tp += int(abs(est[j, 1] - ref[i, 1]) <= max(0.05, 0.2 * (ref[i, 1] - ref[i, 0])) + 1e-9)
                i, j = i + 1, j + 1
            elif d < 0:
                j += 1
            else:
                i += 1
        res["onoff"].append(f1(tp, len(ref), len(est)))
        T = p.shape[1]
        masks = []
        for s in (ref, est):
            mk = np.zeros(T, dtype=bool)
            for a, b in s:
                mk[max(0, int(round(a / FRAME_S))):max(0, int(round(b / FRAME_S)))] = True
            masks.append(mk)
        union = (masks[0] | masks[1]).sum()
        res["frame_iou"].append((masks[0] & masks[1]).sum() / union if union else 1.0)
    out = {k: float(np.mean(v)) for k, v in res.items()}
    if kinds:
        for h, name in enumerate(KIND_HEADS):
            out["kind_" + name] = f1(int(kc[h, 0]), int(kc[h, 1]), int(kc[h, 2]))
    return out


@torch.no_grad()
def estimate_shifts(net, rows, device, max_ms=60) -> np.ndarray:
    """ per training song the label shift (s, 10 ms steps) that maximises the onset log likelihood of the model
        on the vocals (only the frames near labeled onsets count) """
    net.eval()
    shifts = np.zeros(len(rows))
    steps = np.arange(-max_ms // 10, max_ms // 10 + 1)
    for k, r in enumerate(rows):
        audio = cached_audio(r["id"], "dual" if net.dual else "vocals")
        p_on = np.clip(song_probs(net, audio, device, **cached_aux(net, r["id"]))[1], 1e-4, 1 - 1e-4)
        on_frames = np.rint(load_segments(r["id"])[:, 0] / FRAME_S).astype(int)
        scores = []
        for s in steps:
            idx = on_frames + s
            idx = idx[(idx >= 0) & (idx < len(p_on))]
            scores.append(np.log(p_on[idx]).sum())
        shifts[k] = steps[int(np.argmax(scores))] * FRAME_S
    return shifts


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    train_rows = read_selection("train", args.limit)
    if args.subset:                                     # only the training songs listed (ids of selection.csv)
        keep = {ln.strip() for ln in Path(args.subset).read_text().splitlines() if ln.strip()}
        train_rows = [r for r in train_rows if r["id"] in keep]
    val_rows = read_selection("val", args.val_limit)
    net = CueNet(args.ch, args.hidden, stem2d=args.stem2d, dual=args.dual, kinds=args.kinds, pitch=args.pitch,
                 ctc=args.ctc).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * (
        len(train_rows) * args.crops // args.batch), pct_start=0.1)
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()
    say("args {0}".format(vars(args)))
    say("train {0} songs, val {1} songs, {2} parameters".format(len(train_rows), len(val_rows), n_params))
    shifts = np.zeros(len(train_rows))
    history, best = [], -1.0
    for epoch in range(args.epochs):
        if args.calib and epoch == args.epochs // 2:
            t = time.time()
            shifts = estimate_shifts(net, train_rows, device)
            np.save(run / "shifts.npy", shifts)
            vals, counts = np.unique(np.rint(shifts * 1000).astype(int), return_counts=True)
            say("label shifts estimated in {0:.0f} s: {1}".format(time.time() - t, dict(zip(vals.tolist(), counts.tolist()))))
        ds = SongCrops(train_rows, args.crops, args.sigma, aug=True, seed=args.seed * 1000 + epoch, shifts=shifts,
                       dual=args.dual, kinds=args.kinds, pitch=args.pitch, ctc=args.ctc)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=False)
        net.train()
        t, tot, n_b = time.time(), np.zeros(3), 0
        for batch in dl:
            x, y = batch[0].to(device, non_blocking=True), batch[-1].to(device, non_blocking=True)
            pf = batch[1].to(device, non_blocking=True) if args.pitch else None
            cf = batch[1 + int(args.pitch)].to(device, non_blocking=True) if args.ctc else None
            loss, la, lb = loss_fn(net(x, pf, cf), y, args.pos_weight, args.kind_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += (loss.item(), la, lb)
            n_b += 1
        t_train = time.time() - t
        cache = {}
        src = "dual" if args.dual else "vocals"     # logged as "vocals"; "mix" = without separation
        m = {thr: evaluate(net, val_rows, device, src, thr, cache) for thr in (0.2, 0.3, 0.4, 0.5)}
        thr_best = max(m, key=lambda k: m[k]["on50"])
        mm = evaluate(net, val_rows, device, "mixmix" if args.dual else "mix", thr_best)
        entry = {"epoch": epoch + 1, "loss": tot[0] / n_b, "act": tot[1] / n_b, "bnd": tot[2] / n_b,
                 "thr": thr_best, **{"vocals_" + k: v for k, v in m[thr_best].items()},
                 **{"mix_" + k: v for k, v in mm.items()}, "seconds": t_train}
        history.append(entry)
        say("epoch {epoch:2d} loss {loss:.4f} (act {act:.4f} bnd {bnd:.4f}) | vocals thr {thr} on50 {vocals_on50:.3f} "
            "cen50 {vocals_cen50:.3f} onoff {vocals_onoff:.3f} iou {vocals_frame_iou:.3f} | mix on50 {mix_on50:.3f} "
            "cen50 {mix_cen50:.3f} | {seconds:.0f} s".format(**entry)
            + ("" if not args.kinds else " | kinds F1 gold {0:.3f} free {1:.3f} rap {2:.3f}".format(
                entry["vocals_kind_gold"], entry["vocals_kind_free"], entry["vocals_kind_rap"])))
        if entry["vocals_on50"] > best:
            best = entry["vocals_on50"]
            torch.save({"model": net.state_dict(), "args": vars(args), "epoch": epoch + 1, "thr": thr_best},
                       run / "best.pt")
        (run / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    say("best vocals on50 {0:.3f}".format(best))


def load_net(name, device):
    ck = torch.load(RUNS / name / "best.pt", map_location=device, weights_only=False)
    a = ck["args"]
    net = CueNet(a["ch"], a["hidden"], stem2d=a.get("stem2d", 0), dual=a.get("dual", False),
                 kinds=a.get("kinds", False), pitch=a.get("pitch", False), ctc=a.get("ctc", False)).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, ck


def cmd_predict(args):
    sys.path.insert(0, str(HERE))
    from timing_eval import Song, read_manifest, write_note_file
    from timing_baseline_ctc import load_audio
    device = torch.device(args.device)
    net, ck = load_net(args.name, device)
    thr = args.thr if args.thr else ck["thr"]
    split_dir = ROOT / "dev" / "results" / "timing_eval" / args.split
    dest = split_dir / "pred" / "cuenet_{0}_{1}".format(args.name, args.source)
    probs_dir = split_dir / "cache" / "cuenet_{0}_{1}".format(args.name, args.source)
    probs_dir.mkdir(parents=True, exist_ok=True)
    beat_ms = 5.0
    ctc_models = {}
    for row in read_manifest(split_dir):
        if not row.get("audio"):                         # no audio file next to the note file
            print("skipped {0}: no audio".format(row["id"]), flush=True)
            continue
        audio = load_audio(row, "vocals" if args.source == "dual" else args.source, split_dir / "cache" / "audio",
                           args.separator)
        if args.source == "dual":
            mix = load_audio(row, "mix", split_dir / "cache" / "audio", args.separator)
            n = min(len(audio), len(mix))
            audio = np.stack([audio[:n], mix[:n]])
        pitch = None
        if net.pitch:
            from timing_baseline_ctc import rmvpe_track
            pitch = rmvpe_track(row, "vocals", split_dir, args.separator)
        ctc = split_ctc(row, split_dir, args.separator, args.device, ctc_models) if net.ctc else None
        p = song_probs(net, audio, device, pitch=pitch, ctc=ctc)
        np.save(probs_dir / (row["id"] + ".npy"), p.astype(np.float16))
        notes_s = decode(p, thr)
        if len(notes_s) == 0:
            continue
        midi = np.load(split_dir / "cache" / "rmvpe_vocals" / (row["id"] + ".npz"))["midi"]
        gap = float(round(notes_s[0, 0] * 1000.0))
        notes, prev = [], 0
        for a, b in notes_s:
            seg = midi[int(a * 100):int(b * 100) + 1]
            seg = seg[seg > 0]
            pitch = int(round(float(np.median(seg)))) - 60 if len(seg) else 0
            b0 = max(prev, int(round((a * 1000.0 - gap) / beat_ms)))
            b1 = max(b0 + 1, int(round((b * 1000.0 - gap) / beat_ms)))
            notes.append({"kind": ":", "beat": b0, "length": b1 - b0, "pitch": pitch, "text": "x", "line": 0})
            prev = b1
        write_note_file(dest / (row["id"] + ".txt"), Song(row["path"]).header_lines, 15000.0 / beat_ms, gap, notes)
    print("wrote", dest, "threshold", thr)


def split_ctc(row: dict, split_dir: Path, separator: str, device: str, models: dict) -> np.ndarray:
    """ grouped CTC log posteriors of the vocals of a timing_eval song: the emission cache of timing_baseline_ctc.py
        (model by #LANGUAGE as --model auto), computed and cached if missing """
    from timing_baseline_ctc import CTCModel, label_index, load_audio, model_for
    mname = model_for(row["language"], "auto")
    epath = split_dir / "cache" / "emission_{0}_vocals".format(mname) / (row["id"] + ".npy")
    if epath.exists():
        emission = np.load(epath).astype(np.float32)
    else:
        if mname not in models:
            models[mname] = CTCModel(mname, device)
        emission = models[mname].emission(load_audio(row, "vocals", split_dir / "cache" / "audio", separator))
        epath.parent.mkdir(parents=True, exist_ok=True)
        np.save(epath, emission.astype(np.float16))
    return ctc_groups(emission, list(label_index(mname)))


def cmd_ctc(args):
    """ <id>.ctc.npz for every cached song (train and val): grouped CTC log posteriors (ctc_groups) of the cached
        vocals, CTC model by #LANGUAGE as timing_baseline_ctc.py --model auto """
    import logging
    logging.disable(logging.WARNING)
    from timing_eval import Song, language_code
    from timing_baseline_ctc import CTCModel, model_for
    with open(LISTS / "selection.csv", newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if (CACHE / (r["id"] + ".labels.npz")).exists()]
    models, done, t, used = {}, 0, time.time(), {}
    for r in rows:
        out = CACHE / (r["id"] + ".ctc.npz")
        if out.exists():
            continue
        try:
            lang = language_code(str(Song(r["path"]).meta.get("#LANGUAGE", "")))
        except Exception:
            lang = "unknown"
        mname = model_for(lang, "auto")
        if mname not in models:
            models[mname] = CTCModel(mname, args.device)
        audio = np.load(CACHE / (r["id"] + ".vocals.npy")).astype(np.float32) / 32768.0
        logp = ctc_groups(models[mname].emission(audio), models[mname].labels)
        np.savez_compressed(out, logp=logp.astype(np.float16), model=mname)
        used[mname] = used.get(mname, 0) + 1
        done += 1
        if done % 100 == 0:
            print("{0} songs, {1:.0f} s, models {2}".format(done, time.time() - t, used), flush=True)
    print("ctc features written for {0} songs, models {1}".format(done, used))


def cmd_kinds(args):
    """ <id>.kinds.npz for every cached song: all notes (incl. freestyle / rap) as (start, end) in s with the same
        offset as the pitchnet cache labels, and their kinds (KIND_CODES) """
    import logging
    logging.disable(logging.WARNING)
    from timing_eval import Song
    with open(LISTS / "selection.csv", newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if (CACHE / (r["id"] + ".labels.npz")).exists()]
    worst, done, failed = 0.0, 0, 0
    for r in rows:
        try:
            song = Song(r["path"])
        except Exception:
            failed += 1
            continue
        with np.load(CACHE / (r["id"] + ".labels.npz")) as z:
            offset_s, cached = float(z["offset_s"]), z["segments"].astype(np.float64)
        dur = len(np.load(CACHE / (r["id"] + ".mix.npy"), mmap_mode="r")) / SR
        seg = np.array([(n["t0"] + offset_s, n["t1"] + offset_s) for n in song.notes], dtype=np.float64).reshape(-1, 2)
        kinds = np.array([KIND_CODES.get(n["kind"], 0) for n in song.notes], dtype=np.int8)
        inside = (seg[:, 0] >= 0) & (seg[:, 1] <= dur)
        seg, kinds = seg[inside], kinds[inside]
        sing = seg[np.isin(kinds, (0, 1))]
        if len(sing) == len(cached) and len(sing):        # the same singable notes as the cache labels
            worst = max(worst, float(np.abs(sing - cached).max()))
        np.savez(CACHE / (r["id"] + ".kinds.npz"), segments=seg.astype(np.float32), kinds=kinds)
        done += 1
    print("kinds written for {0} songs ({1} failed); largest difference to the cached singable notes {2:.4f} s".format(
        done, failed, worst))


def cmd_rmvpe(args):
    """ <id>.rmvpe.npz for every cached song (train and val): RMVPE midi and confidence of the cached vocals, the same
        decoding as timing_baseline_ctc.rmvpe_track (threshold 0.15) """
    sys.path.insert(0, str(ROOT))
    from ultrastar_pitch import rmvpe
    with open(LISTS / "selection.csv", newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if (CACHE / (r["id"] + ".labels.npz")).exists()]
    model = rmvpe.Rmvpe(gpu=args.device != "cpu")
    done, t = 0, time.time()
    for r in rows:
        out = CACHE / (r["id"] + ".rmvpe.npz")
        if out.exists():
            continue
        audio = np.load(CACHE / (r["id"] + ".vocals.npy")).astype(np.float32) / 32768.0
        f0, conf = rmvpe.decode_salience(model.salience(audio), threshold=0.15)
        midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
        np.savez_compressed(out, midi=midi.astype(np.float16), conf=conf.astype(np.float16))
        done += 1
        if done % 100 == 0:
            print("{0} songs, {1:.0f} s".format(done, time.time() - t), flush=True)
    print("rmvpe tracks written for {0} songs".format(done))


def cmd_analyze(args):
    """ onset recall at 50 ms per note category on the val songs (cached labels) and the share of false positives """
    import logging
    logging.disable(logging.WARNING)
    sys.path.insert(0, str(ROOT))
    from ultrastar_pitch.project_parser import ProjectParser
    device = torch.device(args.device)
    net, ck = load_net(args.name, device)
    thr = args.thr if args.thr else ck["thr"]
    cats = ["all", "word start", "syllable in word", "melisma (~)", "after a pause", "legato", "first of line",
            "< 100 ms", "100 - 200 ms", ">= 200 ms"]
    cnt = {c: [0, 0] for c in cats}
    fp = [0, 0]
    for r in read_selection("val"):
        parser = ProjectParser()
        parser.load_note_file(r["path"])
        sing, seg = parser.singable, load_segments(r["id"])
        if len(sing) != len(seg):                     # notes outside the audio were dropped from the cache
            continue
        audio = cached_audio(r["id"], args.source)
        est = decode(song_probs(net, audio, device, **cached_aux(net, r["id"])), thr)[:, 0]
        ref = seg[:, 0]
        matched, used = np.zeros(len(ref), bool), np.zeros(len(est), bool)
        i = j = 0
        while i < len(ref) and j < len(est):
            d = est[j] - ref[i]
            if abs(d) <= 0.05 + 1e-9:
                matched[i] = used[j] = True
                i, j = i + 1, j + 1
            elif d < 0:
                j += 1
            else:
                i += 1
        fp[0] += int((~used).sum())
        fp[1] += len(est)
        gaps = np.insert(seg[1:, 0] - seg[:-1, 1], 0, 9.0)
        texts = [str(x["text"]) for x in sing]
        for k in range(len(ref)):
            t, dur = texts[k], seg[k, 1] - seg[k, 0]
            keys = ["all", "after a pause" if gaps[k] > 0.02 else "legato",
                    "< 100 ms" if dur < 0.1 else "100 - 200 ms" if dur < 0.2 else ">= 200 ms"]
            if t.lstrip().startswith("~"):
                keys.append("melisma (~)")
            elif k == 0 or t.startswith(" ") or texts[k - 1].endswith(" "):
                keys.append("word start")
            else:
                keys.append("syllable in word")
            if k == 0 or sing[k]["phrase"] != sing[k - 1]["phrase"]:
                keys.append("first of line")
            for c in keys:
                cnt[c][0] += int(matched[k])
                cnt[c][1] += 1
    print("run {0}, source {1}, threshold {2}".format(args.name, args.source, thr))
    for c in cats:
        m, n = cnt[c]
        print("  {0:18s} n {1:6d}  recall at 50 ms {2:5.1f} %".format(c, n, 100.0 * m / max(1, n)))
    print("  false positives: {0:.1f} % of the predicted onsets".format(100.0 * fp[0] / max(1, fp[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--crops", type=int, default=4, help="crops per song and epoch")
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--ch", type=int, default=128)
    t.add_argument("--hidden", type=int, default=96)
    t.add_argument("--stem2d", type=int, default=0, help="channels of a 2-d convolution stem on the semitone "
                   "spectrogram (0 = none)")
    t.add_argument("--dual", action="store_true", help="two input channels: vocals and mix")
    t.add_argument("--sigma", type=float, default=1.0, help="frames, width of the soft onset / offset targets")
    t.add_argument("--pos-weight", type=float, default=5.0)
    t.add_argument("--kinds", action="store_true", help="learn all notes incl. freestyle / rap and three note kind "
                   "outputs (golden, freestyle, rap); needs the kinds cache (cmd kinds)")
    t.add_argument("--kind-weight", type=float, default=1.0)
    t.add_argument("--pitch", action="store_true", help="four more inputs from the RMVPE track of the vocals "
                   "(pitch_features); needs the RMVPE cache (cmd rmvpe)")
    t.add_argument("--ctc", action="store_true", help="four more inputs from the CTC emission of the vocals "
                   "(ctc_features: blank, word separator, vowel, consonant); needs the CTC cache (cmd ctc)")
    t.add_argument("--calib", action="store_true", help="re-estimate the label shift per song after half of the epochs")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--val-limit", type=int, default=0)
    t.add_argument("--subset", default="", help="file with the selection.csv ids of the training songs to use "
                   "(plan A6: half-split models for out-of-fold onset probabilities)")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    p = sub.add_parser("predict")
    p.add_argument("--name", required=True)
    p.add_argument("--source", default="vocals", choices=["vocals", "mix", "dual"])
    p.add_argument("--split", default="val")
    p.add_argument("--thr", type=float, default=0.0, help="onset threshold (default: the one chosen on val)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--separator", default=str(ROOT / "models" / "htdemucs_vocals.onnx"))
    sub.add_parser("kinds")
    r = sub.add_parser("rmvpe")
    r.add_argument("--device", default="cuda")
    c = sub.add_parser("ctc")
    c.add_argument("--device", default="cuda")
    a = sub.add_parser("analyze")
    a.add_argument("--name", required=True)
    a.add_argument("--source", default="vocals", choices=["vocals", "mix", "dual", "mixmix"])
    a.add_argument("--thr", type=float, default=0.0)
    a.add_argument("--device", default="cuda")
    args = ap.parse_args()
    {"train": cmd_train, "predict": cmd_predict, "analyze": cmd_analyze, "kinds": cmd_kinds,
     "rmvpe": cmd_rmvpe, "ctc": cmd_ctc}[args.cmd](args)


if __name__ == "__main__":
    main()
