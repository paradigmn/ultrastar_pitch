#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          classification.py
@brief         determine the pitch by analysing the provided data
@author        paradigm

Two kinds of models are supported, told apart by the name of the onnx input:
  "spec"   pitchnet_2026_12_29 (the default, binaries/): 3-window multiscale (64 / 128 / 256 ms)
           standardised log-frequency spectrograms [1, 3, T, 216] (multiscale_spectrogram), returning
           per-frame log probabilities of the 12 pitch classes, voicing logit, and 72-semitone
           octave-register mean & variance (predict_frames_rich); stem_ch=48, ch=96, trained on
           SC-Former vocals + mix with short-note frame weighting (dev/results/audit_2026-12-27).
  "power"  legacy 128 ms single-window frame models (e.g. pitchnet_2026_12_12): power spectrum
           [1, T, 536] -> (logprob, voicing).
  "mdct"   pitchnet_2020_12_14 (the model of the 1.x versions, kept in binaries/ for comparisons,
           --pitchnet-model): one feature vector per audio window of a note (AudioPreprocessor),
           probabilities of the 12 pitch classes per window (predict)
"""

import os
import sys
import logging
import numpy as np
import onnxruntime as rt
import scipy.fft

from .onnx_providers import configure_session_options, default_cpu_threads, default_providers, log_device

MODEL_NAME = "pitchnet_2026_12_29.onnx"
LOGGER = logging.getLogger(__name__)

# front end of the frame models (the same numbers as dev/pitchnet_model.py)
FRAME_SR = 16000
FRAME_N_FFT = 2048              # 128 ms Hann window (legacy "power" model)
FRAME_HOP = 160                 # 10 ms
FRAME_FFT_BINS = 536            # FFT bins below 4.2 kHz, the input of the legacy "power" model
FRAME_TUNING_MAX = 100.0        # cents: largest tuning offset shift_power corrects ...
FRAME_FFT_BINS_TUNING = int(np.ceil(FRAME_FFT_BINS * 2.0 ** (FRAME_TUNING_MAX / 1200.0))) + 2   # ... with these bins
FRAME_CHUNK = 2000              # frames per onnx call ...
FRAME_MARGIN = 100              # ... with this margin on both sides, dropped afterwards
MULTISCALE_WINDOWS = (1024, 2048, 4096)     # 64, 128, 256 ms Hann windows of pitchnet_2026_12_29
_LOG_FB_CACHE = {}


def _log_filterbank(n_fft: int):
    """ (fb_T [n_used, 216] float32, n_used int): triangular log-frequency filterbank (3 bins/semitone, C2..B7) """
    cached = _LOG_FB_CACHE.get(n_fft)
    if cached is not None:
        return cached
    n_bins = 72 * 3
    midi = 36 + np.arange(n_bins) / 3.0
    centres = 440.0 * 2.0 ** ((midi - 69.0) / 12.0)
    fft_freqs = np.arange(n_fft // 2 + 1) * FRAME_SR / n_fft
    df = FRAME_SR / n_fft
    step = 2.0 ** (1.0 / 36.0)
    fb = np.zeros((n_bins, n_fft // 2 + 1), dtype=np.float64)
    for k, c in enumerate(centres):
        lo = min(c / step, c - df)
        hi = max(c * step, c + df)
        w = np.maximum(0.0, np.minimum((fft_freqs - lo) / (c - lo), (hi - fft_freqs) / (hi - c)))
        fb[k] = w / max(float(w.sum()), 1e-9)
    n_used = int(np.max(np.nonzero(fb.sum(axis=0))[0])) + 1
    result = (fb[:, :n_used].T.astype(np.float32).copy(), n_used)
    _LOG_FB_CACHE[n_fft] = result
    return result


def multiscale_spectrogram(audio: np.ndarray, tuning_cents: float = 0.0, chunk: int = 2048) -> np.ndarray:
    """ float32 waveform [N] (-1 .. 1) -> [3, T, 216] standardised log-frequency spectrograms for the
        64, 128 and 256 ms Hann windows, T = N // FRAME_HOP + 1, tuning corrected in the spectrum """
    audio = np.asarray(audio, dtype=np.float32)
    n_frames = len(audio) // FRAME_HOP + 1
    cents = float(np.clip(tuning_cents, -FRAME_TUNING_MAX, FRAME_TUNING_MAX)) if tuning_cents else 0.0
    views = []
    for w in MULTISCALE_WINDOWS:
        nf = max(w, 2048)
        pad = nf // 2
        a = audio if len(audio) > pad else np.pad(audio, (0, pad + 1 - len(audio)))
        x = np.concatenate([a[pad:0:-1], a, a[-2:-pad - 2:-1]]).astype(np.float32)
        n = 1 + (len(x) - nf) // FRAME_HOP
        frames = np.lib.stride_tricks.as_strided(x, (n, nf), (x.strides[0] * FRAME_HOP, x.strides[0]))
        win_small = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(w) / w)).astype(np.float32)
        win_en = float((win_small ** 2).sum())
        if w < nf:
            left = (nf - w) // 2
            win = np.zeros(nf, dtype=np.float32)
            win[left:left + w] = win_small
        else:
            win = win_small
        fb_t, n_used = _log_filterbank(nf)
        n_freq = nf // 2 + 1
        if abs(cents) > 1e-6:
            n_bins = min(n_freq, int(np.ceil(n_used * 2.0 ** (FRAME_TUNING_MAX / 1200.0))) + 2)
        else:
            n_bins = n_used
        power = np.empty((n, n_bins), dtype=np.float32)
        fft_workers = default_cpu_threads()
        for s in range(0, n, chunk):
            sp = scipy.fft.rfft(frames[s:s + chunk] * win, axis=1, workers=fft_workers)[:, :n_bins]
            power[s:s + chunk] = sp.real ** 2 + sp.imag ** 2
        if abs(cents) > 1e-6:
            power = shift_power(power, cents, n_out=n_used)
        P = (power @ fb_t) * np.float32(768.0 / win_en)
        db = 10.0 * np.log10(P + 1e-10)
        m = db.mean(axis=-1, keepdims=True)
        std = np.sqrt(((db - m) ** 2).mean(axis=-1, keepdims=True))
        views.append(((db - m) / (std + 1.0))[:n_frames].astype(np.float32))
    return np.stack(views, axis=0)


def power_spectrogram(audio: np.ndarray, chunk: int = 2048, n_bins: int = FRAME_FFT_BINS) -> np.ndarray:
    """ float32 waveform [N] (-1 .. 1) -> power of the first n_bins (FRAME_FFT_BINS) FFT bins per 10 ms frame
        [T, n_bins], T = N // FRAME_HOP + 1, frame t centred at t * 10 ms (reflect padded, periodic
        Hann window, like torch.stft(center=True) in the training) """
    pad = FRAME_N_FFT // 2
    if len(audio) <= pad:   # the reflect padding needs pad + 1 samples (64 ms)
        audio = np.pad(audio, (0, pad + 1 - len(audio)))
    x = np.concatenate([audio[pad:0:-1], audio, audio[-2:-pad - 2:-1]]).astype(np.float32)
    n = 1 + (len(x) - FRAME_N_FFT) // FRAME_HOP
    frames = np.lib.stride_tricks.as_strided(x, (n, FRAME_N_FFT), (x.strides[0] * FRAME_HOP, x.strides[0]))
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME_N_FFT) / FRAME_N_FFT)).astype(np.float32)
    out = np.empty((n, n_bins), dtype=np.float32)
    fft_workers = default_cpu_threads()
    for s in range(0, n, chunk):
        spec = scipy.fft.rfft(frames[s:s + chunk] * window, axis=1, workers=fft_workers)[:, :n_bins]
        out[s:s + chunk] = spec.real ** 2 + spec.imag ** 2
    return out


def shift_power(power: np.ndarray, cents: float, n_out: int = FRAME_FFT_BINS) -> np.ndarray:
    """ tuning correction in the frequency domain: power spectrum [T, n_in] of a song that is `cents` sharp
        (negative: flat) -> the power spectrum of the same song in tune [T, n_out]. Bin k of the result is
        read at bin k * 2^(cents / 1200) of the input (linear interpolation), which is what resampling the
        audio does to the spectrum, without touching the time axis; n_in must reach that bin
        (power_spectrogram(..., n_bins=FRAME_FFT_BINS_TUNING) for up to FRAME_TUNING_MAX cents) """
    src = np.arange(n_out) * 2.0 ** (float(cents) / 1200.0)
    i0 = np.clip(np.floor(src).astype(int), 0, power.shape[1] - 2)
    frac = np.clip(src - i0, 0.0, 1.0).astype(np.float32)
    return power[:, i0] * (1.0 - frac) + power[:, i0 + 1] * frac


class PitchClassifier:
    """ determines pitch by a trained neuronal network """

    def __init__(self, model: str = None):
        """ load and init onnx model """
        sess_options = rt.SessionOptions()
        # sequential + low-memory + bounded threads (avoids huge ORT_PARALLEL arenas & UI freezes)
        configure_session_options(sess_options)
        # optimize graph at runtime
        sess_options.graph_optimization_level = (
            rt.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        providers = default_providers()
        if model:
            # load model from external source
            self.sess = rt.InferenceSession(model, sess_options, providers=providers)
        elif getattr(sys, "frozen", False):
            # load tmodel from meipass (pyinstaller)
            self.sess = rt.InferenceSession(
                os.path.join(sys._MEIPASS, MODEL_NAME),
                sess_options,
                providers=providers,
            )
        else:
            # load models from binary folder
            self.sess = rt.InferenceSession(
                os.path.join(os.path.dirname(__file__), "binaries", MODEL_NAME),
                sess_options,
                providers=providers,
            )
        self.input_name = self.sess.get_inputs()[0].name
        # multiscale frame model ("spec") or legacy single-window frame model ("power")
        self.multiscale = self.input_name == "spec"
        self.frame_based = self.input_name in ("spec", "power")
        self.model_name = os.path.basename(model) if model else MODEL_NAME
        log_device(LOGGER, self.model_name, self.sess, providers)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """ predict pitch probabilities from a given feature set (batch_size, feature_size) """
        if self.frame_based:
            raise ValueError("{0} is a frame model, use predict_frames".format(self.model_name))
        return self.sess.run(None, {self.input_name: X.astype(np.float32)})[0]

    def predict_frames_rich(self, samples: np.ndarray, tuning_cents: float = 0.0):
        """ 16 kHz int16 (or float -1 .. 1) samples -> (logprob [T, 12], voicing [T], reg_mean [T] or None,
            reg_var [T] or None); reg_mean / reg_var are returned by multiscale ("spec") models """
        audio = samples.astype(np.float32) / (32768.0 if samples.dtype.kind == "i" else 1.0)
        if self.multiscale:
            return self.predict_spec(multiscale_spectrogram(audio, tuning_cents))
        if not tuning_cents:
            lp, v = self.predict_power(power_spectrogram(audio))
            return lp, v, None, None
        cents = float(np.clip(tuning_cents, -FRAME_TUNING_MAX, FRAME_TUNING_MAX))
        lp, v = self.predict_power(shift_power(power_spectrogram(audio, n_bins=FRAME_FFT_BINS_TUNING), cents))
        return lp, v, None, None

    def predict_frames(self, samples: np.ndarray, tuning_cents: float = 0.0):
        """ 16 kHz int16 (or float -1 .. 1) samples of the whole song -> (log probabilities of the 12 pitch
            classes per 10 ms frame [T, 12], voicing probability per frame [T]); the song is run in chunks
            with a margin, so the memory stays small and long songs give the same result as short ones.
            tuning_cents: tuning offset of the song (e.g. the RMVPE estimate), corrected in the spectrum """
        lp, v, _, _ = self.predict_frames_rich(samples, tuning_cents)
        return lp, v

    def predict_spec(self, spec: np.ndarray):
        """ predict_frames_rich on precomputed multiscale_spectrogram [3, T, 216] """
        if not self.multiscale:
            raise ValueError("{0} is not a multiscale frame model".format(self.model_name))
        spec = spec[None]
        n = spec.shape[2]
        logprob, voicing, rmean, rvar = [], [], [], []
        pos = 0
        while pos < n:
            start, end = max(0, pos - FRAME_MARGIN), min(n, pos + FRAME_CHUNK + FRAME_MARGIN)
            lp, v, rm, rv = self.sess.run(None, {self.input_name: spec[:, :, start:end]})
            keep = slice(pos - start, pos - start + min(FRAME_CHUNK, n - pos))
            logprob.append(lp[0, keep])
            voicing.append(v[0, keep])
            rmean.append(rm[0, keep])
            rvar.append(rv[0, keep])
            pos += FRAME_CHUNK
        voicing = np.concatenate(voicing)
        return (
            np.concatenate(logprob),
            1.0 / (1.0 + np.exp(-voicing)),
            np.concatenate(rmean),
            np.concatenate(rvar),
        )

    def predict_power(self, power: np.ndarray):
        """ predict_frames on a precomputed power_spectrogram [T, FRAME_FFT_BINS] (several models on one song) """
        if self.input_name != "power":
            raise ValueError("{0} is not a legacy power-spectrum frame model".format(self.model_name))
        power = power[None]
        n = power.shape[1]
        logprob, voicing = [], []
        pos = 0
        while pos < n:
            start, end = max(0, pos - FRAME_MARGIN), min(n, pos + FRAME_CHUNK + FRAME_MARGIN)
            lp, v = self.sess.run(None, {self.input_name: power[:, start:end]})
            keep = slice(pos - start, pos - start + min(FRAME_CHUNK, n - pos))
            logprob.append(lp[0, keep])
            voicing.append(v[0, keep])
            pos += FRAME_CHUNK
        voicing = np.concatenate(voicing)
        return np.concatenate(logprob), 1.0 / (1.0 + np.exp(-voicing))

    @staticmethod
    def frame_scores_per_note(logprob: np.ndarray, segments) -> np.ndarray:
        """ log of the mean probability per note [n, 12]: the frame probabilities are summed over the frames
            whose centre lies inside the note (start, end in seconds), as the tool does for RMVPE """
        prob = np.exp(logprob.astype(np.float64))
        cs = np.vstack([np.zeros((1, 12)), np.cumsum(prob, axis=0)])
        arr = np.asarray(segments, dtype=np.float64).reshape(-1, 2)
        frame_s = FRAME_HOP / FRAME_SR
        lo = np.clip(np.rint(arr[:, 0] / frame_s).astype(int), 0, len(prob))
        hi = np.clip(np.rint(arr[:, 1] / frame_s).astype(int), 0, len(prob))
        hi = np.maximum(hi, np.minimum(lo + 1, len(prob)))
        lo = np.minimum(lo, hi - 1)
        summed = cs[hi] - cs[lo]
        return np.log(summed / np.maximum(summed.sum(axis=1, keepdims=True), 1e-9) + 1e-6)

    @staticmethod
    def pool_rich_notes(logprob: np.ndarray, voicing: np.ndarray, reg_mean: np.ndarray, reg_var: np.ndarray,
                        segments):
        """ pool frame arrays to per-note (logp [N,12], voicing [N], entropy [N], stability [N],
            normalised octave-register mean [N], normalised register std [N]) for ContextNetV2 """
        prob = np.exp(logprob.astype(np.float64))
        voic = np.asarray(voicing, dtype=np.float64)
        rmean = np.asarray(reg_mean, dtype=np.float64)
        rvar = np.asarray(reg_var, dtype=np.float64)
        arr = np.asarray(segments, dtype=np.float64).reshape(-1, 2)
        L = len(prob)
        frame_s = FRAME_HOP / FRAME_SR
        lo = np.clip(np.rint(arr[:, 0] / frame_s).astype(int), 0, L)
        hi = np.clip(np.rint(arr[:, 1] / frame_s).astype(int), 0, L)
        hi = np.maximum(hi, np.minimum(lo + 1, L))
        lo = np.minimum(lo, hi - 1)
        cnt = np.maximum(hi - lo, 1).astype(np.float64)

        cp = np.vstack([np.zeros((1, 12)), np.cumsum(prob, axis=0)])
        u = cp[hi] - cp[lo]
        p = u / np.maximum(u.sum(axis=1, keepdims=True), 1e-9)
        lp = np.log(p + 1e-6)

        cv = np.concatenate([[0.0], np.cumsum(voic)])
        nv = (cv[hi] - cv[lo]) / cnt

        cf = np.concatenate([[0.0], np.cumsum(prob.max(axis=1))])
        nstab = (cf[hi] - cf[lo]) / cnt

        nent = -(p * np.log(p + 1e-9)).sum(axis=1) / np.log(12.0)

        crm = np.concatenate([[0.0], np.cumsum(rmean)])
        crm2 = np.concatenate([[0.0], np.cumsum(rmean ** 2 + rvar)])
        nrm = (crm[hi] - crm[lo]) / cnt
        nrv = np.maximum((crm2[hi] - crm2[lo]) / cnt - nrm ** 2, 0.0)
        return (
            lp.astype(np.float32),
            nv.astype(np.float32),
            nent.astype(np.float32),
            nstab.astype(np.float32),
            ((nrm - 36.0) / 36.0).astype(np.float32),
            (np.sqrt(nrv) / 12.0).astype(np.float32),
        )
