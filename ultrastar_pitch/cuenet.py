#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          cuenet.py
@brief         note activity, onset, offset and note kind probabilities per 10 ms frame (automatic timing)
@author        paradigm

cuenet is a small network (1.1 M parameters: convolutions over time and a bidirectional GRU) that learned from the
community note files where notes start and end and which notes are golden, freestyle or rap notes. It reads the
separated vocals and the mix of a song (two STFTs each: 2048 points on a semitone filterbank for pitch changes,
512 points on 64 mel bands for attacks) and returns per 10 ms frame the probabilities of "a note is active", "a note
starts", "a note ends" (and with the note kind outputs: golden, freestyle, rap). Trained with dev/cuenet.py,
exported with dev/export_cuenet.py; the ONNX graph starts after the STFTs, which are computed here with numpy.
"""

import logging
import os
import sys
from typing import Optional, Sequence

import numpy as np

from .onnx_providers import configure_session_options

logger = logging.getLogger(__name__)

SR = 16000
HOP = 160                       # 10 ms frames
LONG_FFT, LONG_BINS = 2048, 536     # FFT bins below 4.2 kHz (the semitone filterbank needs no more)
SHORT_FFT, SHORT_BINS = 512, 257
CHUNK_S = 60.0                  # a song is computed in chunks of 60 s ...
MARGIN_S = 5.0                  # ... with 5 s of context on both sides (as dev/cuenet.py song_probs)
COMBO_MODEL_NAME = "cuenet_combo_2026_11_28.onnx"     # activity, onset, offset
KINDS_MODEL_NAME = "cuenet_kinds_2026_11_28.onnx"     # + golden, freestyle, rap


def binary_path(file_name: str) -> str:
    """ path of a model file shipped in binaries/ (or next to the executable of the pyinstaller build) """
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, file_name)    # pylint: disable=protected-access
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "binaries", file_name)


def stft_power(x: np.ndarray, n_fft: int, n_bins: int) -> np.ndarray:
    """ power of the first n_bins bins of a centred STFT (periodic Hann window, hop 160, reflect padding as
        torch.stft with center=True): x float [N] -> float32 [N // 160 + 1, n_bins], computed in float64 """
    pad = n_fft // 2
    if len(x) <= pad:
        raise ValueError("cuenet: {0} samples are too few for the STFT".format(len(x)))
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    y = np.pad(np.asarray(x, dtype=np.float64), pad, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::HOP]
    out = np.empty((len(frames), n_bins), dtype=np.float32)
    for k in range(0, len(frames), 2000):                   # blocks keep the temporary arrays small
        z = np.fft.rfft(frames[k:k + 2000] * window, axis=-1)[:, :n_bins]
        out[k:k + 2000] = z.real ** 2 + z.imag ** 2
    return out


class CueNet:
    """ one exported cuenet model (dual: vocals and mix) """

    def __init__(self, model_path: str, providers: Optional[Sequence[str]] = None, num_threads: int = 0):
        import onnxruntime as ort
        options = ort.SessionOptions()
        configure_session_options(options, num_threads=num_threads)
        self.model_path = model_path
        self._session = ort.InferenceSession(model_path, options,
                                             providers=list(providers or ["CPUExecutionProvider"]))
        names = {i.name for i in self._session.get_inputs()}
        if names != {"vocals_long", "vocals_short", "mix_long", "mix_short"}:
            raise ValueError("{0} is not a cuenet export (inputs {1})".format(model_path, sorted(names)))
        meta = self._session.get_modelmeta().custom_metadata_map or {}
        self.n_out = len(meta.get("outputs", "activity, onset, offset").split(","))

    def probs(self, vocals: np.ndarray, mix: np.ndarray, round_float16: bool = True,
              chunk_s: Optional[float] = None, progress=None) -> np.ndarray:
        """ probabilities [n_out, N // 160 + 1] of a song from its vocals and mix (16 kHz mono, int16 or float in
            -1 .. 1, cut to the shorter of both). round_float16 rounds them to float16 (and back), as the caches
            of the development pipeline stored them """
        n = min(len(vocals), len(mix))
        x = np.stack([np.asarray(vocals[:n]), np.asarray(mix[:n])])
        x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
        n_frames = n // HOP + 1
        out = np.zeros((self.n_out, n_frames), dtype=np.float32)
        chunk, margin = int((CHUNK_S if chunk_s is None else chunk_s) * SR), int(MARGIN_S * SR)
        pos = 0
        while pos < n:
            if progress is not None:
                progress.check()
            s, e = max(0, pos - margin), min(n, pos + chunk + margin)
            feeds = {}
            for name, sig in (("vocals", x[0, s:e]), ("mix", x[1, s:e])):
                feeds[name + "_long"] = stft_power(sig, LONG_FFT, LONG_BINS)[None]
                feeds[name + "_short"] = stft_power(sig, SHORT_FFT, SHORT_BINS)[None]
            p = self._session.run(None, feeds)[0][0]
            f0, f1 = (pos - s) // HOP, (min(n, pos + chunk) - s) // HOP
            out[:, pos // HOP:pos // HOP + (f1 - f0)] = p[:, f0:f1]
            pos += chunk
        if n_frames > 1:
            out[:, -1] = out[:, -2]
        if round_float16:
            out = out.astype(np.float16).astype(np.float32)
        return out
