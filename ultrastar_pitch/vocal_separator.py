#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          vocal_separator.py
@brief         isolate the vocals of a song with an exported HTDemucs (Demucs v4) onnx model
@author        paradigm

Two kinds of model files are supported, both exported with dev/export_demucs_vocals.py:
  - one input `input` (1, 2, N): the whole HTDemucs including its STFT and inverse STFT, output (1, S, 2, N) with
    S stems (with --vocals-only one, the vocals channel is found automatically, see VocalSeparator); this is
    htdemucs_vocals.onnx of the release models-v1;
  - two inputs `input` (1, 2, N) and `spec` (1, 2, 2048, T, 2) (--no-stft): the network without the STFT, which is
    computed here with numpy (stft / istft, the conventions of HTDemucs._spec / _ispec); outputs `spec_out`
    (1, S, 2, 2048, T, 2) and `time_out` (1, S, 2, N), the vocals are time_out + istft(spec_out). Same weights,
    smaller file (htdemucs_vocals_nostft_2026_12_15.onnx of the release models-v3) and a bit faster on the CPU.
The input has a fixed length (7.8 s, 44.1 kHz, stereo), longer songs are processed in overlapping chunks, which
are blended with a triangular window (same scheme as demucs.apply.apply_model with shifts=0). The default overlap
0.02 (a crossfade of 0.16 s) needs about a quarter less time than the 0.25 of demucs and of ultrastar_pitch 2.0.0;
measured on 249 songs, the timing and pitch results stay within the noise of the 0.25 setting (dev/README.md).
Only numpy and onnxruntime are needed, torch isn't.
"""

import logging
import os
import sys
from typing import Callable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

from .model_files import VOCAL_MODEL_ENV_VAR as MODEL_ENV_VAR, VOCAL_MODEL_FILE_NAMES as MODEL_FILE_NAMES, find_model

# overlap of the chunks (share of the chunk length); 0.25 up to version 2.0.0
DEFAULT_OVERLAP = 0.02
# STFT of HTDemucs (_spec / _ispec): 4096 samples, hop 1024, periodic Hann window, normalized
STFT_N_FFT = 4096
STFT_HOP = 1024


class VocalSeparatorError(Exception):
    """ base class of all errors raised by the vocal separator """


class SeparatorModelError(VocalSeparatorError):
    """ the model file is missing, corrupt or doesn't have the expected signature """


class SeparationFailedError(VocalSeparatorError):
    """ the separation of an audio signal failed """


def default_model_path() -> Optional[str]:
    """ path of the separation model ($ULTRASTAR_PITCH_VOCAL_MODEL, executable folder, user data
        folder, models/ next to the sources) or None; in every folder the file without STFT
        (htdemucs_vocals_nostft_2026_12_15.onnx) is preferred to htdemucs_vocals.onnx """
    return find_model(MODEL_FILE_NAMES, MODEL_ENV_VAR)


def _hann(n_fft: int) -> np.ndarray:
    """ periodic Hann window (torch.hann_window) """
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)


def _pad_last(x: np.ndarray, left: int, right: int, mode: str) -> np.ndarray:
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(left, right)], mode=mode)


def stft(x: np.ndarray) -> np.ndarray:
    """ HTDemucs._spec: x (..., N) -> (..., 2048, ceil(N / 1024), 2) float32 (real, imaginary part); demucs pads
        1.5 hops on both sides (reflect, plus zeros up to a whole number of hops), torch.stft pads half a window
        (center, reflect), then the first two and the last two frames are dropped; computed in float64 """
    n = x.shape[-1]
    frames_out = -(-n // STFT_HOP)
    pad = STFT_HOP // 2 * 3
    if n <= pad + frames_out * STFT_HOP - n:
        raise ValueError("stft: {0} samples are too few for the reflect padding".format(n))
    y = _pad_last(x.astype(np.float64), pad, pad + frames_out * STFT_HOP - n, "reflect")
    y = _pad_last(y, STFT_N_FFT // 2, STFT_N_FFT // 2, "reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, STFT_N_FFT, axis=-1)[..., ::STFT_HOP, :]
    z = np.fft.rfft(frames * _hann(STFT_N_FFT), axis=-1) / np.sqrt(STFT_N_FFT)
    z = np.swapaxes(z[..., 2:2 + frames_out, :-1], -1, -2)
    return np.stack([z.real, z.imag], -1).astype(np.float32)


def istft(z: np.ndarray, length: int) -> np.ndarray:
    """ HTDemucs._ispec: z (..., 2048, T, 2) -> (..., length) float32; the inverse of stft (torch.istft with
        center and length, the window-square envelope divided out); computed in float64 """
    window = _hann(STFT_N_FFT)
    zc = z[..., 0].astype(np.float64) + 1j * z[..., 1].astype(np.float64)
    zc = np.pad(zc, [(0, 0)] * (zc.ndim - 2) + [(0, 1), (2, 2)])          # Nyquist bin, two frames on each side
    n = zc.shape[-1]
    frames = np.fft.irfft(np.swapaxes(zc, -1, -2), n=STFT_N_FFT, axis=-1) * (np.sqrt(STFT_N_FFT) * window)
    per = STFT_N_FFT // STFT_HOP
    blocks = frames.reshape(frames.shape[:-1] + (per, STFT_HOP))
    y = np.zeros(frames.shape[:-2] + (n + per - 1, STFT_HOP))
    env = np.zeros((n + per - 1, STFT_HOP))
    window_sq = (window ** 2).reshape(per, STFT_HOP)
    for k in range(per):                                                    # overlap-add
        y[..., k:k + n, :] += blocks[..., :, k, :]
        env[k:k + n] += window_sq[k]
    y = y.reshape(y.shape[:-2] + (-1,))
    env = env.reshape(-1)
    pad = STFT_HOP // 2 * 3
    used = STFT_HOP * (-(-length // STFT_HOP)) + 2 * pad
    y = y[..., STFT_N_FFT // 2:STFT_N_FFT // 2 + used] / env[STFT_N_FFT // 2:STFT_N_FFT // 2 + used]
    return y[..., pad:pad + length].astype(np.float32)


class VocalSeparator:
    """ isolate the vocal stem of a stereo signal (not thread safe, use one instance per thread) """

    SAMPLE_RATE = 44100

    def __init__(
        self,
        model_path: str,
        vocals_index: Optional[int] = None,
        overlap: float = DEFAULT_OVERLAP,
        num_threads: int = 0,
        providers: Optional[Sequence[str]] = None,
    ):
        """ load the onnx model, vocals_index is the vocals channel of the model output.
            None (default) detects it: the onnx metadata key "vocals_index" if present (written by
            export_demucs_vocals.py), else 0 for a model with a single output stem, else 3 (drums,
            bass, other, vocals). num_threads=0 lets onnxruntime decide """
        if not 0 <= overlap < 1:
            raise ValueError("overlap has to be in the range [0, 1)")
        model_path = os.fspath(model_path)
        if not os.path.isfile(model_path):
            raise SeparatorModelError("vocal separation model not found: '{0}'".format(model_path))
        import onnxruntime as ort  # imported here, so the module stays cheap to import

        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only
        # without the memory pattern the peak memory is about 1.5 GB lower at the same speed and output
        options.enable_mem_pattern = False
        if num_threads > 0:
            options.intra_op_num_threads = num_threads
        try:
            active_providers = list(
                providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            self._session = ort.InferenceSession(
                model_path, options, providers=active_providers
            )
        except Exception as err:  # onnxruntime raises a variety of exception types
            raise SeparatorModelError(
                "can't load vocal separation model '{0}': {1}".format(model_path, err)
            ) from err
        inputs = {i.name: i.shape for i in self._session.get_inputs()}
        outputs = {o.name: o.shape for o in self._session.get_outputs()}
        self._split = set(inputs) == {"input", "spec"}
        if self._split:
            in_shape = inputs["input"]
            spec_out = outputs.get("spec_out") or []
            stems = spec_out[1] if len(spec_out) > 1 else None    # an unusable shape fails the signature check below
        else:
            in_shape = self._session.get_inputs()[0].shape
            stems = self._session.get_outputs()[0].shape[1] if len(self._session.get_outputs()[0].shape) == 4 else None
        if vocals_index is None:
            vocals_index = self._detect_vocals_index(stems)
        if not self._valid_signature(inputs, outputs, vocals_index):
            raise SeparatorModelError(
                "'{0}' is not a fixed length HTDemucs model (inputs {1}, outputs {2}, "
                "vocals index {3})".format(model_path, inputs, outputs, vocals_index)
            )
        self.model_name = os.path.basename(model_path)
        session_providers = self._session.get_providers()
        if "CUDAExecutionProvider" not in session_providers:
            logger.warning(
                "ONNX Runtime is using CPU only for %s; active providers: %s",
                self.model_name,
                session_providers,
            )
        else:
            logger.info("ONNX Runtime providers for %s: %s", self.model_name, session_providers)
        self._input_name = "input" if self._split else self._session.get_inputs()[0].name
        self._segment = in_shape[2]
        self._vocals_index = vocals_index
        self._overlap = overlap

    def _valid_signature(self, inputs: dict, outputs: dict, vocals_index: int) -> bool:
        """ fixed input length, stereo, the vocals index within the stems; for the model without STFT all four
            shapes (time_out may have symbolic dimensions, it is checked when the model runs) """
        def fixed(dim) -> bool:
            return isinstance(dim, int) and dim > 0

        if not self._split:
            if len(inputs) != 1 or len(outputs) < 1:
                return False
            in_shape = self._session.get_inputs()[0].shape
            out_shape = self._session.get_outputs()[0].shape
            return (len(in_shape) == 3 and in_shape[1] == 2 and fixed(in_shape[2]) and len(out_shape) == 4
                    and fixed(out_shape[1]) and 0 <= vocals_index < out_shape[1])
        x, spec = inputs["input"], inputs["spec"]
        spec_out, time_out = outputs.get("spec_out"), outputs.get("time_out")
        if spec_out is None or time_out is None or len(x) != 3 or not fixed(x[2]) or x[:2] != [1, 2]:
            return False
        frames = -(-x[2] // STFT_HOP)
        if spec != [1, 2, STFT_N_FFT // 2, frames, 2] or len(spec_out) != 6 or not fixed(spec_out[1]):
            return False
        if spec_out[0] != 1 or spec_out[2:] != [2, STFT_N_FFT // 2, frames, 2] or len(time_out) != 4:
            return False
        if fixed(time_out[1]) and time_out[1] != spec_out[1]:
            return False
        return 0 <= vocals_index < spec_out[1]

    def _detect_vocals_index(self, stems: Optional[int]) -> int:
        """ vocals channel of the model output: onnx metadata, else single stem -> 0, else 3 """
        try:
            meta = self._session.get_modelmeta().custom_metadata_map or {}
            if "vocals_index" in meta:
                return int(meta["vocals_index"])
        except Exception:  # metadata is optional, don't fail because of it
            logger.debug("can't read the onnx metadata", exc_info=True)
        if stems == 1:
            return 0
        return 3

    def _vocals(self, chunk: np.ndarray) -> np.ndarray:
        """ the vocals (2, segment) of one normalised chunk (2, segment) """
        segment = self._segment
        if not self._split:
            stems = self._session.run(None, {self._input_name: chunk[None]})[0]
            if stems.shape[-1] != segment or stems.shape[-2] != 2:
                raise SeparationFailedError("unexpected model output shape {0}".format(stems.shape))
            return stems[0, self._vocals_index]
        x = chunk[None]
        spec_out, time_out = self._session.run(["spec_out", "time_out"], {"input": x, "spec": stft(x)})
        if time_out.shape[-1] != segment or time_out.shape[-2] != 2 or time_out.shape[1] != spec_out.shape[1]:
            raise SeparationFailedError("unexpected model output shape {0}".format(time_out.shape))
        return time_out[0, self._vocals_index] + istft(spec_out[0, self._vocals_index], segment)

    def separate(
        self, wav: np.ndarray, progress: Optional[Callable[[int, int], None]] = None
    ) -> np.ndarray:
        """ wav: float array of shape (2, samples) at 44.1 kHz, returns the vocal stem (same shape).
            progress(done, total) is called after every chunk, it may raise an exception to abort """
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim != 2 or wav.shape[0] != 2:
            raise ValueError("expected audio of shape (2, samples) at 44.1 kHz")
        n_samples = wav.shape[1]
        if n_samples == 0:
            raise SeparationFailedError("the audio signal is empty")
        if not np.isfinite(wav).all():
            raise SeparationFailedError("the audio signal contains NaN or infinite values")
        segment = self._segment
        # the model expects normalised audio, the original level is restored afterwards
        mono = wav.mean(0)
        mean = mono.mean()
        std = mono.std(ddof=1) + 1e-8 if n_samples > 1 else 1e-8
        wav_norm = (wav - mean) / std
        stride = int((1 - self._overlap) * segment)
        # triangular window with maximum in the middle of the chunk
        weight = np.concatenate(
            [np.arange(1, segment // 2 + 1), np.arange(segment - segment // 2, 0, -1)]
        ).astype(np.float32)
        weight /= weight.max()
        out = np.zeros_like(wav_norm)
        total_weight = np.zeros(n_samples, dtype=np.float32)
        offsets = range(0, n_samples, stride)
        for idx, offset in enumerate(offsets):
            length = min(segment, n_samples - offset)
            # a short last chunk is centered in real audio context instead of zero padding
            # (like demucs.apply.TensorChunk.padded) and the output is center trimmed again
            delta = segment - length
            start = offset - delta // 2
            end = start + segment
            low, high = max(0, start), min(n_samples, end)
            chunk = np.pad(wav_norm[:, low:high], ((0, 0), (low - start, end - high)))
            try:
                vocals = self._vocals(chunk)
            except SeparationFailedError:
                raise
            except Exception as err:  # e.g. out of memory
                raise SeparationFailedError("inference failed: {0}".format(err)) from err
            vocals = vocals[:, delta // 2 : segment - (delta - delta // 2)]
            out[:, offset : offset + length] += weight[:length] * vocals
            total_weight[offset : offset + length] += weight[:length]
            if progress is not None:
                progress(idx + 1, len(offsets))
        return (out / total_weight) * std + mean
