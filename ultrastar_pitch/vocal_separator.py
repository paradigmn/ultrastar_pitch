#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          vocal_separator.py
@brief         isolate the vocals of a song with an onnx model (SC-Former Small, or HTDemucs of earlier versions)
@author        paradigm

Three kinds of model files are supported, told apart by their inputs:
  - only `spec` (1, 4, 2048, T): SC-Former Small, exported with dev/export_scformer_vocals.py, the model of this
    version (release models-v4). The input is the STFT of the mix (real and imaginary part of the left, then of the
    right channel), the output `mask` (same shape) a complex mask: vocals = inverse STFT of mask * STFT. Both are
    computed here with numpy (mask_stft / mask_istft). The metadata key "segment" gives the samples of a chunk;
  - `input` (1, 2, N) and `spec` (1, 2, 2048, T, 2): HTDemucs (Demucs v4) without its STFT, exported with
    dev/export_demucs_vocals.py --no-stft, the model of the versions 2.1 and 2.2 (release models-v3). The STFT is
    computed here (stft / istft, the conventions of HTDemucs._spec / _ispec); outputs `spec_out`
    (1, S, 2, 2048, T, 2) and `time_out` (1, S, 2, N), the vocals are time_out + istft(spec_out);
  - only `input` (1, 2, N): the whole HTDemucs including its STFT and inverse STFT, output (1, S, 2, N) with S
    stems (the vocals channel is found automatically, see VocalSeparator), the model of version 2.0 (models-v1).
A chunk has a fixed length (8 s or 7.8 s, 44.1 kHz, stereo), longer songs are processed in overlapping chunks, which
are blended with a triangular window (same scheme as demucs.apply.apply_model with shifts=0). The default overlap
0.02 (a crossfade of 0.16 s) needs about a quarter less time than the 0.25 of demucs and of ultrastar_pitch 2.0.0;
measured with HTDemucs on 249 songs, the timing and pitch results stay within the noise of the 0.25 setting, and
SC-Former was also evaluated at 0.25 and 0.50 overlap on 249 validation songs (plus 188 web-lyrics songs) with no
downstream gain (0.02 kept; dev/README.md).
Only numpy and onnxruntime are needed, torch isn't.
"""

import logging
import os
import sys
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

from .model_files import VOCAL_MODEL_ENV_VAR as MODEL_ENV_VAR, VOCAL_MODEL_FILE_NAMES as MODEL_FILE_NAMES, find_model
from .onnx_providers import default_providers, log_device, make_session

# overlap of the chunks (share of the chunk length); 0.25 up to version 2.0.0
DEFAULT_OVERLAP = 0.02
# STFT of both networks: 4096 samples, hop 1024 (window, padding and scaling differ, see stft and mask_stft)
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
        folder, models/ next to the sources) or None; in every folder the model of this version is preferred to
        the files of earlier versions (order of model_files.VOCAL_MODEL_FILE_NAMES) """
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


def _overlap_add(frames: np.ndarray, window: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ frames (..., T, 4096), already multiplied by the window -> their sum at a distance of one hop and the sum of
        the squared windows (the envelope to divide by), both of length (T + 3) * 1024 """
    n, per = frames.shape[-2], STFT_N_FFT // STFT_HOP
    blocks = frames.reshape(frames.shape[:-1] + (per, STFT_HOP))
    y = np.zeros(frames.shape[:-2] + (n + per - 1, STFT_HOP))
    env = np.zeros((n + per - 1, STFT_HOP))
    window_sq = (window ** 2).reshape(per, STFT_HOP)
    for k in range(per):
        y[..., k:k + n, :] += blocks[..., :, k, :]
        env[k:k + n] += window_sq[k]
    return y.reshape(y.shape[:-2] + (-1,)), env.reshape(-1)


def istft(z: np.ndarray, length: int) -> np.ndarray:
    """ HTDemucs._ispec: z (..., 2048, T, 2) -> (..., length) float32; the inverse of stft (torch.istft with
        center and length, the window-square envelope divided out); computed in float64 """
    window = _hann(STFT_N_FFT)
    zc = z[..., 0].astype(np.float64) + 1j * z[..., 1].astype(np.float64)
    zc = np.pad(zc, [(0, 0)] * (zc.ndim - 2) + [(0, 1), (2, 2)])          # Nyquist bin, two frames on each side
    frames = np.fft.irfft(np.swapaxes(zc, -1, -2), n=STFT_N_FFT, axis=-1) * (np.sqrt(STFT_N_FFT) * window)
    y, env = _overlap_add(frames, window)
    pad = STFT_HOP // 2 * 3
    used = STFT_HOP * (-(-length // STFT_HOP)) + 2 * pad
    y = y[..., STFT_N_FFT // 2:STFT_N_FFT // 2 + used] / env[STFT_N_FFT // 2:STFT_N_FFT // 2 + used]
    return y[..., pad:pad + length].astype(np.float32)


def _mask_window() -> np.ndarray:
    """ window of SC-Former: a symmetric Hann window of 4098 points without the zeros at its ends """
    return 0.5 * (1 - np.cos(2 * np.pi * (np.arange(STFT_N_FFT) + 1) / (STFT_N_FFT + 1)))


def mask_stft(x: np.ndarray, n_frames: int) -> np.ndarray:
    """ STFT of SC-Former: x (2, N) -> (2, 2048, n_frames) complex; the first frame ends with the first hop of the
        signal, zeros around the signal, no scaling, without the Nyquist bin; computed in float64 """
    left = STFT_N_FFT - STFT_HOP
    y = _pad_last(x.astype(np.float64), left, n_frames * STFT_HOP - x.shape[-1], "constant")
    frames = np.lib.stride_tricks.sliding_window_view(y, STFT_N_FFT, axis=-1)[..., ::STFT_HOP, :]
    return np.swapaxes(np.fft.rfft(frames * _mask_window(), axis=-1)[..., :-1], -1, -2)


def mask_istft(z: np.ndarray, length: int) -> np.ndarray:
    """ the inverse of mask_stft: z (2, 2048, T) complex -> (2, length) float32; computed in float64 """
    window, left = _mask_window(), STFT_N_FFT - STFT_HOP
    frames = np.fft.irfft(np.pad(np.swapaxes(z, -1, -2), ((0, 0), (0, 0), (0, 1))), n=STFT_N_FFT, axis=-1) * window
    y, env = _overlap_add(frames, window)
    return (y[:, left:left + length] / env[left:left + length]).astype(np.float32)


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
            None (default) detects it: the onnx metadata key "vocals_index" if present (written by the
            export scripts), else 0 for a model with a single output stem, else 3 (drums, bass, other,
            vocals). num_threads=0 lets onnxruntime decide """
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
            requested = list(providers or default_providers(model_path))
            self._session = make_session(model_path, options, requested)
        except Exception as err:  # onnxruntime raises a variety of exception types
            raise SeparatorModelError(
                "can't load vocal separation model '{0}': {1}".format(model_path, err)
            ) from err
        inputs = {i.name: i.shape for i in self._session.get_inputs()}
        outputs = {o.name: o.shape for o in self._session.get_outputs()}
        metadata = self._metadata()
        self._mask = set(inputs) == {"spec"}
        self._split = set(inputs) == {"input", "spec"}
        if self._mask:
            in_shape, stems = [1, 2, metadata.get("segment", 0)], 1
        elif self._split:
            in_shape = inputs["input"]
            spec_out = outputs.get("spec_out") or []
            stems = spec_out[1] if len(spec_out) > 1 else None    # an unusable shape fails the signature check below
        else:
            in_shape = self._session.get_inputs()[0].shape
            stems = self._session.get_outputs()[0].shape[1] if len(self._session.get_outputs()[0].shape) == 4 else None
        if vocals_index is None:                # a single stem is the vocals, HTDemucs has them behind the other three
            vocals_index = metadata.get("vocals_index", 0 if stems == 1 else 3)
        if not self._valid_signature(inputs, outputs, vocals_index, metadata.get("segment", 0)):
            raise SeparatorModelError(
                "'{0}' is not a supported separation model (inputs {1}, outputs {2}, vocals index {3}, metadata {4})"
                .format(model_path, inputs, outputs, vocals_index, metadata)
            )
        self.model_name = os.path.basename(model_path)
        log_device(logger, self.model_name, self._session, requested)
        self._input_name = "input" if self._split else self._session.get_inputs()[0].name
        self._segment = in_shape[2]
        self._vocals_index = vocals_index
        self._overlap = overlap

    def _valid_signature(self, inputs: dict, outputs: dict, vocals_index: int, segment: int) -> bool:
        """ fixed input length (segment: that of the metadata, for SC-Former), stereo, the vocals index within the
            stems; for the models without STFT all shapes (time_out may have symbolic dimensions, it is checked when
            the model runs) """
        def fixed(dim) -> bool:
            return isinstance(dim, int) and dim > 0

        if self._mask:
            spec = inputs["spec"]           # every sample of the chunk lies in four frames
            return (len(spec) == 4 and spec[:3] == [1, 4, STFT_N_FFT // 2] and fixed(spec[3])
                    and outputs.get("mask") == spec and vocals_index == 0
                    and 0 < segment <= spec[3] * STFT_HOP - (STFT_N_FFT - STFT_HOP))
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

    def _metadata(self) -> Dict[str, int]:
        """ the numbers "vocals_index" and "segment" of the onnx metadata, as far as the file has them """
        found = {}
        try:
            meta = self._session.get_modelmeta().custom_metadata_map or {}
            for key in ("vocals_index", "segment"):
                if key in meta:
                    found[key] = int(meta[key])
        except Exception:  # metadata is optional, don't fail because of it
            logger.debug("can't read the onnx metadata", exc_info=True)
        return found

    def _vocals(self, chunk: np.ndarray) -> np.ndarray:
        """ the vocals (2, segment) of one chunk (2, segment), which is normalised for HTDemucs """
        segment = self._segment
        if self._mask:
            spec = mask_stft(chunk, self._session.get_inputs()[0].shape[3])
            planes = np.stack([spec.real, spec.imag], 1).reshape((1, 4) + spec.shape[1:]).astype(np.float32)
            mask = self._session.run(["mask"], {"spec": planes})[0]
            if mask.shape != planes.shape:
                raise SeparationFailedError("unexpected model output shape {0}".format(mask.shape))
            mask = mask.reshape((2, 2) + spec.shape[1:]).astype(np.float64)
            return mask_istft(spec * (mask[:, 0] + 1j * mask[:, 1]), segment)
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
            progress(done, total) is called before the first chunk and after every one, it may raise an exception to
            abort """
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim != 2 or wav.shape[0] != 2:
            raise ValueError("expected audio of shape (2, samples) at 44.1 kHz")
        n_samples = wav.shape[1]
        if n_samples == 0:
            raise SeparationFailedError("the audio signal is empty")
        if not np.isfinite(wav).all():
            raise SeparationFailedError("the audio signal contains NaN or infinite values")
        segment = self._segment
        mean, std = np.float32(0), np.float32(1)        # SC-Former was trained with the audio as it is
        if not self._mask:      # HTDemucs expects normalised audio, the original level is restored afterwards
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
        if progress is not None:            # loading the model has taken a while
            progress(0, len(offsets))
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
                scale = 1.0
                if self._mask:
                    # guard against SC-Former collapse on very quiet chunks (synthetic signal collapsed between -38.4
                    # and -44.4 dBFS); linear rescaling to RMS 0.03 (-30.5 dBFS) leaves louder chunks untouched
                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                    if 1e-6 < rms < 0.03:
                        scale = 0.03 / rms
                vocals = self._vocals(chunk * np.float32(scale) if scale != 1.0 else chunk)
                if scale != 1.0:
                    vocals = vocals / np.float32(scale)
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
