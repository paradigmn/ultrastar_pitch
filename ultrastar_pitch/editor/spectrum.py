#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Logarithmic-frequency STFT magnitude spectrogram engine (16 kHz, MIDI 36..96, 4 rows/semitone)
matching ultrastar_pitch's browser listening-test visualization:

- Sample rate: 16 kHz mono (separate Mix and Vocals tracks)
- Window: Hann, symmetric padding (n_fft // 2), hop = 160 samples (10 ms / column)
  * Standard (128 ms): n_fft = 2048, rfft size = 2048
  * Short window (64 ms): n_fft = 1024, zero-padded to 4096 before rfft
- Y-axis: MIDI 36 (C2 ~ 65.4 Hz) to MIDI 96 (C7 ~ 2093.0 Hz), PER_ST = 4 (241 rows)
  Linear interpolation of STFT magnitude onto f(midi) = 440 * 2^((midi - 69) / 12)
- Dynamics: 20 * log10(mag + 1e-9), clipped to top 60 dB relative to maximum, uint8 (0..255)
- Colormap: 6-stop Magma 256-entry RGBA LUT rendered into QImage (nearest-neighbor).
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import wave
from typing import Dict, Optional, Tuple

import numpy as np
from PySide6.QtGui import QImage

from ..project_parser import ProjectParser
from .models import SongProject

# Exact listening-test spectrogram constants
SR = 16_000
HOP = 160                     # 10 ms per column
HOP_MS = 10.0
MIDI_MIN = 36                 # C2 (~65.41 Hz) -> UltraStar pitch -24
MIDI_MAX = 96                 # C7 (~2093.00 Hz) -> UltraStar pitch +36
PER_ST = 4                    # 4 rows per semitone (25 cents / row)
N_ROWS = (MIDI_MAX - MIDI_MIN) * PER_ST + 1  # 241 rows
DB_RANGE = 60.0

# Musical MIDI & Hz frequency grid (ascending: row 0 = MIDI 36, row 240 = MIDI 96)
MIDI_GRID = np.linspace(MIDI_MIN, MIDI_MAX, N_ROWS, dtype=np.float64)
FREQ_GRID = 440.0 * (2.0 ** ((MIDI_GRID - 69.0) / 12.0))


def _build_magma_lut() -> np.ndarray:
    """Build the exact 6-stop 256-entry RGBA Magma colormap LUT."""
    stops = np.array(
        [
            [0, 0, 4],
            [50, 10, 94],
            [140, 40, 125],
            [222, 73, 104],
            [252, 160, 108],
            [252, 253, 191],
        ],
        dtype=np.float64,
    )
    x_stops = np.linspace(0.0, 255.0, len(stops))
    x_lut = np.arange(256, dtype=np.float64)
    lut = np.empty((256, 4), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.round(np.interp(x_lut, x_stops, stops[:, c])).astype(np.uint8)
    lut[:, 3] = 255
    return lut


MAGMA_LUT = _build_magma_lut()


def spectrogram_to_qimage(spec_u8: np.ndarray) -> QImage:
    """
    Convert a top-down uint8 spectrogram array of shape (N_ROWS, n_frames)
    into an owned RGBA8888 QImage using the 6-stop Magma LUT.
    """
    rgba = np.ascontiguousarray(MAGMA_LUT[spec_u8])
    h, w, _ = rgba.shape
    return QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


# --------------------------------------------------------------------------- #
# Audio decoding (16 kHz Mono float32)
# --------------------------------------------------------------------------- #

def decode_audio_mono_16k(path: str) -> Optional[np.ndarray]:
    """Decode any audio file to 16 kHz mono float32 via ffmpeg (with WAV fallback)."""
    if not path or not os.path.isfile(path):
        return None

    ffmpeg = ProjectParser().ffmpeg
    if ffmpeg and (os.path.isfile(ffmpeg) or shutil.which(ffmpeg)):
        try:
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v", "error",
                    "-i", path,
                    "-vn",
                    "-ac", "1",
                    "-ar", str(SR),
                    "-f", "f32le",
                    "pipe:1",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                shell=False,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.stdout:
                return np.frombuffer(proc.stdout, dtype="<f4").copy()
        except Exception:
            pass

    # Pure-Python fallback for uncompressed PCM WAV files
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as wf:
                sr_in = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            elif sw == 4:
                pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
            else:
                return None
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1)
            if sr_in != SR and len(pcm) > 1:
                n_out = max(1, int(round(len(pcm) * SR / sr_in)))
                x_old = np.linspace(0.0, 1.0, len(pcm), dtype=np.float64)
                x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
                pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
            return pcm
        except Exception:
            return None

    return None


def compute_waveform_envelope(audio_16k: np.ndarray, hop: int = HOP) -> list[float]:
    """Compute a normalized 10 ms amplitude envelope (0..1) from 16 kHz mono audio."""
    n_frames = max(1, len(audio_16k) // hop)
    trimmed = audio_16k[: n_frames * hop].reshape(n_frames, hop)
    peaks = np.max(np.abs(trimmed), axis=1).astype(np.float32)
    pmax = float(np.max(peaks)) if len(peaks) else 0.0
    if pmax > 1e-6:
        peaks = np.clip(peaks / pmax, 0.0, 1.0)
    return peaks.tolist()


# --------------------------------------------------------------------------- #
# Exact log-frequency STFT spectrogram computation
# --------------------------------------------------------------------------- #

def compute_log_spectrogram(audio_16k: np.ndarray, short_window: bool = False) -> np.ndarray:
    """
    Compute the exact STFT magnitude spectrogram in dB, linearly interpolated onto
    MIDI 36..96 (PER_ST = 4, 241 rows) and quantized to uint8 (top 60 dB).

    Returns top-down uint8 array of shape (241, n_frames) where:
      - row 0   = MIDI 96 (C7, UltraStar +36)
      - row 240 = MIDI 36 (C2, UltraStar -24)
      - col t   = centered at t * 10 ms
    """
    n_fft = 1024 if short_window else 2048
    fft_size = 4096 if short_window else 2048
    pad = n_fft // 2

    audio = np.asarray(audio_16k, dtype=np.float32)
    if audio.size == 0:
        return np.zeros((N_ROWS, 1), dtype=np.uint8)

    pad_mode = "reflect" if audio.size > pad else "constant"
    padded = np.pad(audio, (pad, pad), mode=pad_mode)
    n_frames = max(1, 1 + (padded.size - n_fft) // HOP)

    win = np.hanning(n_fft).astype(np.float32)
    frames_view = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::HOP][:n_frames]

    # Precompute linear interpolation indices from rfft bins -> FREQ_GRID
    bin_hz = SR / float(fft_size)
    f_bins = FREQ_GRID / bin_hz
    idx0 = np.clip(np.floor(f_bins).astype(np.int32), 0, fft_size // 2)
    idx1 = np.minimum(idx0 + 1, fft_size // 2)
    frac = (f_bins - idx0).astype(np.float32)
    inv_frac = 1.0 - frac

    out_mag = np.empty((N_ROWS, n_frames), dtype=np.float32)
    chunk_size = 2048
    for start in range(0, n_frames, chunk_size):
        end = min(n_frames, start + chunk_size)
        windowed = frames_view[start:end] * win
        mag = np.abs(np.fft.rfft(windowed, n=fft_size, axis=1)).astype(np.float32)
        interp_mag = mag[:, idx0] * inv_frac + mag[:, idx1] * frac
        out_mag[:, start:end] = interp_mag.T

    db = 20.0 * np.log10(out_mag + 1e-9)
    max_db = float(np.max(db))
    norm = np.clip((db - (max_db - DB_RANGE)) / DB_RANGE, 0.0, 1.0)
    u8 = np.round(norm * 255.0).astype(np.uint8)
    # Flip vertically so row 0 is highest pitch (MIDI 96 = C7)
    return np.ascontiguousarray(u8[::-1, :])


# --------------------------------------------------------------------------- #
# Realistic synthetic spectrogram fallback (for demo song / missing audio)
# --------------------------------------------------------------------------- #

def synthesize_spectrogram(
    project: SongProject,
    source: str,
    short_window: bool = False,
) -> np.ndarray:
    """
    Generate an acoustically realistic top-down uint8 (241, n_frames) log-frequency
    spectrogram for the built-in demo song (or when no local audio file is available).
    - source == 'vocals': clear vocal F0 + 2nd..6th harmonics + formants + consonant onsets
    - source == 'mix': vocals blended with synthpad chords, bass/kick fundamentals, and hi-hats
    """
    analysis = project.analysis
    n_frames = max(100, len(analysis.rmvpe_pitch) or int(project.total_ms / HOP_MS))
    # Ascending MIDI grid: row 0 = MIDI 36, row 240 = MIDI 96
    midi_col = MIDI_GRID[:, None]  # (241, 1)

    # Start in dB space (range -60 .. 0 dB)
    rng = np.random.default_rng(42 if source == "vocals" else 99)
    noise_floor = -57.5 if source == "vocals" else -49.5
    spec_db = noise_floor + rng.normal(0.0, 1.6 if source == "vocals" else 2.2, size=(N_ROWS, n_frames)).astype(np.float32)

    # Bandwidth slightly wider in short-window mode (64 ms) vs sharper in 128 ms mode
    bw_scale = 1.35 if short_window else 0.92

    # 1. Instrumental backing for Mix spectrum (bass, kick, synthpad chords, hi-hats)
    if source == "mix":
        t = np.arange(n_frames, dtype=np.float32) * (HOP_MS / 1000.0)
        beat_phase = (t * (project.bpm / 60.0)) % 1.0
        # Kick thump around MIDI 36..44
        kick_env = np.exp(-beat_phase * (12.0 if short_window else 8.0)).astype(np.float32)
        kick_band = np.exp(-0.5 * ((midi_col - 38.5) / (3.2 * bw_scale)) ** 2).astype(np.float32)
        spec_db = np.maximum(spec_db, -48.0 + 36.0 * (kick_band * kick_env[None, :]))

        # Snare / hi-hat broadband energy on offbeats
        hat_phase = ((t * (project.bpm / 60.0) * 2.0) + 0.5) % 1.0
        hat_env = np.exp(-hat_phase * (22.0 if short_window else 14.0)).astype(np.float32)
        hat_band = np.exp(-0.5 * ((midi_col - 85.0) / 8.5) ** 2).astype(np.float32)
        hat_tex = 0.65 + 0.35 * rng.random((N_ROWS, n_frames), dtype=np.float32)
        spec_db = np.maximum(spec_db, -52.0 + 26.0 * (hat_band * hat_env[None, :] * hat_tex))

        # Warm synthpad + bass chord progression cycling every ~16 beats
        chords = (
            (48, 55, 60, 64, 67),  # C major
            (45, 52, 57, 60, 64),  # A minor
            (41, 48, 53, 57, 60),  # F major
            (43, 50, 55, 59, 62),  # G major
        )
        bar_idx = (np.floor(np.maximum(0.0, (t * 1000.0 - project.gap_ms) / max(1.0, project.ms_per_beat)) / 16.0).astype(np.int32)) % len(chords)
        for ci, chord_midis in enumerate(chords):
            mask = (bar_idx == ci).astype(np.float32)
            if not np.any(mask):
                continue
            pad_col = np.zeros((N_ROWS, 1), dtype=np.float32)
            for idx_m, cm in enumerate(chord_midis):
                # Fundamental + soft 2nd harmonic of synth chord
                amp = 0.72 if idx_m == 0 else 0.52
                pad_col += amp * np.exp(-0.5 * ((midi_col - cm) / (0.65 * bw_scale)) ** 2).astype(np.float32)
                pad_col += (amp * 0.42) * np.exp(-0.5 * ((midi_col - (cm + 12.0)) / (0.55 * bw_scale)) ** 2).astype(np.float32)
            pad_col = np.clip(pad_col, 0.0, 1.0)
            spec_db = np.maximum(spec_db, -50.0 + 30.0 * (pad_col * mask[None, :]))

    # 2. Vocal fundamental + 2nd..6th harmonics following RMVPE continuous F0 curve
    rmvpe = analysis.rmvpe_pitch
    voc_env = analysis.waveform_vocals
    n_rmvpe = min(n_frames, len(rmvpe))
    if n_rmvpe > 0:
        voiced_cols = [i for i in range(n_rmvpe) if rmvpe[i] is not None]
        if voiced_cols:
            cols = np.array(voiced_cols, dtype=np.int32)
            f0_midi = np.array([60.0 + float(rmvpe[i]) for i in voiced_cols], dtype=np.float32)
            amp = np.array(
                [max(0.25, float(voc_env[i])) if i < len(voc_env) else 0.7 for i in voiced_cols],
                dtype=np.float32,
            )
            # Build harmonic energy across the voiced columns
            voc_energy = np.zeros((N_ROWS, len(cols)), dtype=np.float32)
            # (harmonic number, relative gain, bandwidth in semitones)
            harmonics = (
                (1, 0.96, 0.46),
                (2, 0.90, 0.40),
                (3, 0.76, 0.36),
                (4, 0.58, 0.34),
                (5, 0.44, 0.32),
                (6, 0.30, 0.32),
            )
            for h_num, rel_gain, base_bw in harmonics:
                h_midi = f0_midi + float(12.0 * math.log2(h_num))
                bw = base_bw * bw_scale
                # Formant tilt: gentle emphasis around MIDI 64..86 (330 Hz .. 1.2 kHz)
                formant = 0.72 + 0.28 * np.exp(-0.5 * ((h_midi - 76.0) / 11.0) ** 2)
                dist = (midi_col - h_midi[None, :]) / bw
                band = np.exp(-0.5 * dist * dist) * (rel_gain * amp[None, :] * formant[None, :])
                voc_energy = np.maximum(voc_energy, band)

            voc_db = -56.0 + 55.0 * np.clip(voc_energy, 0.0, 1.0)
            spec_db[:, cols] = np.maximum(spec_db[:, cols], voc_db)

    # 3. Subtle consonant/onset bursts at CueNet onsets (sharper in short-window 64 ms mode)
    onset_w = 2 if short_window else 4
    for t_ms, strength in analysis.onsets:
        c = int(round(t_ms / HOP_MS))
        if 0 <= c < n_frames:
            c0 = max(0, c - onset_w // 2)
            c1 = min(n_frames, c + onset_w)
            burst_band = np.exp(-0.5 * ((midi_col - 82.0) / 9.0) ** 2).astype(np.float32)
            burst_tex = 0.55 + 0.45 * rng.random((N_ROWS, c1 - c0), dtype=np.float32)
            burst_db = -54.0 + (24.0 * float(strength)) * burst_band * burst_tex
            spec_db[:, c0:c1] = np.maximum(spec_db[:, c0:c1], burst_db)

    norm = np.clip((spec_db + DB_RANGE) / DB_RANGE, 0.0, 1.0)
    u8 = np.round(norm * 255.0).astype(np.uint8)
    return np.ascontiguousarray(u8[::-1, :])


# --------------------------------------------------------------------------- #
# Project-scoped Spectrum Cache (lazy computation + Magma QImage cache)
# --------------------------------------------------------------------------- #

class SpectrumCache:
    """
    Lazily computes and caches decoded 16 kHz audio, uint8 spectrograms, and Magma QImages
    for a SongProject across ('mix' | 'vocals') x (128 ms | 64 ms).
    """

    def __init__(self, project: SongProject):
        self._project = project
        self._pcm_cache: Dict[str, Optional[np.ndarray]] = {}
        self._spec_cache: Dict[Tuple[str, bool], np.ndarray] = {}
        self._qimg_cache: Dict[Tuple[str, bool], QImage] = {}
        self._is_real_cache: Dict[str, bool] = {}

    def set_pcm(self, source: str, pcm_16k: Optional[np.ndarray]) -> None:
        """Inject already-decoded 16 kHz mono float32 PCM (avoids duplicate ffmpeg calls)."""
        self._pcm_cache[source] = pcm_16k
        self._is_real_cache[source] = pcm_16k is not None and pcm_16k.size > 0
        for short_w in (False, True):
            self._spec_cache.pop((source, short_w), None)
            self._qimg_cache.pop((source, short_w), None)

    def clear_images(self) -> None:
        """Drop cached spectrogram arrays and QImages to free RAM before heavy AI jobs."""
        self._spec_cache.clear()
        self._qimg_cache.clear()

    def _get_pcm(self, source: str) -> Optional[np.ndarray]:
        if source in self._pcm_cache:
            return self._pcm_cache[source]
        path = (
            self._project.analysis.audio_vocals_path
            if source == "vocals"
            else self._project.analysis.audio_mix_path
        )
        pcm = decode_audio_mono_16k(path) if path else None
        self._pcm_cache[source] = pcm
        self._is_real_cache[source] = pcm is not None
        return pcm

    def is_real_audio(self, source: str) -> bool:
        if source not in self._is_real_cache:
            path = (
                self._project.analysis.audio_vocals_path
                if source == "vocals"
                else self._project.analysis.audio_mix_path
            )
            return bool(path and os.path.isfile(path))
        return self._is_real_cache[source]

    def ensure_real_waveforms(self) -> bool:
        """Populate AnalysisData waveforms from real audio files if available."""
        updated = False
        analysis = self._project.analysis
        if analysis.audio_mix_path and os.path.isfile(analysis.audio_mix_path):
            pcm = self._get_pcm("mix")
            if pcm is not None and pcm.size > 0:
                analysis.waveform_mix = compute_waveform_envelope(pcm)
                analysis.duration_ms = max(analysis.duration_ms, len(analysis.waveform_mix) * HOP_MS)
                updated = True
        if analysis.audio_vocals_path and os.path.isfile(analysis.audio_vocals_path):
            pcm = self._get_pcm("vocals")
            if pcm is not None and pcm.size > 0:
                analysis.waveform_vocals = compute_waveform_envelope(pcm)
                analysis.duration_ms = max(analysis.duration_ms, len(analysis.waveform_vocals) * HOP_MS)
                updated = True
        return updated

    def get_image(self, source: str, short_window: bool = False) -> Tuple[QImage, bool]:
        """
        Return (Magma QImage, is_real_audio) for source ('mix' | 'vocals') and window mode.
        Computes and caches lazily on first request.
        """
        key = (source, short_window)
        if key in self._qimg_cache:
            return self._qimg_cache[key], self._is_real_cache.get(source, False)

        pcm = self._get_pcm(source)
        if pcm is not None and pcm.size > 0:
            spec_u8 = compute_log_spectrogram(pcm, short_window=short_window)
            is_real = True
        else:
            spec_u8 = synthesize_spectrogram(self._project, source=source, short_window=short_window)
            is_real = False

        self._spec_cache[key] = spec_u8
        qimg = spectrogram_to_qimage(spec_u8)
        self._qimg_cache[key] = qimg
        return qimg, is_real
