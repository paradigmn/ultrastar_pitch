#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time audio playback engine for the ultrastar_pitch Qt Song Editor:
- Stereo 44.1 kHz playback via `miniaudio` (MIT, zero external Linux system libs)
- Sample-accurate XOR switching between Mix / Vocals / Mute with de-click crossfading
- Real-time polyphonic MIDI reference synthesizer (warm harmonic electric-piano tone + piano-key auditioning)
- Sample-accurate musical beat metronome (accented bar downbeats, auto-scaled for v1/v2 UltraStar BPM grids)
- Pitch-preserving WSOLA time-stretching for 0.5x / 0.75x / 1.25x playback speeds
- Reuses ProjectParser's bundled ffmpeg to decode audio once for playback, real waveforms, and 16 kHz spectrograms
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from ..project_parser import ProjectParser
from .models import Note, SongProject
from .spectrum import SR as SPEC_SR
from .spectrum import decode_audio_mono_16k

logger = logging.getLogger(__name__)

PLAYBACK_SR = 44_100
CHANNELS = 2
BUFFER_MS = 35
_FADE_SAMPLES = int(0.006 * PLAYBACK_SR)  # ~6 ms de-click ramp


@dataclass(frozen=True)
class SynthNoteEvent:
    """Lightweight immutable note tuple for lock-free audio-thread synthesis."""

    note_id: int
    start_sample: int
    end_sample: int
    freq_hz: float
    gain: float


def usdx_pitch_to_hz(usdx_pitch: int) -> float:
    """Convert UltraStar pitch integer (0 = C4 = MIDI 60) to frequency in Hz."""
    midi = 60.0 + float(usdx_pitch)
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def musical_beat_step(ms_per_beat: float, version_major: int = 1) -> int:
    """
    Choose how many UltraStar beats correspond to one musical metronome click.
    UltraStar v1/legacy quadruples BPM (so 4 beats ~ 1 quarter note, or 8/16 for double/quad-time files);
    v2 uses real BPM (1 beat = 1 quarter note). Keeps click period in a comfortable musical range (~280..760 ms).
    """
    step = 1 if version_major >= 2 else 4
    if ms_per_beat <= 0:
        return step
    period = step * ms_per_beat
    while period < 270.0 and step < 64:
        step *= 2
        period = step * ms_per_beat
    while period > 850.0 and step > 1 and step % 2 == 0:
        step //= 2
        period = step * ms_per_beat
    return max(1, step)


# --------------------------------------------------------------------------- #
# Audio decoding (uses ProjectParser's bundled ffmpeg, with PCM WAV fallback)
# --------------------------------------------------------------------------- #

def decode_audio_stereo_44k(path: str, ffmpeg_bin: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Decode any audio file to contiguous float32 stereo array of shape (N, 2) at 44.1 kHz.
    Returns None if the file cannot be read or decoded.
    """
    if not path or not os.path.isfile(path):
        return None

    ffmpeg = ffmpeg_bin or ProjectParser().ffmpeg
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v", "error",
                "-i", path,
                "-vn",
                "-ac", str(CHANNELS),
                "-ar", str(PLAYBACK_SR),
                "-f", "f32le",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            shell=False,
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.stdout:
            pcm = np.frombuffer(proc.stdout, dtype="<f4")
            n_frames = len(pcm) // CHANNELS
            if n_frames > 0:
                return np.ascontiguousarray(pcm[: n_frames * CHANNELS].reshape(n_frames, CHANNELS), dtype=np.float32)
    except Exception as err:
        logger.debug("ffmpeg stereo decode failed for %s: %s", path, err)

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
            if ch == 1:
                stereo = np.stack([pcm, pcm], axis=1)
            else:
                frames = pcm.reshape(-1, ch)
                stereo = frames[:, :2] if ch >= 2 else np.repeat(frames, 2, axis=1)
            if sr_in != PLAYBACK_SR and len(stereo) > 1:
                g = math.gcd(PLAYBACK_SR, sr_in)
                up, down = PLAYBACK_SR // g, sr_in // g
                left = resample_poly(stereo[:, 0], up, down).astype(np.float32)
                right = resample_poly(stereo[:, 1], up, down).astype(np.float32)
                stereo = np.stack([left, right], axis=1)
            return np.ascontiguousarray(stereo, dtype=np.float32)
        except Exception as err:
            logger.debug("wav stereo fallback failed for %s: %s", path, err)

    return None


def stereo_44k_to_mono_16k(stereo_44k: np.ndarray) -> np.ndarray:
    """Convert 44.1 kHz stereo float32 audio to 16 kHz mono float32 for waveforms & STFT spectrograms."""
    if stereo_44k.size == 0:
        return np.zeros(0, dtype=np.float32)
    mono = stereo_44k.mean(axis=1, dtype=np.float32)
    g = math.gcd(SPEC_SR, PLAYBACK_SR)
    return np.ascontiguousarray(resample_poly(mono, SPEC_SR // g, PLAYBACK_SR // g), dtype=np.float32)


def mono_16k_to_stereo_44k(mono_16k: np.ndarray) -> np.ndarray:
    """Convert 16 kHz mono float32/int16 audio to 44.1 kHz stereo float32 for playback."""
    arr = np.asarray(mono_16k)
    if arr.size == 0:
        return np.zeros((0, CHANNELS), dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        mono = arr.astype(np.float32) / 32768.0
    else:
        mono = arr.astype(np.float32, copy=False)
    g = math.gcd(PLAYBACK_SR, SPEC_SR)
    up = resample_poly(mono, PLAYBACK_SR // g, SPEC_SR // g).astype(np.float32)
    return np.ascontiguousarray(np.stack([up, up], axis=1), dtype=np.float32)


# --------------------------------------------------------------------------- #
# Lightweight Pitch-Preserving WSOLA Time-Stretcher (for 0.5x / 0.75x / 1.25x)
# --------------------------------------------------------------------------- #

class _WsolaStretcher:
    """
    Streaming Waveform-Similarity Overlap-Add (WSOLA) time-stretcher.
    Preserves vocal pitch across 0.5x..1.25x playback speeds with minimal CPU overhead.
    """

    WIN = 2048      # ~46.4 ms Hann window
    HS = 512        # ~11.6 ms synthesis hop (4x overlap -> constant sum = 2.0)
    TOL = 256       # +-5.8 ms similarity search window

    def __init__(self) -> None:
        self._hann = np.hanning(self.WIN).astype(np.float32)
        # With 4x overlap of Hann(WIN) at hop WIN/4, sum(hann^2) ~ 1.5; normalize by exact overlap sum (~2.0)
        self._win_col = (self._hann / 2.0)[:, None]
        self._ola = np.zeros((self.WIN, CHANNELS), dtype=np.float32)
        self._out_buf = np.zeros((0, CHANNELS), dtype=np.float32)
        self._prev_tail = np.zeros(self.HS, dtype=np.float32)
        self._primed = False

    def reset(self) -> None:
        self._ola.fill(0.0)
        self._out_buf = np.zeros((0, CHANNELS), dtype=np.float32)
        self._prev_tail.fill(0.0)
        self._primed = False

    def pull(self, track: np.ndarray, pos_samples: float, n_frames: int, speed: float) -> Tuple[np.ndarray, float]:
        """
        Synthesize `n_frames` stereo samples from `track` starting at `pos_samples` at rate `speed`.
        Returns (stereo_chunk, next_pos_samples).
        """
        n_total = len(track)
        if n_total == 0:
            return np.zeros((n_frames, CHANNELS), dtype=np.float32), pos_samples + n_frames * speed

        ha = self.HS * speed
        cur_pos = pos_samples
        chunks: List[np.ndarray] = []
        have = len(self._out_buf)
        if have > 0:
            chunks.append(self._out_buf)
            self._out_buf = np.zeros((0, CHANNELS), dtype=np.float32)

        while have < n_frames:
            nom = int(round(cur_pos))
            best = nom
            if self._primed and 0 <= nom < n_total:
                # Coarse stride-4 correlation against expected continuation reduces CPU 4x
                lo = max(0, nom - self.TOL)
                hi = min(n_total - self.WIN, nom + self.TOL)
                if hi > lo:
                    ref = self._prev_tail[::4]
                    best_score = -1e30
                    for cand in range(lo, hi + 1, 8):
                        seg = track[cand : cand + self.HS : 4, 0]
                        if len(seg) == len(ref):
                            score = float(np.dot(seg, ref))
                            if score > best_score:
                                best_score = score
                                best = cand

            # Extract window with zero padding near track boundaries
            frame = np.zeros((self.WIN, CHANNELS), dtype=np.float32)
            s0 = max(0, best)
            s1 = min(n_total, best + self.WIN)
            if s1 > s0:
                dst0 = s0 - best
                frame[dst0 : dst0 + (s1 - s0)] = track[s0:s1]

            self._ola += frame * self._win_col
            ready = self._ola[: self.HS].copy()
            self._ola[: self.WIN - self.HS] = self._ola[self.HS :]
            self._ola[self.WIN - self.HS :] = 0.0

            # Expected continuation for the next grain (HS samples after chosen analysis frame)
            cont0 = best + self.HS
            if 0 <= cont0 and cont0 + self.HS <= n_total:
                self._prev_tail = track[cont0 : cont0 + self.HS, 0].copy()
                self._primed = True
            else:
                self._primed = False

            chunks.append(ready)
            have += self.HS
            cur_pos += ha

        joined = np.concatenate(chunks, axis=0)
        out = joined[:n_frames]
        self._out_buf = joined[n_frames:]
        return out, pos_samples + n_frames * speed


# --------------------------------------------------------------------------- #
# Pure-NumPy Real-Time Mixer (unit-testable without audio hardware!)
# --------------------------------------------------------------------------- #

class AudioMixer:
    """
    Thread-safe real-time DSP mixer combining:
    - Audio track playback (XOR: Mix / Vocals / Mute) with WSOLA speed control
    - Polyphonic MIDI reference synthesizer for UltraStar notes + one-shot piano-key preview
    - Sample-accurate metronome click generator on musical beats (with bar downbeat accent)
    """

    def __init__(self, sample_rate: int = PLAYBACK_SR):
        self.sample_rate = sample_rate
        self._lock = threading.RLock()

        # Audio buffers: (N, 2) float32 at self.sample_rate
        self._mix: Optional[np.ndarray] = None
        self._vocals: Optional[np.ndarray] = None

        # Transport state
        self._playing = False
        self._finished = False
        self._pos_samples = 0.0
        self._stop_samples: Optional[float] = None
        self._speed = 1.0

        # Output mode toggles
        self._audio_source = "vocals"  # "mix" | "vocals" | "mute"
        self._midi_enabled = False
        self._metronome_enabled = False

        # De-click crossfade gains for Mix / Vocals tracks
        self._gain_mix = 0.0
        self._gain_vocals = 1.0

        # Song timing grid & synth note schedule
        self._gap_samples = 0.0
        self._beat_samples = 0.5 * sample_rate
        self._metro_step = 4
        self._notes: List[SynthNoteEvent] = []
        self._active_phases: Dict[int, float] = {}

        # Active metronome click impulses: list of [offset_samples, freq_hz, gain, duration_samples]
        self._clicks: List[List[float]] = []
        self._last_metro_idx: Optional[int] = None

        # One-shot piano-key preview tones: list of [phase, freq_hz, elapsed_samples, total_samples]
        self._previews: List[List[float]] = []

        self._wsola_mix = _WsolaStretcher()
        self._wsola_vocals = _WsolaStretcher()

    # ---- Configuration (called from UI / loader threads) ------------------ #

    def set_tracks(
        self,
        mix: Optional[np.ndarray] = None,
        vocals: Optional[np.ndarray] = None,
    ) -> None:
        with self._lock:
            self._mix = mix
            self._vocals = vocals
            self._wsola_mix.reset()
            self._wsola_vocals.reset()

    def set_track(self, source: str, stereo_44k: Optional[np.ndarray]) -> None:
        with self._lock:
            if source == "vocals":
                self._vocals = stereo_44k
                self._wsola_vocals.reset()
            else:
                self._mix = stereo_44k
                self._wsola_mix.reset()

    def has_track(self, source: str) -> bool:
        with self._lock:
            return (self._vocals is not None) if source == "vocals" else (self._mix is not None)

    def sync_project(self, project: SongProject) -> None:
        """Update timing grid and synth note schedule from the editable SongProject."""
        sr = self.sample_rate
        gap_s = project.gap_ms * sr / 1000.0
        beat_s = project.ms_per_beat * sr / 1000.0
        step = musical_beat_step(project.ms_per_beat, project.version_major)

        events: List[SynthNoteEvent] = []
        active_voice = project.active_voice
        for n in project.notes:
            if active_voice is not None and n.voice != active_voice:
                continue
            if n.duration <= 0 or n.kind == "F":
                continue
            s0 = max(0, int(round(project.beat_to_ms(n.start) * sr / 1000.0)))
            s1 = max(s0 + 1, int(round(project.beat_to_ms(n.end) * sr / 1000.0)))
            # Normal & Golden notes clearly audible; Rap notes softer reference tone
            gain = 0.24 if n.kind == "*" else (0.20 if n.kind == ":" else 0.08)
            events.append(SynthNoteEvent(n.id, s0, s1, usdx_pitch_to_hz(n.pitch), gain))

        with self._lock:
            self._gap_samples = gap_s
            self._beat_samples = max(1.0, beat_s)
            self._metro_step = step
            self._notes = events

    def set_audio_source(self, source: str) -> None:
        with self._lock:
            if source in ("mix", "vocals", "mute"):
                self._audio_source = source

    def set_midi_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._midi_enabled = bool(enabled)
            if not enabled:
                self._active_phases.clear()

    def set_metronome_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._metronome_enabled = bool(enabled)
            self._last_metro_idx = None
            if not enabled:
                self._clicks.clear()

    def set_speed(self, rate: float) -> None:
        with self._lock:
            clamped = max(0.25, min(2.0, float(rate)))
            if not math.isclose(clamped, self._speed):
                self._speed = clamped
                self._wsola_mix.reset()
                self._wsola_vocals.reset()

    def start(self, start_ms: float, stop_ms: Optional[float] = None) -> None:
        with self._lock:
            self._pos_samples = max(0.0, start_ms * self.sample_rate / 1000.0)
            self._stop_samples = (
                max(self._pos_samples, stop_ms * self.sample_rate / 1000.0)
                if stop_ms is not None
                else None
            )
            self._playing = True
            self._finished = False
            self._active_phases.clear()
            self._clicks.clear()
            self._last_metro_idx = None
            self._wsola_mix.reset()
            self._wsola_vocals.reset()

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._finished = False
            self._stop_samples = None
            self._active_phases.clear()
            self._clicks.clear()
            self._last_metro_idx = None

    def seek(self, ms: float) -> None:
        with self._lock:
            self._pos_samples = max(0.0, ms * self.sample_rate / 1000.0)
            if self._stop_samples is not None and self._pos_samples >= self._stop_samples:
                self._stop_samples = None
            self._finished = False
            self._active_phases.clear()
            self._last_metro_idx = None
            self._wsola_mix.reset()
            self._wsola_vocals.reset()

    def preview_pitch(self, usdx_pitch: int, duration_ms: float = 210.0) -> None:
        """Queue a short pleasant piano-key audition tone at `usdx_pitch`."""
        freq = usdx_pitch_to_hz(usdx_pitch)
        total = max(1, int(round(duration_ms * self.sample_rate / 1000.0)))
        with self._lock:
            # Keep at most 4 overlapping preview tones
            if len(self._previews) >= 4:
                self._previews.pop(0)
            self._previews.append([0.0, freq, 0.0, float(total)])

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def is_finished(self) -> bool:
        with self._lock:
            return self._finished

    @property
    def position_ms(self) -> float:
        with self._lock:
            return self._pos_samples * 1000.0 / self.sample_rate

    @property
    def has_active_sound(self) -> bool:
        with self._lock:
            return self._playing or bool(self._previews) or bool(self._clicks)

    # ---- Audio block synthesis (called from audio callback or tests) ------ #

    def _read_track(
        self,
        track: Optional[np.ndarray],
        stretcher: _WsolaStretcher,
        pos: float,
        n_frames: int,
        speed: float,
    ) -> np.ndarray:
        if track is None or len(track) == 0:
            return np.zeros((n_frames, CHANNELS), dtype=np.float32)
        if math.isclose(speed, 1.0, abs_tol=1e-4):
            idx0 = int(round(pos))
            out = np.zeros((n_frames, CHANNELS), dtype=np.float32)
            s0 = max(0, idx0)
            s1 = min(len(track), idx0 + n_frames)
            if s1 > s0:
                dst0 = s0 - idx0
                out[dst0 : dst0 + (s1 - s0)] = track[s0:s1]
            return out
        chunk, _ = stretcher.pull(track, pos, n_frames, speed)
        return chunk

    def _render_midi(self, out: np.ndarray, pos0: float, pos1: float, n_frames: int) -> None:
        """Additive warm electric-piano tone for all notes overlapping [pos0, pos1]."""
        sr = float(self.sample_rate)
        t_song = np.linspace(pos0, pos1, n_frames, endpoint=False, dtype=np.float64)
        attack = 0.008 * sr
        release = 0.025 * sr
        still_active: set[int] = set()

        for ev in self._notes:
            if ev.end_sample <= pos0 or ev.start_sample >= pos1:
                continue
            still_active.add(ev.note_id)
            mask = (t_song >= ev.start_sample) & (t_song < ev.end_sample)
            if not np.any(mask):
                continue

            phase0 = self._active_phases.get(ev.note_id, 0.0)
            # Local phase advances at real output sample rate so pitch is preserved even at 0.5x/1.25x!
            dphi = 2.0 * math.pi * ev.freq_hz / sr
            idx = np.nonzero(mask)[0]
            count = len(idx)
            phases = phase0 + dphi * np.arange(count, dtype=np.float64)
            self._active_phases[ev.note_id] = float((phase0 + dphi * count) % (2.0 * math.pi))

            # Warm fundamental + gentle 2nd & 3rd harmonics
            wave_sig = (
                np.sin(phases)
                + 0.25 * np.sin(2.0 * phases)
                + 0.08 * np.sin(3.0 * phases)
            ).astype(np.float32)

            # Smooth attack/release envelope in song-sample coordinates
            ts = t_song[idx]
            env_a = np.clip((ts - ev.start_sample) / max(1.0, attack), 0.0, 1.0)
            env_r = np.clip((ev.end_sample - ts) / max(1.0, release), 0.0, 1.0)
            sig = wave_sig * (env_a * env_r).astype(np.float32) * float(ev.gain * 0.75)
            out[idx, 0] += sig
            out[idx, 1] += sig

        # Drop phase memory of finished notes
        for nid in list(self._active_phases):
            if nid not in still_active:
                del self._active_phases[nid]

    def _trigger_metronome_clicks(self, pos0: float, pos1: float, speed: float) -> None:
        """Schedule crisp woodblock clicks for every musical beat crossing in [pos0, pos1)."""
        step_samples = self._beat_samples * self._metro_step
        if step_samples <= 0 or pos1 <= pos0:
            return
        k0 = int(math.floor((pos0 - self._gap_samples) / step_samples))
        k1 = int(math.floor((pos1 - self._gap_samples) / step_samples))
        for k in range(max(0, k0), k1 + 1):
            beat_pos = self._gap_samples + k * step_samples
            if beat_pos < pos0 or beat_pos >= pos1:
                continue
            if self._last_metro_idx is not None and k == self._last_metro_idx:
                continue
            self._last_metro_idx = k
            offset_out = (beat_pos - pos0) / max(0.05, speed)
            is_downbeat = (k % 4 == 0)
            freq = 1520.0 if is_downbeat else 1020.0
            gain = 0.34 if is_downbeat else 0.21
            dur = (0.024 if is_downbeat else 0.018) * self.sample_rate
            # [elapsed_in_click (can start negative for sub-block delay), freq_hz, gain, duration_samples]
            self._clicks.append([-offset_out, freq, gain, dur])

    def _render_clicks(self, out: np.ndarray, n_frames: int) -> None:
        if not self._clicks:
            return
        sr = float(self.sample_rate)
        t = np.arange(n_frames, dtype=np.float32)
        keep: List[List[float]] = []
        for click in self._clicks:
            elapsed0, freq, gain, dur = click
            local_t = t + float(elapsed0)
            active = (local_t >= 0.0) & (local_t < dur)
            if np.any(active):
                lt = local_t[active]
                env = np.exp(-lt / (dur * 0.24)).astype(np.float32)
                tone = (np.sin(2.0 * math.pi * freq * lt / sr) + 0.35 * np.sin(4.0 * math.pi * freq * lt / sr)).astype(
                    np.float32
                )
                sig = tone * env * float(gain)
                out[active, 0] += sig
                out[active, 1] += sig
            click[0] = elapsed0 + n_frames
            if click[0] < dur:
                keep.append(click)
        self._clicks = keep

    def _render_previews(self, out: np.ndarray, n_frames: int) -> None:
        if not self._previews:
            return
        sr = float(self.sample_rate)
        t = np.arange(n_frames, dtype=np.float64)
        keep: List[List[float]] = []
        for tone in self._previews:
            phase0, freq, elapsed, total = tone
            rem = int(max(0.0, total - elapsed))
            count = min(n_frames, rem)
            if count > 0:
                dphi = 2.0 * math.pi * freq / sr
                phases = phase0 + dphi * t[:count]
                tone[0] = float((phase0 + dphi * count) % (2.0 * math.pi))
                u = (elapsed + t[:count]) / max(1.0, total)
                env = (np.minimum(1.0, u / 0.04) * np.exp(-3.2 * u)).astype(np.float32)
                sig = (
                    (np.sin(phases) + 0.22 * np.sin(2.0 * phases) + 0.06 * np.sin(3.0 * phases)).astype(np.float32)
                    * env
                    * 0.24
                )
                out[:count, 0] += sig
                out[:count, 1] += sig
            tone[2] = elapsed + count
            if tone[2] < total:
                keep.append(tone)
        self._previews = keep

    def render_block(self, n_frames: int) -> np.ndarray:
        """Render the next `n_frames` stereo float32 frames (shape: (n_frames, 2), clipped to [-1, 1])."""
        out = np.zeros((n_frames, CHANNELS), dtype=np.float32)
        with self._lock:
            if self._playing:
                speed = self._speed
                pos0 = self._pos_samples
                pos1 = pos0 + n_frames * speed

                hit_stop = False
                eff_frames = n_frames
                if self._stop_samples is not None and pos1 >= self._stop_samples:
                    eff_frames = max(0, int(math.ceil((self._stop_samples - pos0) / max(0.05, speed))))
                    eff_frames = min(n_frames, eff_frames)
                    pos1 = self._stop_samples
                    hit_stop = True

                # Target XOR gains for Mix / Vocals / Mute
                tgt_mix = 1.0 if self._audio_source == "mix" else 0.0
                tgt_voc = 1.0 if self._audio_source == "vocals" else 0.0

                if eff_frames > 0:
                    # Smooth de-click gain ramp across the block
                    ramp = min(eff_frames, _FADE_SAMPLES)
                    g_mix_arr = np.full(eff_frames, tgt_mix, dtype=np.float32)
                    g_voc_arr = np.full(eff_frames, tgt_voc, dtype=np.float32)
                    if self._gain_mix != tgt_mix and ramp > 0:
                        g_mix_arr[:ramp] = np.linspace(self._gain_mix, tgt_mix, ramp, dtype=np.float32)
                    if self._gain_vocals != tgt_voc and ramp > 0:
                        g_voc_arr[:ramp] = np.linspace(self._gain_vocals, tgt_voc, ramp, dtype=np.float32)
                    self._gain_mix = float(g_mix_arr[-1])
                    self._gain_vocals = float(g_voc_arr[-1])

                    if self._mix is not None and (tgt_mix > 0.0 or np.any(g_mix_arr > 0.0)):
                        chunk_m = self._read_track(self._mix, self._wsola_mix, pos0, eff_frames, speed)
                        out[:eff_frames] += chunk_m * g_mix_arr[:, None]
                    if self._vocals is not None and (tgt_voc > 0.0 or np.any(g_voc_arr > 0.0)):
                        chunk_v = self._read_track(self._vocals, self._wsola_vocals, pos0, eff_frames, speed)
                        out[:eff_frames] += chunk_v * g_voc_arr[:, None]

                    if self._midi_enabled:
                        self._render_midi(out[:eff_frames], pos0, pos1, eff_frames)
                    if self._metronome_enabled:
                        self._trigger_metronome_clicks(pos0, pos1, speed)

                self._pos_samples = pos1
                if hit_stop:
                    # Tiny 4 ms tail fade to prevent end-of-segment click
                    tail = min(eff_frames, int(0.004 * self.sample_rate))
                    if tail > 1:
                        out[eff_frames - tail : eff_frames] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
                    self._playing = False
                    self._finished = True
                    self._active_phases.clear()

            # Always render active click tails and piano-key previews (even when paused)
            self._render_clicks(out, n_frames)
            self._render_previews(out, n_frames)

        # Soft limiter / clip so combined Audio + MIDI + Metronome never distorts harshly
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out = np.tanh(out).astype(np.float32)
        return out


# --------------------------------------------------------------------------- #
# Hardware Output Wrapper (`miniaudio.PlaybackDevice` with headless fallback)
# --------------------------------------------------------------------------- #

class AudioEngine:
    """
    Manages `miniaudio.PlaybackDevice` streaming from `AudioMixer` plus background
    async audio file decoding. Falls back gracefully to a silent wall-clock timer
    when running headless (`QT_QPA_PLATFORM=offscreen`) or without audio hardware.
    """

    def __init__(self, *, headless: Optional[bool] = None):
        if headless is None:
            headless = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        self._headless = headless
        self.mixer = AudioMixer(sample_rate=PLAYBACK_SR)
        self._device = None
        self._device_running = False
        self._last_callback_ts = 0.0
        self._hardware_available = not headless
        self._load_gen = 0
        self._load_lock = threading.Lock()

        # Fallback silent wall-clock state (used only when no audio hardware is active)
        self._fb_playing = False
        self._fb_start_wall = 0.0
        self._fb_start_ms = 0.0
        self._fb_stop_ms: Optional[float] = None
        self._fb_speed = 1.0
        self._fb_finished = False

    @property
    def hardware_active(self) -> bool:
        return self._is_device_alive()

    def _is_device_alive(self) -> bool:
        if not self._device_running or self._device is None:
            return False
        if not bool(getattr(self._device, "running", True)):
            return False
        if (
            self.mixer.is_playing
            and self._last_callback_ts > 0.0
            and (time.monotonic() - self._last_callback_ts) > 0.75
        ):
            return False
        return True

    def _close_device(self) -> None:
        dev = self._device
        self._device = None
        self._device_running = False
        self._last_callback_ts = 0.0
        if dev is not None:
            try:
                dev.stop_callback = None
            except Exception:
                pass
            try:
                if getattr(dev, "running", False):
                    dev.stop()
            except Exception:
                pass
            try:
                dev.close()
            except Exception:
                pass

    def _on_device_stopped(self) -> None:
        """Called by miniaudio if the output device disconnects or stops unexpectedly."""
        self._device_running = False
        if self.mixer.is_playing and not self._fb_playing:
            self._fb_start_ms = self.mixer.position_ms
            self._fb_start_wall = time.monotonic()
            self._fb_playing = True
            self._fb_finished = False

    def _ensure_device(self) -> bool:
        if self._headless:
            return False
        if self._is_device_alive():
            return True
        if self._device is not None:
            # Previously open device died/unplugged: tear down cleanly and try opening a fresh one
            self._close_device()
        try:
            import miniaudio

            dev = miniaudio.PlaybackDevice(
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=CHANNELS,
                sample_rate=PLAYBACK_SR,
                buffersize_msec=BUFFER_MS,
                app_name="ultrastar_pitch",
            )
            dev.stop_callback = self._on_device_stopped

            def _stream_gen():
                req = yield b""
                while True:
                    self._last_callback_ts = time.monotonic()
                    n_frames = max(1, int(req))
                    block = self.mixer.render_block(n_frames)
                    req = yield block

            gen = _stream_gen()
            next(gen)
            dev.start(gen)
            self._device = dev
            self._device_running = True
            self._last_callback_ts = time.monotonic()
            self._hardware_available = True
            return True
        except Exception as err:
            logger.warning("Could not open audio output device (falling back to silent playhead): %s", err)
            self._close_device()
            return False

    def invalidate_loads(self) -> int:
        """Bump load generation and clear loaded audio tracks so stale async decodes are ignored (H5)."""
        with self._load_lock:
            self._load_gen += 1
            gen = self._load_gen
        self.mixer.set_tracks(None, None)
        return gen

    def load_project_audio_async(
        self,
        project: SongProject,
        on_done: Callable[[int, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]], None],
        *,
        fallback_vocals_16k: Optional[np.ndarray] = None,
    ) -> int:
        """
        Decode Mix and Vocals tracks on a background daemon thread.
        If no vocals file exists on disk and `fallback_vocals_16k` is provided (e.g. from
        TimingPipeline / analysis_cache), resamples it to 44.1 kHz stereo for immediate playback.
        Calls `on_done(gen_id, mix_44k, vocals_44k, mix_16k, vocals_16k)` when done.
        """
        gen = self.invalidate_loads()
        mix_path = project.analysis.audio_mix_path
        voc_path = project.analysis.audio_vocals_path
        fb_voc = fallback_vocals_16k

        def _worker() -> None:
            ffmpeg = ProjectParser().ffmpeg
            mix_44k = decode_audio_stereo_44k(mix_path, ffmpeg) if mix_path else None
            voc_44k = decode_audio_stereo_44k(voc_path, ffmpeg) if voc_path else None
            # Decode 16 kHz mono via ProjectParser's exact pipeline for CLI parity (M12)
            mix_16k = decode_audio_mono_16k(mix_path) if mix_path else None
            if mix_16k is None and mix_44k is not None:
                mix_16k = stereo_44k_to_mono_16k(mix_44k)
            if voc_path:
                voc_16k = decode_audio_mono_16k(voc_path)
                if voc_16k is None and voc_44k is not None:
                    voc_16k = stereo_44k_to_mono_16k(voc_44k)
            elif fb_voc is not None and np.asarray(fb_voc).size > 0:
                voc_44k = mono_16k_to_stereo_44k(fb_voc)
                arr = np.asarray(fb_voc)
                voc_16k = (
                    (arr.astype(np.float32) / 32768.0)
                    if np.issubdtype(arr.dtype, np.integer)
                    else arr.astype(np.float32, copy=False)
                )
            else:
                voc_16k = None
            with self._load_lock:
                if gen != self._load_gen:
                    return
            if voc_44k is not None:
                self.mixer.set_tracks(mix_44k, voc_44k)
            else:
                # Preserve any vocals track hydrated from analysis_cache for this same load generation
                self.mixer.set_track("mix", mix_44k)
            on_done(gen, mix_44k, voc_44k, mix_16k, voc_16k)

        t = threading.Thread(target=_worker, name="ultrastar_audio_loader", daemon=True)
        t.start()
        return gen

    def set_track_from_16k(self, source: str, mono_16k: np.ndarray) -> None:
        """Install a 16 kHz mono audio buffer (e.g. cached/separated vocals) for playback."""
        self.mixer.set_track(source, mono_16k_to_stereo_44k(mono_16k))

    @property
    def current_load_gen(self) -> int:
        with self._load_lock:
            return self._load_gen

    def sync_project(self, project: SongProject) -> None:
        self.mixer.sync_project(project)

    def set_audio_source(self, source: str) -> None:
        self.mixer.set_audio_source(source)

    def set_midi_enabled(self, enabled: bool) -> None:
        self.mixer.set_midi_enabled(enabled)

    def set_metronome_enabled(self, enabled: bool) -> None:
        self.mixer.set_metronome_enabled(enabled)

    def set_speed(self, rate: float) -> None:
        if self._fb_playing:
            self._fb_start_ms = self.position_ms
            self._fb_start_wall = time.monotonic()
        self._fb_speed = max(0.25, min(2.0, float(rate)))
        self.mixer.set_speed(self._fb_speed)

    def start(self, start_ms: float, stop_ms: Optional[float] = None) -> None:
        self._fb_finished = False
        self._fb_stop_ms = stop_ms
        self.mixer.start(start_ms, stop_ms)
        if self._ensure_device():
            self._fb_playing = False
            self._last_callback_ts = time.monotonic()
        else:
            self._fb_playing = True
            self._fb_start_wall = time.monotonic()
            self._fb_start_ms = start_ms

    def stop(self) -> None:
        self.mixer.stop()
        self._fb_playing = False
        self._fb_finished = False
        self._fb_stop_ms = None

    def seek(self, ms: float) -> None:
        self.mixer.seek(ms)
        if self._fb_stop_ms is not None and ms >= self._fb_stop_ms:
            self._fb_stop_ms = None
        self._fb_finished = False
        if self._fb_playing:
            self._fb_start_ms = ms
            self._fb_start_wall = time.monotonic()

    def preview_pitch(self, usdx_pitch: int, duration_ms: float = 210.0) -> None:
        self.mixer.preview_pitch(usdx_pitch, duration_ms=duration_ms)
        self._ensure_device()

    def _check_hardware_handover(self) -> bool:
        """Return True if hardware playback is healthy; hand over to silent wall-clock if unplugged."""
        if self._is_device_alive():
            return True
        if self._device_running:
            self._on_device_stopped()
            self._close_device()
        return False

    @property
    def is_playing(self) -> bool:
        if self._check_hardware_handover():
            return self.mixer.is_playing
        return self._fb_playing

    @property
    def is_finished(self) -> bool:
        if self._check_hardware_handover():
            return self.mixer.is_finished
        return self._fb_finished

    @property
    def position_ms(self) -> float:
        if self._check_hardware_handover():
            return self.mixer.position_ms
        if not self._fb_playing:
            return self.mixer.position_ms
        elapsed_ms = (time.monotonic() - self._fb_start_wall) * 1000.0 * self._fb_speed
        pos = self._fb_start_ms + elapsed_ms
        if self._fb_stop_ms is not None and pos >= self._fb_stop_ms:
            pos = self._fb_stop_ms
            self._fb_playing = False
            self._fb_finished = True
            self.mixer.seek(pos)
        return pos

    def close(self) -> None:
        with self._load_lock:
            self._load_gen += 1
        self.stop()
        self._close_device()
