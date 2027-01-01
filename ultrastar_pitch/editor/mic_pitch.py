#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time microphone capture, FFT-accelerated YIN pitch detection, and
UltraStar Deluxe (USDX) 0..10,000 live singing scorer (Stage 2).

Zero extra dependencies: runs directly on `miniaudio.CaptureDevice` + `numpy`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .models import Note, SongProject

if TYPE_CHECKING:
    from .usdx_preview import UsdxLineWindow

logger = logging.getLogger(__name__)

MIC_SR = 16_000
MIC_WINDOW = 1024  # 64 ms @ 16 kHz (resolves cleanly down to C2 ≈ 65.4 Hz)
MIC_HOP = 160      # 10 ms hop
MIC_BUFFER_MS = 20

FMIN_HZ = 65.0     # ~C2
FMAX_HZ = 1100.0   # ~C#6
YIN_THRESHOLD = 0.16
DEFAULT_RMS_GATE = 0.018

# Authentic USDX pitch tolerances in semitones (octave-invariant mod 12)
DIFFICULTY_TOLERANCES: Dict[str, float] = {
    "easy": 2.0,
    "medium": 1.0,
    "hard": 0.55,
}
DIFFICULTY_LABELS: Dict[str, str] = {
    "easy": "Easy (±2 st)",
    "medium": "Medium (±1 st)",
    "hard": "Hard (Exact)",
}

MAX_SONG_SCORE = 10_000
MAX_LINE_BONUS = 1_000


# --------------------------------------------------------------------------- #
# Pure FFT-accelerated YIN pitch estimator
# --------------------------------------------------------------------------- #

def hz_to_usdx_pitch(freq_hz: float) -> float:
    """Convert frequency in Hz to continuous UltraStar pitch (0.0 = C4 ≈ 261.63 Hz)."""
    return 12.0 * math.log2(max(1e-6, freq_hz) / 440.0) + 9.0


def yin_detect_pitch(
    frame: np.ndarray,
    sr: int = MIC_SR,
    *,
    fmin: float = FMIN_HZ,
    fmax: float = FMAX_HZ,
    threshold: float = YIN_THRESHOLD,
    rms_gate: float = DEFAULT_RMS_GATE,
) -> Tuple[Optional[float], float, float]:
    """
    Estimate monophonic singing pitch from a 1D float32 audio frame using FFT-YIN.

    Returns ``(usdx_pitch, rms, confidence)`` where:
    - ``usdx_pitch`` is continuous UltraStar semitones (0 = C4), or ``None`` if silent/unpitched
    - ``rms`` is linear root-mean-square amplitude (0..1)
    - ``confidence`` is periodicity confidence in ``0..1`` (``1 - cmndf[tau]``)
    """
    x = np.asarray(frame, dtype=np.float32)
    n = x.size
    if n < 64 or not np.all(np.isfinite(x)):
        return None, 0.0, 0.0

    # Subtract DC offset BEFORE measuring RMS so hardware DC bias never falsely triggers voice/rap hits
    x = x - float(np.mean(x, dtype=np.float64))
    rms = float(np.sqrt(np.mean(x * x, dtype=np.float64)))
    if not math.isfinite(rms) or rms < rms_gate:
        return None, 0.0 if not math.isfinite(rms) else rms, 0.0
    w = n // 2
    tau_min = max(2, int(sr / max(1.0, fmax)))
    tau_max = min(w - 2, int(sr / max(1.0, fmin)))
    if tau_max <= tau_min:
        return None, rms, 0.0

    # Fast difference function d(tau) = E0 + E(tau) - 2 * R(tau) via zero-padded rfft
    n_fft = 1
    while n_fft < 2 * n:
        n_fft <<= 1
    a = np.zeros(n_fft, dtype=np.float32)
    b = np.zeros(n_fft, dtype=np.float32)
    a[:w] = x[:w]
    b[:n] = x
    acf = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), n_fft)[:w]

    sq = np.empty(n + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(x.astype(np.float64) ** 2, out=sq[1:])
    e0 = sq[w]
    e_tau = sq[w : w + w] - sq[:w]
    d = np.maximum(0.0, e0 + e_tau - 2.0 * acf)
    d[0] = 0.0

    # Cumulative Mean Normalized Difference Function (CMNDF)
    cmndf = np.ones(w, dtype=np.float64)
    running = np.cumsum(d[1:])
    nz = running > 1e-12
    lags = np.arange(1, w, dtype=np.float64)
    cmndf[1:] = np.where(nz, d[1:] * lags / np.where(nz, running, 1.0), 1.0)

    # Absolute threshold search -> first dip below threshold, then walk to local minimum
    sub = cmndf[tau_min : tau_max + 1]
    hits = np.flatnonzero(sub < threshold)
    if hits.size == 0:
        return None, rms, 0.0

    tau = tau_min + int(hits[0])
    while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
        tau += 1

    # Parabolic interpolation for sub-sample precision (< 2 cents error)
    c_prev = cmndf[tau - 1]
    c_curr = cmndf[tau]
    c_next = cmndf[tau + 1]
    denom = c_prev - 2.0 * c_curr + c_next
    shift = 0.5 * (c_prev - c_next) / denom if abs(denom) > 1e-12 else 0.0
    shift = max(-0.5, min(0.5, shift))
    tau_f = float(tau) + shift
    if tau_f <= 0.0:
        return None, rms, 0.0

    freq = float(sr) / tau_f
    if not (fmin * 0.9 <= freq <= fmax * 1.1):
        return None, rms, 0.0

    conf = max(0.0, min(1.0, 1.0 - float(c_curr)))
    return hz_to_usdx_pitch(freq), rms, conf


def rms_to_meter_level(rms: float) -> float:
    """Map linear RMS (0..1) into a responsive 0..1 logarithmic VU meter scale (-54 dB .. 0 dB)."""
    if rms <= 1e-5:
        return 0.0
    db = 20.0 * math.log10(min(1.0, rms))
    return max(0.0, min(1.0, (db + 54.0) / 54.0))


# --------------------------------------------------------------------------- #
# Real-time miniaudio CaptureDevice microphone engine
# --------------------------------------------------------------------------- #

def list_capture_devices() -> List[Tuple[str, Optional[Any]]]:
    """
    Enumerate available audio capture devices as ``[(display_name, device_id), ...]``.
    Always begins with ``("System Default Microphone", None)`` and never raises on headless hosts.
    """
    out: List[Tuple[str, Optional[Any]]] = [("System Default Microphone", None)]
    try:
        import miniaudio  # type: ignore

        devs = miniaudio.Devices()
        for info in devs.get_captures():
            name = str(info.get("name", "")).strip() or "Unnamed Microphone"
            out.append((name, info.get("id")))
    except Exception as err:
        logger.debug("Capture device enumeration unavailable: %s", err)
    return out


class MicrophonePitchEngine:
    """
    Low-latency mono microphone capture and YIN pitch estimator backed by `miniaudio.CaptureDevice`.

    Call `process_samples(arr)` directly in unit tests to drive the exact same DSP path offline.
    """

    def __init__(self, *, rms_gate: float = DEFAULT_RMS_GATE, sr: int = MIC_SR):
        self._sr = sr
        self._rms_gate = max(0.001, float(rms_gate))
        self._lock = threading.Lock()
        self._device = None
        self._running = False
        self._error: Optional[str] = None
        self._device_name: str = "System Default Microphone"

        # Rolling window + hop accumulator (accessed inside audio thread or offline tests)
        self._ring = np.zeros(MIC_WINDOW, dtype=np.float32)
        self._hop_accum = 0
        self._pitch_hist: Deque[float] = deque(maxlen=3)

        # Latest thread-safe readout polled by the 60 fps UI timer
        self._latest_rms: float = 0.0
        self._latest_level: float = 0.0
        self._latest_pitch: Optional[float] = None
        self._latest_voiced: bool = False
        self._latest_confidence: float = 0.0
        self._last_sample_ts: float = 0.0

    @property
    def rms_gate(self) -> float:
        with self._lock:
            return self._rms_gate

    def set_rms_gate(self, gate: float) -> None:
        with self._lock:
            self._rms_gate = max(0.001, min(0.5, float(gate)))

    @property
    def is_running(self) -> bool:
        with self._lock:
            if not self._running:
                return False
            if self._device is not None and not bool(getattr(self._device, "running", True)):
                return False
            return True

    @property
    def error_message(self) -> Optional[str]:
        with self._lock:
            return self._error

    @property
    def device_name(self) -> str:
        with self._lock:
            return self._device_name

    def _on_device_stopped(self) -> None:
        with self._lock:
            self._running = False
            self._latest_rms = 0.0
            self._latest_level = 0.0
            self._latest_pitch = None
            self._latest_voiced = False
            self._latest_confidence = 0.0

    def snapshot(self, *, max_age_s: float = 0.20) -> Tuple[Optional[float], bool, float, float, float]:
        """Return ``(usdx_pitch, voiced, rms, vu_level, confidence)`` atomically.

        When a live capture device disconnects or stops delivering samples for > ``max_age_s``
        (default 200 ms), stale pitch/voiced readings are automatically expired (H6).
        """
        with self._lock:
            if self._device is not None:
                dev_alive = bool(getattr(self._device, "running", True))
                stale = self._last_sample_ts > 0.0 and (time.monotonic() - self._last_sample_ts) > max_age_s
                if not dev_alive or stale:
                    if not dev_alive:
                        self._running = False
                    self._latest_rms = 0.0
                    self._latest_level = 0.0
                    self._latest_pitch = None
                    self._latest_voiced = False
                    self._latest_confidence = 0.0
            return (
                self._latest_pitch,
                self._latest_voiced,
                self._latest_rms,
                self._latest_level,
                self._latest_confidence,
            )

    def start(self, device_id: Optional[Any] = None, device_name: str = "System Default Microphone") -> bool:
        """Open and start `miniaudio.CaptureDevice`. Returns True on success."""
        self.stop()
        try:
            import miniaudio  # type: ignore

            dev = miniaudio.CaptureDevice(
                input_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=self._sr,
                buffersize_msec=MIC_BUFFER_MS,
                device_id=device_id,
            )
            dev.stop_callback = self._on_device_stopped

            def _capture_gen():
                while True:
                    data = yield
                    if data:
                        arr = np.frombuffer(data, dtype=np.float32)
                        self.process_samples(arr)

            gen = _capture_gen()
            next(gen)
            dev.start(gen)
            with self._lock:
                self._device = dev
                self._running = True
                self._error = None
                self._device_name = device_name
                self._last_sample_ts = time.monotonic()
            return True
        except Exception as err:
            logger.warning("Failed to start microphone capture (%s): %s", device_name, err)
            with self._lock:
                self._device = None
                self._running = False
                self._error = str(err)
            return False

    def stop(self) -> None:
        with self._lock:
            dev = self._device
            self._device = None
            self._running = False
        # Stop & close hardware device BEFORE clearing state so late callbacks cannot repopulate it
        if dev is not None:
            try:
                dev.stop_callback = None
            except Exception:
                pass
            try:
                dev.stop()
            except Exception:
                pass
            try:
                dev.close()
            except Exception:
                pass
        with self._lock:
            self._latest_rms = 0.0
            self._latest_level = 0.0
            self._latest_pitch = None
            self._latest_voiced = False
            self._latest_confidence = 0.0
            self._last_sample_ts = 0.0
            self._ring.fill(0.0)
            self._hop_accum = 0
            self._pitch_hist.clear()

    def process_samples(self, samples: np.ndarray) -> None:
        """Feed mono float32 samples into the rolling ring buffer and update YIN pitch state."""
        arr = np.asarray(samples, dtype=np.float32).ravel()
        n = arr.size
        if n == 0:
            return

        if n >= MIC_WINDOW:
            self._ring[:] = arr[-MIC_WINDOW:]
            self._hop_accum = MIC_HOP
        else:
            self._ring[:-n] = self._ring[n:]
            self._ring[-n:] = arr
            self._hop_accum += n

        if self._hop_accum < MIC_HOP:
            return
        self._hop_accum = 0

        gate = self.rms_gate
        raw_pitch, rms, conf = yin_detect_pitch(self._ring, sr=self._sr, rms_gate=gate)
        voiced = rms >= gate

        if raw_pitch is not None:
            # 3-frame median filter suppresses single-frame octave jumps cleanly
            self._pitch_hist.append(raw_pitch)
            smoothed_pitch: Optional[float] = float(np.median(list(self._pitch_hist)))
        else:
            self._pitch_hist.clear()
            smoothed_pitch = None

        target_lvl = rms_to_meter_level(rms)
        with self._lock:
            # Fast attack, smooth decay VU ballistics
            prev_lvl = self._latest_level
            self._latest_level = target_lvl if target_lvl >= prev_lvl else (prev_lvl * 0.82 + target_lvl * 0.18)
            self._latest_rms = rms
            self._latest_voiced = voiced
            self._latest_pitch = smoothed_pitch
            self._latest_confidence = conf
            self._last_sample_ts = time.monotonic()


# --------------------------------------------------------------------------- #
# Authentic UltraStar Deluxe (USDX) Live Singing Scorer
# --------------------------------------------------------------------------- #

def fold_pitch_to_reference(sung_pitch: float, ref_pitch: float) -> float:
    """Fold ``sung_pitch`` by whole octaves (12 st) to lie within [-6, +6) st of ``ref_pitch``."""
    diff = ((sung_pitch - ref_pitch + 6.0) % 12.0) - 6.0
    return ref_pitch + diff


def evaluate_note_hit(
    sung_pitch: Optional[float],
    note: Note,
    difficulty: str = "medium",
    *,
    mic_voiced: bool = False,
) -> Tuple[bool, Optional[float]]:
    """
    Evaluate whether live microphone input hits ``note`` under USDX rules.

    Returns ``(is_hit, semitone_delta)``:
    - Normal (':') / Golden ('*'): octave-invariant pitch match within difficulty tolerance.
    - Rap ('R') / Golden Rap ('G'): hits whenever ``mic_voiced`` is True (pitch-independent).
    - Freestyle ('F'): never scored (returns ``(False, None)``).
    """
    if note.kind == "F":
        return False, None
    if note.kind in ("R", "G"):
        return bool(mic_voiced), (0.0 if mic_voiced else None)
    if sung_pitch is None:
        return False, None
    tol = DIFFICULTY_TOLERANCES.get(difficulty, DIFFICULTY_TOLERANCES["medium"])
    diff = ((sung_pitch - float(note.pitch) + 6.0) % 12.0) - 6.0
    return abs(diff) <= tol, diff


def line_rating_for_accuracy(accuracy: Optional[float]) -> Optional[str]:
    """Classic USDX line rating label for a 0..1 accuracy ratio."""
    if accuracy is None:
        return None
    if accuracy >= 0.90:
        return "Perfect!"
    if accuracy >= 0.75:
        return "Great!"
    if accuracy >= 0.55:
        return "Good"
    if accuracy >= 0.35:
        return "Cool"
    return "Awful"


@dataclass(frozen=True)
class SungTracePoint:
    """Single live singing sample plotted on a USDX note staff."""

    beat: float
    folded_pitch: float
    is_hit: bool
    note_id: Optional[int]


@dataclass(frozen=True)
class UsdxScoreSnapshot:
    """Immutable score & live-singing readout snapshot for HUD/canvas painting."""

    total_score: int
    base_score: int
    golden_score: int
    line_bonus: int
    accuracy_pct: Optional[float]
    hit_beats: int
    attempted_beats: int
    current_folded_pitch: Optional[float]
    current_raw_pitch: Optional[float]
    current_is_hit: bool
    current_note_id: Optional[int]


class UsdxScoringSession:
    """
    Tracks beat-level hits, per-line bonuses, and live sung pitch ribbons for a SongProject.

    Scoring follows UltraStar Deluxe's 0..10,000 point scale:
    - Normal (':') and Rap ('R') beats carry weight 1.
    - Golden ('*') and Golden Rap ('G') beats carry weight 2 (base + golden bonus).
    - Freestyle ('F') notes carry weight 0.
    - Line bonus pool (up to 1,000 pts across scoreable lines) awards bonus points
      per line proportional to accuracy above 40% (maxing out at 90%).
    """

    MAX_TRACE_POINTS_PER_LINE = 600

    def __init__(
        self,
        project: SongProject,
        *,
        voice: Optional[int] = None,
        difficulty: str = "medium",
    ):
        self._project = project
        self._voice = voice
        self._difficulty = difficulty if difficulty in DIFFICULTY_TOLERANCES else "medium"

        self._windows: List[UsdxLineWindow] = []
        self._window_by_line: Dict[int, UsdxLineWindow] = {}
        self._scoreable_notes_by_line: Dict[int, List[Note]] = {}
        self._reachable_beats_by_note: Dict[int, Set[int]] = {}
        self._note_by_id: Dict[int, Note] = {}
        self._total_weighted_beats: int = 0
        self._total_normal_beats: int = 0
        self._total_golden_beats: int = 0
        self._line_total_beats: Dict[int, int] = {}

        # Mutable live session progress
        self._hit_beats_by_note: Dict[int, Set[int]] = {}
        self._attempted_beats_by_note: Dict[int, Set[int]] = {}
        self._trace_by_line: Dict[int, List[SungTracePoint]] = {}
        self._last_play_beat: Optional[float] = None
        self._last_snapshot = UsdxScoreSnapshot(0, 0, 0, 0, None, 0, 0, None, None, False, None)

        self._rebuild_pools()

    @property
    def difficulty(self) -> str:
        return self._difficulty

    def set_difficulty(self, difficulty: str) -> None:
        if difficulty in DIFFICULTY_TOLERANCES:
            self._difficulty = difficulty

    def _rebuild_pools(self) -> None:
        from .usdx_preview import compute_usdx_line_windows

        self._windows = compute_usdx_line_windows(self._project, voice=self._voice)
        self._window_by_line = {w.line_index: w for w in self._windows}
        self._scoreable_notes_by_line.clear()
        self._reachable_beats_by_note.clear()
        self._note_by_id.clear()
        self._line_total_beats.clear()

        normal_beats = 0
        golden_beats = 0
        claimed_beats: Set[int] = set()
        for win in self._windows:
            scoreable: List[Note] = []
            line_beats = 0
            for note in win.notes:
                self._note_by_id[note.id] = note
                if note.kind == "F" or note.duration <= 0:
                    continue
                # Only count integer beats reachable within the line's visible window and not shadowed by an overlap (M7)
                b_lo = max(int(note.start), int(math.ceil(win.show_beat)) if win.show_beat > -1e8 else int(note.start))
                b_hi = min(int(note.end), int(math.ceil(win.hide_beat)))
                reachable = {b for b in range(b_lo, b_hi) if b not in claimed_beats}
                if not reachable:
                    continue
                claimed_beats.update(reachable)
                self._reachable_beats_by_note[note.id] = reachable
                scoreable.append(note)
                cnt = len(reachable)
                line_beats += cnt
                if note.kind in ("*", "G"):
                    golden_beats += cnt
                else:
                    normal_beats += cnt
            if scoreable:
                self._scoreable_notes_by_line[win.line_index] = scoreable
                self._line_total_beats[win.line_index] = line_beats

        self._total_normal_beats = normal_beats
        self._total_golden_beats = golden_beats
        self._total_weighted_beats = normal_beats + 2 * golden_beats

    def reset(self) -> None:
        self._hit_beats_by_note.clear()
        self._attempted_beats_by_note.clear()
        self._trace_by_line.clear()
        self._last_play_beat = None
        self._last_snapshot = UsdxScoreSnapshot(0, 0, 0, 0, None, 0, 0, None, None, False, None)

    def reset_line(self, line_index: int) -> None:
        """Clear recorded score & sung trace for a single line (e.g. when re-singing with R)."""
        win = self._window_by_line.get(line_index)
        if win is not None:
            for note in win.notes:
                self._hit_beats_by_note.pop(note.id, None)
                self._attempted_beats_by_note.pop(note.id, None)
        self._trace_by_line.pop(line_index, None)
        self._last_play_beat = None
        self._last_snapshot = self._compute_snapshot(None, None, False, None)

    def trace_for_line(self, line_index: int) -> Sequence[SungTracePoint]:
        return self._trace_by_line.get(line_index, ())

    def hit_beats_for_note(self, note_id: int) -> Set[int]:
        return self._hit_beats_by_note.get(note_id, set())

    def line_accuracy(self, line_index: int, *, live_attempted: bool = False) -> Optional[float]:
        """Return 0..1 hit ratio for a line if at least one beat of that line has been attempted."""
        total = self._line_total_beats.get(line_index, 0)
        if total <= 0:
            return None
        notes = self._scoreable_notes_by_line.get(line_index, ())
        attempted = sum(len(self._attempted_beats_by_note.get(n.id, ())) for n in notes)
        if attempted == 0:
            return None
        hits = sum(len(self._hit_beats_by_note.get(n.id, ())) for n in notes)
        denom = attempted if live_attempted else total
        return max(0.0, min(1.0, hits / float(max(1, denom))))

    def snapshot(self) -> UsdxScoreSnapshot:
        return self._last_snapshot

    def record_sample(
        self,
        beat: float,
        sung_pitch: Optional[float],
        mic_voiced: bool,
        *,
        is_playing: bool,
    ) -> UsdxScoreSnapshot:
        """Process one live microphone frame at ``beat`` and return the updated score snapshot."""
        from .usdx_preview import resolve_usdx_line_at_beat

        cur_win, _nxt, is_gap = resolve_usdx_line_at_beat(self._windows, beat)
        active_win = cur_win if (cur_win is not None and not is_gap) else None

        active_note: Optional[Note] = None
        if active_win is not None:
            for note in active_win.notes:
                if float(note.start) <= beat < float(note.end):
                    active_note = note
                    break

        # Fold live sung pitch into the visible staff octave
        folded_pitch: Optional[float] = None
        is_hit = False
        if active_note is not None:
            is_hit, _delta = evaluate_note_hit(
                sung_pitch, active_note, self._difficulty, mic_voiced=mic_voiced
            )
            if active_note.kind in ("R", "G"):
                if mic_voiced and active_win is not None:
                    folded_pitch = 0.5 * (active_win.min_pitch + active_win.max_pitch)
            elif sung_pitch is not None:
                folded_pitch = fold_pitch_to_reference(sung_pitch, float(active_note.pitch))
        elif sung_pitch is not None and active_win is not None:
            mid = 0.5 * (active_win.min_pitch + active_win.max_pitch)
            folded_pitch = fold_pitch_to_reference(sung_pitch, mid)

        if is_playing:
            # Score every elapsed integer beat since the previous tick (up to 8 beats) so fast BPMs
            # or brief UI stalls never skip beats (M6).
            prev_b = self._last_play_beat
            if prev_b is not None and 0.0 < (beat - prev_b) <= 8.0:
                beat_indices = range(int(math.floor(prev_b)), int(math.floor(beat)) + 1)
            else:
                beat_indices = (int(math.floor(beat)),)
            self._last_play_beat = beat

            for b_idx in beat_indices:
                b_win, _bnxt, b_gap = resolve_usdx_line_at_beat(self._windows, float(b_idx) + 0.01)
                if b_win is None or b_gap:
                    continue
                for n in b_win.notes:
                    if n.kind == "F" or n.duration <= 0:
                        continue
                    if n.start <= b_idx < n.end:
                        if b_idx in self._reachable_beats_by_note.get(n.id, ()):
                            self._attempted_beats_by_note.setdefault(n.id, set()).add(b_idx)
                            hit_b, _ = evaluate_note_hit(
                                sung_pitch, n, self._difficulty, mic_voiced=mic_voiced
                            )
                            if hit_b:
                                self._hit_beats_by_note.setdefault(n.id, set()).add(b_idx)
                        break

            if active_win is not None and folded_pitch is not None and active_win.first_beat - 1.0 <= beat <= active_win.last_end_beat + 1.0:
                pts = self._trace_by_line.setdefault(active_win.line_index, [])
                if not pts or abs(beat - pts[-1].beat) >= 0.08:
                    pts.append(
                        SungTracePoint(
                            beat=beat,
                            folded_pitch=folded_pitch,
                            is_hit=is_hit,
                            note_id=active_note.id if active_note is not None else None,
                        )
                    )
                    if len(pts) > self.MAX_TRACE_POINTS_PER_LINE:
                        del pts[: len(pts) - self.MAX_TRACE_POINTS_PER_LINE]
        else:
            self._last_play_beat = None

        self._last_snapshot = self._compute_snapshot(
            folded_pitch,
            sung_pitch,
            is_hit,
            active_note.id if active_note is not None else None,
        )
        return self._last_snapshot

    def _compute_snapshot(
        self,
        folded_pitch: Optional[float],
        raw_pitch: Optional[float],
        is_hit: bool,
        note_id: Optional[int],
    ) -> UsdxScoreSnapshot:
        n_score_lines = len(self._scoreable_notes_by_line)
        line_bonus_pool = MAX_LINE_BONUS if n_score_lines >= 2 else 0
        note_score_pool = MAX_SONG_SCORE - line_bonus_pool

        hit_normal = 0
        hit_golden = 0
        total_hit_beats = 0
        total_attempted = 0

        for nid, note in self._note_by_id.items():
            if note.kind == "F":
                continue
            hits = len(self._hit_beats_by_note.get(nid, ()))
            att = len(self._attempted_beats_by_note.get(nid, ()))
            total_hit_beats += hits
            total_attempted += att
            if note.kind in ("*", "G"):
                hit_golden += hits
            else:
                hit_normal += hits

        if self._total_weighted_beats > 0:
            pts_per_weight = note_score_pool / float(self._total_weighted_beats)
            base_score = int(round((hit_normal + hit_golden) * pts_per_weight))
            golden_score = int(round(hit_golden * pts_per_weight))
        else:
            base_score = 0
            golden_score = 0

        # Per-line bonus (USDX ramp: 0% below 40% accuracy, 100% at >= 90% accuracy)
        line_bonus_f = 0.0
        if line_bonus_pool > 0:
            per_line_max = line_bonus_pool / float(n_score_lines)
            for li, total_b in self._line_total_beats.items():
                if total_b <= 0:
                    continue
                notes = self._scoreable_notes_by_line[li]
                hits = sum(len(self._hit_beats_by_note.get(n.id, ())) for n in notes)
                ratio = hits / float(total_b)
                if ratio > 0.40:
                    factor = min(1.0, (ratio - 0.40) / 0.50)
                    line_bonus_f += per_line_max * factor
        line_bonus = int(round(line_bonus_f))

        total_score = min(MAX_SONG_SCORE, base_score + golden_score + line_bonus)
        acc_pct = (100.0 * total_hit_beats / float(total_attempted)) if total_attempted > 0 else None

        return UsdxScoreSnapshot(
            total_score=total_score,
            base_score=base_score,
            golden_score=golden_score,
            line_bonus=line_bonus,
            accuracy_pct=acc_pct,
            hit_beats=total_hit_beats,
            attempted_beats=total_attempted,
            current_folded_pitch=folded_pitch,
            current_raw_pitch=raw_pitch,
            current_is_hit=is_hit,
            current_note_id=note_id,
        )
