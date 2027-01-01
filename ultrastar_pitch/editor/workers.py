#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Background QThread workers and real AI pipeline adapters for the ultrastar_pitch Qt Song Editor:
- PipelineWorker(QThread): cancellable background runner bridged to ultrastar_pitch.progress.Progress
- run_pitch_detection_job: runs real DetectionPipeline in-memory (Top-3 pitch candidates + RMVPE curve)
- run_timing_from_lyrics_job: runs real TimingPipeline + DetectionPipeline (lyrics -> complete SongProject)
- run_cached_retime_job: serializes edited lines with @m:ss anchors -> fast cached TimingPipeline retime
- try_load_cached_analysis: instant RMVPE / CueNet / vocals hydration from analysis_cache.py
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PySide6.QtCore import QThread, Signal

from .. import analysis_cache
from .. import lyrics as lyrics_mod
from .. import rmvpe as rmvpe_mod
from ..audio_preprocessor import AudioPreprocessor
from ..cuenet import COMBO_MODEL_NAME, KINDS_MODEL_NAME
from ..detection_pipeline import DetectionPipeline
from ..line_confidence import RISK_LIMIT
from ..note_timing import render_note_file
from ..onnx_providers import release_memory
from ..pitch_classifier import PitchClassifier
from ..progress import Cancelled, Progress
from ..project_parser import VOCALS_FILE_NAME, ProjectParser, set_output_mode
from ..stochastic_postprocessor import StochasticPostprocessor
from ..timing_pipeline import (
    Analysis,
    TimingPipeline,
    TimingResult,
    default_ctc_path,
    header_lines,
    lyrics_report,
)
from ..version import __version__
from ..vocal_separator import default_model_path as default_vocal_path
from .models import MIN_CANDIDATE_PROB, Note, SongProject, load_ultrastar_file

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Generic cancellable QThread worker wrapping ultrastar_pitch.progress.Progress
# --------------------------------------------------------------------------- #

_ACTIVE_WORKERS: Set["PipelineWorker"] = set()


def active_workers() -> List["PipelineWorker"]:
    """Return all currently running PipelineWorker instances across windows and dialogs."""
    stale = [w for w in list(_ACTIVE_WORKERS) if not w.isRunning()]
    for w in stale:
        _ACTIVE_WORKERS.discard(w)
    return [w for w in list(_ACTIVE_WORKERS) if w.isRunning()]


def has_active_workers() -> bool:
    """True if any background AI/download/batch worker is still running anywhere in the editor."""
    return bool(active_workers())


def cancel_all_workers() -> None:
    """Request cooperative cancellation on every active PipelineWorker."""
    for w in list(_ACTIVE_WORKERS):
        w.cancel()


def wait_for_active_workers(timeout_ms: int = 15000) -> bool:
    """Wait cooperatively for all active PipelineWorkers while keeping Qt events flowing."""
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + max(0.0, timeout_ms / 1000.0)
    while True:
        running = active_workers()
        if not running:
            return True
        if time.monotonic() >= deadline:
            return False
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
        for w in running:
            if w.wait(25):
                break


class PipelineWorker(QThread):
    """Run any blocking `work(progress)` pipeline off the Qt UI thread with live progress & cancel."""

    progress_changed = Signal(str, int)  # (human text, percentage 0..100)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        work: Callable[[Progress], Any],
        initial_text: str = "Starting analysis…",
        parent=None,
    ):
        # Intentionally pass parent=None to QThread so closing a dialog/window can never trigger
        # Qt's fatal "QThread: Destroyed while thread is still running" abort; lifetime is pinned
        # in _ACTIVE_WORKERS until finished fires on the main thread.
        super().__init__(None)
        self._owner = parent
        self._work = work
        self._initial_text = initial_text
        self._progress = Progress(show=self._on_progress)
        self._outcome_kind: str = ""
        self._outcome_value: Any = None
        # Dispatch outcome on the main thread AFTER the OS thread has fully exited
        self.finished.connect(self._dispatch_outcome)

    def cancel(self) -> None:
        """Request cooperative cancellation at the next pipeline checkpoint (thread-safe)."""
        self._progress.cancel()

    def start(self, priority: QThread.Priority = QThread.Priority.LowPriority) -> None:  # type: ignore[override]
        """Start background AI inference at LowPriority so the Qt UI & OS desktop stay responsive."""
        _ACTIVE_WORKERS.add(self)
        super().start(priority)

    @property
    def is_cancelled(self) -> bool:
        return self._progress.cancelled

    def _on_progress(self, progress: Progress) -> None:
        share = progress.share
        pct = int(round(max(0.0, min(1.0, share)) * 100.0)) if share is not None else 0
        text = progress.text() or self._initial_text
        self.progress_changed.emit(text, pct)

    def run(self) -> None:
        self.progress_changed.emit(self._initial_text, 0)
        try:
            self._progress.check()
            result = self._work(self._progress)
        except Cancelled:
            self._outcome_kind = "cancelled"
            self._outcome_value = None
        except Exception as err:
            logger.exception("Editor pipeline worker failed")
            self._outcome_kind = "failed"
            self._outcome_value = str(err) or err.__class__.__name__
        else:
            self._outcome_kind = "ok"
            self._outcome_value = result

    def _dispatch_outcome(self) -> None:
        _ACTIVE_WORKERS.discard(self)
        kind = self._outcome_kind
        val = self._outcome_value
        self._outcome_value = None
        try:
            if kind == "ok":
                self.finished_ok.emit(val)
            elif kind == "cancelled":
                self.cancelled.emit()
            elif kind == "failed":
                self.failed.emit(str(val))
        finally:
            self.deleteLater()


class WorkerDialogController:
    """
    Shared worker/close controller for modal dialogs that run a PipelineWorker
    (BatchFolderDialog, ModelsDialog, GraphicsCardDialog).

    Guarantees that pressing Esc (`reject()`) or clicking the titlebar close button
    (`closeEvent()`) cancels the running worker cleanly and keeps the dialog open until
    the thread has actually finished, preventing detached workers and QThread aborts.
    """

    def __init__(self, dialog, *, on_busy: Callable[[bool], None], on_stopping: Optional[Callable[[str], None]] = None):
        self._dialog = dialog
        self._on_busy = on_busy
        self._on_stopping = on_stopping
        self.worker: Optional[PipelineWorker] = None
        self.close_pending: bool = False

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def start(
        self,
        work: Callable[[Progress], Any],
        initial_text: str,
        *,
        on_ok: Callable[[Any], None],
        on_fail: Callable[[str], None],
        on_cancel: Callable[[], None],
        on_done: Optional[Callable[[], None]] = None,
        on_progress: Optional[Callable[[str, int], None]] = None,
    ) -> bool:
        if self.is_running() or has_active_workers():
            return False

        self.close_pending = False
        worker = PipelineWorker(work, initial_text=initial_text, parent=self._dialog)

        def _finish(callback: Callable[[], None]) -> None:
            if self.worker is worker:
                self.worker = None
            self._on_busy(False)
            if on_done is not None:
                on_done()
            closing = self.close_pending
            self.close_pending = False
            if not closing:
                callback()
            else:
                from PySide6.QtWidgets import QDialog

                QDialog.reject(self._dialog)

        if on_progress is not None:
            worker.progress_changed.connect(on_progress)
        worker.finished_ok.connect(lambda val: _finish(lambda: on_ok(val)))
        worker.failed.connect(lambda msg: _finish(lambda: on_fail(msg)))
        worker.cancelled.connect(lambda: _finish(on_cancel))

        self.worker = worker
        self._on_busy(True)
        worker.start()
        return True

    def cancel(self, message: str = "Stopping after current step…") -> None:
        if self.is_running() and self.worker is not None:
            self.worker.cancel()
            if self._on_stopping is not None:
                self._on_stopping(message)

    def handle_reject(self, super_reject: Callable[[], None]) -> None:
        if self.is_running():
            self.close_pending = True
            self.cancel("Stopping after current step… (closing when stopped)")
            return
        super_reject()

    def handle_close_event(self, event, super_close: Callable[[Any], None]) -> None:
        if self.is_running():
            self.close_pending = True
            self.cancel("Stopping after current step… (closing when stopped)")
            event.ignore()
            return
        super_close(event)


# --------------------------------------------------------------------------- #
# Pure data-mapping & signal helpers (unit-testable without audio/Qt)
# --------------------------------------------------------------------------- #

def probs_to_top3_candidates(
    probs_12: np.ndarray,
    ref_pitch: int,
    k: int = 3,
    min_prob: float = MIN_CANDIDATE_PROB,
) -> List[Tuple[int, float]]:
    """
    Convert a 12-class pitch-class probability vector into up to Top-K most likely
    UltraStar pitches projected into the octave closest to `ref_pitch`.
    Rank #1 is always included; runner-ups below `min_prob` (default 1%) are omitted
    so negligible 0% candidates do not clutter the Inspector or Piano-Roll.
    """
    arr = np.asarray(probs_12, dtype=np.float64).ravel()
    if arr.size != 12 or not np.all(np.isfinite(arr)):
        return []
    total = float(arr.sum())
    if total > 0.0:
        arr = arr / total
    order = np.argsort(-arr, kind="stable")[: max(1, min(int(k), 12))]
    out: List[Tuple[int, float]] = []
    for rank, pc in enumerate(order):
        prob = float(arr[int(pc)])
        if rank > 0 and prob < min_prob:
            continue
        usdx_pitch = int(ProjectParser.nearest_octave(int(pc), int(ref_pitch)))
        out.append((usdx_pitch, prob))
    return out


def rmvpe_midi_to_editor_curve(midi_10ms: Optional[np.ndarray]) -> List[Optional[float]]:
    """
    Convert a 10 ms RMVPE MIDI array (0 = unvoiced, 60 = C4) into editor UltraStar
    semitone units (0.0 = C4, None = unvoiced).
    """
    if midi_10ms is None:
        return []
    arr = np.asarray(midi_10ms, dtype=np.float32).ravel()
    return [float(m - 60.0) if m > 0.0 else None for m in arr.tolist()]


def compute_note_rmvpe_medians(
    notes: Sequence[Note],
    project: SongProject,
    rmvpe_curve: Sequence[Optional[float]],
    hop_ms: float = 10.0,
) -> Dict[int, Optional[float]]:
    """Compute per-note median voiced RMVPE pitch (UltraStar semitones) on the 10 ms grid."""
    n_frames = len(rmvpe_curve)
    if n_frames == 0 or hop_ms <= 0.0:
        return {n.id: None for n in notes}
    medians: Dict[int, Optional[float]] = {}
    for n in notes:
        s_f = max(0, int(round(project.beat_to_ms(n.start) / hop_ms)))
        e_f = min(n_frames, int(round(project.beat_to_ms(n.end) / hop_ms)))
        if e_f <= s_f:
            medians[n.id] = None
            continue
        voiced = [v for v in rmvpe_curve[s_f:e_f] if v is not None]
        medians[n.id] = float(np.median(voiced)) if voiced else None
    return medians


def extract_cuenet_onsets(
    onset_probs_10ms: Optional[np.ndarray],
    hop_ms: float = 10.0,
    threshold: float = 0.35,
    min_gap_frames: int = 5,
) -> List[Tuple[float, float]]:
    """
    Extract peak CueNet onset markers `(time_ms, strength)` from the 10 ms onset
    probability stream (`Analysis.probs[1]`) with non-maximum suppression.
    """
    if onset_probs_10ms is None:
        return []
    p = np.asarray(onset_probs_10ms, dtype=np.float32).ravel()
    n = p.size
    if n == 0:
        return []
    if n == 1:
        return [(0.0, float(p[0]))] if p[0] >= threshold else []

    left = np.concatenate(([-np.inf], p[:-1]))
    right = np.concatenate((p[1:], [-np.inf]))
    peak_idx = np.flatnonzero((p >= threshold) & (p >= left) & (p > right))
    if peak_idx.size == 0:
        # Handle flat plateaus where p == right
        peak_idx = np.flatnonzero((p >= threshold) & (p >= left) & (p >= right))
    if peak_idx.size == 0:
        return []

    # Greedy NMS: keep strongest peaks separated by at least min_gap_frames
    ranked = sorted(peak_idx.tolist(), key=lambda idx: (-float(p[idx]), idx))
    kept: List[int] = []
    for idx in ranked:
        if all(abs(idx - prev) >= min_gap_frames for prev in kept):
            kept.append(idx)
    kept.sort()
    return [(float(idx) * hop_ms, float(min(1.0, max(0.0, p[idx])))) for idx in kept]


def compute_waveform_envelope_10ms(
    samples_16k: Optional[np.ndarray],
    hop_ms: float = 10.0,
    sr: int = 16000,
) -> List[float]:
    """Compute a normalized [0, 1] peak amplitude envelope on the 10 ms editor grid."""
    if samples_16k is None:
        return []
    arr = np.asarray(samples_16k)
    if arr.size == 0:
        return []
    if np.issubdtype(arr.dtype, np.integer):
        x = np.abs(arr.astype(np.float32)) / 32768.0
    else:
        x = np.abs(arr.astype(np.float32, copy=False))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    n_frames = int(np.ceil(x.size / hop))
    pad = n_frames * hop - x.size
    if pad:
        x = np.pad(x, (0, pad))
    peaks = x.reshape(n_frames, hop).max(axis=1)
    top = float(peaks.max()) if peaks.size else 0.0
    if top > 1e-6:
        peaks = np.clip(peaks / top, 0.0, 1.0)
    return peaks.tolist()


def format_anchor_timestamp(ms: float) -> str:
    """Format milliseconds as `@m:ss.d` accepted by `ultrastar_pitch.lyrics.syllables`."""
    total_tenths = max(0, int(round(ms / 100.0)))
    mins, rem_tenths = divmod(total_tenths, 600)
    secs = rem_tenths / 10.0
    return f"@{mins}:{secs:04.1f}"


def project_to_anchored_lyrics(
    project: SongProject,
    override_anchor: Optional[Tuple[int, float]] = None,
) -> str:
    """
    Serialize the project's lines into hyphenated lyrics text with `@m:ss.d` prefixes
    for every anchored line, ready for `TimingPipeline(..., exact_lyrics=True).analyse(..., mode='hyph')`.
    Validates that anchor timestamps strictly increase across lines.
    """
    ov_line, ov_ms = override_anchor if override_anchor is not None else (-1, 0.0)
    active_voice = project.active_voice

    out_lines: List[str] = []
    last_anchor_tenths: Optional[int] = None
    last_anchor_line: int = -1

    for line in project.lines:
        if active_voice is not None and line.voice != active_voice:
            continue
        notes = [n for n in project.notes_in_line(line.index) if n.text.strip() != "~"]
        if not notes:
            continue

        # Reconstruct hyphenated words from UltraStar syllable spacing conventions
        words: List[str] = []
        for idx, n in enumerate(notes):
            raw = n.text
            stripped = raw.strip()
            if not stripped:
                continue
            starts_word = (idx == 0) or raw.startswith(" ") or not words
            if starts_word:
                words.append(stripped)
            else:
                prev = words[-1]
                if prev.endswith("-"):
                    words[-1] = prev + stripped
                else:
                    words[-1] = prev + "-" + stripped
        if not words:
            continue

        line_str = " ".join(words)
        anchor = ov_ms if line.index == ov_line else line.anchor_ms
        if anchor is not None:
            tenths = max(0, int(round(anchor / 100.0)))
            if last_anchor_tenths is not None and tenths <= last_anchor_tenths:
                raise lyrics_mod.LyricsError(
                    f"Anchor on line {line.index + 1} ({format_anchor_timestamp(anchor)}) "
                    f"must be later than line {last_anchor_line + 1} "
                    f"({format_anchor_timestamp(last_anchor_tenths * 100.0)})."
                )
            last_anchor_tenths = tenths
            last_anchor_line = line.index
            line_str = f"{format_anchor_timestamp(anchor)} {line_str}"
        out_lines.append(line_str)

    if not out_lines:
        raise lyrics_mod.LyricsError("The song contains no lyrics lines to retime.")
    return "\n".join(out_lines) + "\n"


def language_code_from_header(project: SongProject) -> str:
    """Resolve `#LANGUAGE` header text (e.g. 'German', 'de', 'Japanese (romanized)') to a language code."""
    raw = project.headers.get("#LANGUAGE", "").strip().lower()
    if not raw:
        return "en"
    if raw in lyrics_mod.LANGUAGE_NAMES:
        return raw
    for code, name in lyrics_mod.LANGUAGE_NAMES.items():
        if raw == name.lower() or raw.startswith(name.lower().split()[0]):
            return code
    aliases = {
        "deutsch": "de",
        "englisch": "en",
        "spanisch": "es",
        "español": "es",
        "französisch": "fr",
        "français": "fr",
        "italienisch": "it",
        "italiano": "it",
        "japanisch": "ja",
        "koreanisch": "ko",
        "niederländisch": "nl",
        "nederlands": "nl",
        "polnisch": "pl",
        "polski": "pl",
        "portugiesisch": "pt",
        "português": "pt",
        "finnisch": "fi",
        "suomi": "fi",
        "schwedisch": "sv",
        "svenska": "sv",
    }
    for prefix, code in aliases.items():
        if raw.startswith(prefix):
            return code
    return "en"


def apply_analysis_to_project(
    project: SongProject,
    analysis: Analysis,
    mix_16k: Optional[np.ndarray] = None,
) -> None:
    """Populate `project.analysis` and per-note RMVPE medians from a real `TimingPipeline` `Analysis`."""
    rmvpe_curve = rmvpe_midi_to_editor_curve(analysis.midi)
    onsets = extract_cuenet_onsets(analysis.probs[1] if analysis.probs.ndim == 2 and analysis.probs.shape[0] > 1 else None)
    project.analysis.hop_ms = 10.0
    project.analysis.rmvpe_pitch = rmvpe_curve
    project.analysis.onsets = onsets
    if analysis.vocals is not None and analysis.vocals.size > 0:
        project.analysis.waveform_vocals = compute_waveform_envelope_10ms(analysis.vocals)
    if mix_16k is not None and mix_16k.size > 0:
        project.analysis.waveform_mix = compute_waveform_envelope_10ms(mix_16k)
    dur_ms = max(
        project.analysis.duration_ms,
        project.beat_to_ms(project.total_beats),
        len(rmvpe_curve) * 10.0,
        len(project.analysis.waveform_vocals) * 10.0,
    )
    project.analysis.duration_ms = dur_ms

    medians = compute_note_rmvpe_medians(project.notes, project, rmvpe_curve)
    for n in project.notes:
        n.rmvpe_pitch = medians.get(n.id)


def apply_timing_metadata_to_lines(project: SongProject, result: TimingResult) -> None:
    """Map `TimingResult.uncertain` risks and `TimingResult.added` repeats onto `project.lines`."""
    if not project.lines:
        return
    # Compute each SongLine's start time in seconds for closest-line matching
    line_starts_s: List[Tuple[int, float]] = []
    for ln in project.lines:
        ln.risk = 0.0
        ln.status_note = ""
        b0, _ = project.line_beat_range(ln.index)
        line_starts_s.append((ln.index, project.beat_to_ms(b0) / 1000.0))

    def _match_line(target_s: float) -> Optional[int]:
        if not line_starts_s:
            return None
        best_idx, best_s = min(line_starts_s, key=lambda pair: abs(pair[1] - target_s))
        return best_idx if abs(best_s - target_s) <= 0.25 else None

    for start_s, _text in result.added:
        li = _match_line(float(start_s))
        if li is not None:
            project.lines[li].status_note = "Repeat added automatically"

    for start_s, _text, risk in result.uncertain:
        li = _match_line(float(start_s))
        if li is not None:
            project.lines[li].risk = float(risk)
            pct = int(round(float(risk) * 100.0))
            if project.lines[li].risk >= RISK_LIMIT:
                project.lines[li].status_note = f"Uncertain timing ({pct}% risk)"


def try_load_cached_analysis(
    audio_mix_path: Optional[str],
    *,
    vocal_model: Optional[str] = None,
    rmvpe_model: Optional[str] = None,
    ctc_model: Optional[str] = None,
) -> Optional[Analysis]:
    """
    Look up a previously cached `TimingPipeline` `Analysis` for `audio_mix_path` via
    `analysis_cache.py`. Safe to call from any background thread; never raises.
    """
    if not audio_mix_path or not os.path.isfile(audio_mix_path):
        return None
    v_path = vocal_model or default_vocal_path()
    r_path = rmvpe_model or rmvpe_mod.default_model_path()
    c_path = ctc_model or default_ctc_path()
    if not (v_path and r_path and c_path):
        return None
    if not (os.path.isfile(v_path) and os.path.isfile(r_path) and os.path.isfile(c_path)):
        return None
    try:
        key = analysis_cache.song_key(
            audio_mix_path,
            (v_path, r_path, c_path),
            COMBO_MODEL_NAME,
            KINDS_MODEL_NAME,
            __version__,
        )
        kept = analysis_cache.load(key)
    except OSError as err:
        logger.debug("analysis_cache lookup skipped for %s: %s", audio_mix_path, err)
        return None
    if kept is None or set(kept) != set(Analysis._fields):
        return None
    return Analysis(**kept)


# --------------------------------------------------------------------------- #
# Real Pipeline Job Outcomes & Runners
# --------------------------------------------------------------------------- #

def create_default_detection_pipeline() -> DetectionPipeline:
    """Create a default DetectionPipeline matching the CLI configuration."""
    return DetectionPipeline(
        ProjectParser(),
        AudioPreprocessor(stride=128),
        PitchClassifier(),
        StochasticPostprocessor(),
        vocal_model=default_vocal_path(),
        rmvpe_model=rmvpe_mod.default_model_path(),
    )


def _float32_to_int16(samples: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if samples is None:
        return None
    arr = np.asarray(samples)
    if arr.size == 0:
        return None
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int16, copy=False)
    return np.clip(np.rint(arr.astype(np.float32, copy=False) * 32768.0), -32768, 32767).astype(np.int16)


def _int16_to_float32(samples: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if samples is None:
        return None
    arr = np.asarray(samples)
    if arr.size == 0:
        return None
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) / 32768.0).copy()
    return arr.astype(np.float32, copy=False)


def _extract_pitch_updates(
    pipe: DetectionPipeline,
    rendered_notes: Sequence[Note],
) -> Dict[int, Tuple[int, List[Tuple[int, float]]]]:
    """Map `DetectionPipeline` outputs & Top-3 probabilities onto editor `Note.id`s."""
    updates: Dict[int, Tuple[int, List[Tuple[int, float]]]] = {}
    parser = pipe.project_parser

    singable_notes = [n for n in rendered_notes if n.kind in (":", "*")]
    note_probs = pipe.last_note_probs
    for idx, (note, parsed) in enumerate(zip(singable_notes, parser.singable)):
        new_pitch = int(parsed["pitch_out"])
        cands = (
            probs_to_top3_candidates(note_probs[idx], ref_pitch=new_pitch)
            if note_probs is not None and idx < len(note_probs)
            else []
        )
        updates[note.id] = (new_pitch, cands)

    unpitched_notes = [n for n in rendered_notes if n.kind in ("F", "R", "G")]
    free_probs = pipe.last_free_probs
    for idx, (note, parsed) in enumerate(zip(unpitched_notes, parser.unpitched)):
        new_pitch = int(parsed["pitch_out"])
        cands = (
            probs_to_top3_candidates(free_probs[idx], ref_pitch=new_pitch)
            if free_probs is not None and idx < len(free_probs)
            else []
        )
        updates[note.id] = (new_pitch, cands)

    return updates


@dataclass
class PitchDetectionOutcome:
    """In-memory result of a real `DetectionPipeline.transform(..., notes_new=None)` run."""

    note_updates: Dict[int, Tuple[int, List[Tuple[int, float]]]] = field(default_factory=dict)
    rmvpe_curve: Optional[List[Optional[float]]] = None
    rmvpe_medians: Dict[int, Optional[float]] = field(default_factory=dict)
    models_used: str = ""
    sources_used: str = ""
    timing_offset_ms: float = 0.0
    timing_warnings: List[str] = field(default_factory=list)
    vocals_wav_path: Optional[str] = None


def run_pitch_detection_job(
    project_snapshot: SongProject,
    *,
    detection_pipeline: Optional[DetectionPipeline] = None,
    postproc: bool = True,
    correct_timing: bool = True,
    separate_vocals: bool = False,
    mix_16k: Optional[np.ndarray] = None,
    vocals_16k: Optional[np.ndarray] = None,
    progress: Optional[Progress] = None,
) -> PitchDetectionOutcome:
    """
    Run the real `DetectionPipeline` on the current in-memory `SongProject` without overwriting
    the user's file on disk. Returns updated pitches, Top-3 candidates, and RMVPE curve.
    """
    pipe = detection_pipeline or create_default_detection_pipeline()
    lines, _, _, rendered_notes = project_snapshot.export_ultrastar_lines_with_map(force_utf8_header=True)
    if not rendered_notes:
        raise ValueError("The song contains no notes to analyze.")

    # Place temporary .txt next to the note/audio file so relative #MP3 / vocals.wav resolve cleanly
    work_dir: Optional[str] = None
    if project_snapshot.file_path:
        cand_dir = os.path.dirname(os.path.abspath(project_snapshot.file_path))
        if os.path.isdir(cand_dir):
            work_dir = cand_dir
    if work_dir is None and project_snapshot.analysis.audio_mix_path:
        cand_dir = os.path.dirname(os.path.abspath(project_snapshot.analysis.audio_mix_path))
        if os.path.isdir(cand_dir):
            work_dir = cand_dir

    mix_i16 = _float32_to_int16(mix_16k)
    voc_i16 = _float32_to_int16(vocals_16k)
    audio_arg: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = (
        (mix_i16, voc_i16) if mix_i16 is not None else None
    )

    tmp_path: Optional[str] = None
    old_correct_timing = pipe.correct_timing
    old_fixes = pipe.fixes
    try:
        write_lines = list(lines)
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=".ultrastar_pitch_edit_", suffix=".txt", dir=work_dir)
        except OSError:
            # Read-only song folder fallback (M11): use system temp dir and embed absolute audio paths
            mix_abs = project_snapshot.analysis.audio_mix_path
            voc_abs = project_snapshot.analysis.audio_vocals_path
            rewritten: List[str] = []
            for ln in write_lines:
                up = ln.lstrip().upper()
                if mix_abs and (up.startswith("#MP3:") or up.startswith("#AUDIO:")):
                    key = ln.split(":", 1)[0]
                    rewritten.append(f"{key}:{os.path.abspath(mix_abs)}\n")
                elif voc_abs and up.startswith("#VOCALS:"):
                    key = ln.split(":", 1)[0]
                    rewritten.append(f"{key}:{os.path.abspath(voc_abs)}\n")
                else:
                    rewritten.append(ln)
            write_lines = rewritten
            fd, tmp_path = tempfile.mkstemp(prefix=".ultrastar_pitch_edit_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(write_lines)

        pipe.correct_timing = bool(correct_timing)
        pipe.fixes = ()  # DRC fixes remain explicit & undoable in the editor
        pipe.transform(
            tmp_path,
            None,
            postproc=postproc,
            separate_vocals=separate_vocals,
            progress=progress,
            audio=audio_arg,
        )

        updates = _extract_pitch_updates(pipe, rendered_notes)
        rmvpe_curve: Optional[List[Optional[float]]] = None
        rmvpe_medians: Dict[int, Optional[float]] = {}
        if pipe.last_rmvpe_midi is not None:
            rmvpe_curve = rmvpe_midi_to_editor_curve(pipe.last_rmvpe_midi)
            rmvpe_medians = compute_note_rmvpe_medians(rendered_notes, project_snapshot, rmvpe_curve)

        exp_sep = os.path.basename(pipe.vocal_model) if getattr(pipe, "vocal_model", None) else None
        vocals_wav = pipe.project_parser.find_vocals_file(expected_separator=exp_sep)
        warnings = list(pipe.last_timing.warnings) if pipe.last_timing is not None else []
        return PitchDetectionOutcome(
            note_updates=updates,
            rmvpe_curve=rmvpe_curve,
            rmvpe_medians=rmvpe_medians,
            models_used=pipe.last_models,
            sources_used=pipe.last_sources,
            timing_offset_ms=float(pipe.last_timing_offset_s) * 1000.0,
            timing_warnings=warnings,
            vocals_wav_path=vocals_wav,
        )
    finally:
        pipe.correct_timing = old_correct_timing
        pipe.fixes = old_fixes
        pipe.release_models()
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@dataclass
class TimingJobOutcome:
    """In-memory result of `TimingPipeline` + `DetectionPipeline` (Create from Lyrics / Cached Retime)."""

    project: SongProject
    timing_result: TimingResult
    report_lines: List[str] = field(default_factory=list)
    mix_16k: Optional[np.ndarray] = None
    vocals_16k: Optional[np.ndarray] = None
    models_used: str = ""
    sources_used: str = ""


def save_vocals_wav_next_to_audio(
    audio_path: str,
    vocals_16k_i16: np.ndarray,
    *,
    separator_name: str = "",
    sample_rate: int = 16000,
) -> Optional[str]:
    """
    Save separated 16 kHz mono int16 vocals as `vocals.wav` (or `vocals_<stem>.wav` if
    `vocals.wav` belongs to another audio file in the same folder) alongside its `.json`
    metadata sidecar, matching `ProjectParser._save_vocals()` / `find_vocals_file()`.
    Returns the written path, or None if the folder is not writable.
    """
    abs_audio = os.path.abspath(audio_path)
    folder = os.path.dirname(abs_audio)
    if not os.path.isdir(folder) or vocals_16k_i16 is None or vocals_16k_i16.size == 0:
        return None
    audio_name = os.path.basename(abs_audio)
    stem = os.path.splitext(audio_name)[0]
    try:
        entries = {name.lower(): name for name in os.listdir(folder)}
        target = VOCALS_FILE_NAME
        if VOCALS_FILE_NAME in entries:
            json_name = entries.get(VOCALS_FILE_NAME + ".json")
            same_audio = False
            if json_name:
                try:
                    with open(os.path.join(folder, json_name), encoding="utf-8") as fh:
                        same_audio = str(json.load(fh).get("audio", "")).lower() == audio_name.lower()
                except (OSError, ValueError, AttributeError):
                    same_audio = False
            if not same_audio:
                target = f"vocals_{stem.lower()}.wav"

        dest = os.path.join(folder, entries.get(target, target))
        pcm = np.ascontiguousarray(vocals_16k_i16, dtype="<i2")
        meta = {
            "audio": audio_name,
            "size": os.path.getsize(abs_audio),
            "separator": os.path.basename(separator_name) if separator_name else "",
            "sample_rate": int(sample_rate),
        }
        wav_tmp = dest + ".tmp"
        json_tmp = dest + ".json.tmp"
        try:
            with open(json_tmp, "w", encoding="utf-8") as jf:
                json.dump(meta, jf)
            with wave.open(wav_tmp, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm.tobytes())
            set_output_mode(wav_tmp, dest)
            set_output_mode(json_tmp, dest + ".json")
            outdated = os.path.isfile(dest)
            for ending in ("", ".json") if outdated else (".json", ""):
                os.replace(dest + ending + ".tmp", dest + ending)
        finally:
            for leftover in (wav_tmp, json_tmp):
                if os.path.isfile(leftover):
                    try:
                        os.remove(leftover)
                    except OSError:
                        pass
            if not os.path.isfile(dest) and os.path.isfile(dest + ".json"):
                try:
                    os.remove(dest + ".json")
                except OSError:
                    pass
        logger.info("Saved separated vocals to %s", dest)
        return dest
    except OSError as err:
        logger.warning("Could not save vocals.wav into %s: %s", folder, err)
        return None


def _carry_original_pitches_from_snapshot(project: SongProject, snapshot: SongProject) -> None:
    """Preserve pre-retime `original_pitch` and `(original_start_ms, original_end_ms)` so Original Diff shows both pitch and timing shifts."""
    old_by_line: Dict[int, List[Tuple[int, float, float]]] = {}
    for ln in snapshot.lines:
        vals: List[Tuple[int, float, float]] = []
        for n in snapshot.notes_in_line(ln.index):
            if n.text.strip() == "~":
                continue
            orig_p = n.original_pitch if n.original_pitch is not None else n.pitch
            orig_s = n.original_start_ms if n.original_start_ms is not None else snapshot.beat_to_ms(n.start)
            orig_e = n.original_end_ms if n.original_end_ms is not None else snapshot.beat_to_ms(n.end)
            vals.append((orig_p, orig_s, orig_e))
        old_by_line[ln.index] = vals

    for ln in project.lines:
        prev_vals = old_by_line.get(ln.index, [])
        cursor = 0
        last_orig_p: Optional[int] = None
        for note in project.notes_in_line(ln.index):
            if note.text.strip() == "~":
                if last_orig_p is not None:
                    note.original_pitch = last_orig_p
                continue
            if cursor < len(prev_vals):
                orig_p, orig_s, orig_e = prev_vals[cursor]
                note.original_pitch = orig_p
                note.original_start_ms = orig_s
                note.original_end_ms = orig_e
                last_orig_p = orig_p
                cursor += 1
            else:
                last_orig_p = note.original_pitch


def _build_timed_project_with_pitches(
    audio_path: str,
    result: TimingResult,
    mix_i16: np.ndarray,
    analysis: Analysis,
    hdr_lines: Sequence[str],
    *,
    detection_pipeline: Optional[DetectionPipeline],
    postproc: bool,
    progress: Optional[Progress],
    reset_original_pitch: bool = True,
    save_vocals_file: bool = True,
    separator_model: Optional[str] = None,
) -> Tuple[SongProject, str, str]:
    """Render `TimingResult` into a `SongProject`, run `DetectionPipeline`, and hydrate overlays."""
    text = render_note_file(hdr_lines, result.beat_ms, result.gap_ms, result.notes)
    abs_audio = os.path.abspath(audio_path)

    pipe = detection_pipeline or create_default_detection_pipeline()
    old_fixes = pipe.fixes
    try:
        with tempfile.TemporaryDirectory(prefix="ultrastar_pitch_") as tmp:
            timed_path = os.path.join(tmp, "timed.txt")
            with open(timed_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)

            project = load_ultrastar_file(timed_path)
            project.file_path = None
            project.modified = True
            project.analysis.audio_mix_path = abs_audio

            # Attach existing vocals.wav next to the audio, or save separated vocals there by default
            probe = ProjectParser()
            probe.load_note_file(timed_path)
            probe.proj_dir = os.path.dirname(abs_audio)
            found_voc = probe.find_vocals_file()
            if found_voc is None and save_vocals_file and analysis.vocals is not None and analysis.vocals.size > 0:
                sep_name = separator_model or getattr(pipe, "vocal_model", None) or default_vocal_path() or ""
                found_voc = save_vocals_wav_next_to_audio(abs_audio, analysis.vocals, separator_name=sep_name)
            project.analysis.audio_vocals_path = found_voc

            pipe.fixes = ()
            pipe.transform(
                timed_path,
                None,
                postproc=postproc,
                use_vocals=True,
                audio=(mix_i16, analysis.vocals),
                saliences=(
                    analysis.salience_mix.astype(np.float32),
                    analysis.salience_vocals.astype(np.float32),
                ),
                progress=progress,
            )

            _, _, _, rendered_notes = project.export_ultrastar_lines_with_map()
            updates = _extract_pitch_updates(pipe, rendered_notes)
            for note in project.notes:
                if note.id in updates:
                    new_pitch, cands = updates[note.id]
                    note.pitch = new_pitch
                    note.pitch_candidates = cands
                    if reset_original_pitch:
                        note.original_pitch = new_pitch

            apply_analysis_to_project(project, analysis, mix_16k=mix_i16)
            apply_timing_metadata_to_lines(project, result)
            return project, pipe.last_models, pipe.last_sources
    finally:
        pipe.fixes = old_fixes
        pipe.release_models()


def run_timing_from_lyrics_job(
    audio_path: str,
    artist: str,
    title: str,
    language: str,
    lyrics_text: str,
    *,
    exact_lyrics: bool = False,
    use_cache: bool = True,
    save_vocals_file: bool = True,
    postproc: bool = True,
    detection_pipeline: Optional[DetectionPipeline] = None,
    timing_pipeline: Optional[TimingPipeline] = None,
    progress: Optional[Progress] = None,
) -> TimingJobOutcome:
    """Create a complete timed + pitch-detected `SongProject` from an audio file and lyrics."""
    if detection_pipeline is not None:
        detection_pipeline.release_models()
    tp = timing_pipeline or TimingPipeline(exact_lyrics=exact_lyrics, cache=use_cache)
    try:
        result, mix_i16, analysis = tp.analyse(audio_path, lyrics_text, language, progress=progress)
    finally:
        tp._models.clear()
        release_memory()

    hdrs = header_lines(artist, title, language, os.path.basename(audio_path))
    project, models_used, sources_used = _build_timed_project_with_pitches(
        audio_path,
        result,
        mix_i16,
        analysis,
        hdrs,
        detection_pipeline=detection_pipeline,
        postproc=postproc,
        progress=progress,
        reset_original_pitch=True,
        save_vocals_file=save_vocals_file,
        separator_model=getattr(tp, "vocal_model", None),
    )
    return TimingJobOutcome(
        project=project,
        timing_result=result,
        report_lines=lyrics_report(result),
        mix_16k=_int16_to_float32(mix_i16),
        vocals_16k=_int16_to_float32(analysis.vocals),
        models_used=models_used,
        sources_used=sources_used,
    )


def run_cached_retime_job(
    project_snapshot: SongProject,
    line_index: int,
    anchor_ms: float,
    *,
    postproc: bool = True,
    save_vocals_file: bool = True,
    detection_pipeline: Optional[DetectionPipeline] = None,
    timing_pipeline: Optional[TimingPipeline] = None,
    progress: Optional[Progress] = None,
) -> TimingJobOutcome:
    """
    Retime the current project using `TimingPipeline(exact_lyrics=True, cache=True)` with
    `@m:ss.d` anchors serialized from `project_snapshot.lines` (fast when cached in `analysis_cache`).
    """
    if project_snapshot.is_duet:
        raise ValueError(
            "Cached retiming is currently only available for single-voice songs (not duets)."
        )
    audio_path = project_snapshot.analysis.audio_mix_path
    if not audio_path or not os.path.isfile(audio_path):
        raise ValueError(
            "Cached retiming requires a local audio file (#MP3 / #AUDIO) on disk."
        )

    anchored_lyrics = project_to_anchored_lyrics(
        project_snapshot, override_anchor=(line_index, anchor_ms)
    )
    lang = language_code_from_header(project_snapshot)

    if detection_pipeline is not None:
        detection_pipeline.release_models()
    tp = timing_pipeline or TimingPipeline(exact_lyrics=True, cache=True)
    try:
        result, mix_i16, analysis = tp.analyse(
            audio_path, anchored_lyrics, lang, mode="hyph", progress=progress
        )
    finally:
        tp._models.clear()
        release_memory()

    artist = project_snapshot.headers.get("#ARTIST", "").strip() or "Unknown"
    title = project_snapshot.headers.get("#TITLE", "").strip() or "Untitled"
    hdrs = header_lines(artist, title, lang, os.path.basename(audio_path))
    project, models_used, sources_used = _build_timed_project_with_pitches(
        audio_path,
        result,
        mix_i16,
        analysis,
        hdrs,
        detection_pipeline=detection_pipeline,
        postproc=postproc,
        progress=progress,
        reset_original_pitch=False,
        save_vocals_file=save_vocals_file,
        separator_model=getattr(tp, "vocal_model", None),
    )

    # Preserve original pitches from snapshot so Original Diff stays intact across retiming
    _carry_original_pitches_from_snapshot(project, project_snapshot)

    # Preserve existing song headers, format version & file path while applying the new BPM/GAP
    merged_headers = copy.deepcopy(project_snapshot.headers)
    if project_snapshot.version is not None and project_snapshot.version[0] >= 2:
        project.bpm = 60000.0 / max(1e-6, result.beat_ms)
        merged_headers["#BPM"] = f"{project.bpm:.4f}"
    else:
        merged_headers["#BPM"] = project.headers["#BPM"]
    merged_headers["#GAP"] = project.headers["#GAP"]
    project.headers = merged_headers
    project.header_order = list(project_snapshot.header_order)
    project.file_path = project_snapshot.file_path
    project.version = project_snapshot.version
    if project_snapshot.analysis.audio_vocals_path:
        project.analysis.audio_vocals_path = project_snapshot.analysis.audio_vocals_path

    # Carry over anchors (including the newly updated anchor_ms on line_index)
    old_anchors: Dict[int, float] = {}
    for ln in project_snapshot.lines:
        if ln.anchor_ms is not None:
            old_anchors[ln.index] = ln.anchor_ms
    old_anchors[line_index] = anchor_ms
    for ln in project.lines:
        if ln.index in old_anchors:
            ln.anchor_ms = old_anchors[ln.index]
    if 0 <= line_index < len(project.lines):
        project.lines[line_index].status_note = (
            f"Retimed with anchor {format_anchor_timestamp(anchor_ms)}"
        )

    return TimingJobOutcome(
        project=project,
        timing_result=result,
        report_lines=lyrics_report(result),
        mix_16k=_int16_to_float32(mix_i16),
        vocals_16k=_int16_to_float32(analysis.vocals),
        models_used=models_used,
        sources_used=sources_used,
    )
