#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive Yass-inspired Piano-Roll canvas (QPainter), Overview Minimap, and QUndoCommands
for the ultrastar_pitch Qt Song Editor mockup.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QUndoCommand,
    QWheelEvent,
)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .models import (
    MIN_CANDIDATE_PROB,
    HygieneIssue,
    Note,
    SongLine,
    SongProject,
    format_clock,
    format_prob_pct,
    format_time,
    pitch_to_name,
)
from .spectrum import HOP_MS, MIDI_MAX, N_ROWS, PER_ST, SpectrumCache
from .theme import COLORS


BLACK_KEYS = {1, 3, 6, 8, 10}  # C#, D#, F#, G#, A#


# --------------------------------------------------------------------------- #
# Undo / Redo commands
# --------------------------------------------------------------------------- #

class ModifyNoteCommand(QUndoCommand):
    """Undoable modification of a single note's geometry, pitch, kind, or syllable."""

    def __init__(
        self,
        project: SongProject,
        note_id: int,
        old_state: Tuple[int, int, int, str, str],
        new_state: Tuple[int, int, int, str, str],
        on_applied,
        description: str = "Edit note",
    ):
        super().__init__(description)
        self._project = project
        self._note_id = note_id
        self._old = old_state
        self._new = new_state
        self._on_applied = on_applied

    def _apply(self, state: Tuple[int, int, int, str, str]) -> None:
        note = self._project.note_by_id(self._note_id)
        if note is None:
            return
        note.start, note.duration, note.pitch, note.kind, note.text = state
        self._project.modified = True
        self._on_applied(self._note_id)

    def redo(self) -> None:
        self._apply(self._new)

    def undo(self) -> None:
        self._apply(self._old)


HeaderState = Tuple[
    Dict[str, str],
    List[str],
    float,
    float,
    Optional[Tuple[int, int, int]],
]


def capture_header_state(project: SongProject) -> HeaderState:
    """Capture an exact lossless snapshot of headers, header order, BPM, GAP, and version."""
    return (
        dict(project.headers),
        list(project.header_order),
        float(project.bpm),
        float(project.gap_ms),
        project.version,
    )


def restore_header_state(project: SongProject, state: HeaderState) -> None:
    """Restore an exact lossless snapshot of headers, header order, BPM, GAP, and version."""
    headers, header_order, bpm, gap_ms, version = state
    project.headers = dict(headers)
    project.header_order = list(header_order)
    project.bpm = float(bpm)
    project.gap_ms = float(gap_ms)
    project.version = version


class HeaderChangeCommand(QUndoCommand):
    """Undoable header / #BPM / #GAP / #VERSION mutation preserving exact header strings."""

    def __init__(
        self,
        project: SongProject,
        old_state: HeaderState,
        new_state: HeaderState,
        on_applied,
        description: str,
    ):
        super().__init__(description)
        self._project = project
        self._old_state = (
            dict(old_state[0]), list(old_state[1]), float(old_state[2]), float(old_state[3]), old_state[4]
        )
        self._new_state = (
            dict(new_state[0]), list(new_state[1]), float(new_state[2]), float(new_state[3]), new_state[4]
        )
        self._on_applied = on_applied

    def redo(self) -> None:
        restore_header_state(self._project, self._new_state)
        self._project.modified = True
        self._on_applied()

    def undo(self) -> None:
        restore_header_state(self._project, self._old_state)
        self._project.modified = True
        self._on_applied()


class SnapshotProjectCommand(QUndoCommand):
    """Undoable bulk edit (e.g., DRC Auto-Fix, Split/Join, Pitch Detection, Cached Retime)."""

    def __init__(
        self,
        project: SongProject,
        old_notes: List[Note],
        old_lines: List[SongLine],
        new_notes: List[Note],
        new_lines: List[SongLine],
        on_applied,
        description: str,
        old_extra: Optional[Tuple[bool, List[str], List[int]]] = None,
        new_extra: Optional[Tuple[bool, List[str], List[int]]] = None,
        old_timing: Optional[Tuple[float, float]] = None,
        new_timing: Optional[Tuple[float, float]] = None,
        old_analysis: Optional[Tuple[List[Optional[float]], List[Tuple[float, float]]]] = None,
        new_analysis: Optional[Tuple[List[Optional[float]], List[Tuple[float, float]]]] = None,
        old_header_state: Optional[HeaderState] = None,
        new_header_state: Optional[HeaderState] = None,
    ):
        super().__init__(description)
        self._project = project
        self._old_notes = copy.deepcopy(old_notes)
        self._old_lines = copy.deepcopy(old_lines)
        self._new_notes = copy.deepcopy(new_notes)
        self._new_lines = copy.deepcopy(new_lines)
        self._old_extra = copy.deepcopy(old_extra)
        self._new_extra = copy.deepcopy(new_extra)
        self._old_timing = old_timing
        self._new_timing = new_timing
        self._old_analysis = (list(old_analysis[0]), list(old_analysis[1])) if old_analysis is not None else None
        self._new_analysis = (list(new_analysis[0]), list(new_analysis[1])) if new_analysis is not None else None
        self._old_header_state = (
            (
                dict(old_header_state[0]),
                list(old_header_state[1]),
                float(old_header_state[2]),
                float(old_header_state[3]),
                old_header_state[4],
            )
            if old_header_state is not None
            else None
        )
        self._new_header_state = (
            (
                dict(new_header_state[0]),
                list(new_header_state[1]),
                float(new_header_state[2]),
                float(new_header_state[3]),
                new_header_state[4],
            )
            if new_header_state is not None
            else None
        )
        self._on_applied = on_applied

    def _apply_extra(self, extra: Optional[Tuple[bool, List[str], List[int]]]) -> None:
        if extra is None:
            return
        has_end, trailing, voices = extra
        self._project.has_end_marker = has_end
        self._project.trailing_lines_after_end = list(trailing)
        self._project.voices = list(voices)

    def _apply_timing(self, timing: Optional[Tuple[float, float]]) -> None:
        if timing is None:
            return
        bpm, gap_ms = timing
        self._project.bpm = bpm
        self._project.gap_ms = gap_ms
        self._project.headers["#BPM"] = f"{bpm:.4f}".rstrip("0").rstrip(".")
        self._project.headers["#GAP"] = f"{gap_ms:.3f}".rstrip("0").rstrip(".")

    def _apply_analysis(self, analysis_state: Optional[Tuple[List[Optional[float]], List[Tuple[float, float]]]]) -> None:
        if analysis_state is None:
            return
        rmvpe_curve, onsets = analysis_state
        self._project.analysis.rmvpe_pitch = list(rmvpe_curve)
        self._project.analysis.onsets = list(onsets)

    def redo(self) -> None:
        self._project.notes = copy.deepcopy(self._new_notes)
        self._project.lines = copy.deepcopy(self._new_lines)
        self._apply_extra(self._new_extra)
        if self._new_header_state is not None:
            restore_header_state(self._project, self._new_header_state)
        else:
            self._apply_timing(self._new_timing)
        self._apply_analysis(self._new_analysis)
        self._project.modified = True
        self._on_applied()

    def undo(self) -> None:
        self._project.notes = copy.deepcopy(self._old_notes)
        self._project.lines = copy.deepcopy(self._old_lines)
        self._apply_extra(self._old_extra)
        if self._old_header_state is not None:
            restore_header_state(self._project, self._old_header_state)
        else:
            self._apply_timing(self._old_timing)
        self._apply_analysis(self._old_analysis)
        self._project.modified = True
        self._on_applied()


# --------------------------------------------------------------------------- #
# Piano-Roll Widget
# --------------------------------------------------------------------------- #

class PianoRollWidget(QWidget):
    """
    Custom QPainter piano-roll editor featuring:
    - Piano keyboard gutter with note names & UltraStar pitch numbers
    - Time/beat ruler with draggable playhead, line break markers, & @timestamp pins
    - Smooth overlays: Waveform (Mix/Vocals), RMVPE continuous pitch curve, CueNet onsets, Original pitch ghosts
    - Direct note drag (pitch & beat), edge resize, inline syllable edit, and background pan
    - Single-Line focus mode (Yass classic) & Multi-Line timeline mode
    """

    note_selected = Signal(object)      # Optional[int] primary note_id
    selection_changed = Signal(object, object)  # (Optional[int] primary_id, List[int] selected_ids)
    line_activated = Signal(int)        # active line_index
    playhead_changed = Signal(float)    # playhead_ms
    playhead_scrubbed = Signal(float)   # playhead_ms (explicit user ruler click/drag)
    pitch_clicked = Signal(int)         # UltraStar pitch clicked on left piano keyboard gutter
    viewport_changed = Signal()         # emitted whenever scroll/zoom changes
    note_edit_committed = Signal(int, tuple, tuple, str)  # note_id, old_state, new_state, desc
    notes_batch_edit_committed = Signal(object, object, str)  # old_notes, new_notes, desc
    note_split_requested = Signal(int, int)  # (note_id, split_beat)
    linebreak_moved = Signal(int, int, int)  # line_index, old_beat, new_beat
    candidate_pitch_selected = Signal(int, int)  # (note_id, candidate_pitch)
    spectrum_options_changed = Signal()  # emitted when 64ms/harmonics toggles change
    status_hint = Signal(str)

    KEY_WIDTH = 66
    RULER_HEIGHT = 36
    EDGE_HIT_PX = 7

    def __init__(self, project: SongProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(260)

        self.project: SongProject = project
        self.issues: List[HygieneIssue] = []
        self._error_note_ids: Set[int] = set()
        self._style_note_ids: Set[int] = set()

        # Selection & view state
        self.selected_note_id: Optional[int] = None
        self.selected_note_ids: Set[int] = set()
        self.active_line_index: int = 0
        self.playhead_ms: float = project.beat_to_ms(0)

        # Viewport parameters
        self.view_start_beat: float = -4.0
        self.px_per_beat: float = 16.0
        self.top_pitch: float = 19.0
        self.px_per_semi: float = 22.0
        self.vertical_mode: str = "song"  # "song" (song-static) | "harmonics" (song + 2x..4x/5x overtones)
        self._vertical_user_adjusted: bool = False

        # Background & overlay toggles (background & candidates off by default)
        self.background_mode: str = "none"  # "none" | "waveform" | "spectrum_mix" | "spectrum_vocals"
        self.show_waveform: bool = False
        self.waveform_source: str = "vocals"  # "vocals" | "mix"
        self.spectrum_short_window: bool = False  # False: 128 ms (2048 FFT), True: 64 ms (1024 -> 4096 FFT)
        self.show_harmonics: bool = False  # Optional view: project 2x..5x note multiples onto overtones
        self.show_rmvpe: bool = False
        self.show_onsets: bool = False
        self.show_original_ghosts: bool = False
        self.show_pitch_candidates: bool = False  # Top-3 clickable pitch candidates on canvas

        self._spectrum_cache = SpectrumCache(project)
        # Waveforms & spectrograms are populated asynchronously via set_decoded_audio_16k() (H7)

        # Compact floating spectrum HUD in top-right canvas corner (shown only in spectrum modes)
        self._build_spectrum_overlay_bar()

        # Interaction state
        self._hover_note_id: Optional[int] = None
        self._hover_candidate: Optional[Tuple[int, int]] = None  # (note_id, cand_pitch)
        self._hover_pitch: Optional[int] = None
        self._hover_break_line: Optional[int] = None
        self._playing_midi_pitch: Optional[int] = None
        self._drag_mode: Optional[str] = None  # None | 'move' | 'move_group' | 'resize_l' | 'resize_r' | 'pan' | 'scrub' | 'linebreak'
        self._drag_note_id: Optional[int] = None
        self._drag_harmonic: int = 1  # 1 for fundamental note, 2..5 when dragging a harmonic multiple
        self._drag_break_line: Optional[int] = None
        self._drag_break_orig_beat: Optional[int] = None
        self._drag_origin_pos: QPointF = QPointF()
        self._drag_origin_state: Optional[Tuple[int, int, int, str, str]] = None
        self._drag_group_origin_notes: Optional[List[Note]] = None
        self._drag_group_origin_map: Dict[int, Tuple[int, int]] = {}  # note_id -> (start, pitch)
        self._drag_group_moved: bool = False
        self._drag_origin_view: Tuple[float, float] = (0.0, 0.0)
        self._drag_hud_text: str = ""
        self._drag_hud_pos: QPointF = QPointF()

        # Inline syllable editor
        self._inline_editor: Optional[QLineEdit] = None
        self._inline_note_id: Optional[int] = None

    def _build_spectrum_overlay_bar(self) -> None:
        bar = QFrame(self)
        bar.setStyleSheet(
            """
            QFrame {
                background-color: rgba(20, 24, 33, 215);
                border: 1px solid #3f495e;
                border-radius: 7px;
            }
            QLabel {
                color: #cbd5e1;
                font-size: 11px;
                border: none;
                background: transparent;
                padding: 0 3px;
            }
            QPushButton {
                background-color: #222733;
                color: #cbd5e1;
                border: 1px solid #3f495e;
                border-radius: 9px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #31384a;
            }
            QPushButton:checked {
                background-color: #243757;
                border-color: #4c8dff;
                color: #ffffff;
            }
            """
        )
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(7, 4, 7, 4)
        hl.setSpacing(5)

        self._spec_lbl = QLabel("Spectrum")
        self._btn_short_win = QPushButton("64 ms")
        self._btn_short_win.setCheckable(True)
        self._btn_short_win.setChecked(self.spectrum_short_window)
        self._btn_short_win.setToolTip(
            "Short window (64 ms, n_fft=1024 → 4096) instead of standard (128 ms, n_fft=2048)"
        )
        self._btn_short_win.toggled.connect(self._on_short_win_pill)

        self._btn_harmonics = QPushButton("Multiples 2–5×")
        self._btn_harmonics.setCheckable(True)
        self._btn_harmonics.setChecked(self.show_harmonics)
        self._btn_harmonics.setToolTip(
            "Optional view: project note multiples (2nd–5th overtones) onto the spectrum (H)"
        )
        self._btn_harmonics.toggled.connect(self._on_harmonics_pill)

        self._btn_y_mode = QPushButton("Y: +Overtones")
        self._btn_y_mode.setCheckable(True)
        self._btn_y_mode.setChecked(self.vertical_mode == "harmonics")
        self._btn_y_mode.setToolTip(
            "Switch static vertical axis between song pitch range and song + overtones"
        )
        self._btn_y_mode.clicked.connect(self._on_y_mode_pill)

        hl.addWidget(self._spec_lbl)
        hl.addWidget(self._btn_short_win)
        hl.addWidget(self._btn_harmonics)
        hl.addWidget(self._btn_y_mode)
        bar.setVisible(False)
        self._spec_bar = bar

    def _position_spectrum_bar(self) -> None:
        if not hasattr(self, "_spec_bar"):
            return
        self._spec_bar.adjustSize()
        bw = self._spec_bar.sizeHint().width()
        bh = self._spec_bar.sizeHint().height()
        x = max(self.KEY_WIDTH + 8, self.width() - bw - 10)
        y = self.RULER_HEIGHT + 8
        self._spec_bar.setGeometry(x, y, bw, bh)

    def _update_spectrum_bar_label(self) -> None:
        if not hasattr(self, "_spec_bar"):
            return
        is_spec = self.background_mode in ("spectrum_mix", "spectrum_vocals")
        self._spec_bar.setVisible(is_spec)
        if not is_spec:
            return
        src = "vocals" if self.background_mode == "spectrum_vocals" else "mix"
        is_real = self._spectrum_cache.is_real_audio(src)
        src_name = "Vocal Spectrum" if src == "vocals" else "Spectrum (Mix)"
        win_txt = "64 ms" if self.spectrum_short_window else "128 ms"
        origin = "Audio" if is_real else "Preview"
        self._spec_lbl.setText(f"{src_name} • {win_txt} • {origin}")
        self._btn_y_mode.blockSignals(True)
        self._btn_y_mode.setChecked(self.vertical_mode == "harmonics" and not self._vertical_user_adjusted)
        self._btn_y_mode.setText("Y: Reset" if self._vertical_user_adjusted else "Y: +Overtones")
        self._btn_y_mode.blockSignals(False)
        self._position_spectrum_bar()

    def _on_short_win_pill(self, checked: bool) -> None:
        if self.spectrum_short_window != checked:
            self.set_spectrum_short_window(checked)
            self.spectrum_options_changed.emit()

    def _on_harmonics_pill(self, checked: bool) -> None:
        if self.show_harmonics != checked:
            self.set_show_harmonics(checked)
            self.spectrum_options_changed.emit()

    def _on_y_mode_pill(self, checked: bool) -> None:
        if self._vertical_user_adjusted:
            # First click after manual vertical pan/zoom restores clean song-static axis
            self.set_vertical_mode(self.vertical_mode)
        else:
            self.set_vertical_mode("harmonics" if checked else "song")
        self.spectrum_options_changed.emit()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._vertical_user_adjusted and self.height() > self.RULER_HEIGHT + 40:
            self.fit_vertical_song_range(emit_viewport=True)
        self._position_spectrum_bar()

    def set_background_mode(self, mode: str) -> bool:
        """
        Switch canvas background between 'waveform', 'spectrum_mix', 'spectrum_vocals', and 'none'.
        Returns True if real audio is backing the selected spectrum mode (or waveform).
        """
        if mode not in ("waveform", "spectrum_mix", "spectrum_vocals", "none"):
            mode = "waveform"
        self.background_mode = mode
        self.show_waveform = mode == "waveform"
        is_real = False
        if mode in ("spectrum_mix", "spectrum_vocals"):
            src = "vocals" if mode == "spectrum_vocals" else "mix"
            _, is_real = self._spectrum_cache.get_image(src, short_window=self.spectrum_short_window)
        self._update_spectrum_bar_label()
        self.update()
        return is_real

    def set_spectrum_short_window(self, enabled: bool) -> None:
        self.spectrum_short_window = enabled
        self._btn_short_win.blockSignals(True)
        self._btn_short_win.setChecked(enabled)
        self._btn_short_win.blockSignals(False)
        if self.background_mode in ("spectrum_mix", "spectrum_vocals"):
            src = "vocals" if self.background_mode == "spectrum_vocals" else "mix"
            self._spectrum_cache.get_image(src, short_window=enabled)
        self._update_spectrum_bar_label()
        self.update()

    def set_show_harmonics(self, enabled: bool) -> None:
        self.show_harmonics = enabled
        self._btn_harmonics.blockSignals(True)
        self._btn_harmonics.setChecked(enabled)
        self._btn_harmonics.blockSignals(False)
        if not self._vertical_user_adjusted:
            target_vmode = "harmonics" if enabled else "song"
            if self.vertical_mode != target_vmode:
                self.vertical_mode = target_vmode
                self.fit_vertical_song_range(emit_viewport=True)
        self._update_spectrum_bar_label()
        self.update()

    def set_vertical_mode(self, mode: str) -> None:
        """Set static vertical axis mode ('song' | 'harmonics') and re-center vertically."""
        self.vertical_mode = "harmonics" if mode == "harmonics" else "song"
        self._vertical_user_adjusted = False
        self.fit_vertical_song_range(emit_viewport=True)
        self._update_spectrum_bar_label()
        self.update()

    def fit_vertical_song_range(self, emit_viewport: bool = False) -> None:
        """
        Compute a song-static vertical pitch range that cleanly fills the current canvas height:
        - 'song': fits all notes of the entire song with comfortable padding (Yass-style static Y)
        - 'harmonics': extends upward to include 2x..4x/5x overtones (capped at MIDI C7 = +36)
        """
        if not self.project.notes:
            return
        pitches = [n.pitch for n in self.project.notes]
        for n in self.project.notes:
            if n.original_pitch is not None:
                pitches.append(n.original_pitch)
            if n.rmvpe_pitch is not None:
                pitches.append(int(round(n.rmvpe_pitch)))
        p_min, p_max = float(min(pitches)), float(max(pitches))
        canvas_h = max(160.0, self.height() - self.RULER_HEIGHT)

        if self.vertical_mode == "harmonics":
            low = min(-24.0, p_min - 2.0) if p_min < -22.0 else max(-24.0, p_min - 2.0)
            high = min(36.0, max(p_max + 20.5, low + 34.0))
            span = max(28.0, high - low)
            self.px_per_semi = max(8.5, min(20.0, canvas_h / span))
            mid = (low + high) / 2.0
        else:
            span = max(18.0, (p_max - p_min) + 6.5)
            self.px_per_semi = max(10.0, min(32.0, canvas_h / span))
            mid = (p_min + p_max) / 2.0

        # pitch_to_y(p) is top edge of row p -> center of row `mid` lands at exact canvas center
        self.top_pitch = mid + self.visible_semitone_span() / 2.0 - 0.5
        self.update()
        if emit_viewport:
            self.viewport_changed.emit()

    # ---- Data & view setters --------------------------------------------- #

    def set_project(self, project: SongProject) -> None:
        self._close_inline_editor(commit=False)
        self.project = project
        self._spectrum_cache = SpectrumCache(project)
        # Never block the UI thread decoding ffmpeg here; _begin_audio_load() populates
        # SpectrumCache & real waveforms asynchronously via set_decoded_audio_16k() (H7).
        self._vertical_user_adjusted = False
        first_id = project.notes[0].id if project.notes else None
        self.selected_note_id = first_id
        self.selected_note_ids = {first_id} if first_id is not None else set()
        self.active_line_index = 0
        self.playhead_ms = project.beat_to_ms(project.notes[0].start if project.notes else 0)
        self.fit_vertical_song_range(emit_viewport=False)
        self.fit_initial_view()
        self._update_spectrum_bar_label()
        self.update()
        self.viewport_changed.emit()

    def set_decoded_audio_16k(
        self,
        mix_16k: Optional[np.ndarray],
        vocals_16k: Optional[np.ndarray],
    ) -> None:
        """Feed background-decoded 16 kHz audio into SpectrumCache and real waveform envelopes."""
        from .spectrum import compute_waveform_envelope

        analysis = self.project.analysis
        if mix_16k is not None and mix_16k.size > 0:
            self._spectrum_cache.set_pcm("mix", mix_16k)
            analysis.waveform_mix = compute_waveform_envelope(mix_16k)
            analysis.duration_ms = max(analysis.duration_ms, len(analysis.waveform_mix) * HOP_MS)
        if vocals_16k is not None and vocals_16k.size > 0:
            self._spectrum_cache.set_pcm("vocals", vocals_16k)
            analysis.waveform_vocals = compute_waveform_envelope(vocals_16k)
            analysis.duration_ms = max(analysis.duration_ms, len(analysis.waveform_vocals) * HOP_MS)
        self._update_spectrum_bar_label()
        self.update()

    def set_issues(self, issues: List[HygieneIssue]) -> None:
        self.issues = issues
        self._error_note_ids = {i.note_id for i in issues if i.severity == "error" and i.note_id is not None}
        self._style_note_ids = {i.note_id for i in issues if i.severity == "style" and i.note_id is not None}
        self.update()

    def set_playhead_ms(self, ms: float, auto_follow: bool = False) -> None:
        self.playhead_ms = max(0.0, ms)
        if auto_follow:
            beat = self.project.ms_to_beat(self.playhead_ms)
            vis_beats = self.visible_beat_span()
            if beat > self.view_start_beat + vis_beats * 0.85 or beat < self.view_start_beat:
                self.view_start_beat = max(-6.0, beat - vis_beats * 0.2)
                self.viewport_changed.emit()
        self.update()

    def set_zoom(self, px_per_beat: Optional[float] = None, px_per_semi: Optional[float] = None) -> None:
        if px_per_beat is not None:
            center_beat = self.view_start_beat + self.visible_beat_span() / 2.0
            self.px_per_beat = max(1.0, min(60.0, px_per_beat))
            self.view_start_beat = max(-10.0, center_beat - self.visible_beat_span() / 2.0)
        if px_per_semi is not None:
            self._vertical_user_adjusted = True
            center_pitch = self.top_pitch - self.visible_semitone_span() / 2.0
            self.px_per_semi = max(8.0, min(42.0, px_per_semi))
            self.top_pitch = center_pitch + self.visible_semitone_span() / 2.0
            self._update_spectrum_bar_label()
        self.update()
        self.viewport_changed.emit()

    def fit_initial_view(self) -> None:
        """Frame the first ~1.3–2 lines horizontally while keeping the song-static vertical axis."""
        if not self.project.notes:
            return
        b0, b1 = self.project.line_beat_range(0)
        canvas_w = max(600.0, self.width() - self.KEY_WIDTH)
        span = max(40.0, (b1 - b0) * 1.25)
        self.px_per_beat = max(1.5, min(18.0, canvas_w / span))
        self.view_start_beat = max(-6.0, b0 - max(4.0, (b1 - b0) * 0.06))
        if not self._vertical_user_adjusted:
            self.fit_vertical_song_range(emit_viewport=False)

    def fit_line(self, line_index: int) -> None:
        """Fit the active line horizontally while keeping the vertical pitch axis static."""
        self.active_line_index = line_index
        line_notes = self.project.notes_in_line(line_index)
        if not line_notes:
            return
        b0 = min(n.start for n in line_notes)
        b1 = max(n.end for n in line_notes)
        if 0 <= line_index < len(self.project.lines):
            bb = self.project.lines[line_index].break_beat
            if bb is not None and b0 - 24 <= bb < b0:
                b0 = bb
        pad = max(4.0, (b1 - b0) * 0.08)
        span = max(16.0, (b1 - b0) + 2.0 * pad)
        canvas_w = max(200.0, self.width() - self.KEY_WIDTH)
        self.px_per_beat = max(1.0, min(42.0, canvas_w / span))
        self.view_start_beat = max(-10.0, b0 - pad)
        self.update()
        self.viewport_changed.emit()

    def fit_notes(self, note_ids: List[int], granularity: str = "range") -> None:
        """
        Frame the horizontal viewport around a selection of notes according to its granularity
        while keeping the vertical pitch axis static (Yass-style):
        - 'syllable': frame the syllable's full line horizontally
        - 'word' / 'range': zoom horizontally into the marked syllables with surrounding context
        - 'line': fit the entire line horizontally
        - 'lines': zoom out horizontally to frame all selected lines at once
        """
        id_set = set(note_ids)
        notes = [n for n in self.project.notes if n.id in id_set]
        if not notes:
            return

        if granularity in ("syllable", "line"):
            self.fit_line(notes[0].line_index)
            return

        canvas_w = max(200.0, self.width() - self.KEY_WIDTH)

        b0 = min(n.start for n in notes)
        b1 = max(n.end for n in notes)
        beat_len = max(4.0, float(b1 - b0))

        if granularity == "lines":
            pad = max(4.0, beat_len * 0.06)
            total_span = beat_len + 2.0 * pad
            self.px_per_beat = max(1.0, min(42.0, canvas_w / total_span))
            self.view_start_beat = max(-10.0, b0 - pad)
        else:
            # 'word' or partial-line 'range': zoomed-in horizontal focus with generous context
            pad = max(6.0, beat_len * 0.65)
            total_span = beat_len + 2.0 * pad
            self.px_per_beat = max(1.5, min(34.0, canvas_w / total_span))
            center_b = (b0 + b1) / 2.0
            self.view_start_beat = max(-10.0, center_b - self.visible_beat_span() / 2.0)

        self.update()
        self.viewport_changed.emit()

    def ensure_notes_visible(self, note_ids: List[int]) -> None:
        """Pan viewport (without changing zoom) so the selection range is visible."""
        id_set = set(note_ids)
        notes = [n for n in self.project.notes if n.id in id_set]
        if not notes:
            return
        b0 = min(n.start for n in notes)
        b1 = max(n.end for n in notes)
        vis = self.visible_beat_span()
        changed = False
        if b0 < self.view_start_beat + 2 or b1 > self.view_start_beat + vis - 2:
            if (b1 - b0) < vis * 0.85:
                center = (b0 + b1) / 2.0
                self.view_start_beat = max(-10.0, center - vis / 2.0)
            else:
                self.view_start_beat = max(-10.0, b0 - vis * 0.12)
            changed = True

        # Only pan vertically if the user manually zoomed/scrolled vertically and notes fell out of view
        if self._vertical_user_adjusted:
            p_min = min(n.pitch for n in notes)
            p_max = max(n.pitch for n in notes)
            bot_pitch = self.top_pitch - self.visible_semitone_span()
            if p_max > self.top_pitch - 1.5 or p_min < bot_pitch + 1.5:
                mid = (p_min + p_max) / 2.0
                self.top_pitch = mid + self.visible_semitone_span() / 2.0 - 0.5
                changed = True
        if changed:
            self.viewport_changed.emit()

    def ordered_selected_note_ids(self) -> List[int]:
        """Return currently selected note IDs in song order."""
        if not self.selected_note_ids:
            return []
        return [
            n.id
            for n in sorted(self.project.notes, key=lambda x: (x.line_index, x.start, x.id))
            if n.id in self.selected_note_ids
        ]

    def _active_line_set(self) -> Set[int]:
        """Lines currently considered active (for un-dimming in single-line mode)."""
        lines = {n.line_index for n in self.project.notes if n.id in self.selected_note_ids}
        return lines if lines else {self.active_line_index}

    def center_on_line(self, line_index: int, fit_zoom: bool = False) -> None:
        self.active_line_index = line_index
        if fit_zoom:
            self.fit_line(line_index)
            return
        line_notes = self.project.notes_in_line(line_index)
        if not line_notes:
            return
        b0 = min(n.start for n in line_notes)
        self.view_start_beat = max(-6.0, b0 - 12.0)
        self.update()
        self.viewport_changed.emit()

    def select_notes(
        self,
        note_ids: List[int],
        *,
        ensure_visible: bool = False,
        fit_selection: bool = False,
        granularity: str = "range",
        sync_playhead: bool = False,
    ) -> None:
        id_set = set(note_ids)
        ordered_notes = [
            n
            for n in sorted(self.project.notes, key=lambda x: (x.line_index, x.start, x.id))
            if n.id in id_set
        ]
        ordered_ids = [n.id for n in ordered_notes]
        self.selected_note_ids = set(ordered_ids)
        self.selected_note_id = ordered_ids[0] if ordered_ids else None

        if ordered_notes:
            first_note = ordered_notes[0]
            if first_note.line_index != self.active_line_index:
                self.active_line_index = first_note.line_index
                self.line_activated.emit(first_note.line_index)

            if sync_playhead:
                self.playhead_ms = max(0.0, self.project.beat_to_ms(first_note.start))
                self.playhead_changed.emit(self.playhead_ms)

            if fit_selection:
                self.fit_notes(ordered_ids, granularity=granularity)
            elif ensure_visible:
                self.ensure_notes_visible(ordered_ids)

        self.note_selected.emit(self.selected_note_id)
        self.selection_changed.emit(self.selected_note_id, ordered_ids)
        self.update()

    def select_note(self, note_id: Optional[int], ensure_visible: bool = False) -> None:
        self.select_notes(
            [note_id] if note_id is not None else [],
            ensure_visible=ensure_visible,
        )

    # ---- Coordinate conversions ------------------------------------------ #

    def visible_beat_span(self) -> float:
        return max(1.0, (self.width() - self.KEY_WIDTH) / self.px_per_beat)

    def visible_semitone_span(self) -> float:
        return max(1.0, (self.height() - self.RULER_HEIGHT) / self.px_per_semi)

    def beat_to_x(self, beat: float) -> float:
        return self.KEY_WIDTH + (beat - self.view_start_beat) * self.px_per_beat

    def x_to_beat(self, x: float) -> float:
        return self.view_start_beat + (x - self.KEY_WIDTH) / self.px_per_beat

    def ms_to_x(self, ms: float) -> float:
        return self.beat_to_x(self.project.ms_to_beat(ms))

    def pitch_to_y(self, pitch: float) -> float:
        """Top Y coordinate of a semitone row."""
        return self.RULER_HEIGHT + (self.top_pitch - pitch) * self.px_per_semi

    def y_to_pitch(self, y: float) -> int:
        return int(round(self.top_pitch - (y - self.RULER_HEIGHT) / self.px_per_semi - 0.5))

    def note_rect(self, note: Note) -> QRectF:
        x = self.beat_to_x(note.start)
        w = max(6.0, note.duration * self.px_per_beat)
        y = self.pitch_to_y(note.pitch) + 2.0
        h = max(8.0, self.px_per_semi - 4.0)
        return QRectF(x, y, w, h)

    # ---- Painting -------------------------------------------------------- #

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = self.width(), self.height()
        canvas_rect = QRectF(self.KEY_WIDTH, self.RULER_HEIGHT, w - self.KEY_WIDTH, h - self.RULER_HEIGHT)

        # Base background
        p.fillRect(self.rect(), QColor(COLORS["bg_base"]))

        # 1. Background (Magma log-frequency spectrogram or dark pitch lanes)
        is_spectrum = self.background_mode in ("spectrum_mix", "spectrum_vocals")
        p.save()
        p.setClipRect(canvas_rect)
        if is_spectrum:
            p.fillRect(canvas_rect, QColor(0, 0, 4))
            self._draw_spectrogram(p, canvas_rect)
            self._draw_pitch_grid(p, canvas_rect, spectrum_overlay=True)
            self._draw_line_regions(p, canvas_rect)
            self._draw_beat_grid(p, canvas_rect, spectrum_overlay=True)
        else:
            self._draw_pitch_grid(p, canvas_rect, spectrum_overlay=False)
            self._draw_line_regions(p, canvas_rect)
            self._draw_beat_grid(p, canvas_rect, spectrum_overlay=False)
            if self.background_mode == "waveform":
                self._draw_waveform(p, canvas_rect)

        # 2. Signal overlays
        if self.show_onsets:
            self._draw_onsets(p, canvas_rect)
        if self.show_rmvpe:
            self._draw_rmvpe_curve(p, canvas_rect)

        # 3. Original pitch ghost notes (before pitch detection)
        if self.show_original_ghosts:
            self._draw_original_ghosts(p, canvas_rect)

        # 4. Top-3 pitch candidates, harmonic multiples, and notes
        if self.show_pitch_candidates:
            self._draw_pitch_candidates(p, canvas_rect)
        if self.show_harmonics:
            self._draw_harmonics(p, canvas_rect)
        self._draw_notes(p, canvas_rect)
        if self.show_harmonics:
            self._draw_selected_harmonic_guides(p, canvas_rect)

        # 5. Playhead vertical line (or clean empty-state prompt when no song is loaded)
        if self.project.is_empty:
            self._draw_empty_state(p, canvas_rect)
        else:
            self._draw_playhead_line(p, canvas_rect)

        # 6. Drag HUD tooltip
        if self._drag_mode in ("move", "move_group", "resize_l", "resize_r") and self._drag_hud_text:
            self._draw_drag_hud(p)
        p.restore()

        # 7. Left piano keyboard gutter
        self._draw_piano_keys(p, h)

        # 8. Top ruler (timestamps, beats, line breaks, anchors, playhead handle)
        self._draw_ruler(p, w)

        # Top-left corner block
        corner = QRectF(0, 0, self.KEY_WIDTH, self.RULER_HEIGHT)
        p.fillRect(corner, QColor(COLORS["bg_panel"]))
        p.setPen(QColor(COLORS["border"]))
        p.drawLine(QPointF(self.KEY_WIDTH, 0), QPointF(self.KEY_WIDTH, h))
        p.drawLine(QPointF(0, self.RULER_HEIGHT), QPointF(w, self.RULER_HEIGHT))
        p.setPen(QColor(COLORS["text_muted"]))
        font = QFont(self.font())
        font.setPointSize(8)
        font.setBold(True)
        p.setFont(font)
        p.drawText(corner, Qt.AlignmentFlag.AlignCenter, "PITCH")

    def _draw_spectrogram(self, p: QPainter, rect: QRectF) -> None:
        src = "vocals" if self.background_mode == "spectrum_vocals" else "mix"
        img, _ = self._spectrum_cache.get_image(src, short_window=self.spectrum_short_window)
        if img.isNull() or img.width() <= 0 or img.height() <= 0:
            return

        n_frames = img.width()
        t_left_ms = self.project.beat_to_ms(self.view_start_beat)
        t_right_ms = self.project.beat_to_ms(self.view_start_beat + self.visible_beat_span())
        c0 = max(0, int(math.floor(t_left_ms / HOP_MS)) - 1)
        c1 = min(n_frames, int(math.ceil(t_right_ms / HOP_MS)) + 2)
        if c1 <= c0:
            return

        # Row 0 center is MIDI_MAX (C7 = UltraStar +36), top edge is +36.125 (PER_ST = 4)
        top_usdx_edge = (MIDI_MAX - 60.0) + 0.5 / PER_ST
        vis_top_usdx = self.top_pitch + 0.5
        vis_bot_usdx = self.top_pitch - self.visible_semitone_span() + 0.5
        r0 = max(0, int(math.floor((top_usdx_edge - vis_top_usdx) * PER_ST)) - 1)
        r1 = min(N_ROWS, int(math.ceil((top_usdx_edge - vis_bot_usdx) * PER_ST)) + 1)
        if r1 <= r0:
            return

        dst_x0 = self.ms_to_x((c0 - 0.5) * HOP_MS)
        dst_x1 = self.ms_to_x((c1 - 0.5) * HOP_MS)
        dst_y0 = self.pitch_to_y(top_usdx_edge - r0 / float(PER_ST)) + 0.5 * self.px_per_semi
        dst_y1 = self.pitch_to_y(top_usdx_edge - r1 / float(PER_ST)) + 0.5 * self.px_per_semi

        p.save()
        # Match HTML5 Canvas imageSmoothingEnabled = false for crisp 25-cent / 10-ms bins
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.drawImage(
            QRectF(dst_x0, dst_y0, dst_x1 - dst_x0, dst_y1 - dst_y0),
            img,
            QRectF(c0, r0, c1 - c0, r1 - r0),
        )
        p.restore()

    def _draw_pitch_grid(self, p: QPainter, rect: QRectF, spectrum_overlay: bool = False) -> None:
        max_p = int(self.top_pitch) + 2
        min_p = int(self.top_pitch - self.visible_semitone_span()) - 2
        sel_note = self.project.note_by_id(self.selected_note_id) if self.selected_note_id else None

        for pitch in range(min_p, max_p + 1):
            y = self.pitch_to_y(pitch)
            row_rect = QRectF(rect.left(), y, rect.width(), self.px_per_semi)
            midi_pc = (60 + pitch) % 12

            if not spectrum_overlay:
                if midi_pc in BLACK_KEYS:
                    p.fillRect(row_rect, QColor("#11141a"))
                else:
                    p.fillRect(row_rect, QColor("#171b23"))

            if sel_note is not None and sel_note.pitch == pitch:
                p.fillRect(row_rect, QColor(76, 141, 255, 28 if spectrum_overlay else 22))
            elif self._hover_pitch == pitch:
                p.fillRect(row_rect, QColor(255, 255, 255, 16 if spectrum_overlay else 10))

            if spectrum_overlay:
                # Prominent horizontal octave lines on C2..C7 (matching listening-test spec)
                if midi_pc == 0:
                    y_center = y + 0.5 * self.px_per_semi
                    p.setPen(QPen(QColor(226, 232, 240, 118), 1.1, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(rect.left(), y_center), QPointF(rect.right(), y_center))
                else:
                    p.setPen(QPen(QColor(255, 255, 255, 18), 1.0))
                    p.drawLine(QPointF(rect.left(), y + self.px_per_semi), QPointF(rect.right(), y + self.px_per_semi))
            else:
                # Subtle horizontal row dividers (slightly brighter on C notes)
                pen_color = QColor("#2c3445") if midi_pc == 0 else QColor("#1e232e")
                p.setPen(QPen(pen_color, 1.0))
                p.drawLine(QPointF(rect.left(), y + self.px_per_semi), QPointF(rect.right(), y + self.px_per_semi))

    def _draw_line_regions(self, p: QPainter, rect: QRectF) -> None:
        active_lines = self._active_line_set()

        # Subtle highlight wash behind multi-note selection range
        if len(self.selected_note_ids) > 1:
            sel_notes = [n for n in self.project.notes if n.id in self.selected_note_ids]
            if sel_notes:
                sx0 = self.beat_to_x(min(n.start for n in sel_notes))
                sx1 = self.beat_to_x(max(n.end for n in sel_notes))
                if sx1 >= rect.left() and sx0 <= rect.right():
                    p.fillRect(QRectF(sx0, rect.top(), max(2.0, sx1 - sx0), rect.height()), QColor(76, 141, 255, 16))

        for line in self.project.lines:
            b0, b1 = self.project.line_beat_range(line.index)
            x0 = self.beat_to_x(b0 - 1.5)
            x1 = self.beat_to_x(b1 + 1.5)
            if x1 < rect.left() or x0 > rect.right():
                continue

            # Highlight uncertain lines with a subtle warm amber tint
            if line.is_uncertain:
                p.fillRect(QRectF(x0, rect.top(), x1 - x0, rect.height()), QColor(245, 158, 11, 14))

            # Line break divider
            if line.break_beat is not None:
                bx = self.beat_to_x(line.break_beat)
                if rect.left() <= bx <= rect.right():
                    pen = QPen(QColor(COLORS["warning"] if line.is_uncertain else "#3b465c"), 1.2, Qt.PenStyle.DashLine)
                    p.setPen(pen)
                    p.drawLine(QPointF(bx, rect.top()), QPointF(bx, rect.bottom()))

            # Manual @timestamp anchor line
            if line.anchor_ms is not None:
                ax = self.ms_to_x(line.anchor_ms)
                if rect.left() <= ax <= rect.right():
                    pen = QPen(QColor(COLORS["anchor"]), 1.4, Qt.PenStyle.DotLine)
                    p.setPen(pen)
                    p.drawLine(QPointF(ax, rect.top()), QPointF(ax, rect.bottom()))

    def _draw_beat_grid(self, p: QPainter, rect: QRectF, spectrum_overlay: bool = False) -> None:
        # Adaptive beat step depending on horizontal zoom
        if self.px_per_beat >= 18:
            minor_step, major_step = 1, 4
        elif self.px_per_beat >= 9:
            minor_step, major_step = 2, 8
        elif self.px_per_beat >= 4.5:
            minor_step, major_step = 4, 16
        elif self.px_per_beat >= 2.2:
            minor_step, major_step = 8, 32
        else:
            minor_step, major_step = 16, 64

        b_start = max(0, int(self.view_start_beat) - major_step)
        b_end = int(self.view_start_beat + self.visible_beat_span()) + major_step
        b_start -= b_start % minor_step

        for b in range(b_start, b_end + 1, minor_step):
            x = self.beat_to_x(b)
            if x < rect.left() or x > rect.right():
                continue
            is_major = (b % major_step == 0)
            if spectrum_overlay:
                col = QColor(255, 255, 255, 42 if is_major else 18)
            else:
                col = QColor("#293040" if is_major else "#1d222d")
            p.setPen(QPen(col, 1.0))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

    def _draw_waveform(self, p: QPainter, rect: QRectF) -> None:
        analysis = self.project.analysis
        if not analysis.waveform_mix:
            return

        mid_y = rect.center().y()
        max_amp_h = rect.height() * 0.34
        hop = analysis.hop_ms

        def render_wave(samples: List[float], color: QColor, alpha_fill: int, alpha_line: int) -> None:
            n = len(samples)
            if n < 2:
                return
            t_start = max(0.0, self.project.beat_to_ms(self.view_start_beat))
            t_end = self.project.beat_to_ms(self.view_start_beat + self.visible_beat_span())
            i_start = max(0, int(t_start / hop))
            i_end = min(n - 1, int(t_end / hop) + 1)
            if i_end <= i_start:
                return

            # Downsample cleanly to ~2 px per step
            step = max(1, int((i_end - i_start) / max(1.0, rect.width() / 2.5)))
            top_pts: List[QPointF] = []
            bot_pts: List[QPointF] = []
            for idx in range(i_start, i_end + 1, step):
                amp = max(samples[idx:min(n, idx + step)])
                x = self.ms_to_x(idx * hop)
                dy = amp * max_amp_h
                top_pts.append(QPointF(x, mid_y - dy))
                bot_pts.append(QPointF(x, mid_y + dy))

            if len(top_pts) < 2:
                return
            path = QPainterPath()
            path.moveTo(top_pts[0])
            for pt in top_pts[1:]:
                path.lineTo(pt)
            for pt in reversed(bot_pts):
                path.lineTo(pt)
            path.closeSubpath()

            fill = QColor(color)
            fill.setAlpha(alpha_fill)
            stroke = QColor(color)
            stroke.setAlpha(alpha_line)
            p.setBrush(fill)
            p.setPen(QPen(stroke, 1.0))
            p.drawPath(path)

        if self.waveform_source in ("mix", "both"):
            render_wave(analysis.waveform_mix, QColor(COLORS["waveform_mix"]), 34, 65)
        if self.waveform_source in ("vocals", "both"):
            render_wave(analysis.waveform_vocals, QColor(COLORS["waveform_vocals"]), 36, 95)

    def _draw_onsets(self, p: QPainter, rect: QRectF) -> None:
        analysis = self.project.analysis
        if not analysis.onsets:
            return
        for t_ms, strength in analysis.onsets:
            x = self.ms_to_x(t_ms)
            if x < rect.left() or x > rect.right():
                continue
            # Faint guide line + crisp bottom tick
            c_guide = QColor(COLORS["onset"])
            c_guide.setAlpha(int(26 + 30 * strength))
            p.setPen(QPen(c_guide, 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

            tick_h = 8.0 + 14.0 * strength
            c_tick = QColor(COLORS["onset"])
            c_tick.setAlpha(185)
            p.setPen(QPen(c_tick, 2.0))
            p.drawLine(QPointF(x, rect.bottom() - tick_h), QPointF(x, rect.bottom()))

    def _draw_rmvpe_curve(self, p: QPainter, rect: QRectF) -> None:
        rmvpe = self.project.analysis.rmvpe_pitch
        if not rmvpe:
            return
        hop = self.project.analysis.hop_ms
        t_start = max(0.0, self.project.beat_to_ms(self.view_start_beat))
        t_end = self.project.beat_to_ms(self.view_start_beat + self.visible_beat_span())
        i_start = max(0, int(t_start / hop))
        i_end = min(len(rmvpe) - 1, int(t_end / hop) + 1)

        path = QPainterPath()
        in_seg = False
        prev_val: Optional[float] = None

        for i in range(i_start, i_end + 1):
            val = rmvpe[i]
            if val is None:
                in_seg = False
                prev_val = None
                continue
            x = self.ms_to_x(i * hop)
            y = self.pitch_to_y(val) + self.px_per_semi * 0.5
            if not in_seg or (prev_val is not None and abs(val - prev_val) > 3.5):
                path.moveTo(x, y)
                in_seg = True
            else:
                path.lineTo(x, y)
            prev_val = val

        # Soft outer glow + crisp core stroke
        glow = QColor(COLORS["rmvpe"])
        glow.setAlpha(65)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glow, 5.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)

        core = QColor(COLORS["rmvpe"])
        core.setAlpha(235)
        p.setPen(QPen(core, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)

    def _draw_original_ghosts(self, p: QPainter, rect: QRectF) -> None:
        for note in self.project.notes:
            if self.project.active_voice is not None and note.voice != self.project.active_voice:
                continue
            has_timing_diff = self.project.note_timing_changed(note)
            if not note.pitch_changed and not has_timing_diff:
                continue
            if has_timing_diff and note.original_start_ms is not None and note.original_end_ms is not None:
                x = self.ms_to_x(note.original_start_ms)
                w = max(6.0, self.ms_to_x(note.original_end_ms) - x)
            else:
                x = self.beat_to_x(note.start)
                w = max(6.0, note.duration * self.px_per_beat)
            n_rect = self.note_rect(note)
            if max(x + w, n_rect.right()) < rect.left() or min(x, n_rect.left()) > rect.right():
                continue

            ghost_pitch = note.original_pitch if note.original_pitch is not None else note.pitch
            gy = self.pitch_to_y(ghost_pitch) + 3.0
            gh = max(6.0, self.px_per_semi - 6.0)
            g_rect = QRectF(x, gy, w, gh)

            # Connector line from ghost -> new note (shows both timing & pitch shift)
            conn_color = QColor(COLORS["ghost"])
            conn_color.setAlpha(140)
            p.setPen(QPen(conn_color, 1.2, Qt.PenStyle.DotLine))
            p.drawLine(g_rect.center(), n_rect.center())

            # Ghost rectangle
            fill = QColor(COLORS["ghost"])
            fill.setAlpha(30)
            border = QColor(COLORS["ghost"])
            border.setAlpha(165)
            p.setBrush(fill)
            p.setPen(QPen(border, 1.2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(g_rect, 4.0, 4.0)

    def _draw_empty_state(self, p: QPainter, rect: QRectF) -> None:
        """Draw a clean, non-intrusive welcome prompt centered on the empty Piano Roll."""
        card_w = min(500.0, max(280.0, rect.width() - 48.0))
        card_h = 128.0
        cx = rect.center().x()
        cy = rect.center().y()
        card = QRectF(cx - card_w * 0.5, cy - card_h * 0.5, card_w, card_h)

        p.save()
        p.setBrush(QColor(22, 26, 34, 232))
        p.setPen(QPen(QColor(COLORS["border_strong"]), 1.2))
        p.drawRoundedRect(card, 10.0, 10.0)

        title_font = QFont(self.font())
        title_font.setPointSize(13)
        title_font.setWeight(QFont.Weight.DemiBold)
        p.setFont(title_font)
        p.setPen(QColor(COLORS["text_primary"]))
        p.drawText(
            QRectF(card.left() + 18.0, card.top() + 16.0, card.width() - 36.0, 26.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "No Song Loaded",
        )

        body_font = QFont(self.font())
        body_font.setPointSize(9)
        p.setFont(body_font)
        p.setPen(QColor(COLORS["text_secondary"]))
        p.drawText(
            QRectF(card.left() + 18.0, card.top() + 46.0, card.width() - 36.0, 44.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            "Open an UltraStar .txt file (Ctrl+O), drag & drop a .txt or audio file here,\n"
            "or create a timed song via File → Create from Audio File…",
        )

        hint_font = QFont(self.font())
        hint_font.setPointSize(8)
        p.setFont(hint_font)
        p.setPen(QColor(COLORS["text_muted"]))
        p.drawText(
            QRectF(card.left() + 18.0, card.bottom() - 28.0, card.width() - 36.0, 20.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "Tip: Try the built-in example anytime via File → Load Demo Song",
        )
        p.restore()

    def _note_colors(self, kind: str) -> Tuple[QColor, QColor]:
        mapping = {
            ":": (COLORS["note_normal"], COLORS["note_normal_border"]),
            "*": (COLORS["note_golden"], COLORS["note_golden_border"]),
            "F": (COLORS["note_freestyle"], COLORS["note_freestyle_border"]),
            "R": (COLORS["note_rap"], COLORS["note_rap_border"]),
            "G": (COLORS["note_golden_rap"], COLORS["note_golden_rap_border"]),
        }
        fill_hex, border_hex = mapping.get(kind, mapping[":"])
        return QColor(fill_hex), QColor(border_hex)

    def _draw_notes(self, p: QPainter, rect: QRectF) -> None:
        font = QFont(self.font())
        font.setPointSize(9)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        fm = QFontMetrics(font)

        for note in self.project.notes:
            r = self.note_rect(note)
            if r.right() < rect.left() or r.left() > rect.right():
                continue

            is_selected = note.id in self.selected_note_ids
            is_primary = note.id == self.selected_note_id
            is_hovered = note.id == self._hover_note_id
            has_error = note.id in self._error_note_ids
            has_style = note.id in self._style_note_ids
            dimmed = (
                self.project.active_voice is not None
                and note.voice != self.project.active_voice
            )

            base_fill, base_border = self._note_colors(note.kind)
            if dimmed:
                dim_fill = QColor(base_fill)
                dim_fill.setAlpha(38)
                dim_border = QColor(base_border)
                dim_border.setAlpha(85)
                p.setBrush(dim_fill)
                p.setPen(QPen(dim_border, 1.0, Qt.PenStyle.DashLine))
                p.drawRoundedRect(r, 4.0, 4.0)
                continue

            if is_hovered and not is_selected:
                base_fill = base_fill.lighter(114)
            # Translucent fill in all modes so the RMVPE pitch contour (and spectrogram) shines through
            base_fill.setAlpha(172 if is_selected else 145)

            # Subtle vertical gradient for depth
            top_c = base_fill.lighter(115)
            bot_c = base_fill.darker(108)
            top_c.setAlpha(base_fill.alpha())
            bot_c.setAlpha(base_fill.alpha())
            grad = QLinearGradient(r.topLeft(), r.bottomLeft())
            grad.setColorAt(0.0, top_c)
            grad.setColorAt(1.0, bot_c)

            # Soft outer glow for multi-selected notes so Lyrics selection stands out cleanly
            if is_selected and len(self.selected_note_ids) > 1:
                halo = QColor(COLORS["accent"])
                halo.setAlpha(110)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(halo, 4.2))
                p.drawRoundedRect(r.adjusted(-1.0, -1.0, 1.0, 1.0), 5.0, 5.0)

            p.setBrush(QBrush(grad))
            if is_primary:
                p.setPen(QPen(QColor(COLORS["note_selected"]), 2.2))
            elif is_selected:
                p.setPen(QPen(QColor("#dbeafe"), 1.9))
            elif has_error:
                p.setPen(QPen(QColor(COLORS["error"]), 2.0))
            else:
                p.setPen(QPen(base_border, 1.2))
            p.drawRoundedRect(r, 4.0, 4.0)

            # Right-aligned note type badge in distinct italic monospace font (never confused with lyrics)
            kind_tags = {
                "*": ("★", QColor("#ffd066")),
                "F": ("F", QColor("#c4b5fd")),
                "R": ("R", QColor("#fda4af")),
                "G": ("G", QColor("#fdba74")),
            }
            tag_info = kind_tags.get(note.kind)
            right_inset = 4.0
            if tag_info is not None and r.width() >= 24.0 and r.height() >= 9.5:
                tag_txt, tag_col = tag_info
                tag_font = QFont("JetBrains Mono", 6 if r.height() < 13.0 else 7)
                tag_font.setStyleHint(QFont.StyleHint.Monospace)
                tag_font.setItalic(True)
                tag_font.setBold(True)
                tag_fm = QFontMetrics(tag_font)
                tag_w = max(13.0, tag_fm.horizontalAdvance(tag_txt) + 6.0)
                tag_h = max(8.0, min(r.height() - 2.0, 14.0))
                tag_rect = QRectF(
                    r.right() - tag_w - 2.5,
                    r.center().y() - tag_h * 0.5,
                    tag_w,
                    tag_h,
                )
                p.setBrush(QColor(12, 15, 22, 165))
                p.setPen(QPen(tag_col, 0.8))
                p.drawRoundedRect(tag_rect, 2.5, 2.5)
                p.setFont(tag_font)
                p.setPen(tag_col)
                p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag_txt)
                p.setFont(font)
                right_inset = tag_w + 6.5

            # Error corner stripe / indicator
            if has_error:
                err_bar = QRectF(r.left() + 1, r.top() + 1, 4.0, r.height() - 2)
                p.fillRect(err_bar, QColor(COLORS["error"]))
            elif has_style:
                dot_x = r.right() - right_inset - 4.0
                if dot_x > r.left() + 6.0:
                    warn_dot = QRectF(dot_x, r.top() + 3, 4.5, 4.5)
                    p.setBrush(QColor(COLORS["warning"]))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.drawEllipse(warn_dot)

            # RMVPE pitch mismatch indicator (when singing differs > 0.7 semitones from note)
            if (
                self.show_rmvpe
                and note.rmvpe_pitch is not None
                and abs(note.rmvpe_pitch - note.pitch) >= 0.7
            ):
                dot_cx = max(r.left() + 6.0, r.right() - right_inset - 2.0)
                p.setBrush(QColor(COLORS["rmvpe"]))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(dot_cx, r.bottom() - 5), 2.8, 2.8)
                if is_selected:
                    # Subtle vertical guide connecting selected note to RMVPE target pitch
                    rmvpe_y = self.pitch_to_y(note.rmvpe_pitch) + self.px_per_semi * 0.5
                    cx = r.center().x()
                    guide = QColor(COLORS["rmvpe"])
                    guide.setAlpha(180)
                    p.setPen(QPen(guide, 1.4, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(cx, r.top() if rmvpe_y < r.center().y() else r.bottom()), QPointF(cx, rmvpe_y))

            # Clean syllable text on the left (note type never mixed into lyric text)
            label = note.text.strip() or "·"
            p.setPen(QColor("#ffffff"))
            inner = r.adjusted(5.0, 0.0, -right_inset, 0.0)
            if inner.width() >= 12:
                elided = fm.elidedText(label, Qt.TextElideMode.ElideRight, int(inner.width()))
                p.drawText(inner, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)

    def _visible_candidates_for_note(self, note: Note) -> List[Tuple[int, int, float]]:
        """
        Return list of (rank_1based, cand_pitch, cand_prob) to display as clickable
        alternative pitch bars on the canvas for `note`.
        - Never shows negligible (<1%) candidates.
        - Selected/hovered note: shows all meaningful alternative pitches (>=1%) from Top-3.
        - Unselected notes: shows competing candidates when the note has noticeable uncertainty
          (active pitch probability < 92% and alternative >= 6%) so confident notes stay clean.
        """
        if not note.pitch_candidates:
            return []
        is_focus = (note.id in self.selected_note_ids) or (note.id == self._hover_note_id)
        active_prob = note.active_pitch_confidence or 1.0
        out: List[Tuple[int, int, float]] = []
        for rank, (cand_pitch, prob) in enumerate(note.pitch_candidates[:3], start=1):
            if cand_pitch == note.pitch or prob < MIN_CANDIDATE_PROB:
                continue
            if is_focus or (active_prob < 0.92 and prob >= 0.06):
                out.append((rank, cand_pitch, prob))
        return out

    def _candidate_rect(self, note: Note, cand_pitch: int) -> QRectF:
        x = self.beat_to_x(note.start)
        w = max(14.0, note.duration * self.px_per_beat)
        y = self.pitch_to_y(cand_pitch) + 2.5
        h = max(9.0, self.px_per_semi - 5.0)
        return QRectF(x, y, w, h)

    @staticmethod
    def _candidate_color(rank: int, prob: float) -> QColor:
        if rank == 1:
            return QColor("#2dd4bf")  # model's #1 preferred pitch (when note currently differs)
        if prob >= 0.18:
            return QColor("#fbbf24")  # strong runner-up candidate
        return QColor("#94a3b8")      # lower-probability 3rd candidate

    def _draw_pitch_candidates(self, p: QPainter, rect: QRectF) -> None:
        """
        Draw clickable Top-3 alternative pitch candidate bars directly on the Piano-Roll.
        Clicking any bar snaps the note to that candidate pitch (with Ctrl+Z undo).
        """
        font = QFont(self.font())
        font.setPointSize(8)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        fm = QFontMetrics(font)

        for note in self.project.notes:
            cands = self._visible_candidates_for_note(note)
            if not cands:
                continue
            nr = self.note_rect(note)
            if nr.right() < rect.left() - 24 or nr.left() > rect.right() + 24:
                continue

            is_focus = (note.id in self.selected_note_ids) or (note.id == self._hover_note_id)
            cx = nr.center().x()

            for rank, cand_pitch, prob in cands:
                cr = self._candidate_rect(note, cand_pitch)
                if cr.bottom() < rect.top() or cr.top() > rect.bottom():
                    continue
                is_hov = self._hover_candidate == (note.id, cand_pitch)
                col = self._candidate_color(rank, prob)

                # Dotted vertical connector from current note to candidate pitch
                conn = QColor(col)
                conn.setAlpha(200 if (is_focus or is_hov) else 125)
                p.setPen(QPen(conn, 1.3 if is_hov else 1.1, Qt.PenStyle.DotLine))
                y_from = nr.top() if cr.center().y() < nr.center().y() else nr.bottom()
                y_to = cr.bottom() if cr.center().y() < nr.center().y() else cr.top()
                p.drawLine(QPointF(cx, y_from), QPointF(cx, y_to))

                # Dark backing for crisp contrast over Magma spectrogram + tinted fill + dashed border
                p.setBrush(QColor(15, 19, 28, 195 if is_hov else 165))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(cr, 4.0, 4.0)

                fill = QColor(col)
                fill.setAlpha(95 if is_hov else (52 if is_focus else 36))
                border = QColor(col)
                border.setAlpha(255 if is_hov else (215 if is_focus else 165))
                pen_style = Qt.PenStyle.SolidLine if is_hov else Qt.PenStyle.DashLine
                p.setBrush(fill)
                p.setPen(QPen(border, 1.8 if is_hov else 1.3, pen_style))
                p.drawRoundedRect(cr, 4.0, 4.0)

                # Label inside candidate bar (e.g. "1: C5 54%"), or compact pill beside if narrow
                pct_txt = format_prob_pct(prob)
                full_lbl = f"{rank}: {pitch_to_name(cand_pitch)} {pct_txt}"
                short_lbl = f"{rank}: {pct_txt}"
                inner = cr.adjusted(4.0, 0.0, -4.0, 0.0)
                p.setPen(QColor("#ffffff") if is_hov else col)
                if inner.width() >= fm.horizontalAdvance(full_lbl):
                    p.drawText(inner, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, full_lbl)
                elif inner.width() >= fm.horizontalAdvance(short_lbl):
                    p.drawText(inner, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, short_lbl)
                elif is_focus or is_hov:
                    tw = fm.horizontalAdvance(full_lbl) + 8.0
                    tag = QRectF(cr.right() + 4.0, cr.center().y() - 7.5, tw, 15.0)
                    p.setBrush(QColor(15, 18, 25, 225))
                    p.setPen(QPen(col, 0.9))
                    p.drawRoundedRect(tag, 3.0, 3.0)
                    p.setPen(col)
                    p.drawText(tag, Qt.AlignmentFlag.AlignCenter, full_lbl)

    def _harmonic_rect(self, note: Note, h_num: int) -> Optional[QRectF]:
        """Bounding rectangle of a note's h-th harmonic multiple (h = 2..5), or None if above C7."""
        semi = note.pitch + 12.0 * math.log2(h_num)
        if semi > 36.5:
            return None
        bar_h = max(5.0, min(14.0, self.px_per_semi * 0.58))
        x0 = self.beat_to_x(note.start)
        w = max(5.0, note.duration * self.px_per_beat)
        y_center = self.pitch_to_y(semi) + 0.5 * self.px_per_semi
        return QRectF(x0, y_center - bar_h * 0.5, w, bar_h)

    def _draw_harmonics(self, p: QPainter, rect: QRectF) -> None:
        """
        Optional overtone multiples view: projects 2x..5x harmonic multiples
        (midi + 12 * log2(h)) of all visible pitched notes as translucent hollow frames
        directly onto the overtones so melody contours can be aligned against upper harmonics.
        """
        harmonic_specs = (
            (2, QColor("#22d3ee"), 32, 155),  # 2x (+12.00 st): cyan
            (3, QColor("#4ade80"), 26, 130),  # 3x (+19.02 st): emerald
            (4, QColor("#fbbf24"), 20, 105),  # 4x (+24.00 st): amber
            (5, QColor("#fb7185"), 16, 85),   # 5x (+27.86 st): rose
        )

        for note in self.project.notes:
            is_selected = note.id in self.selected_note_ids
            is_hovered = note.id == self._hover_note_id
            if not is_selected and note.kind not in (":", "*"):
                continue

            x0 = self.beat_to_x(note.start)
            x1 = self.beat_to_x(note.end)
            if x1 < rect.left() or x0 > rect.right():
                continue

            for h_num, base_col, fill_a, stroke_a in harmonic_specs:
                hr = self._harmonic_rect(note, h_num)
                if hr is None or hr.bottom() < rect.top() or hr.top() > rect.bottom():
                    continue

                fill = QColor(base_col)
                fill.setAlpha(
                    min(70, fill_a + 24) if is_selected else (min(56, fill_a + 18) if is_hovered else fill_a)
                )
                stroke = QColor(base_col)
                stroke.setAlpha(235 if is_selected else (215 if is_hovered else stroke_a))

                if is_selected:
                    # Crisp white halo behind selected note's harmonic boxes
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(255, 255, 255, 145), 3.0))
                    p.drawRoundedRect(hr, 3.0, 3.0)

                p.setBrush(fill)
                p.setPen(QPen(stroke, 1.5 if (is_selected or is_hovered) else 1.0))
                p.drawRoundedRect(hr, 3.0, 3.0)

    def _draw_selected_harmonic_guides(self, p: QPainter, rect: QRectF) -> None:
        """Draw crisp 1x..5x labels and subtle vertical harmonic column guide on the primary note."""
        prim = self.project.note_by_id(self.selected_note_id) if self.selected_note_id else None
        if prim is None:
            return
        x0 = self.beat_to_x(prim.start)
        x1 = self.beat_to_x(prim.end)
        if x1 < rect.left() or x0 > rect.right():
            return

        harmonic_colors = (
            (1, QColor("#38bdf8")),
            (2, QColor("#22d3ee")),
            (3, QColor("#4ade80")),
            (4, QColor("#fbbf24")),
            (5, QColor("#fb7185")),
        )

        # Subtle dotted vertical guide connecting fundamental up to highest visible harmonic
        ys = []
        for h_num, _ in harmonic_colors:
            semi = prim.pitch + 12.0 * math.log2(h_num)
            if semi <= 36.5:
                ys.append(self.pitch_to_y(semi) + 0.5 * self.px_per_semi)
        if len(ys) >= 2:
            cx = (x0 + x1) * 0.5
            p.setPen(QPen(QColor(255, 255, 255, 75), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(cx, ys[0]), QPointF(cx, ys[-1]))

        badge_font = QFont(self.font())
        badge_font.setPointSize(8)
        badge_font.setBold(True)
        p.setFont(badge_font)

        for h_num, color in harmonic_colors:
            semi = prim.pitch + 12.0 * math.log2(h_num)
            if semi > 36.5:
                continue
            y = self.pitch_to_y(semi) + 0.5 * self.px_per_semi
            if y < rect.top() - 10 or y > rect.bottom() + 10:
                continue
            tag_rect = QRectF(x1 + 4.0, y - 7.5, 22.0, 15.0)
            p.setBrush(QColor(15, 18, 25, 215))
            p.setPen(QPen(color, 1.0))
            p.drawRoundedRect(tag_rect, 3.0, 3.0)
            p.setPen(color)
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, f"{h_num}×")

    def _draw_playhead_line(self, p: QPainter, rect: QRectF) -> None:
        x = self.ms_to_x(self.playhead_ms)
        if rect.left() <= x <= rect.right():
            p.setPen(QPen(QColor(COLORS["playhead"]), 1.8))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

    def set_playing_midi_pitch(self, pitch: Optional[int]) -> None:
        if self._playing_midi_pitch != pitch:
            self._playing_midi_pitch = pitch
            self.update()

    def _draw_piano_keys(self, p: QPainter, h: int) -> None:
        p.save()
        gutter = QRectF(0, self.RULER_HEIGHT, self.KEY_WIDTH, h - self.RULER_HEIGHT)
        p.setClipRect(gutter)
        p.fillRect(gutter, QColor(COLORS["bg_panel"]))

        max_p = int(self.top_pitch) + 2
        min_p = int(self.top_pitch - self.visible_semitone_span()) - 2
        sel_note = self.project.note_by_id(self.selected_note_id) if self.selected_note_id else None

        font = QFont(self.font())
        font.setPointSize(8)
        p.setFont(font)

        for pitch in range(min_p, max_p + 1):
            y = self.pitch_to_y(pitch)
            key_rect = QRectF(0, y, self.KEY_WIDTH, self.px_per_semi)
            midi_pc = (60 + pitch) % 12
            is_black = midi_pc in BLACK_KEYS
            is_midi_live = self._playing_midi_pitch is not None and self._playing_midi_pitch == pitch
            is_sel = sel_note is not None and sel_note.pitch == pitch
            is_hov = self._hover_pitch == pitch

            if is_midi_live:
                bg = QColor("#14b8a6")
            elif is_sel:
                bg = QColor(COLORS["accent"])
            elif is_hov:
                bg = QColor(COLORS["bg_hover"])
            elif is_black:
                bg = QColor("#151921")
            else:
                bg = QColor("#252b38")

            p.fillRect(key_rect, bg)
            if is_black and not is_sel and not is_midi_live:
                # Subtle inset for black key look
                p.fillRect(QRectF(self.KEY_WIDTH - 14, y, 14, self.px_per_semi), QColor("#1c212c"))

            p.setPen(QPen(QColor(COLORS["bg_base"]), 1.0))
            p.drawLine(QPointF(0, y + self.px_per_semi), QPointF(self.KEY_WIDTH, y + self.px_per_semi))

            # Draw note name on C keys, selected key, MIDI-playing key, hovered key, or tall rows
            show_label = (midi_pc == 0) or is_sel or is_midi_live or is_hov or (self.px_per_semi >= 19 and not is_black)
            if show_label:
                name = pitch_to_name(pitch)
                p.setPen(QColor("#ffffff" if (is_sel or is_midi_live or midi_pc == 0) else COLORS["text_secondary"]))
                p.drawText(
                    key_rect.adjusted(6, 0, -6, 0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    name,
                )
                # UltraStar pitch integer right-aligned
                p.setPen(QColor("#dbeafe" if (is_sel or is_midi_live) else COLORS["text_muted"]))
                p.drawText(
                    key_rect.adjusted(4, 0, -6, 0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                    f"{pitch}",
                )
        p.restore()

    def _draw_ruler(self, p: QPainter, w: int) -> None:
        ruler = QRectF(self.KEY_WIDTH, 0, w - self.KEY_WIDTH, self.RULER_HEIGHT)
        p.save()
        p.setClipRect(ruler)
        p.fillRect(ruler, QColor(COLORS["bg_panel"]))

        # Uncertain line ribbon & active selection band in ruler
        active_lines = self._active_line_set()
        for line in self.project.lines:
            b0, b1 = self.project.line_beat_range(line.index)
            x0, x1 = self.beat_to_x(b0 - 1), self.beat_to_x(b1 + 1)
            if x1 < ruler.left() or x0 > ruler.right():
                continue
            if line.is_uncertain:
                p.fillRect(QRectF(x0, 0, x1 - x0, 4.0), QColor(COLORS["warning"]))
            elif line.index in active_lines:
                p.fillRect(QRectF(x0, 0, x1 - x0, 3.0), QColor(COLORS["accent"]))

        if len(self.selected_note_ids) > 1:
            sel_notes = [n for n in self.project.notes if n.id in self.selected_note_ids]
            if sel_notes:
                sx0 = self.beat_to_x(min(n.start for n in sel_notes))
                sx1 = self.beat_to_x(max(n.end for n in sel_notes))
                if sx1 >= ruler.left() and sx0 <= ruler.right():
                    p.fillRect(QRectF(sx0, self.RULER_HEIGHT - 4, max(4.0, sx1 - sx0), 4.0), QColor(COLORS["accent"]))

        # Beat & time ticks (prevent label overlap at every zoom level)
        step = 256
        for candidate in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            if candidate * self.px_per_beat >= 72.0:
                step = candidate
                break
        b_start = max(0, int(self.view_start_beat) - step)
        b_start -= b_start % step
        b_end = int(self.view_start_beat + self.visible_beat_span()) + step

        font = QFont(self.font())
        font.setPointSize(8)
        p.setFont(font)

        for b in range(b_start, b_end + 1, step):
            x = self.beat_to_x(b)
            if x < ruler.left() - 30 or x > ruler.right() + 30:
                continue
            p.setPen(QPen(QColor(COLORS["border_strong"]), 1.0))
            p.drawLine(QPointF(x, self.RULER_HEIGHT - 10), QPointF(x, self.RULER_HEIGHT))

            ms = self.project.beat_to_ms(b)
            p.setPen(QColor(COLORS["text_secondary"]))
            p.drawText(QRectF(x + 3, 4, 62, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, format_time(ms))
            p.setPen(QColor(COLORS["text_muted"]))
            p.drawText(QRectF(x + 3, 18, 48, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"B{b}")

        # Line badges & anchor pins (L2, L3, ... pills with break_beat are draggable horizontally)
        for line in self.project.lines:
            if self.project.active_voice is not None and line.voice != self.project.active_voice:
                continue
            b0, _ = self.project.line_beat_range(line.index)
            lx = self.beat_to_x(line.break_beat if line.break_beat is not None else b0)
            if ruler.left() - 24 <= lx <= ruler.right() + 24:
                pill = QRectF(lx + 2, 18, 34 if line.is_uncertain else 24, 14)
                is_break_hot = (
                    line.break_beat is not None
                    and (line.index == self._hover_break_line or line.index == self._drag_break_line)
                )
                if is_break_hot:
                    p.setPen(QPen(QColor(COLORS["accent"]), 2.0))
                    p.drawLine(QPointF(lx, 0), QPointF(lx, self.RULER_HEIGHT))
                    bg = QColor(COLORS["accent_soft"])
                    fg = QColor("#ffffff")
                elif line.is_uncertain:
                    bg = QColor("#452c0e")
                    fg = QColor("#fcd34d")
                else:
                    bg = QColor(COLORS["bg_elevated"])
                    fg = QColor(COLORS["text_secondary"])
                p.setBrush(bg)
                p.setPen(QPen(QColor(COLORS["accent"]) if is_break_hot else fg, 1.2 if is_break_hot else 0.8))
                p.drawRoundedRect(pill, 3.0, 3.0)
                p.setPen(fg)
                tag = f"L{line.index + 1}!" if line.is_uncertain else f"L{line.index + 1}"
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)

            if line.anchor_ms is not None:
                ax = self.ms_to_x(line.anchor_ms)
                if ruler.left() <= ax <= ruler.right():
                    pin = QRectF(ax - 22, 2, 44, 15)
                    p.setBrush(QColor("#0e344d"))
                    p.setPen(QPen(QColor(COLORS["anchor"]), 1.0))
                    p.drawRoundedRect(pin, 3.0, 3.0)
                    p.setPen(QColor("#7dd3fc"))
                    p.drawText(pin, Qt.AlignmentFlag.AlignCenter, f"@{format_clock(line.anchor_ms)}")

        # Playhead triangular handle
        if not self.project.is_empty:
            px = self.ms_to_x(self.playhead_ms)
            if ruler.left() - 8 <= px <= ruler.right() + 8:
                tri = QPainterPath()
                tri.moveTo(px - 6, self.RULER_HEIGHT - 12)
                tri.lineTo(px + 6, self.RULER_HEIGHT - 12)
                tri.lineTo(px, self.RULER_HEIGHT)
                tri.closeSubpath()
                p.fillPath(tri, QColor(COLORS["playhead"]))

        p.restore()

    def _draw_drag_hud(self, p: QPainter) -> None:
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(self._drag_hud_text) + 16
        th = 24
        x = min(self.width() - tw - 10, max(self.KEY_WIDTH + 8, self._drag_hud_pos.x() + 14))
        y = max(self.RULER_HEIGHT + 8, self._drag_hud_pos.y() - 32)
        box = QRectF(x, y, tw, th)
        p.setBrush(QColor(20, 24, 33, 235))
        p.setPen(QPen(QColor(COLORS["accent"]), 1.2))
        p.drawRoundedRect(box, 5.0, 5.0)
        p.setPen(QColor("#ffffff"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, self._drag_hud_text)

    # ---- Hit testing & mouse/wheel interaction --------------------------- #

    def _hit_test_note_ex(self, pos: QPointF) -> Tuple[Optional[Note], str, int]:
        """
        Return (note, zone, harmonic_num) where:
        - zone is 'resize_l' | 'resize_r' | 'body' | ''
        - harmonic_num is 1 for fundamental note, or 2..5 when hitting a harmonic multiple
        Fundamental notes (1x) always take precedence over overtone projections.
        """
        if pos.x() < self.KEY_WIDTH or pos.y() < self.RULER_HEIGHT:
            return None, "", 0
        # Check selected note first so overlapping notes stay controllable
        ordered = [
            n for n in reversed(self.project.notes)
            if self.project.active_voice is None or n.voice == self.project.active_voice
        ]
        if self.selected_note_id is not None:
            sel = self.project.note_by_id(self.selected_note_id)
            if sel is not None and (self.project.active_voice is None or sel.voice == self.project.active_voice):
                ordered = [sel] + [n for n in ordered if n.id != sel.id]
        for note in ordered:
            r = self.note_rect(note)
            if r.adjusted(-2, -2, 2, 2).contains(pos):
                if abs(pos.x() - r.left()) <= self.EDGE_HIT_PX and r.width() >= 14:
                    return note, "resize_l", 1
                if abs(pos.x() - r.right()) <= self.EDGE_HIT_PX and r.width() >= 14:
                    return note, "resize_r", 1
                return note, "body", 1

        # Pass 2: check visible 2x..5x harmonic multiples when overtone view is active
        if self.show_harmonics:
            for note in ordered:
                is_selected = note.id in self.selected_note_ids
                if not is_selected and note.kind not in (":", "*"):
                    continue
                for h_num in (2, 3, 4, 5):
                    hr = self._harmonic_rect(note, h_num)
                    if hr is not None and hr.adjusted(-2, -3, 2, 3).contains(pos):
                        return note, "body", h_num

        return None, "", 0

    def _hit_test_candidate(self, pos: QPointF) -> Optional[Tuple[Note, int, int, float]]:
        """Return (note, rank, cand_pitch, cand_prob) if `pos` hits a visible pitch candidate bar."""
        if not self.show_pitch_candidates or pos.x() < self.KEY_WIDTH or pos.y() < self.RULER_HEIGHT:
            return None
        ordered = [
            n for n in reversed(self.project.notes)
            if self.project.active_voice is None or n.voice == self.project.active_voice
        ]
        if self.selected_note_id is not None:
            sel = self.project.note_by_id(self.selected_note_id)
            if sel is not None and (self.project.active_voice is None or sel.voice == self.project.active_voice):
                ordered = [sel] + [n for n in ordered if n.id != sel.id]
        for note in ordered:
            for rank, cand_pitch, prob in self._visible_candidates_for_note(note):
                cr = self._candidate_rect(note, cand_pitch)
                if cr.adjusted(-2, -2, 2, 2).contains(pos):
                    return note, rank, cand_pitch, prob
        return None

    def _hit_test_linebreak(self, pos: QPointF) -> Optional[int]:
        """Return `line.index` if `pos` hits a draggable `-` line-break badge/tick in the ruler."""
        if pos.y() >= self.RULER_HEIGHT or pos.x() < self.KEY_WIDTH:
            return None
        for line in reversed(self.project.lines):
            if line.break_beat is None:
                continue
            if self.project.active_voice is not None and line.voice != self.project.active_voice:
                continue
            lx = self.beat_to_x(line.break_beat)
            pill = QRectF(lx + 2, 18, 34 if line.is_uncertain else 24, 14)
            if pill.adjusted(-4, -3, 4, 3).contains(pos) or (abs(pos.x() - lx) <= 5.0 and pos.y() >= 14.0):
                return line.index
        return None

    def _hit_test_note(self, pos: QPointF) -> Tuple[Optional[Note], str]:
        note, zone, _h = self._hit_test_note_ex(pos)
        return note, zone

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._close_inline_editor(commit=True)
        pos = event.position()

        # Ruler click -> drag line-break marker if hit, otherwise scrub playhead
        if pos.y() < self.RULER_HEIGHT and pos.x() >= self.KEY_WIDTH:
            if event.button() == Qt.MouseButton.LeftButton:
                hit_li = self._hit_test_linebreak(pos)
                if hit_li is not None:
                    line = self.project.lines[hit_li]
                    self._drag_mode = "linebreak"
                    self._drag_break_line = hit_li
                    self._drag_break_orig_beat = line.break_beat
                    self._drag_origin_pos = pos
                    self._drag_hud_pos = QPointF(pos.x(), self.RULER_HEIGHT + 38.0)
                    self._drag_hud_text = (
                        f"Line {hit_li + 1} break (-) • Beat {line.break_beat} "
                        f"({format_time(self.project.beat_to_ms(line.break_beat or 0))})"
                    )
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    self.update()
                    return
            self._drag_mode = "scrub"
            self._scrub_to_x(pos.x())
            return

        # Left piano gutter click -> highlight & audition pitch
        if pos.x() < self.KEY_WIDTH and pos.y() >= self.RULER_HEIGHT:
            pitch = self.y_to_pitch(pos.y())
            self._hover_pitch = pitch
            self.pitch_clicked.emit(pitch)
            self.status_hint.emit(f"Keyboard preview: {pitch_to_name(pitch)} (UltraStar {pitch})")
            self.update()
            return

        # Middle button or Alt+Left -> pan
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.AltModifier
        ):
            self._drag_mode = "pan"
            self._drag_origin_pos = pos
            self._drag_origin_view = (self.view_start_beat, self.top_pitch)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            note, zone, h_num = self._hit_test_note_ex(pos)
            # If no fundamental note (1x) was hit, check clickable Top-3 pitch candidate bars first
            if note is None or h_num >= 2:
                cand_hit = self._hit_test_candidate(pos)
                if cand_hit is not None:
                    c_note, c_rank, c_pitch, c_prob = cand_hit
                    self.select_note(c_note.id)
                    self.candidate_pitch_selected.emit(c_note.id, c_pitch)
                    self.status_hint.emit(
                        f"Applied candidate #{c_rank} ({pitch_to_name(c_pitch)}, {format_prob_pct(c_prob)}) "
                        f"to '{c_note.text.strip()}'"
                    )
                    return
            if note is not None:
                mods = event.modifiers()
                if mods & Qt.KeyboardModifier.ControlModifier:
                    new_ids = set(self.selected_note_ids)
                    if note.id in new_ids and len(new_ids) > 1:
                        new_ids.remove(note.id)
                    else:
                        new_ids.add(note.id)
                    self.select_notes(list(new_ids))
                    return
                if mods & Qt.KeyboardModifier.ShiftModifier and self.selected_note_id is not None:
                    ordered = sorted(self.project.notes, key=lambda n: (n.line_index, n.start, n.id))
                    i_a = next((i for i, n in enumerate(ordered) if n.id == self.selected_note_id), -1)
                    i_b = next((i for i, n in enumerate(ordered) if n.id == note.id), -1)
                    if i_a >= 0 and i_b >= 0:
                        lo, hi = min(i_a, i_b), max(i_a, i_b)
                        self.select_notes([n.id for n in ordered[lo:hi + 1]])
                        return

                # Dragging a note (or one of its harmonic multiples) that's already in a multi-selection
                if zone == "body" and len(self.selected_note_ids) > 1 and note.id in self.selected_note_ids:
                    self._drag_note_id = note.id
                    self._drag_harmonic = h_num
                    self._drag_origin_pos = pos
                    self._drag_mode = "move_group"
                    self._drag_group_moved = False
                    self._drag_group_origin_notes = copy.deepcopy(self.project.notes)
                    self._drag_group_origin_map = {
                        n.id: (n.start, n.pitch)
                        for n in self.project.notes
                        if n.id in self.selected_note_ids
                    }
                    self._drag_hud_pos = pos
                    self._drag_hud_text = f"Move {len(self.selected_note_ids)} notes"
                    self.update()
                    return

                self.select_note(note.id)
                self._drag_note_id = note.id
                self._drag_harmonic = h_num
                self._drag_origin_pos = pos
                self._drag_origin_state = (note.start, note.duration, note.pitch, note.kind, note.text)
                self._drag_mode = "move" if zone == "body" else zone
                self._drag_hud_pos = pos
                prefix = f"{h_num}× → " if h_num >= 2 else ""
                self._drag_hud_text = f"{prefix}{pitch_to_name(note.pitch)} ({note.pitch:+d}) • Beat {note.start}"
                if h_num >= 2:
                    self.status_hint.emit(
                        f"{h_num}× overtone → Selected note '{note.text.strip()}' ({pitch_to_name(note.pitch)})"
                    )
                self.update()
            else:
                # Background drag pans smoothly (Yass-style!)
                self._drag_mode = "pan"
                self._drag_origin_pos = pos
                self._drag_origin_view = (self.view_start_beat, self.top_pitch)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()

        if self._drag_mode == "scrub":
            self._scrub_to_x(pos.x())
            return

        if self._drag_mode == "linebreak" and self._drag_break_line is not None:
            li = self._drag_break_line
            if 0 <= li < len(self.project.lines):
                new_beat = max(0, int(round(self.x_to_beat(pos.x()))))
                self.project.lines[li].break_beat = new_beat
                self._drag_hud_pos = QPointF(pos.x(), self.RULER_HEIGHT + 38.0)
                self._drag_hud_text = (
                    f"Line {li + 1} break (-) • Beat {new_beat} "
                    f"({format_time(self.project.beat_to_ms(new_beat))})"
                )
                self.update()
            return

        if self._drag_mode == "pan":
            dx = pos.x() - self._drag_origin_pos.x()
            dy = pos.y() - self._drag_origin_pos.y()
            self.view_start_beat = max(-10.0, self._drag_origin_view[0] - dx / self.px_per_beat)
            # Keep vertical axis static during normal horizontal panning unless Shift is held
            # or the user manually zoomed/scrolled vertically.
            if self._vertical_user_adjusted or (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                if abs(dy) > 2.0:
                    self._vertical_user_adjusted = True
                    self._update_spectrum_bar_label()
                self.top_pitch = self._drag_origin_view[1] + dy / self.px_per_semi
            self.update()
            self.viewport_changed.emit()
            return

        if self._drag_mode == "move_group" and self._drag_group_origin_map:
            d_beats = int(round((pos.x() - self._drag_origin_pos.x()) / self.px_per_beat))
            d_semi = int(round((self._drag_origin_pos.y() - pos.y()) / self.px_per_semi))
            if d_beats != 0 or d_semi != 0:
                self._drag_group_moved = True
            for n in self.project.notes:
                if n.id in self._drag_group_origin_map:
                    orig_start, orig_pitch = self._drag_group_origin_map[n.id]
                    n.start = max(0, orig_start + d_beats)
                    n.pitch = max(-60, min(84, orig_pitch + d_semi))
            self._drag_hud_text = (
                f"{len(self._drag_group_origin_map)} notes  •  Δ {d_semi:+d} st  •  Δ {d_beats:+d} beats"
            )
            self._drag_hud_pos = pos
            self.update()
            return

        if self._drag_mode in ("move", "resize_l", "resize_r") and self._drag_note_id and self._drag_origin_state:
            note = self.project.note_by_id(self._drag_note_id)
            if note is None:
                return
            orig_start, orig_dur, orig_pitch, _k, _t = self._drag_origin_state
            d_beats = int(round((pos.x() - self._drag_origin_pos.x()) / self.px_per_beat))
            d_semi = int(round((self._drag_origin_pos.y() - pos.y()) / self.px_per_semi))

            if self._drag_mode == "move":
                note.start = max(0, orig_start + d_beats)
                note.pitch = max(-60, min(84, orig_pitch + d_semi))
                prefix = f"{self._drag_harmonic}× → " if self._drag_harmonic >= 2 else ""
                self._drag_hud_text = (
                    f"{prefix}{pitch_to_name(note.pitch)} ({note.pitch}) • Beat {note.start} ({format_time(self.project.beat_to_ms(note.start))})"
                )
            elif self._drag_mode == "resize_r":
                note.duration = max(1, orig_dur + d_beats)
                self._drag_hud_text = f"Duration: {note.duration} beats (end {note.end})"
            elif self._drag_mode == "resize_l":
                new_start = max(0, min(orig_start + orig_dur - 1, orig_start + d_beats))
                note.duration = (orig_start + orig_dur) - new_start
                note.start = new_start
                self._drag_hud_text = f"Start: Beat {note.start} • Duration: {note.duration}"

            self._drag_hud_pos = pos
            self.update()
            return

        # Idle hover feedback
        if pos.y() < self.RULER_HEIGHT and pos.x() >= self.KEY_WIDTH:
            self._hover_pitch = None
            hit_li = self._hit_test_linebreak(pos)
            self._hover_break_line = hit_li
            self._hover_note_id = None
            self._hover_candidate = None
            self.setCursor(Qt.CursorShape.SizeHorCursor if hit_li is not None else Qt.CursorShape.ArrowCursor)
            self.update()
            return

        self._hover_break_line = None
        if pos.y() >= self.RULER_HEIGHT:
            self._hover_pitch = self.y_to_pitch(pos.y())
        else:
            self._hover_pitch = None

        note, zone, h_num = self._hit_test_note_ex(pos)
        if note is not None and h_num == 1:
            self._hover_note_id = note.id
            self._hover_candidate = None
            if zone in ("resize_l", "resize_r"):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            else:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            cand_hit = self._hit_test_candidate(pos)
            if cand_hit is not None:
                c_note, _c_rank, c_pitch, _c_prob = cand_hit
                self._hover_note_id = c_note.id
                self._hover_candidate = (c_note.id, c_pitch)
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif note is not None:
                self._hover_note_id = note.id
                self._hover_candidate = None
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self._hover_note_id = None
                self._hover_candidate = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_mode == "linebreak":
            li = self._drag_break_line
            orig_beat = self._drag_break_orig_beat
            new_beat = self.project.lines[li].break_beat if (li is not None and 0 <= li < len(self.project.lines)) else None
            self._drag_mode = None
            self._drag_break_line = None
            self._drag_break_orig_beat = None
            self._drag_hud_text = ""
            self.setCursor(Qt.CursorShape.ArrowCursor)
            if li is not None and orig_beat is not None and new_beat is not None and new_beat != orig_beat:
                # Restore original before emitting so Undo snapshot captures the pre-drag beat cleanly
                self.project.lines[li].break_beat = orig_beat
                self.linebreak_moved.emit(li, orig_beat, new_beat)
            self.update()
            return

        if self._drag_mode == "move_group":
            clicked_id = self._drag_note_id
            moved = self._drag_group_moved
            old_notes = self._drag_group_origin_notes
            self._drag_mode = None
            self._drag_note_id = None
            self._drag_group_origin_notes = None
            self._drag_group_origin_map = {}
            self._drag_group_moved = False
            self._drag_hud_text = ""
            self.setCursor(Qt.CursorShape.ArrowCursor)
            if moved and old_notes is not None:
                self.notes_batch_edit_committed.emit(
                    old_notes, copy.deepcopy(self.project.notes), "Move selected notes"
                )
            elif clicked_id is not None:
                # Plain click without drag collapses multi-selection to the clicked note
                self.select_note(clicked_id)
            self.update()
            return

        if self._drag_mode in ("move", "resize_l", "resize_r") and self._drag_note_id and self._drag_origin_state:
            note = self.project.note_by_id(self._drag_note_id)
            if note is not None:
                new_state = (note.start, note.duration, note.pitch, note.kind, note.text)
                if new_state != self._drag_origin_state:
                    desc = "Move note" if self._drag_mode == "move" else "Resize note"
                    self.note_edit_committed.emit(note.id, self._drag_origin_state, new_state, desc)
        self._drag_mode = None
        self._drag_note_id = None
        self._drag_harmonic = 1
        self._drag_origin_state = None
        self._drag_hud_text = ""
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        # Double-clicking the top-left PITCH corner resets the vertical axis to song-static
        if pos.x() < self.KEY_WIDTH and pos.y() < self.RULER_HEIGHT:
            self.set_vertical_mode("harmonics" if self.show_harmonics else "song")
            self.spectrum_options_changed.emit()
            self.status_hint.emit("Vertical axis reset to song pitch range")
            return
        note, _, h_num = self._hit_test_note_ex(pos)
        if note is not None and h_num == 1:
            self._drag_mode = None
            self._drag_note_id = None
            self._drag_origin_state = None
            self._drag_hud_text = ""
            if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                self.select_note(note.id)
                self._open_inline_editor(note)
                return
            if note.duration < 2:
                self.select_note(note.id)
                self.status_hint.emit(
                    "Note is too short to split (min. 2 beats) – press F2 or Alt+Double-click to edit text"
                )
                return
            raw_beat = int(round(self.x_to_beat(pos.x())))
            split_beat = max(note.start + 1, min(note.end - 1, raw_beat))
            self.note_split_requested.emit(note.id, split_beat)
            return

        # Double-clicking empty canvas (or ruler) clears note selection and repositions the red playhead line
        if pos.x() >= self.KEY_WIDTH and not self.project.is_empty:
            self._drag_mode = None
            self._drag_note_id = None
            self._drag_origin_state = None
            self._drag_hud_text = ""
            self.select_note(None)
            self._scrub_to_x(pos.x())
            beat = int(round(self.project.ms_to_beat(self.playhead_ms)))
            self.status_hint.emit(f"Playhead set to {format_time(self.playhead_ms)} (Beat {beat})")

    def edit_selected_note_text(self) -> None:
        """Open the inline syllable editor on the currently selected note (F2 shortcut)."""
        if self.selected_note_id is None:
            return
        note = self.project.note_by_id(self.selected_note_id)
        if note is not None:
            self._open_inline_editor(note)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta == 0:
            return
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier and mods & Qt.KeyboardModifier.ShiftModifier:
            factor = 1.12 if delta > 0 else 1 / 1.12
            self.set_zoom(px_per_semi=self.px_per_semi * factor)
        elif mods & Qt.KeyboardModifier.ControlModifier:
            # Zoom around mouse cursor X
            mouse_beat = self.x_to_beat(event.position().x())
            factor = 1.15 if delta > 0 else 1 / 1.15
            self.px_per_beat = max(1.0, min(60.0, self.px_per_beat * factor))
            self.view_start_beat = max(-10.0, mouse_beat - (event.position().x() - self.KEY_WIDTH) / self.px_per_beat)
            self.update()
            self.viewport_changed.emit()
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            # Vertical scroll (unlocks manual Y until reset)
            self._vertical_user_adjusted = True
            self.top_pitch += (1.5 if delta > 0 else -1.5)
            self._update_spectrum_bar_label()
            self.update()
        else:
            # Horizontal timeline scroll
            step = max(2.0, self.visible_beat_span() * 0.12)
            self.view_start_beat = max(-10.0, self.view_start_beat - (step if delta > 0 else -step))
            self.update()
            self.viewport_changed.emit()

    def _scrub_to_x(self, x: float) -> None:
        beat = max(0.0, self.x_to_beat(x))
        self.playhead_ms = max(0.0, self.project.beat_to_ms(beat))
        self.playhead_changed.emit(self.playhead_ms)
        self.playhead_scrubbed.emit(self.playhead_ms)
        self.update()

    # ---- Inline syllable editor ------------------------------------------ #

    def _open_inline_editor(self, note: Note) -> None:
        self._close_inline_editor(commit=False)
        r = self.note_rect(note)
        editor = QLineEdit(note.text, self)
        editor.setGeometry(int(r.left()), int(r.top()) - 2, max(84, int(r.width()) + 16), int(r.height()) + 4)
        editor.selectAll()
        editor.setFocus()
        editor.returnPressed.connect(lambda: self._close_inline_editor(commit=True))
        editor.editingFinished.connect(lambda: self._close_inline_editor(commit=True))
        editor.show()
        self._inline_editor = editor
        self._inline_note_id = note.id

    def _close_inline_editor(self, commit: bool) -> None:
        if self._inline_editor is None:
            return
        editor = self._inline_editor
        note_id = self._inline_note_id
        self._inline_editor = None
        self._inline_note_id = None
        new_text = editor.text()
        editor.deleteLater()
        if commit and note_id is not None:
            note = self.project.note_by_id(note_id)
            if note is not None and new_text != note.text:
                old_state = (note.start, note.duration, note.pitch, note.kind, note.text)
                new_state = (note.start, note.duration, note.pitch, note.kind, new_text)
                self.note_edit_committed.emit(note.id, old_state, new_state, "Edit syllable")


# --------------------------------------------------------------------------- #
# Full-Song Overview Minimap
# --------------------------------------------------------------------------- #

class OverviewMinimap(QWidget):
    """Compact whole-song minimap directly below the Piano-Roll with draggable viewport box."""

    viewport_jumped = Signal(float)  # new view_start_beat

    def __init__(self, roll: PianoRollWidget, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.roll = roll
        self.setFixedHeight(38)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dragging = False

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#11141a"))
        p.setPen(QColor(COLORS["border"]))
        p.drawLine(0, 0, w, 0)

        proj = self.roll.project
        total_b = max(64.0, float(proj.total_beats))
        if not proj.notes:
            return

        # Uncertain line highlights
        for line in proj.lines:
            if line.is_uncertain:
                b0, b1 = proj.line_beat_range(line.index)
                x0 = (b0 / total_b) * w
                x1 = (b1 / total_b) * w
                p.fillRect(QRectF(x0, 1, max(3.0, x1 - x0), h - 2), QColor(245, 158, 11, 45))

        pitches = [n.pitch for n in proj.notes]
        p_min, p_max = min(pitches) - 2, max(pitches) + 2
        p_span = max(12, p_max - p_min)

        error_ids = {i.note_id for i in self.roll.issues if i.severity == "error" and i.note_id is not None}
        sel_ids = self.roll.selected_note_ids

        for n in proj.notes:
            x = (n.start / total_b) * w
            nw = max(2.0, (n.duration / total_b) * w)
            ny = h - 5 - ((n.pitch - p_min) / p_span) * (h - 10)
            if n.id in sel_ids:
                col = QColor("#ffffff")
            elif n.id in error_ids:
                col = QColor(COLORS["error"])
            elif n.kind == "*":
                col = QColor(COLORS["note_golden"])
            elif n.kind in ("R", "G"):
                col = QColor(COLORS["note_rap"])
            else:
                col = QColor(COLORS["note_normal"])
            p.fillRect(QRectF(x, ny, nw, 3.0 if n.id in sel_ids else 2.5), col)

        # Playhead line
        ph_b = proj.ms_to_beat(self.roll.playhead_ms)
        ph_x = (ph_b / total_b) * w
        p.setPen(QPen(QColor(COLORS["playhead"]), 1.5))
        p.drawLine(QPointF(ph_x, 1), QPointF(ph_x, h - 1))

        # Visible viewport rectangle
        vx0 = max(0.0, (self.roll.view_start_beat / total_b) * w)
        vw = min(w - vx0, (self.roll.visible_beat_span() / total_b) * w)
        vrect = QRectF(vx0, 2, max(12.0, vw), h - 4)
        p.fillRect(vrect, QColor(76, 141, 255, 36))
        p.setPen(QPen(QColor(COLORS["accent"]), 1.2))
        p.drawRect(vrect)

    def _jump_to_x(self, x: float) -> None:
        total_b = max(64.0, float(self.roll.project.total_beats))
        center_beat = (x / max(1, self.width())) * total_b
        new_start = max(-6.0, center_beat - self.roll.visible_beat_span() / 2.0)
        self.viewport_jumped.emit(new_start)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._jump_to_x(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging:
            self._jump_to_x(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = False


class PianoRollContainer(QWidget):
    """Combines PianoRollWidget and OverviewMinimap cleanly."""

    def __init__(self, project: SongProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.roll = PianoRollWidget(project, self)
        self.minimap = OverviewMinimap(self.roll, self)
        layout.addWidget(self.roll, 1)
        layout.addWidget(self.minimap, 0)

        self.roll.viewport_changed.connect(self.minimap.update)
        self.roll.playhead_changed.connect(lambda _: self.minimap.update())
        self.roll.selection_changed.connect(lambda *_: self.minimap.update())
        self.minimap.viewport_jumped.connect(self._on_minimap_jump)

    def _on_minimap_jump(self, start_beat: float) -> None:
        self.roll.view_start_beat = start_beat
        self.roll.update()
        self.minimap.update()
