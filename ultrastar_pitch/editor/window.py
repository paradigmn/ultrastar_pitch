#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ultrastar_pitch – Qt (PySide6-Essentials) Song Editor main window.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import shutil
import sys
import threading
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QEvent, QLocale, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeyEvent, QKeySequence, QUndoStack
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .. import model_download
from .. import rmvpe as rmvpe_mod
from ..onnx_providers import release_memory, set_background_throttling
from ..timing_pipeline import TimingPipeline
from ..version import __version__
from ..vocal_separator import default_model_path as default_vocal_path
from .audio_engine import AudioEngine, musical_beat_step
from .batch_dialogs import AcceptNewDialog, BatchFolderDialog
from .dialogs import (
    CreateFromLyricsDialog,
    GraphicsCardDialog,
    JobProgressDialog,
    MissingModelsPromptDialog,
    ModelsDialog,
    ShortcutsDialog,
    add_recent_file,
    clear_recent_files,
    load_editor_prefs,
    load_recent_files,
    missing_models_tooltip,
    missing_optional_models,
    remove_recent_file,
    save_editor_prefs,
)
from .lyrics_panel import YassLyricsEdit
from .models import (
    AnalysisData,
    Note,
    SongLine,
    SongProject,
    apply_hygiene_fixes,
    check_hygiene,
    create_demo_song,
    create_empty_project,
    format_clock,
    format_prob_pct,
    load_ultrastar_file,
    parse_version_tuple,
    pitch_to_name,
    project_song_dir,
    save_ultrastar_file,
)
from .panels import InspectorPanel, LyricsStripPanel, TransportBar
from .piano_roll import (
    HeaderChangeCommand,
    ModifyNoteCommand,
    PianoRollContainer,
    SnapshotProjectCommand,
    capture_header_state,
)
from .theme import apply_dark_theme
from .usdx_preview import UsdxPreviewWidget
from .workers import (
    PipelineWorker,
    PitchDetectionOutcome,
    TimingJobOutcome,
    apply_analysis_to_project,
    cancel_all_workers,
    has_active_workers,
    wait_for_active_workers,
    compute_note_rmvpe_medians,
    create_default_detection_pipeline,
    run_cached_retime_job,
    run_pitch_detection_job,
    run_timing_from_lyrics_job,
    try_load_cached_analysis,
)


_AUDIO_DROP_EXTS = {".mp3", ".ogg", ".opus", ".m4a", ".flac", ".wav", ".aac", ".wma"}


def _app_icon_path() -> Optional[str]:
    """Locate the bundled application icon (source tree or PyInstaller bundle)."""
    name = "icon.ico" if sys.platform == "win32" else "icon.png"
    if getattr(sys, "frozen", False):
        candidate = os.path.join(getattr(sys, "_MEIPASS", ""), name)
    else:
        candidate = os.path.join(os.path.dirname(os.path.dirname(__file__)), "binaries", name)
    return candidate if os.path.isfile(candidate) else None


class SongEditorWindow(QMainWindow):
    """Main Yass-inspired Song Editor window for ultrastar_pitch."""

    _audio_decoded = Signal(int, object, object, object, object)
    _cache_hydrated = Signal(int, object)

    def __init__(self, project: Optional[SongProject] = None, detection_pipeline=None):
        super().__init__()
        # Throttle ONNX Runtime & SciPy FFT threads inside the GUI so audio and desktop stay responsive (M1)
        set_background_throttling(True)
        self.detection_pipeline = detection_pipeline
        self.project: SongProject = project if project is not None else create_empty_project()
        self.undo_stack = QUndoStack(self)
        self._unsaved_new_project = False
        self._issues = check_hygiene(self.project)
        self._syncing_from_lyrics = False

        icon_path = _app_icon_path()
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))

        # Real-time audio engine (miniaudio + MIDI synth + metronome + headless fallback)
        self.audio = AudioEngine()
        self._audio_decoded.connect(self._on_audio_decoded)
        self._cache_hydrated.connect(self._on_cache_hydrated)
        self._mix_16k: Optional[np.ndarray] = None
        self._vocals_16k: Optional[np.ndarray] = None

        # 60 FPS UI playhead sync timer
        self._playing = False
        self._play_stop_ms: Optional[float] = None
        self._playback_speed = 1.0
        self._midi_enabled = False
        self._playback_midi_active = False
        self._metronome_enabled = False
        self._last_play_beat: Optional[int] = None
        self._last_play_line: Optional[int] = None
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(16)
        self._play_timer.timeout.connect(self._on_play_tick)

        # Real async AI pipeline worker (QThread) + fixed modal progress popup
        self._worker: Optional[PipelineWorker] = None
        self._job_dialog: Optional[JobProgressDialog] = None
        self._timing_pipeline_factory = None  # optional test injection hook

        self.resize(1460, 880)
        self.setAcceptDrops(True)
        self._build_menus()
        self._build_toolbar()
        self._build_central()
        self._connect_signals()
        if self.detection_pipeline is not None:
            self.inspector.chk_fix_all.setChecked(bool(getattr(self.detection_pipeline, "fixes", ())))
            self.inspector.chk_rmvpe_timing.setChecked(
                bool(getattr(self.detection_pipeline, "correct_timing", True))
            )
        self._refresh_model_status()

        # Select an interesting initial note in line 2 (index 2: uncertain line + RMVPE mismatch!)
        # and frame lines 1..2 cleanly in multi-line view
        initial_note = self.project.notes[0].id if self.project.notes else None
        if self.project.file_path is None and not self.project.is_empty:
            for n in self.project.notes:
                if n.text.strip() == "time":
                    initial_note = n.id
                    break
        self._refresh_all(select_note_id=initial_note, ensure_visible=False)
        if self.project.is_empty:
            self.roll.set_playhead_ms(0.0)
            self._update_clock(0.0)
            self.transport.hide_job("Ready  •  Open an UltraStar .txt file or drop one here")
        elif self.project.file_path is None:
            self._sync_overlays(auto_enable=("show_rmvpe", "show_onsets", "show_original_ghosts"))
            self.roll.px_per_beat = 11.5
            self.roll.center_on_line(2, fit_zoom=False)
            self.roll.set_playhead_ms(self.project.beat_to_ms(124))
            self._update_clock(self.roll.playhead_ms)
        else:
            self.roll.fit_initial_view()
            warn_note = (
                f" • {len(self.project.parser_warnings)} parser warning(s)"
                if self.project.parser_warnings
                else ""
            )
            self.transport.hide_job(
                f"Loaded: {os.path.basename(self.project.file_path)} ({len(self.project.notes)} notes{warn_note})"
            )
        self._app_filter_installed = False
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            self._app_filter_installed = True
        else:
            self.installEventFilter(self)
        self.roll.setFocus()
        self._begin_audio_load()

    # ----------------------------------------------------------------------- #
    # UI construction
    # ----------------------------------------------------------------------- #

    def _build_menus(self) -> None:
        mb = self.menuBar()

        # File
        m_file = mb.addMenu("File")
        act_open = QAction("Open UltraStar File…", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self._open_file)
        m_file.addAction(act_open)

        self.menu_recent = m_file.addMenu("Open Recent")
        self._rebuild_recent_menu()

        self.act_create_lyrics = QAction("Create from Audio File…", self)
        self.act_create_lyrics.triggered.connect(self._open_lyrics_dialog)
        m_file.addAction(self.act_create_lyrics)

        act_demo = QAction("Load Demo Song", self)
        act_demo.triggered.connect(self._load_demo)
        m_file.addAction(act_demo)

        m_file.addSeparator()
        act_save = QAction("Save", self)
        act_save.setShortcut(QKeySequence.StandardKey.Save)
        act_save.triggered.connect(self._save_file)
        m_file.addAction(act_save)

        act_save_as = QAction("Save As…", self)
        act_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        act_save_as.triggered.connect(self._save_file_as)
        m_file.addAction(act_save_as)

        m_file.addSeparator()
        act_quit = QAction("Quit", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        # Edit
        m_edit = mb.addMenu("Edit")
        self.act_undo = self.undo_stack.createUndoAction(self, "Undo")
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_redo = self.undo_stack.createRedoAction(self, "Redo")
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        m_edit.addAction(self.act_undo)
        m_edit.addAction(self.act_redo)
        m_edit.addSeparator()

        act_insert = QAction("Insert Note (Insert)", self)
        act_insert.triggered.connect(self._insert_note)
        act_delete = QAction("Delete Selected Note(s) (Del)", self)
        act_delete.triggered.connect(self._delete_selected_notes)
        act_split = QAction("Split Note (S / Double-click)", self)
        act_split.triggered.connect(self._split_selected_note)
        act_merge = QAction("Merge with Next Note (M)", self)
        act_merge.triggered.connect(self._merge_selected_note)
        act_edit_text = QAction("Edit Syllable Text (F2)", self)
        act_edit_text.triggered.connect(lambda: self.roll.edit_selected_note_text())
        m_edit.addAction(act_insert)
        m_edit.addAction(act_delete)
        m_edit.addSeparator()
        m_edit.addAction(act_split)
        m_edit.addAction(act_merge)
        m_edit.addAction(act_edit_text)

        # View
        m_view = mb.addMenu("View")

        self.act_usdx_preview = QAction("USDX Preview Mode (F5)", self, checkable=True)
        self.act_usdx_preview.setChecked(False)
        self.act_usdx_preview.triggered.connect(self.set_usdx_preview_mode)
        m_view.addAction(self.act_usdx_preview)
        m_view.addSeparator()

        bg_group = QActionGroup(self)
        bg_group.setExclusive(True)
        self._bg_actions = {}
        for mode, label in (
            ("none", "Background: Off"),
            ("waveform", "Background: Waveform"),
            ("spectrum_mix", "Background: Spectrum (Mix)"),
            ("spectrum_vocals", "Background: Vocal Spectrum"),
        ):
            a = QAction(label, self, checkable=True)
            a.setChecked(mode == "none")
            a.triggered.connect(lambda checked=False, m=mode: self._set_background_mode(m))
            bg_group.addAction(a)
            m_view.addAction(a)
            self._bg_actions[mode] = a

        m_view.addSeparator()
        self.act_spec_short = QAction("Spectrum: Short Window 64 ms (1024 → 4096)", self, checkable=True)
        self.act_spec_short.setChecked(False)
        self.act_spec_short.triggered.connect(self._set_spectrum_short_window)
        m_view.addAction(self.act_spec_short)

        self.act_harmonics = QAction("Note Multiples on Overtones (2–5×)", self, checkable=True)
        self.act_harmonics.setChecked(False)
        self.act_harmonics.triggered.connect(self._set_show_harmonics)
        m_view.addAction(self.act_harmonics)

        m_view.addSeparator()
        y_group = QActionGroup(self)
        y_group.setExclusive(True)
        self._y_actions = {}
        for ymode, label in (
            ("song", "Vertical Axis: Song Range (Static)"),
            ("harmonics", "Vertical Axis: Song + Overtones"),
        ):
            a = QAction(label, self, checkable=True)
            a.setChecked(ymode == "song")
            a.triggered.connect(lambda checked=False, m=ymode: self._set_vertical_mode(m))
            y_group.addAction(a)
            m_view.addAction(a)
            self._y_actions[ymode] = a

        m_view.addSeparator()
        self._overlay_actions = {}
        for label, attr in (
            ("Show RMVPE Pitch Curve", "show_rmvpe"),
            ("Show Top-3 Pitch Candidates", "show_pitch_candidates"),
            ("Show CueNet Onsets", "show_onsets"),
            ("Show Original Diff (Pitch & Timing)", "show_original_ghosts"),
        ):
            a = QAction(label, self, checkable=True)
            a.setChecked(False)
            a.triggered.connect(lambda c, k=attr: self._toggle_overlay(k, c))
            m_view.addAction(a)
            self._overlay_actions[attr] = a

        # Playback
        m_play = mb.addMenu("Playback")
        act_play_sel = QAction("Play Selection / Stop (Space)", self)
        act_play_sel.triggered.connect(self._toggle_play_selection)
        act_play_sel_midi = QAction("Play Selection – MIDI (Shift+Space)", self)
        act_play_sel_midi.triggered.connect(lambda: self._play_selected_notes(midi_mode="midi"))
        act_play_sel_both = QAction("Play Selection – Audio + MIDI (Ctrl+Space)", self)
        act_play_sel_both.triggered.connect(lambda: self._play_selected_notes(midi_mode="both"))
        act_play_cont = QAction("Play / Pause from Playhead", self)
        act_play_cont.triggered.connect(self._toggle_play)
        act_play_line = QAction("Play Active Line (P)", self)
        act_play_line.triggered.connect(lambda: self._play_active_line())
        act_play_line_midi = QAction("Play Active Line – MIDI (Shift+P)", self)
        act_play_line_midi.triggered.connect(lambda: self._play_active_line(midi_mode="midi"))
        act_play_before = QAction("Play Before Selection (B)", self)
        act_play_before.triggered.connect(lambda: self._play_before())
        act_play_after = QAction("Play After Selection (N)", self)
        act_play_after.triggered.connect(lambda: self._play_after())
        for a in (
            act_play_sel,
            act_play_sel_midi,
            act_play_sel_both,
            act_play_cont,
        ):
            m_play.addAction(a)
        m_play.addSeparator()
        for a in (act_play_line, act_play_line_midi, act_play_before, act_play_after):
            m_play.addAction(a)
        m_play.addSeparator()
        self.act_midi = QAction("MIDI Playback (I)", self, checkable=True)
        self.act_midi.setChecked(False)
        self.act_midi.triggered.connect(self._set_midi_enabled)
        self.act_metronome = QAction("Metronome (K)", self, checkable=True)
        self.act_metronome.setChecked(False)
        self.act_metronome.triggered.connect(self._set_metronome_enabled)
        m_play.addAction(self.act_midi)
        m_play.addAction(self.act_metronome)

        # Analysis
        m_ai = mb.addMenu("Analysis")
        self.act_detect_pitch = QAction("Detect Pitches", self)
        self.act_detect_pitch.triggered.connect(self._run_pitch_detection)
        act_fix = QAction("Run DRC Auto-Fix", self)
        act_fix.triggered.connect(self._run_autofix)
        act_batch = QAction("Batch Process Folder…", self)
        act_batch.triggered.connect(self._open_batch_dialog)
        act_accept = QAction("Accept New Files…", self)
        act_accept.triggered.connect(self._open_accept_new_dialog)
        act_models = QAction("Manage Models…", self)
        act_models.triggered.connect(self._open_models_dialog)
        act_gpu = QAction("Graphics Card (GPU)…", self)
        act_gpu.triggered.connect(self._open_gpu_dialog)
        for a in (self.act_detect_pitch, self.act_create_lyrics, act_fix):
            m_ai.addAction(a)
        m_ai.addSeparator()
        for a in (act_batch, act_accept):
            m_ai.addAction(a)
        m_ai.addSeparator()
        for a in (act_models, act_gpu):
            m_ai.addAction(a)

        # Help
        m_help = mb.addMenu("Help")
        act_keys = QAction("Keyboard Shortcuts…", self)
        act_keys.triggered.connect(lambda: ShortcutsDialog(self).exec())
        m_help.addAction(act_keys)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main Toolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        self.addToolBar(tb)

        # File & Undo
        btn_open = QPushButton("Open…")
        btn_open.clicked.connect(self._open_file)
        tb.addWidget(btn_open)

        btn_save = QPushButton("Save")
        btn_save.setToolTip("Save note file (Ctrl+S)")
        btn_save.clicked.connect(self._save_file)
        tb.addWidget(btn_save)

        tb.addSeparator()

        self.btn_undo = QPushButton("↶")
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.setFixedWidth(32)
        self.btn_undo.clicked.connect(self.undo_stack.undo)
        self.btn_redo = QPushButton("↷")
        self.btn_redo.setToolTip("Redo (Ctrl+Y)")
        self.btn_redo.setFixedWidth(32)
        self.btn_redo.clicked.connect(self.undo_stack.redo)
        tb.addWidget(self.btn_undo)
        tb.addWidget(self.btn_redo)

        tb.addSeparator()

        # Background mode pills (Off by default; Waveform / Spectrum / Vocal Spectrum)
        self._bg_buttons = {}
        for mode, label, tip in (
            ("waveform", "Waveform", "Waveform background (W to cycle)"),
            ("spectrum_mix", "Spectrum", "Log-frequency spectrogram of mix (MIDI C2–C7, Magma, key W)"),
            ("spectrum_vocals", "Vocal Spectrum", "Log-frequency spectrogram of vocals (MIDI C2–C7, Magma, key W)"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(False)
            btn.setProperty("role", "pill")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked, m=mode: self._on_bg_button_clicked(m, checked))
            tb.addWidget(btn)
            self._bg_buttons[mode] = btn

        tb.addSeparator()

        # Overlay pills (all OFF until corresponding analysis data is available)
        self.btn_ov_rmvpe = QPushButton("RMVPE")
        self.btn_ov_cands = QPushButton("Candidates")
        self.btn_ov_onsets = QPushButton("Onsets")
        self.btn_ov_ghost = QPushButton("Original Diff")
        self._overlay_buttons = {}
        for btn, attr in (
            (self.btn_ov_rmvpe, "show_rmvpe"),
            (self.btn_ov_cands, "show_pitch_candidates"),
            (self.btn_ov_onsets, "show_onsets"),
            (self.btn_ov_ghost, "show_original_ghosts"),
        ):
            btn.setCheckable(True)
            btn.setChecked(False)
            btn.setProperty("role", "pill")
            btn.toggled.connect(lambda c, k=attr: self._toggle_overlay(k, c))
            tb.addWidget(btn)
            self._overlay_buttons[attr] = btn

        # Spacer pushing pipeline actions to the right
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().horizontalPolicy().Expanding, spacer.sizePolicy().verticalPolicy())
        tb.addWidget(spacer)

        # Non-intrusive red-highlighted notice when optional offline AI models are missing
        self.btn_missing_models = QPushButton("")
        self.btn_missing_models.setProperty("role", "alert-pill")
        self.btn_missing_models.clicked.connect(self._open_missing_models_info)
        self._act_missing_models = tb.addWidget(self.btn_missing_models)
        self._act_missing_models.setVisible(False)

        # USDX Preview mode toggle (Stage 1: authentic USDX playback/sing-along preview)
        self.btn_usdx_preview = QPushButton("USDX Preview")
        self.btn_usdx_preview.setCheckable(True)
        self.btn_usdx_preview.setChecked(False)
        self.btn_usdx_preview.setProperty("role", "pill")
        self.btn_usdx_preview.setToolTip(
            "Switch to UltraStar Deluxe (USDX) Preview Mode to test-sing and verify line breaks & lyrics (F5)"
        )
        self.btn_usdx_preview.clicked.connect(self.set_usdx_preview_mode)
        tb.addWidget(self.btn_usdx_preview)

        # Single unified entry point to the AI workflow tab (all Pitch/Timing/Batch/Model actions & options)
        self.btn_ai_tab = QPushButton("AI Timing + Pitch")
        self.btn_ai_tab.setProperty("role", "primary")
        self.btn_ai_tab.clicked.connect(self._open_ai_tab)
        tb.addWidget(self.btn_ai_tab)

        # Prevent toolbar buttons from stealing keyboard focus (so Space always plays instead of re-clicking Open...)
        for btn in tb.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _build_central(self) -> None:
        root = QWidget()
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # Top song metadata ribbon (compact)
        ribbon = QWidget()
        ribbon.setStyleSheet("background-color: #161a22; border-bottom: 1px solid #2f3646;")
        rl = QHBoxLayout(ribbon)
        rl.setContentsMargins(12, 5, 12, 5)
        rl.setSpacing(12)
        self.song_title_lbl = QLabel("")
        self.song_title_lbl.setStyleSheet("font-weight: 600; font-size: 13px;")
        self.song_meta_lbl = QLabel("")
        self.song_meta_lbl.setProperty("role", "muted")

        # Duet voice switcher (All | P1 | P2), shown automatically for duet files
        self._voice_host = QWidget()
        self._voice_layout = QHBoxLayout(self._voice_host)
        self._voice_layout.setContentsMargins(0, 0, 0, 0)
        self._voice_layout.setSpacing(3)
        self._voice_group = QButtonGroup(self)
        self._voice_group.setExclusive(True)
        self._voice_buttons: dict[Optional[int], QPushButton] = {}
        self._voice_host.setVisible(False)

        self.song_badge_lbl = QLabel(f"v{__version__}")
        self.song_badge_lbl.setProperty("role", "badge-info")
        rl.addWidget(self.song_title_lbl)
        rl.addWidget(self.song_meta_lbl)
        rl.addStretch(1)
        rl.addWidget(self._voice_host)
        rl.addWidget(self.song_badge_lbl)
        v.addWidget(ribbon)

        # Main horizontal splitter: Main (Piano-Roll + Lyrics Strip) | Right Inspector (Note | Lines | Lyrics | AI | DRC | Song)
        hsplit = QSplitter(Qt.Orientation.Horizontal)

        center_split = QSplitter(Qt.Orientation.Vertical)
        self.roll_container = PianoRollContainer(self.project)
        self.roll = self.roll_container.roll
        self.lyrics_strip = LyricsStripPanel()
        center_split.addWidget(self.roll_container)
        center_split.addWidget(self.lyrics_strip)
        center_split.setStretchFactor(0, 5)
        center_split.setStretchFactor(1, 1)
        hsplit.addWidget(center_split)

        self.inspector = InspectorPanel()
        self.line_panel = self.inspector.line_panel
        hsplit.addWidget(self.inspector)

        hsplit.setStretchFactor(0, 1)
        hsplit.setStretchFactor(1, 0)
        hsplit.setSizes([1080, 380])

        self._editor_pane = hsplit
        self.usdx_preview = UsdxPreviewWidget(self)
        self._main_stack = QStackedWidget()
        self._main_stack.addWidget(self._editor_pane)
        self._main_stack.addWidget(self.usdx_preview)
        self._main_stack.setCurrentWidget(self._editor_pane)

        v.addWidget(self._main_stack, 1)

        # Bottom Transport & Status Bar
        self.transport = TransportBar()
        for btn in self.transport.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for btn in self.lyrics_strip.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        v.addWidget(self.transport)

        self.setCentralWidget(root)

    def _connect_signals(self) -> None:
        self.undo_stack.canUndoChanged.connect(self.btn_undo.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.btn_redo.setEnabled)
        self.undo_stack.cleanChanged.connect(self._on_undo_clean_changed)
        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)

        # Piano-Roll signals
        self.roll.selection_changed.connect(self._on_selection_changed)
        self.roll.line_activated.connect(self._on_line_activated)
        self.roll.playhead_changed.connect(self._update_clock)
        self.roll.playhead_scrubbed.connect(self._on_playhead_scrubbed)
        self.roll.pitch_clicked.connect(self.audio.preview_pitch)
        self.roll.viewport_changed.connect(
            lambda: self.transport.set_zoom_values(self.roll.px_per_beat, self.roll.px_per_semi)
        )
        self.roll.note_edit_committed.connect(self._commit_note_edit)
        self.roll.notes_batch_edit_committed.connect(self._commit_notes_batch_edit)
        self.roll.note_split_requested.connect(self._split_note_at)
        self.roll.linebreak_moved.connect(self._commit_linebreak_move)
        self.roll.candidate_pitch_selected.connect(self._apply_candidate_pitch)
        self.roll.spectrum_options_changed.connect(self._sync_spectrum_menu_state)
        self.roll.status_hint.connect(lambda msg: self.transport.hide_job(msg))

        # Line Navigator tab (inside Right Inspector)
        self.line_panel.line_selected.connect(self._jump_to_line)

        # Bottom Lyrics Strip
        self.lyrics_strip.note_clicked.connect(lambda nid: self.roll.select_note(nid, ensure_visible=True))
        self.lyrics_strip.note_text_edited.connect(self._commit_note_text_edit)
        self.lyrics_strip.insert_requested.connect(self._insert_note)
        self.lyrics_strip.delete_requested.connect(self._delete_selected_notes)
        self.lyrics_strip.split_requested.connect(self._split_selected_note)
        self.lyrics_strip.merge_requested.connect(self._merge_selected_note)
        self.lyrics_strip.snap_rmvpe_requested.connect(
            lambda: self.roll.selected_note_id and self._snap_note_to_rmvpe(self.roll.selected_note_id)
        )
        self.lyrics_strip.set_anchor_requested.connect(self._set_anchor_at_playhead)

        # Right Inspector
        self.inspector.note_property_changed.connect(self._commit_note_edit)
        self.inspector.snap_note_to_rmvpe.connect(self._snap_note_to_rmvpe)
        self.inspector.apply_candidate_pitch.connect(self._apply_candidate_pitch)
        self.inspector.revert_note_pitch.connect(self._revert_note_pitch)
        self.inspector.retime_with_anchor.connect(self._run_cached_retime)
        self.inspector.set_anchor_at_playhead_requested.connect(self._set_anchor_at_playhead)
        self.inspector.clear_line_anchor.connect(self._clear_line_anchor)
        self.inspector.linebreak_changed.connect(self._change_linebreak)
        self.inspector.issue_clicked.connect(self._jump_to_issue)
        self.inspector.autofix_requested.connect(self._run_autofix)
        self.inspector.header_changed.connect(self._on_header_changed)
        self.inspector.browse_media_requested.connect(self._browse_header_media)
        self.inspector.bpm_changed.connect(self._on_bpm_changed)
        self.inspector.gap_changed.connect(self._on_gap_changed)
        self.inspector.bpm_gap_changed.connect(self._on_bpm_gap_changed)
        self.inspector.detect_pitches_requested.connect(self._run_pitch_detection)
        self.inspector.create_from_lyrics_requested.connect(self._open_lyrics_dialog)
        self.inspector.batch_folder_requested.connect(self._open_batch_dialog)
        self.inspector.accept_new_requested.connect(self._open_accept_new_dialog)
        self.inspector.manage_models_requested.connect(self._open_models_dialog)
        self.inspector.graphics_card_requested.connect(self._open_gpu_dialog)
        self.inspector.options_changed.connect(self._update_detect_tooltip)
        self.inspector.lyrics_selection_changed.connect(self._on_lyrics_selection)
        self.inspector.lyrics_edited.connect(self._commit_lyrics_edit)
        self.inspector.play_selection_requested.connect(self._play_selected_notes)
        self._update_detect_tooltip()

        # USDX Preview stage
        self.usdx_preview.exit_requested.connect(lambda: self.set_usdx_preview_mode(False))
        self.usdx_preview.seek_requested.connect(self._on_usdx_seek)
        self.usdx_preview.mic_status_message.connect(self.transport.hide_job)

        # Bottom Transport
        self.transport.play_toggle_requested.connect(self._toggle_play)
        self.transport.stop_requested.connect(self._stop_playback)
        self.transport.rewind_line_requested.connect(self._rewind_active_line)
        self.transport.play_before_requested.connect(self._play_before)
        self.transport.play_page_requested.connect(self._play_active_line)
        self.transport.play_after_requested.connect(self._play_after)
        self.transport.audio_source_changed.connect(self._on_audio_source_changed)
        self.transport.midi_toggled.connect(self._set_midi_enabled)
        self.transport.metronome_toggled.connect(self._set_metronome_enabled)
        self.transport.speed_changed.connect(self._on_speed_changed)
        self.transport.hzoom_changed.connect(lambda v: self.roll.set_zoom(px_per_beat=float(v)))
        self.transport.vzoom_changed.connect(lambda v: self.roll.set_zoom(px_per_semi=float(v)))
        self.transport.fit_line_requested.connect(lambda: self.roll.fit_line(self.roll.active_line_index))
        self.transport.cancel_job_requested.connect(self._cancel_job)

    # ----------------------------------------------------------------------- #
    # Refresh & synchronization
    # ----------------------------------------------------------------------- #

    def _refresh_all(
        self,
        select_note_id: Optional[int] = None,
        ensure_visible: bool = False,
        select_note_ids: Optional[List[int]] = None,
    ) -> None:
        self._issues = check_hygiene(self.project)
        self.roll.set_issues(self._issues)
        if select_note_ids is not None:
            self.roll.select_notes(select_note_ids, ensure_visible=ensure_visible)
        elif select_note_id is not None:
            self.roll.select_note(select_note_id, ensure_visible=ensure_visible)

        mod = " •" if self.project.modified else ""
        if self.project.is_empty:
            self.setWindowTitle(f"ultrastar_pitch {__version__} – Song Editor")
            self.song_title_lbl.setText("No song loaded")
            self.song_meta_lbl.setText(
                "File → Open UltraStar File… (Ctrl+O)  •  File → Create from Audio File…  •  or drag & drop a file"
            )
        else:
            self.setWindowTitle(f"{self.project.title_display}{mod} – ultrastar_pitch {__version__}")
            self.song_title_lbl.setText(f"{self.project.title_display}{mod}")
            fmt_tag = (
                f"v{'.'.join(str(x) for x in self.project.version)}"
                if self.project.version is not None
                else "legacy"
            )
            duet_tag = f"  •  Duet ({'/'.join(f'P{v}' for v in self.project.voices)})" if self.project.is_duet else ""
            self.song_meta_lbl.setText(
                f"BPM {self.project.bpm:g}  •  GAP {self.project.gap_ms:g} ms  •  "
                f"{len(self.project.lines)} lines  •  {len(self.project.notes)} notes  •  {fmt_tag}{duet_tag}"
            )
        self._refresh_voice_switcher()

        sel_ids = self.roll.ordered_selected_note_ids()
        self.line_panel.refresh(self.project, self._issues, self.roll.active_line_index)
        self.lyrics_strip.refresh(
            self.project, self.roll.active_line_index, self.roll.selected_note_id, sel_ids
        )
        self.inspector.refresh(
            self.project,
            self.roll.selected_note_id,
            self.roll.active_line_index,
            self._issues,
            selected_note_ids=sel_ids,
            scroll_lyrics=not self._syncing_from_lyrics,
        )
        self._update_clock(self.roll.playhead_ms)
        self._sync_audio_availability()
        self._sync_overlays()
        self.audio.sync_project(self.project)
        has_notes = bool(self.project.notes)
        self.btn_usdx_preview.setEnabled(has_notes)
        self.act_usdx_preview.setEnabled(has_notes)
        if not has_notes and self.is_usdx_preview_active:
            self.set_usdx_preview_mode(False)
        if self.is_usdx_preview_active:
            self.usdx_preview.set_project(self.project)
            self.usdx_preview.set_playhead_ms(self.roll.playhead_ms)
        self.roll.update()
        self.roll_container.minimap.update()

    def _on_selection_changed(self, note_id: Optional[int], selected_ids: List[int]) -> None:
        self.lyrics_strip.refresh(self.project, self.roll.active_line_index, note_id, selected_ids)
        self.inspector.refresh(
            self.project,
            note_id,
            self.roll.active_line_index,
            self._issues,
            selected_note_ids=selected_ids,
            scroll_lyrics=not self._syncing_from_lyrics,
        )

    def _on_lyrics_selection(self, note_ids: List[int], granularity: str, auto_zoom: bool) -> None:
        if not note_ids:
            return
        self._syncing_from_lyrics = True
        try:
            self.roll.select_notes(
                note_ids,
                ensure_visible=not auto_zoom,
                fit_selection=auto_zoom,
                granularity=granularity,
                sync_playhead=True,
            )
            self.line_panel.set_active_line(self.roll.active_line_index)
        finally:
            self._syncing_from_lyrics = False

        desc = self.inspector.lyrics_panel.editor.describe_selection(note_ids)
        self.transport.hide_job(f"Lyrics selection: {desc}")

    def _on_line_activated(self, line_index: int) -> None:
        self.line_panel.set_active_line(line_index)
        sel_ids = self.roll.ordered_selected_note_ids()
        self.lyrics_strip.refresh(self.project, line_index, self.roll.selected_note_id, sel_ids)
        self.inspector.refresh(
            self.project,
            self.roll.selected_note_id,
            line_index,
            self._issues,
            selected_note_ids=sel_ids,
            scroll_lyrics=not self._syncing_from_lyrics,
        )

    def _line_index_for_beat(self, beat: float) -> Optional[int]:
        """Return the song line index covering `beat` (matching active_voice if filtered)."""
        if not self.project.lines:
            return None
        active_voice = self.project.active_voice
        for n in self.project.notes:
            if active_voice is not None and n.voice != active_voice:
                continue
            if n.start <= beat < n.end:
                return n.line_index
        chosen: Optional[int] = None
        first_visible: Optional[int] = None
        for ln in self.project.lines:
            if active_voice is not None and ln.voice != active_voice:
                continue
            if first_visible is None:
                first_visible = ln.index
            b0, _ = self.project.line_beat_range(ln.index)
            boundary = float(ln.break_beat) if ln.break_beat is not None else float(b0)
            if boundary <= beat:
                chosen = ln.index
        return chosen if chosen is not None else first_visible

    def _sync_line_for_beat(self, beat: float, *, update_strip: bool = True) -> None:
        li = self._line_index_for_beat(beat)
        if li is None:
            return
        self._last_play_line = li
        self.line_panel.set_active_line(li, scroll_to=True)
        if update_strip and self.roll.active_line_index != li:
            self.roll.active_line_index = li
            self.lyrics_strip.refresh(
                self.project, li, self.roll.selected_note_id, self.roll.ordered_selected_note_ids()
            )

    def _on_playhead_scrubbed(self, ms: float) -> None:
        """Seek audio and sync the Lines tab when the user moves the red playhead (ruler or double-click)."""
        self.audio.seek(ms)
        if self._playing and self._play_stop_ms is not None and ms >= self._play_stop_ms:
            self._play_stop_ms = None
        self._sync_line_for_beat(self.project.ms_to_beat(ms), update_strip=True)

    def _update_clock(self, ms: float) -> None:
        beat = self.project.ms_to_beat(ms)
        self.transport.set_clock(ms, self.project.total_ms, beat)
        if self.is_usdx_preview_active:
            self.usdx_preview.set_playhead_ms(ms)
        if not self._playing:
            self._last_play_line = None
            self.inspector.set_playhead_note(None)
            self.roll.set_playing_midi_pitch(None)
            return
        active_note: Optional[Note] = None
        for n in self.project.notes:
            if n.start <= beat < n.end:
                active_note = n
                break
        self.inspector.set_playhead_note(active_note.id if active_note is not None else None)
        self.roll.set_playing_midi_pitch(
            active_note.pitch if (self._playback_midi_active and active_note is not None) else None
        )
        play_line = active_note.line_index if active_note is not None else self._line_index_for_beat(beat)
        if play_line is not None and play_line != self._last_play_line:
            self._last_play_line = play_line
            self.line_panel.set_active_line(play_line, scroll_to=True)
            if self.roll.active_line_index != play_line:
                self.roll.active_line_index = play_line
                self.lyrics_strip.refresh(
                    self.project,
                    play_line,
                    self.roll.selected_note_id,
                    self.roll.ordered_selected_note_ids(),
                )
        if self._metronome_enabled:
            step = musical_beat_step(self.project.ms_per_beat, self.project.version_major)
            cur_click = int(math.floor(beat / step))
            if self._last_play_beat is None or cur_click != self._last_play_beat:
                self._last_play_beat = cur_click
                self.transport.pulse_metronome_beat(downbeat=(cur_click % 4 == 0))

    # ----------------------------------------------------------------------- #
    # Editing commands (all undoable via QUndoStack)
    # ----------------------------------------------------------------------- #

    def _commit_note_edit(
        self, note_id: int, old_state: tuple, new_state: tuple, description: str
    ) -> None:
        cmd = ModifyNoteCommand(
            self.project,
            note_id,
            old_state,
            new_state,
            on_applied=lambda nid: self._refresh_all(select_note_id=nid),
            description=description,
        )
        self.undo_stack.push(cmd)

    def _commit_note_text_edit(self, note_id: int, new_text: str) -> None:
        note = self.project.note_by_id(note_id)
        if note is None or new_text == note.text:
            return
        old_state = (note.start, note.duration, note.pitch, note.kind, note.text)
        new_state = (note.start, note.duration, note.pitch, note.kind, new_text)
        self._commit_note_edit(note.id, old_state, new_state, "Edit syllable text")
        self.transport.hide_job(f"Updated syllable text: '{new_text}' (Ctrl+Z to undo)")

    def _commit_lyrics_edit(self, updates: dict) -> None:
        if not updates:
            return
        old_notes = copy.deepcopy(self.project.notes)
        new_notes = copy.deepcopy(self.project.notes)
        changed = 0
        for n in new_notes:
            if n.id in updates and updates[n.id] != n.text:
                n.text = str(updates[n.id])
                changed += 1
        if changed == 0:
            return
        self._commit_notes_batch_edit(old_notes, new_notes, "Edit lyrics")
        self.transport.hide_job(f"Updated lyrics on {changed} note(s) (Ctrl+Z to undo)")

    def _commit_notes_batch_edit(
        self, old_notes: List[Note], new_notes: List[Note], description: str
    ) -> None:
        sel_ids = self.roll.ordered_selected_note_ids()
        old_lines = copy.deepcopy(self.project.lines)
        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project,
                old_notes,
                old_lines,
                new_notes,
                old_lines,
                on_applied=lambda ids=sel_ids: self._refresh_all(select_note_ids=ids),
                description=description,
            )
        )

    def _snap_note_to_rmvpe(self, note_id: int) -> None:
        note = self.project.note_by_id(note_id)
        if note is None or note.rmvpe_pitch is None:
            return
        new_pitch = int(round(note.rmvpe_pitch))
        if new_pitch == note.pitch:
            return
        old = (note.start, note.duration, note.pitch, note.kind, note.text)
        new = (note.start, note.duration, new_pitch, note.kind, note.text)
        self._commit_note_edit(note.id, old, new, "Snap pitch to RMVPE")
        self.transport.hide_job(f"Snapped '{note.text.strip()}' to {pitch_to_name(new_pitch)} (RMVPE)")

    def _apply_candidate_pitch(self, note_id: int, target_pitch: int) -> None:
        note = self.project.note_by_id(note_id)
        if note is None or note.pitch == target_pitch:
            return
        old = (note.start, note.duration, note.pitch, note.kind, note.text)
        new = (note.start, note.duration, target_pitch, note.kind, note.text)
        self._commit_note_edit(note.id, old, new, "Apply candidate pitch")
        self.transport.hide_job(f"Set '{note.text.strip()}' to candidate {pitch_to_name(target_pitch)}")

    def _revert_note_pitch(self, note_id: int) -> None:
        note = self.project.note_by_id(note_id)
        if note is None or note.original_pitch is None or note.original_pitch == note.pitch:
            return
        old = (note.start, note.duration, note.pitch, note.kind, note.text)
        new = (note.start, note.duration, note.original_pitch, note.kind, note.text)
        self._commit_note_edit(note.id, old, new, "Revert to original pitch")

    def _insert_note(self) -> None:
        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        new_notes = copy.deepcopy(self.project.notes)
        new_lines = copy.deepcopy(self.project.lines)
        if not new_lines:
            new_lines.append(SongLine(index=0, voice=self.project.active_voice or 1))

        sel = self.project.note_by_id(self.roll.selected_note_id) if self.roll.selected_note_id else None
        if sel is not None:
            li = sel.line_index
            voice = sel.voice
            line_notes = [n for n in new_notes if n.line_index == li]
            pos_in_line = next((i for i, n in enumerate(line_notes) if n.id == sel.id), len(line_notes) - 1)
            next_note = line_notes[pos_in_line + 1] if pos_in_line + 1 < len(line_notes) else None
            start = sel.end
            if next_note is not None and next_note.start > sel.end:
                dur = min(4, max(1, next_note.start - sel.end))
            else:
                dur = max(1, min(4, sel.duration))
            pitch = sel.pitch
            text = " la"
            new_note = Note(
                id=self.project.next_note_id(),
                kind=":",
                start=start,
                duration=dur,
                pitch=pitch,
                text=text,
                line_index=li,
                voice=voice,
                original_pitch=pitch,
            )
            insert_idx = next((i for i, n in enumerate(new_notes) if n.id == sel.id), len(new_notes) - 1) + 1
            new_notes.insert(insert_idx, new_note)
        else:
            li = max(0, min(self.roll.active_line_index, len(new_lines) - 1))
            voice = new_lines[li].voice
            start = max(0, int(round(self.project.ms_to_beat(self.roll.playhead_ms))))
            has_line_notes = any(n.line_index == li for n in new_notes)
            new_note = Note(
                id=self.project.next_note_id(),
                kind=":",
                start=start,
                duration=4,
                pitch=0,
                text=" la" if has_line_notes else "la",
                line_index=li,
                voice=voice,
                original_pitch=0,
            )
            new_notes.append(new_note)

        new_id = new_note.id
        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project,
                old_notes,
                old_lines,
                new_notes,
                new_lines,
                on_applied=lambda nid=new_id: self._refresh_all(select_note_id=nid, ensure_visible=True),
                description="Insert note",
            )
        )
        self.transport.hide_job(f"Inserted note at beat {new_note.start} ({pitch_to_name(new_note.pitch)})")

    def _delete_selected_notes(self) -> None:
        sel_ids = self.roll.ordered_selected_note_ids()
        if not sel_ids:
            return
        sel_set = set(sel_ids)
        ordered = sorted(self.project.notes, key=lambda n: (n.line_index, n.start, n.id))
        first_idx = next((i for i, n in enumerate(ordered) if n.id in sel_set), 0)
        remaining_ordered = [n for n in ordered if n.id not in sel_set]
        if remaining_ordered:
            fallback_id: Optional[int] = remaining_ordered[min(first_idx, len(remaining_ordered) - 1)].id
        else:
            fallback_id = None

        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        old_extra = (
            self.project.has_end_marker,
            list(self.project.trailing_lines_after_end),
            list(self.project.voices),
        )

        new_notes = [n for n in copy.deepcopy(self.project.notes) if n.id not in sel_set]
        used_lines = {n.line_index for n in new_notes}
        surviving = [copy.deepcopy(ln) for ln in self.project.lines if ln.index in used_lines]
        if not surviving:
            surviving = [SongLine(index=0, break_beat=None, voice=1)]
        index_map = {ln.index: new_idx for new_idx, ln in enumerate(surviving)}
        prev_voice: Optional[int] = None
        for new_idx, ln in enumerate(surviving):
            ln.index = new_idx
            if new_idx == 0 or ln.voice != prev_voice:
                ln.break_beat = None
                ln.break_beat2 = None
            prev_voice = ln.voice
        for n in new_notes:
            n.line_index = index_map[n.line_index]

        new_voices = sorted({n.voice for n in new_notes}) or [1]
        new_extra = (
            self.project.has_end_marker,
            list(self.project.trailing_lines_after_end),
            new_voices,
        )

        def _after_delete(fid=fallback_id) -> None:
            if fid is not None and self.project.note_by_id(fid) is not None:
                self._refresh_all(select_note_id=fid, ensure_visible=True)
            else:
                first_id = self.project.notes[0].id if self.project.notes else None
                self.roll.select_notes([first_id] if first_id is not None else [])
                self._refresh_all(select_note_id=first_id)

        label = "Delete note" if len(sel_ids) == 1 else f"Delete {len(sel_ids)} notes"
        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project,
                old_notes,
                old_lines,
                new_notes,
                surviving,
                on_applied=_after_delete,
                description=label,
                old_extra=old_extra,
                new_extra=new_extra,
            )
        )
        self.transport.hide_job(f"{label} (Ctrl+Z to undo)")

    def _split_selected_note(self) -> None:
        if self.roll.selected_note_id is None:
            return
        self._split_note_at(self.roll.selected_note_id, None)

    def _split_note_at(self, note_id: int, split_beat: Optional[int] = None) -> None:
        note = self.project.note_by_id(note_id)
        if note is None or note.duration < 2:
            self.transport.hide_job("Note is too short to split (min. 2 beats)")
            return
        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)

        new_notes = copy.deepcopy(self.project.notes)
        target = next(n for n in new_notes if n.id == note.id)
        if split_beat is not None:
            left_dur = max(1, min(target.duration - 1, int(split_beat) - target.start))
        else:
            left_dur = target.duration // 2
        right_dur = target.duration - left_dur
        right_note = Note(
            id=self.project.next_note_id(),
            kind=target.kind,
            start=target.start + left_dur,
            duration=right_dur,
            pitch=target.pitch,
            text="~",
            line_index=target.line_index,
            voice=target.voice,
            original_pitch=target.original_pitch,
            rmvpe_pitch=target.rmvpe_pitch,
        )
        target.duration = left_dur
        if self.project.analysis.rmvpe_pitch:
            meds = compute_note_rmvpe_medians(
                [target, right_note],
                self.project,
                self.project.analysis.rmvpe_pitch,
                hop_ms=self.project.analysis.hop_ms,
            )
            if meds.get(target.id) is not None:
                target.rmvpe_pitch = meds[target.id]
            if meds.get(right_note.id) is not None:
                right_note.rmvpe_pitch = meds[right_note.id]
        idx = new_notes.index(target)
        new_notes.insert(idx + 1, right_note)

        right_id = right_note.id

        def _after_split() -> None:
            sel = right_id if self.project.note_by_id(right_id) is not None else note.id
            self._refresh_all(select_note_id=sel)

        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project, old_notes, old_lines, new_notes, old_lines,
                on_applied=_after_split,
                description="Split note",
            )
        )
        self.transport.hide_job(
            f"Split note '{note.text.strip()}' at beat {target.end} ({left_dur} + {right_dur} beats, + '~')"
        )

    def _merge_selected_note(self) -> None:
        if self.roll.selected_note_id is None:
            return
        line_notes = self.project.notes_in_line(self.roll.active_line_index)
        idx = next((i for i, n in enumerate(line_notes) if n.id == self.roll.selected_note_id), -1)
        if idx < 0 or idx + 1 >= len(line_notes):
            self.transport.hide_job("No following note in this line to merge")
            return
        first, second = line_notes[idx], line_notes[idx + 1]
        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)

        new_notes = copy.deepcopy(self.project.notes)
        t_first = next(n for n in new_notes if n.id == first.id)
        t_second = next(n for n in new_notes if n.id == second.id)
        t_first.duration = max(1, t_second.end - t_first.start)
        if t_second.text.strip() != "~":
            t_first.text = (t_first.text.rstrip("-") + t_second.text)
        new_notes.remove(t_second)

        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project, old_notes, old_lines, new_notes, old_lines,
                on_applied=lambda: self._refresh_all(select_note_id=first.id),
                description="Merge notes",
            )
        )
        self.transport.hide_job("Notes merged")

    def _run_autofix(self) -> None:
        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        old_extra = (
            self.project.has_end_marker,
            list(self.project.trailing_lines_after_end),
            list(self.project.voices),
        )
        candidate = copy.deepcopy(self.project)
        count = apply_hygiene_fixes(candidate)
        if count == 0:
            self.transport.hide_job("No fixable DRC issues found")
            return
        new_extra = (
            candidate.has_end_marker,
            list(candidate.trailing_lines_after_end),
            list(candidate.voices),
        )
        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project, old_notes, old_lines, candidate.notes, candidate.lines,
                on_applied=lambda: self._refresh_all(select_note_id=self.roll.selected_note_id),
                description="DRC Auto-Fix",
                old_extra=old_extra,
                new_extra=new_extra,
            )
        )
        self.transport.hide_job(f"DRC Auto-Fix: {count} fix(es) applied (Ctrl+Z to undo)")

    def _change_linebreak(self, line_index: int, new_beat: int) -> None:
        if not (1 <= line_index < len(self.project.lines)):
            return
        if self.project.lines[line_index].break_beat == new_beat:
            return
        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        new_lines = copy.deepcopy(self.project.lines)
        new_lines[line_index].break_beat = new_beat
        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project, old_notes, old_lines, old_notes, new_lines,
                on_applied=lambda: self._refresh_all(select_note_id=self.roll.selected_note_id),
                description="Move line break",
            )
        )

    def _commit_linebreak_move(self, line_index: int, old_beat: int, new_beat: int) -> None:
        if not (0 <= line_index < len(self.project.lines)) or old_beat == new_beat:
            return
        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        old_lines[line_index].break_beat = old_beat
        new_lines = copy.deepcopy(old_lines)
        new_lines[line_index].break_beat = new_beat
        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project,
                old_notes,
                old_lines,
                old_notes,
                new_lines,
                on_applied=lambda: self._refresh_all(select_note_id=self.roll.selected_note_id),
                description=f"Move line {line_index + 1} break",
            )
        )
        self.transport.hide_job(f"Moved line {line_index + 1} break (-) to beat {new_beat}")

    def _set_anchor_at_playhead(self) -> None:
        li = self.roll.active_line_index
        if not (0 <= li < len(self.project.lines)):
            return
        self.project.lines[li].anchor_ms = self.roll.playhead_ms
        self._refresh_all(select_note_id=self.roll.selected_note_id)
        self.transport.hide_job(
            f"Anchor @{format_clock(self.roll.playhead_ms)} set for line {li + 1} – ready to retime"
        )

    def _clear_line_anchor(self, line_index: int) -> None:
        if 0 <= line_index < len(self.project.lines):
            self.project.lines[line_index].anchor_ms = None
            self._refresh_all(select_note_id=self.roll.selected_note_id)

    def _on_undo_clean_changed(self, clean: bool) -> None:
        if clean and not self._unsaved_new_project and self.project.modified:
            self.project.modified = False
            self.setWindowTitle(f"{self.project.title_display} – ultrastar_pitch {__version__}")
            self.song_title_lbl.setText(self.project.title_display)

    @staticmethod
    def _format_timing_value(value: float, max_decimals: int = 6) -> str:
        s = f"{value:.{max_decimals}f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    def _push_header_command(self, old_state, new_state, description: str) -> None:
        if old_state == new_state:
            return
        self.undo_stack.push(
            HeaderChangeCommand(
                self.project,
                old_state,
                new_state,
                on_applied=lambda: self._refresh_all(select_note_id=self.roll.selected_note_id),
                description=description,
            )
        )

    def _on_header_changed(self, key: str, value: str) -> None:
        clean = value.strip()
        cur_val = self.project.headers.get(key, "").strip()
        if clean == cur_val:
            return

        old_state = capture_header_state(self.project)
        new_headers = dict(old_state[0])
        new_order = list(old_state[1])
        new_bpm = old_state[2]
        new_gap = old_state[3]
        new_version = old_state[4]

        if key == "#VERSION":
            parsed_ver = parse_version_tuple(clean) if clean else None
            if clean and parsed_ver is None:
                QMessageBox.warning(
                    self,
                    "Invalid #VERSION Format",
                    f"'{clean}' is not a valid UltraStar version (expected MAJOR.MINOR.PATCH, e.g. 1.1.0 or 2.0.0, or empty for legacy).",
                )
                self._refresh_all(select_note_id=self.roll.selected_note_id)
                return
            old_major = self.project.version_major
            new_major = parsed_ver[0] if parsed_ver is not None else 1
            new_version = parsed_ver
            if (old_major < 2) != (new_major < 2):
                # Keep note millisecond timing intact when switching between v1 (4x BPM) and v2 (1x BPM)
                new_bpm = new_bpm * 4.0 if new_major >= 2 else new_bpm / 4.0
                new_headers["#BPM"] = self._format_timing_value(new_bpm, 6)
                if "#BPM" not in new_order:
                    new_order.append("#BPM")

        if clean:
            if key not in new_headers and key not in new_order:
                new_order.append(key)
            new_headers[key] = clean
        else:
            new_headers.pop(key, None)

        self._push_header_command(
            old_state,
            (new_headers, new_order, new_bpm, new_gap, new_version),
            f"Edit {key}",
        )

    def _browse_header_media(self, key: str) -> None:
        """Pick an image/video file for #COVER, #BACKGROUND, or #VIDEO and store a relative UltraStar path."""
        song_dir = project_song_dir(self.project)
        if not song_dir:
            QMessageBox.information(
                self,
                "Save Song First",
                f"Please save the UltraStar song file first (Ctrl+S) so {key} can be stored relative to the song folder.",
            )
            return
        if key == "#VIDEO":
            title = "Select Song Video (#VIDEO)"
            flt = "Video files (*.mp4 *.webm *.mkv *.avi *.mov *.m4v);;All files (*)"
        elif key == "#BACKGROUND":
            title = "Select Background Image (#BACKGROUND)"
            flt = "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*)"
        else:
            title = "Select Cover Image (#COVER)"
            flt = "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)"
        chosen, _ = QFileDialog.getOpenFileName(self, title, song_dir, flt)
        if chosen:
            self._assign_header_media_file(key, chosen)

    def _assign_header_media_file(self, key: str, chosen_path: str, *, allow_overwrite_prompt: bool = True) -> bool:
        """Link or copy `chosen_path` into the song folder and update `key` (#COVER/#BACKGROUND/#VIDEO)."""
        song_dir = project_song_dir(self.project)
        if not song_dir or not os.path.isfile(chosen_path):
            return False
        real_dir = os.path.realpath(song_dir)
        real_src = os.path.realpath(chosen_path)

        copied = False
        try:
            in_song_dir = os.path.commonpath([real_dir, real_src]) == real_dir
        except ValueError:
            in_song_dir = False

        if in_song_dir:
            rel_name = os.path.relpath(real_src, real_dir).replace("\\", "/")
        else:
            ext = os.path.splitext(chosen_path)[1].lower()
            if key == "#COVER":
                default_name = f"cover{ext}" if ext else "cover.jpg"
            elif key == "#BACKGROUND":
                default_name = f"background{ext}" if ext else "background.png"
            else:
                default_name = os.path.basename(chosen_path)
            dest = os.path.join(song_dir, default_name)
            if os.path.exists(dest) and os.path.realpath(dest) != real_src:
                alt_name = os.path.basename(chosen_path)
                if allow_overwrite_prompt:
                    ans = QMessageBox.question(
                        self,
                        "Overwrite Existing File?",
                        f"'{default_name}' already exists in the song folder.\n\n"
                        f"Replace it with '{alt_name}'?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No,
                    )
                    if ans != QMessageBox.StandardButton.Yes:
                        return False
            try:
                shutil.copy2(chosen_path, dest)
            except OSError as err:
                QMessageBox.warning(self, "Could Not Copy File", f"Could not copy '{chosen_path}':\n{err}")
                return False
            rel_name = default_name
            copied = True

        self._on_header_changed(key, rel_name)
        if copied:
            self._refresh_all(select_note_id=self.roll.selected_note_id)
        verb = "Copied to song folder and set" if copied else "Set"
        self.transport.hide_job(f"{verb} {key} to '{rel_name}'")
        return True

    def _refresh_voice_switcher(self) -> None:
        if not self.project.is_duet:
            self._voice_host.setVisible(False)
            return
        expected_keys: List[Optional[int]] = [None] + list(self.project.voices)
        if list(self._voice_buttons.keys()) != expected_keys:
            for btn in self._voice_group.buttons():
                self._voice_group.removeButton(btn)
            while self._voice_layout.count():
                item = self._voice_layout.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()
            self._voice_buttons.clear()
            lbl = QLabel("Voice:")
            lbl.setProperty("role", "muted")
            self._voice_layout.addWidget(lbl)
            for vkey in expected_keys:
                text = "All" if vkey is None else f"P{vkey}"
                btn = QPushButton(text)
                btn.setCheckable(True)
                btn.setProperty("role", "pill")
                btn.setToolTip(
                    "Show and edit all duet voices"
                    if vkey is None
                    else f"Focus {self.project.voice_label(vkey)} (dim other voice)"
                )
                btn.clicked.connect(lambda checked=False, v=vkey: self._set_active_voice(v))
                self._voice_group.addButton(btn)
                self._voice_layout.addWidget(btn)
                self._voice_buttons[vkey] = btn
        for vkey, btn in self._voice_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(self.project.active_voice == vkey)
            btn.blockSignals(False)
        self._voice_host.setVisible(True)

    def _set_active_voice(self, voice: Optional[int]) -> None:
        if self.project.active_voice == voice:
            return
        self.project.active_voice = voice
        target_id = self.roll.selected_note_id
        if voice is not None:
            cur = self.project.note_by_id(target_id) if target_id is not None else None
            if cur is None or cur.voice != voice:
                first = next((n for n in self.project.notes if n.voice == voice), None)
                target_id = first.id if first is not None else None
        self._refresh_all(select_note_id=target_id, ensure_visible=True)
        label = "All voices" if voice is None else self.project.voice_label(voice)
        self.transport.hide_job(f"Duet focus: {label}")

    def _on_bpm_changed(self, bpm: float) -> None:
        if math.isclose(bpm, self.project.bpm, rel_tol=0.0, abs_tol=1e-9):
            return
        old_state = capture_header_state(self.project)
        new_headers = dict(old_state[0])
        new_order = list(old_state[1])
        if "#BPM" not in new_order:
            new_order.append("#BPM")
        new_headers["#BPM"] = self._format_timing_value(bpm, 6)
        self._push_header_command(
            old_state,
            (new_headers, new_order, float(bpm), old_state[3], old_state[4]),
            "Edit #BPM",
        )

    def _on_gap_changed(self, gap: float) -> None:
        if math.isclose(gap, self.project.gap_ms, rel_tol=0.0, abs_tol=1e-9):
            return
        old_state = capture_header_state(self.project)
        new_headers = dict(old_state[0])
        new_order = list(old_state[1])
        if "#GAP" not in new_order:
            new_order.append("#GAP")
        new_headers["#GAP"] = self._format_timing_value(gap, 3)
        self._push_header_command(
            old_state,
            (new_headers, new_order, old_state[2], float(gap), old_state[4]),
            "Edit #GAP",
        )

    def _on_bpm_gap_changed(self, bpm: float, gap: float) -> None:
        old_state = capture_header_state(self.project)
        new_headers = dict(old_state[0])
        new_order = list(old_state[1])
        changed = False
        new_bpm = old_state[2]
        new_gap = old_state[3]
        if not math.isclose(bpm, self.project.bpm, rel_tol=0.0, abs_tol=1e-9):
            new_bpm = float(bpm)
            new_headers["#BPM"] = self._format_timing_value(bpm, 6)
            if "#BPM" not in new_order:
                new_order.append("#BPM")
            changed = True
        if not math.isclose(gap, self.project.gap_ms, rel_tol=0.0, abs_tol=1e-9):
            new_gap = float(gap)
            new_headers["#GAP"] = self._format_timing_value(gap, 3)
            if "#GAP" not in new_order:
                new_order.append("#GAP")
            changed = True
        if changed:
            self._push_header_command(
                old_state,
                (new_headers, new_order, new_bpm, new_gap, old_state[4]),
                "Edit #BPM / #GAP",
            )

    # ----------------------------------------------------------------------- #
    # USDX Preview Mode (Stage 1)
    # ----------------------------------------------------------------------- #

    @property
    def is_usdx_preview_active(self) -> bool:
        return self._main_stack.currentWidget() is self.usdx_preview

    def _open_ai_tab(self) -> None:
        if self.is_usdx_preview_active:
            self.set_usdx_preview_mode(False)
        self.inspector.show_ai_tab()

    def set_usdx_preview_mode(self, enabled: bool) -> None:
        if enabled:
            if self.project.is_empty or not self.project.notes:
                self._sync_usdx_toggle_state(False)
                self.transport.hide_job("Load a song with notes to use USDX Preview")
                return
            self.usdx_preview.refresh_mic_devices()
            self.usdx_preview.set_project(self.project)
            self.usdx_preview.set_playhead_ms(self.roll.playhead_ms)
            self.usdx_preview.set_playing(self._playing)
            self._main_stack.setCurrentWidget(self.usdx_preview)
            self.usdx_preview.canvas.setFocus()
            self._sync_usdx_toggle_state(True)
            self.transport.hide_job(
                "USDX Preview Mode (Space: Play/Pause, ←/→: Line, R: Restart Line, M: Flag, Esc: Editor)"
            )
            return

        if not self.is_usdx_preview_active:
            self._sync_usdx_toggle_state(False)
            return

        self.usdx_preview.stop_mic()
        flagged = sorted(self.usdx_preview.flagged_lines)
        self._main_stack.setCurrentWidget(self._editor_pane)
        self.roll.setFocus()
        self._sync_usdx_toggle_state(False)
        cur_beat = self.project.ms_to_beat(self.roll.playhead_ms)
        self._sync_line_for_beat(cur_beat, update_strip=True)
        self.roll.set_playhead_ms(self.roll.playhead_ms, auto_follow=True)
        if flagged:
            labels = ", ".join(f"L{li + 1}" for li in flagged)
            self.transport.hide_job(f"Returned to Editor  •  Flagged in USDX Preview: {labels}")
        else:
            self.transport.hide_job("Returned to Piano-Roll Editor")

    def _sync_usdx_toggle_state(self, active: bool) -> None:
        for ctrl in (self.btn_usdx_preview, self.act_usdx_preview):
            ctrl.blockSignals(True)
            ctrl.setChecked(active)
            ctrl.blockSignals(False)

    def _on_usdx_seek(self, target_ms: float) -> None:
        ms = max(0.0, min(self.project.total_ms, target_ms))
        self.roll.set_playhead_ms(ms, auto_follow=False)
        self.audio.seek(ms)
        if self._playing and self._play_stop_ms is not None and ms >= self._play_stop_ms:
            self._play_stop_ms = None
        self._sync_line_for_beat(self.project.ms_to_beat(ms), update_strip=False)
        self._update_clock(ms)

    # ----------------------------------------------------------------------- #
    # Navigation, View Modes & Overlays
    # ----------------------------------------------------------------------- #

    def _audio_availability(self) -> Tuple[bool, bool]:
        """Return (has_mix, has_vocals) based on real audio files/buffers (True for built-in Demo)."""
        is_demo = (
            self.project.file_path is None
            and self.project.analysis.audio_mix_path is None
            and self.project.analysis.audio_vocals_path is None
            and bool(self.project.analysis.waveform_vocals)
        )
        has_mix = (
            is_demo
            or (self._mix_16k is not None)
            or self.audio.mixer.has_track("mix")
            or bool(
                self.project.analysis.audio_mix_path
                and os.path.isfile(self.project.analysis.audio_mix_path)
            )
        )
        has_vocals = (
            is_demo
            or (self._vocals_16k is not None)
            or self.audio.mixer.has_track("vocals")
            or bool(
                self.project.analysis.audio_vocals_path
                and os.path.isfile(self.project.analysis.audio_vocals_path)
            )
        )
        return has_mix, has_vocals

    def _background_availability(self) -> dict[str, bool]:
        has_mix, has_vocals = self._audio_availability()
        return {
            "none": True,
            "waveform": has_mix or has_vocals,
            "spectrum_mix": has_mix,
            "spectrum_vocals": has_vocals,
        }

    def _sync_audio_availability(self) -> None:
        """Enable/disable Waveform, Spectrum, Vocal Spectrum, and Audio Mix/Vocals controls from real tracks."""
        has_mix, has_vocals = self._audio_availability()
        bg_avail = {
            "waveform": has_mix or has_vocals,
            "spectrum_mix": has_mix,
            "spectrum_vocals": has_vocals,
        }
        bg_tips = {
            "waveform": (
                "Waveform background (W to cycle)",
                "Waveform background not available – no audio file loaded",
            ),
            "spectrum_mix": (
                "Log-frequency spectrogram of mix (MIDI C2–C7, Magma, key W)",
                "Mix spectrum not available – no audio file (#MP3 / #AUDIO) found",
            ),
            "spectrum_vocals": (
                "Log-frequency spectrogram of vocals (MIDI C2–C7, Magma, key W)",
                "Vocal spectrum not available – no #VOCALS / vocals.wav found (enable vocal separation or run 'Create from Audio File…')",
            ),
        }

        curr_bg = self.roll.background_mode
        if curr_bg != "none" and not bg_avail.get(curr_bg, False):
            fallback = "spectrum_mix" if (curr_bg == "spectrum_vocals" and has_mix) else "none"
            self.roll.set_background_mode(fallback)
            curr_bg = fallback

        for mode, is_avail in bg_avail.items():
            tip = bg_tips[mode][0] if is_avail else bg_tips[mode][1]
            btn = self._bg_buttons[mode]
            btn.blockSignals(True)
            btn.setEnabled(is_avail)
            btn.setChecked(curr_bg == mode)
            btn.setToolTip(tip)
            btn.blockSignals(False)
            act = self._bg_actions[mode]
            act.blockSignals(True)
            act.setEnabled(is_avail)
            act.setChecked(curr_bg == mode)
            act.blockSignals(False)
        self._bg_actions["none"].blockSignals(True)
        self._bg_actions["none"].setChecked(curr_bg == "none")
        self._bg_actions["none"].blockSignals(False)

        self.transport.set_audio_availability(has_mix, has_vocals)
        cur_src = self.transport._audio_source
        if cur_src == "vocals" and not has_vocals:
            target = "mix" if has_mix else "mute"
            self.transport.set_audio_source(target)
            self.audio.set_audio_source(target)
            if target != "mute":
                self.roll.waveform_source = target
        elif cur_src == "mix" and not has_mix:
            target = "vocals" if has_vocals else "mute"
            self.transport.set_audio_source(target)
            self.audio.set_audio_source(target)
            if target != "mute":
                self.roll.waveform_source = target

    def _on_bg_button_clicked(self, mode: str, checked: bool) -> None:
        self._set_background_mode(mode if checked else "none")

    def _set_background_mode(self, mode: str) -> None:
        if mode != "none" and not self._background_availability().get(mode, False):
            self._sync_audio_availability()
            if mode == "spectrum_vocals":
                self.transport.hide_job(
                    "Vocal Spectrum not available – no #VOCALS / vocals.wav found"
                )
            else:
                self.transport.hide_job("Audio background not available – no local audio file found")
            return
        if mode in ("spectrum_mix", "spectrum_vocals"):
            self.transport.hide_job("Computing log-frequency spectrogram (16 kHz, MIDI C2–C7)…")
            QApplication.processEvents()
        is_real = self.roll.set_background_mode(mode)
        for m, btn in self._bg_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(m == mode)
            btn.blockSignals(False)
        for m, act in self._bg_actions.items():
            act.blockSignals(True)
            act.setChecked(m == mode)
            act.blockSignals(False)

        win_str = "64 ms / 4096 FFT" if self.roll.spectrum_short_window else "128 ms / 2048 FFT"
        origin = "Real Audio" if is_real else "Synthetic Preview"
        if mode == "waveform":
            self.transport.hide_job(f"Background: Waveform ({self.roll.waveform_source.capitalize()})")
        elif mode == "spectrum_mix":
            self.transport.hide_job(f"Background: Spectrum (Mix • {win_str} • {origin})")
        elif mode == "spectrum_vocals":
            self.transport.hide_job(f"Background: Vocal Spectrum ({win_str} • {origin})")
        else:
            self.transport.hide_job("Background: Off")

    def _cycle_background_mode(self) -> None:
        avail = self._background_availability()
        order = [m for m in ("none", "waveform", "spectrum_mix", "spectrum_vocals") if avail.get(m, False)]
        if len(order) <= 1:
            self.transport.hide_job("No audio file loaded for Waveform / Spectrum background")
            return
        curr = self.roll.background_mode
        nxt = order[(order.index(curr) + 1) % len(order)] if curr in order else order[1]
        self._set_background_mode(nxt)

    def _set_spectrum_short_window(self, enabled: bool) -> None:
        self.roll.set_spectrum_short_window(enabled)
        self._sync_spectrum_menu_state()
        self.transport.hide_job(
            "Spectrum window: 64 ms short (n_fft=1024 → 4096)"
            if enabled
            else "Spectrum window: 128 ms standard (n_fft=2048)"
        )

    def _set_show_harmonics(self, enabled: bool) -> None:
        self.roll.set_show_harmonics(enabled)
        self._sync_spectrum_menu_state()
        self.transport.hide_job(
            "Overtone view (note multiples 2–5×): On" if enabled else "Overtone view: Off"
        )

    def _set_vertical_mode(self, mode: str) -> None:
        self.roll.set_vertical_mode(mode)
        self._sync_spectrum_menu_state()
        self.transport.hide_job(
            "Vertical axis: Song + Overtones (static)"
            if mode == "harmonics"
            else "Vertical axis: Song range (static)"
        )

    def _sync_spectrum_menu_state(self) -> None:
        self.act_spec_short.blockSignals(True)
        self.act_spec_short.setChecked(self.roll.spectrum_short_window)
        self.act_spec_short.blockSignals(False)
        self.act_harmonics.blockSignals(True)
        self.act_harmonics.setChecked(self.roll.show_harmonics)
        self.act_harmonics.blockSignals(False)
        for ymode, act in self._y_actions.items():
            act.blockSignals(True)
            act.setChecked(self.roll.vertical_mode == ymode)
            act.blockSignals(False)

    def _overlay_availability(self) -> dict[str, bool]:
        return {
            "show_rmvpe": bool(self.project.analysis.rmvpe_pitch),
            "show_pitch_candidates": any(n.has_pitch_candidates for n in self.project.notes),
            "show_onsets": bool(self.project.analysis.onsets),
            "show_original_ghosts": any(
                n.pitch_changed or self.project.note_timing_changed(n) for n in self.project.notes
            ),
        }

    def _sync_overlays(self, *, auto_enable: Sequence[str] = ()) -> None:
        """Enable/disable overlay pills based on actual project data; clear overlays without data."""
        avail = self._overlay_availability()
        tips = {
            "show_rmvpe": (
                "Show continuous RMVPE pitch contour behind notes",
                "RMVPE pitch curve not available yet – run 'Detect Pitches' or 'Create from Audio File…'",
            ),
            "show_pitch_candidates": (
                "Show clickable Top-3 pitch candidates on the Piano-Roll (key C, select with 1/2/3)",
                "Top-3 pitch candidates not available yet – run 'Detect Pitches'",
            ),
            "show_onsets": (
                "Show CueNet note onset markers",
                "CueNet onsets not available yet – run 'Create from Audio File…' or cached retiming",
            ),
            "show_original_ghosts": (
                "Show dashed ghosts for notes whose pitch or timing changed compared to original",
                "No pitch or timing changes compared to original yet",
            ),
        }
        auto_set = set(auto_enable)
        for attr, is_avail in avail.items():
            if not is_avail:
                checked = False
            elif attr in auto_set:
                checked = True
            else:
                checked = bool(getattr(self.roll, attr))
            setattr(self.roll, attr, checked)
            tip = tips[attr][0] if is_avail else tips[attr][1]
            if attr in self._overlay_buttons:
                btn = self._overlay_buttons[attr]
                btn.blockSignals(True)
                btn.setEnabled(is_avail)
                btn.setChecked(checked)
                btn.setToolTip(tip)
                btn.blockSignals(False)
            if attr in self._overlay_actions:
                act = self._overlay_actions[attr]
                act.blockSignals(True)
                act.setEnabled(is_avail)
                act.setChecked(checked)
                act.blockSignals(False)

    def _toggle_overlay(self, attr: str, enabled: bool) -> None:
        avail = self._overlay_availability()
        if enabled and not avail.get(attr, False):
            # Refuse enabling an overlay that has no underlying analysis data yet
            self._sync_overlays()
            hints = {
                "show_rmvpe": "RMVPE curve not available yet – run 'Detect Pitches' or 'Create from Audio File…'",
                "show_pitch_candidates": "Top-3 candidates not available yet – run 'Detect Pitches'",
                "show_onsets": "CueNet onsets not available yet – run 'Create from Audio File…' or cached retiming",
                "show_original_ghosts": "Original Diff not available yet – no pitches have changed",
            }
            self.transport.hide_job(hints.get(attr, "Overlay data not available yet"))
            return
        setattr(self.roll, attr, enabled)
        if attr in self._overlay_buttons:
            btn = self._overlay_buttons[attr]
            btn.blockSignals(True)
            btn.setChecked(enabled)
            btn.blockSignals(False)
        if attr in self._overlay_actions:
            act = self._overlay_actions[attr]
            act.blockSignals(True)
            act.setChecked(enabled)
            act.blockSignals(False)
        self.roll.update()
        if attr == "show_pitch_candidates":
            self.transport.hide_job(
                "Top-3 pitch candidates: On" if enabled else "Top-3 pitch candidates: Off"
            )

    def _begin_audio_load(
        self,
        *,
        fallback_vocals_16k: Optional[np.ndarray] = None,
        hydrate_cache: bool = True,
    ) -> None:
        """Start decoding the project's local Mix & Vocals audio files (and check analysis_cache) in background."""
        self.audio.sync_project(self.project)
        self._mix_16k = None
        self._vocals_16k = None
        mix_path = self.project.analysis.audio_mix_path
        voc_path = self.project.analysis.audio_vocals_path
        has_paths = bool(mix_path or voc_path or (fallback_vocals_16k is not None))
        if not has_paths:
            # Always bump load generation so in-flight decodes from a previous song are dropped (H5)
            self.audio.invalidate_loads()
            return
        def _safe_audio_cb(g, m44, v44, m16, v16) -> None:
            try:
                self._audio_decoded.emit(g, m44, v44, m16, v16)
            except RuntimeError:
                pass

        gen = self.audio.load_project_audio_async(
            self.project,
            _safe_audio_cb,
            fallback_vocals_16k=fallback_vocals_16k,
        )
        # Hydrate cached RMVPE & CueNet overlays asynchronously if this song was previously timed
        if hydrate_cache and mix_path and os.path.isfile(mix_path) and not self.project.analysis.rmvpe_pitch:
            def _cache_worker() -> None:
                cached = try_load_cached_analysis(mix_path)
                if cached is not None and gen == self.audio.current_load_gen:
                    try:
                        self._cache_hydrated.emit(gen, cached)
                    except RuntimeError:
                        pass

            threading.Thread(
                target=_cache_worker, name="ultrastar_cache_loader", daemon=True
            ).start()

    def _on_audio_decoded(self, gen: int, mix_44k, vocals_44k, mix_16k, vocals_16k) -> None:
        if gen != self.audio.current_load_gen:
            return
        self._mix_16k = mix_16k
        if vocals_16k is not None:
            self._vocals_16k = vocals_16k
        self.roll.set_decoded_audio_16k(self._mix_16k, self._vocals_16k)
        has_mix = mix_44k is not None
        has_voc = vocals_44k is not None or self.audio.mixer.has_track("vocals")
        self._sync_audio_availability()
        self._update_clock(self.roll.playhead_ms)
        if not self._is_pipeline_running():
            if has_mix and has_voc:
                self.transport.hide_job("Audio ready: Mix + Vocals")
            elif has_mix:
                self.transport.hide_job("Audio ready: Mix (no vocals track)")
            elif has_voc:
                self.transport.hide_job("Audio ready: Vocals")

    def _on_cache_hydrated(self, gen: int, analysis) -> None:
        if gen != self.audio.current_load_gen or analysis is None:
            return
        apply_analysis_to_project(self.project, analysis)
        if (
            analysis.vocals is not None
            and analysis.vocals.size > 0
            and self._vocals_16k is None
            and not self.audio.mixer.has_track("vocals")
        ):
            voc_f32 = (analysis.vocals.astype(np.float32) / 32768.0).copy()
            self._vocals_16k = voc_f32
            self.roll.set_decoded_audio_16k(self._mix_16k, voc_f32)
            self.audio.set_track_from_16k("vocals", voc_f32)
        self._refresh_all(select_note_id=self.roll.selected_note_id)
        self._sync_overlays(auto_enable=("show_rmvpe", "show_onsets"))
        self.roll.update()
        if not self._is_pipeline_running():
            self.transport.hide_job(
                f"Hydrated cached overlays ({len(self.project.analysis.onsets)} CueNet onsets + RMVPE)"
            )

    def _on_audio_source_changed(self, src: str) -> None:
        self.audio.set_audio_source(src)
        if src == "mute":
            self.transport.hide_job("Audio: Muted (MIDI / Metronome only)")
            return
        self.roll.waveform_source = src
        self.roll.update()
        if src == "vocals" and not self.audio.mixer.has_track("vocals") and self.audio.mixer.has_track("mix"):
            self.transport.hide_job("Audio: Vocals (no vocals file loaded – switch to Mix or run separation)")
        elif src == "mix" and not self.audio.mixer.has_track("mix") and self.audio.mixer.has_track("vocals"):
            self.transport.hide_job("Audio: Mix (no mix file loaded)")
        else:
            self.transport.hide_job(f"Audio & Waveform: {src.capitalize()}")

    def _set_midi_enabled(self, enabled: bool) -> None:
        self._midi_enabled = enabled
        self.audio.set_midi_enabled(enabled)
        self.transport.set_midi_enabled(enabled)
        self.act_midi.blockSignals(True)
        self.act_midi.setChecked(enabled)
        self.act_midi.blockSignals(False)
        if not enabled:
            self.roll.set_playing_midi_pitch(None)
        self.transport.hide_job("MIDI playback: On" if enabled else "MIDI playback: Off")

    def _set_metronome_enabled(self, enabled: bool) -> None:
        self._metronome_enabled = enabled
        self._last_play_beat = None
        self.audio.set_metronome_enabled(enabled)
        self.transport.set_metronome_enabled(enabled)
        self.act_metronome.blockSignals(True)
        self.act_metronome.setChecked(enabled)
        self.act_metronome.blockSignals(False)
        self.transport.hide_job("Metronome: On" if enabled else "Metronome: Off")

    def _on_speed_changed(self, rate: float) -> None:
        self._playback_speed = rate
        self.audio.set_speed(rate)
        self.usdx_preview.set_playback_speed(rate)
        self.transport.hide_job(f"Playback speed: {rate:g}×")

    def _jump_to_line(self, line_index: int) -> None:
        self.roll.fit_line(line_index)
        notes = self.project.notes_in_line(line_index)
        if notes:
            self.roll.select_note(notes[0].id)
            self.roll.set_playhead_ms(self.project.beat_to_ms(notes[0].start))
            self._update_clock(self.roll.playhead_ms)

    def _jump_to_issue(self, line_index: Optional[int], note_id: Optional[int]) -> None:
        if note_id is not None:
            self.roll.select_note(note_id, ensure_visible=True)
            note = self.project.note_by_id(note_id)
            if note is not None:
                self.roll.set_playhead_ms(self.project.beat_to_ms(note.start))
                self._update_clock(self.roll.playhead_ms)
        elif line_index is not None:
            self._jump_to_line(line_index)
        else:
            # Header issue -> switch to Song tab and focus the affected header if possible
            matching_key: Optional[str] = None
            sel_item = self.inspector.issue_list.currentItem()
            if sel_item is not None:
                idx = sel_item.data(Qt.ItemDataRole.UserRole)
                if idx is not None and 0 <= idx < len(self._issues):
                    msg = self._issues[idx].message
                    for hdr in ("#COVER", "#BACKGROUND", "#VIDEO", "#VERSION", "#YEAR", "#LANGUAGE", "#GENRE"):
                        if hdr in msg:
                            matching_key = hdr
                            break
            if matching_key is not None:
                self.inspector.focus_header_field(matching_key)
            else:
                self.inspector.show_song_tab()

    # ----------------------------------------------------------------------- #
    # Real-Time Audio Playback (Yass Space / Shift / Ctrl / B / P / N)
    # ----------------------------------------------------------------------- #

    def _resolve_playback_overrides(self, midi_mode: Optional[str]) -> Tuple[Optional[bool], Optional[str], str]:
        """
        Map Yass modifier playback mode to (midi_override, audio_override, label_suffix):
        - None   -> use persistent Audio & MIDI toggles as set in TransportBar
        - 'midi' -> Shift modifier: MIDI instrument only (temporarily mutes audio track)
        - 'both' -> Ctrl / Ctrl+Shift modifier: Audio + MIDI instrument together
        """
        if midi_mode == "midi":
            return True, "mute", " [MIDI]"
        if midi_mode == "both":
            audio_src = self.transport._audio_source
            if audio_src == "mute":
                audio_src = "vocals" if self.audio.mixer.has_track("vocals") else "mix"
            return True, audio_src, " [Audio + MIDI]"
        return None, None, ""

    def _start_playback(
        self,
        start_ms: float,
        stop_ms: Optional[float] = None,
        *,
        midi_override: Optional[bool] = None,
        audio_override: Optional[str] = None,
    ) -> None:
        effective_midi = self._midi_enabled if midi_override is None else midi_override
        effective_audio = self.transport._audio_source if audio_override is None else audio_override
        self._playback_midi_active = effective_midi

        self.audio.sync_project(self.project)
        self.audio.set_audio_source(effective_audio)
        self.audio.set_midi_enabled(effective_midi)
        self.audio.set_metronome_enabled(self._metronome_enabled)
        self.audio.set_speed(self._playback_speed)
        limit_ms = stop_ms if stop_ms is not None else self.project.total_ms
        self.audio.start(start_ms, limit_ms)

        self.roll.set_playhead_ms(start_ms, auto_follow=True)
        self._play_stop_ms = limit_ms
        self._playing = True
        self._last_play_beat = None
        self.transport.set_playing(True)
        self.usdx_preview.set_playing(True)
        self._update_clock(start_ms)
        self._play_timer.start()

    def _stop_playback(self) -> None:
        self._playing = False
        self._playback_midi_active = False
        self._play_stop_ms = None
        self._last_play_beat = None
        self._play_timer.stop()
        self.audio.stop()
        # Restore persistent TransportBar audio/MIDI toggle settings after temporary Shift/Ctrl playback
        self.audio.set_audio_source(self.transport._audio_source)
        self.audio.set_midi_enabled(self._midi_enabled)
        self.transport.set_playing(False)
        self.usdx_preview.set_playing(False)
        self.inspector.set_playhead_note(None)
        self.roll.set_playing_midi_pitch(None)

    def _toggle_play(self) -> None:
        if self._playing:
            self._stop_playback()
        else:
            self._start_playback(self.roll.playhead_ms)

    def _toggle_play_selection(self, midi_mode: Optional[str] = None) -> None:
        """Yass Space behavior: stop if playing, otherwise play ONLY the current selection."""
        if self._playing:
            self._stop_playback()
        else:
            self._play_selected_notes(midi_mode=midi_mode)

    def _rewind_active_line(self) -> None:
        if self.is_usdx_preview_active:
            self.usdx_preview.restart_current_line()
            return
        b0, _ = self.project.line_beat_range(self.roll.active_line_index)
        ms = self.project.beat_to_ms(b0)
        self.audio.seek(ms)
        self.roll.set_playhead_ms(ms, auto_follow=True)
        self._update_clock(ms)

    def _play_active_line(self, midi_mode: Optional[str] = None) -> None:
        b0, b1 = self.project.line_beat_range(self.roll.active_line_index)
        midi_ov, audio_ov, tag = self._resolve_playback_overrides(midi_mode)
        self._start_playback(
            self.project.beat_to_ms(b0),
            self.project.beat_to_ms(b1),
            midi_override=midi_ov,
            audio_override=audio_ov,
        )
        self.transport.hide_job(f"Playing line {self.roll.active_line_index + 1} (P){tag}")

    def _play_before(self, midi_mode: Optional[str] = None) -> None:
        sel_ids = self.roll.ordered_selected_note_ids()
        sel_notes = [n for n in self.project.notes if n.id in set(sel_ids)]
        ref_ms = self.project.beat_to_ms(min(n.start for n in sel_notes)) if sel_notes else self.roll.playhead_ms
        midi_ov, audio_ov, tag = self._resolve_playback_overrides(midi_mode)
        self._start_playback(
            max(0.0, ref_ms - 1500.0),
            ref_ms,
            midi_override=midi_ov,
            audio_override=audio_ov,
        )
        self.transport.hide_job(f"Playing 1.5 s before selection (B){tag}")

    def _play_after(self, midi_mode: Optional[str] = None) -> None:
        sel_ids = self.roll.ordered_selected_note_ids()
        sel_notes = [n for n in self.project.notes if n.id in set(sel_ids)]
        ref_ms = self.project.beat_to_ms(max(n.end for n in sel_notes)) if sel_notes else self.roll.playhead_ms
        midi_ov, audio_ov, tag = self._resolve_playback_overrides(midi_mode)
        self._start_playback(
            ref_ms,
            ref_ms + 1800.0,
            midi_override=midi_ov,
            audio_override=audio_ov,
        )
        self.transport.hide_job(f"Playing after selection (N){tag}")

    def _play_selected_notes(self, midi_mode: Optional[str] = None) -> None:
        sel_ids = self.roll.ordered_selected_note_ids()
        sel_notes = [n for n in self.project.notes if n.id in set(sel_ids)]
        midi_ov, audio_ov, tag = self._resolve_playback_overrides(midi_mode)
        if not sel_notes:
            self._start_playback(
                self.roll.playhead_ms,
                None,
                midi_override=midi_ov,
                audio_override=audio_ov,
            )
            self.transport.hide_job(f"Playing from {format_clock(self.roll.playhead_ms)}{tag}")
            return
        b0 = min(n.start for n in sel_notes)
        b1 = max(n.end for n in sel_notes)
        self._start_playback(
            self.project.beat_to_ms(b0),
            self.project.beat_to_ms(b1),
            midi_override=midi_ov,
            audio_override=audio_ov,
        )
        desc = self.inspector.lyrics_panel.editor.describe_selection(sel_ids)
        self.transport.hide_job(f"Playing selection: {desc}{tag}")

    def _on_play_tick(self) -> None:
        pos_ms = self.audio.position_ms
        limit = self._play_stop_ms if self._play_stop_ms is not None else self.project.total_ms
        if self.audio.is_finished or pos_ms >= limit:
            self.roll.set_playhead_ms(min(pos_ms, limit), auto_follow=True)
            self._stop_playback()
            self._update_clock(self.roll.playhead_ms)
            return
        self.roll.set_playhead_ms(pos_ms, auto_follow=True)
        self._update_clock(pos_ms)
        self.roll_container.minimap.update()

    # ----------------------------------------------------------------------- #
    # Real Async AI Pipeline Jobs (QThread + Progress + Cancel)
    # ----------------------------------------------------------------------- #

    def _is_pipeline_running(self) -> bool:
        return (self._worker is not None and self._worker.isRunning()) or has_active_workers()

    def _refresh_model_status(self) -> None:
        pipe = self.detection_pipeline
        self.inspector.refresh_model_status(
            rmvpe_model=getattr(pipe, "rmvpe_model", None) if pipe is not None else None,
            vocal_model=getattr(pipe, "vocal_model", None) if pipe is not None else None,
            use_rmvpe=bool(getattr(pipe, "use_rmvpe", True)) if pipe is not None else True,
        )
        self._update_detect_tooltip()
        self._sync_missing_models_notice()

    def _missing_models_for_pipeline(self) -> List[str]:
        pipe = self.detection_pipeline
        return missing_optional_models(
            rmvpe_model=getattr(pipe, "rmvpe_model", None) if pipe is not None else None,
            vocal_model=getattr(pipe, "vocal_model", None) if pipe is not None else None,
            use_rmvpe=bool(getattr(pipe, "use_rmvpe", True)) if pipe is not None else True,
        )

    def _sync_missing_models_notice(self) -> None:
        missing = self._missing_models_for_pipeline()
        hidden = bool(load_editor_prefs().get("hide_missing_models_notice"))
        show = bool(missing) and not hidden
        if show:
            n = len(missing)
            self.btn_missing_models.setText(
                f"⚠ {n} optional model{'s' if n != 1 else ''} missing"
            )
            self.btn_missing_models.setToolTip(missing_models_tooltip(missing))
        self._act_missing_models.setVisible(show)

    def _update_detect_tooltip(self) -> None:
        pp = "On" if self.inspector.chk_postproc.isChecked() else "Off"
        if not self.inspector.chk_rmvpe_timing.isEnabled():
            tm = "Off (no model)"
        else:
            tm = "On" if self.inspector.chk_rmvpe_timing.isChecked() else "Off"
        if not self.inspector.chk_sep_vocals.isEnabled():
            sep = "Off (no model)"
        else:
            sep = "On" if self.inspector.chk_sep_vocals.isChecked() else "Off"
        self.btn_ai_tab.setToolTip(
            "Open the unified AI tab (Pitch Detection, Create from Audio File, @Anchor Retime, Batch, Models & GPU)\n"
            f"Current pitch options: Post-proc: {pp} • RMVPE timing: {tm} • Separate vocals: {sep}"
        )

    def _set_pipeline_busy(self, busy: bool) -> None:
        self.act_detect_pitch.setEnabled(not busy)
        self.act_create_lyrics.setEnabled(not busy)
        self.inspector.set_pipeline_busy(busy)

    def _start_worker(self, work, initial_text: str, on_finished, job_title: str) -> None:
        if self._is_pipeline_running():
            self.transport.hide_job("Another analysis job is already running")
            return
        worker = PipelineWorker(work, initial_text=initial_text, parent=self)
        dlg = JobProgressDialog(job_title, initial_text, parent=self)
        dlg.cancel_requested.connect(self._cancel_job)

        def _cleanup() -> None:
            if self._worker is worker:
                self._worker = None
            if self._job_dialog is dlg:
                self._job_dialog = None
            dlg.finish_and_close()
            self._set_pipeline_busy(False)

        def _on_ok(result) -> None:
            _cleanup()
            on_finished(result)

        def _on_fail(msg: str) -> None:
            _cleanup()
            self.transport.hide_job(f"{job_title} failed")
            QMessageBox.warning(self, f"{job_title} Failed", msg)

        def _on_cancel() -> None:
            _cleanup()
            self.transport.hide_job(f"{job_title} canceled")

        worker.progress_changed.connect(self.transport.show_job)
        worker.progress_changed.connect(dlg.update_progress)
        worker.finished_ok.connect(_on_ok)
        worker.failed.connect(_on_fail)
        worker.cancelled.connect(_on_cancel)

        self._worker = worker
        self._job_dialog = dlg
        self._set_pipeline_busy(True)
        self.transport.show_job(initial_text, 0)
        dlg.show()
        if self.isVisible():
            center = self.frameGeometry().center()
            dlg.move(center.x() - dlg.width() // 2, center.y() - dlg.height() // 2)
        worker.start()

    def _cancel_job(self) -> None:
        if self._is_pipeline_running() and self._worker is not None:
            self._worker.cancel()
            self.transport.show_job("Stopping…", self.transport.job_bar.value())
            if self._job_dialog is not None:
                self._job_dialog.mark_stopping()

    def _lightweight_project_snapshot(self) -> SongProject:
        """Clone editable song data for worker threads without duplicating large waveform/RMVPE arrays."""
        p = self.project
        return SongProject(
            file_path=p.file_path,
            headers=dict(p.headers),
            header_order=list(p.header_order),
            bpm=p.bpm,
            gap_ms=p.gap_ms,
            version=p.version,
            encoding=p.encoding,
            notes=copy.deepcopy(p.notes),
            lines=copy.deepcopy(p.lines),
            voices=list(p.voices),
            active_voice=p.active_voice,
            has_end_marker=p.has_end_marker,
            trailing_lines_after_end=list(p.trailing_lines_after_end),
            analysis=AnalysisData(
                audio_mix_path=p.analysis.audio_mix_path,
                audio_vocals_path=p.analysis.audio_vocals_path,
            ),
            modified=p.modified,
        )

    def _run_pitch_detection(self) -> None:
        if self._is_pipeline_running():
            return
        if not self.project.notes:
            self.transport.hide_job("No notes in project to analyze")
            return
        has_audio = self._mix_16k is not None or bool(
            self.project.analysis.audio_mix_path and os.path.isfile(self.project.analysis.audio_mix_path)
        )
        if not has_audio:
            QMessageBox.information(
                self,
                "Audio File Required",
                "Pitch detection requires a local audio file (#MP3 / #AUDIO) next to the note file.\n\n"
                "Open a local UltraStar .txt song (File → Open…) or create one via File → Create from Audio File….",
            )
            return

        snapshot = self._lightweight_project_snapshot()
        postproc = self.inspector.chk_postproc.isChecked()
        correct_timing = self.inspector.chk_rmvpe_timing.isEnabled() and self.inspector.chk_rmvpe_timing.isChecked()
        separate_vocals = self.inspector.chk_sep_vocals.isEnabled() and self.inspector.chk_sep_vocals.isChecked()
        mix_16k = self._mix_16k
        vocals_16k = self._vocals_16k
        existing_pipe = self.detection_pipeline

        def work(progress):
            pipe = existing_pipe or create_default_detection_pipeline()
            outcome = run_pitch_detection_job(
                snapshot,
                detection_pipeline=pipe,
                postproc=postproc,
                correct_timing=correct_timing,
                separate_vocals=separate_vocals,
                mix_16k=mix_16k,
                vocals_16k=vocals_16k,
                progress=progress,
            )
            return pipe, outcome

        self._start_worker(
            work,
            "Detecting pitches…",
            self._apply_pitch_detection_outcome,
            "Pitch Detection",
        )

    def _apply_pitch_detection_outcome(self, payload: Tuple[object, PitchDetectionOutcome]) -> None:
        pipe, outcome = payload
        self.detection_pipeline = pipe

        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        old_analysis = (list(self.project.analysis.rmvpe_pitch), list(self.project.analysis.onsets))

        new_notes = copy.deepcopy(self.project.notes)
        changed = 0
        for n in new_notes:
            if n.id in outcome.note_updates:
                new_pitch, cands = outcome.note_updates[n.id]
                if n.original_pitch is None:
                    n.original_pitch = n.pitch
                if new_pitch != n.pitch:
                    changed += 1
                n.pitch = new_pitch
                n.pitch_candidates = cands
            if n.id in outcome.rmvpe_medians and outcome.rmvpe_medians[n.id] is not None:
                n.rmvpe_pitch = outcome.rmvpe_medians[n.id]

        new_rmvpe = (
            outcome.rmvpe_curve
            if outcome.rmvpe_curve is not None
            else list(self.project.analysis.rmvpe_pitch)
        )
        if new_rmvpe:
            self.project.analysis.duration_ms = max(
                self.project.analysis.duration_ms,
                len(new_rmvpe) * self.project.analysis.hop_ms,
            )
        new_analysis = (new_rmvpe, list(self.project.analysis.onsets))

        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project,
                old_notes,
                old_lines,
                new_notes,
                old_lines,
                on_applied=lambda: self._refresh_all(select_note_id=self.roll.selected_note_id),
                description="Detect pitches",
                old_analysis=old_analysis,
                new_analysis=new_analysis,
            )
        )
        self._sync_overlays(auto_enable=("show_rmvpe", "show_original_ghosts"))
        self.roll.update()

        # If separation produced a new vocals.wav on disk, reload audio so Vocals & Vocal Spectrum work immediately
        if (
            outcome.vocals_wav_path
            and outcome.vocals_wav_path != self.project.analysis.audio_vocals_path
            and os.path.isfile(outcome.vocals_wav_path)
        ):
            self.project.analysis.audio_vocals_path = outcome.vocals_wav_path
            self._begin_audio_load(hydrate_cache=False)

        meta = f"{outcome.models_used}, {outcome.sources_used}".strip(", ")
        n_unc = sum(1 for n in new_notes if n.is_pitch_uncertain)
        unc_suffix = (
            f" • {n_unc} uncertain pitch(es) (see 'Lines → Uncertain' filter)"
            if n_unc
            else " • all pitches confident"
        )
        warn_suffix = (
            f" • ⚠ {outcome.timing_warnings[0]}" if outcome.timing_warnings else ""
        )
        self.transport.hide_job(
            f"Pitch detection done ({meta}): {changed} note(s) changed{unc_suffix}{warn_suffix}"
        )

    def _run_cached_retime(self, line_index: int, anchor_ms: float) -> None:
        if self._is_pipeline_running():
            return
        if self.project.is_duet:
            QMessageBox.information(
                self,
                "Duet Not Supported",
                "Cached retiming is currently available for single-voice songs only (not duets).",
            )
            return
        audio_path = self.project.analysis.audio_mix_path
        if not audio_path or not os.path.isfile(audio_path):
            QMessageBox.information(
                self,
                "Audio File Required",
                "Cached retiming requires a local audio file (#MP3 / #AUDIO) on disk.",
            )
            return
        if self._timing_pipeline_factory is None:
            missing = TimingPipeline().missing_models()
            if missing:
                QMessageBox.warning(
                    self,
                    "Models Missing",
                    "Automatic retiming requires these optional models:\n"
                    f"  {', '.join(missing)}\n\n"
                    "Download them via: ultrastar-pitch --download-models",
                )
                return

        ans = QMessageBox.question(
            self,
            "Retime Entire Song with Anchor?",
            f"Retiming with anchor @{format_clock(anchor_ms)} on Line {line_index + 1} regenerates "
            "timing, notes, and line breaks for the entire song from the alignment pipeline.\n\n"
            "Manual pitch, Golden/Rap/Freestyle, or break edits on other lines will be replaced "
            "(you can revert the entire retime with Ctrl+Z).\n\n"
            "Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return

        snapshot = self._lightweight_project_snapshot()
        self.roll._spectrum_cache.clear_images()
        postproc = self.inspector.chk_postproc.isChecked()
        existing_pipe = self.detection_pipeline
        tp_factory = self._timing_pipeline_factory

        def work(progress):
            pipe = existing_pipe or create_default_detection_pipeline()
            tp = tp_factory(exact_lyrics=True, cache=True) if tp_factory is not None else None
            outcome = run_cached_retime_job(
                snapshot,
                line_index,
                anchor_ms,
                postproc=postproc,
                detection_pipeline=pipe,
                timing_pipeline=tp,
                progress=progress,
            )
            return pipe, outcome

        self._start_worker(
            work,
            f"Retiming with anchor @{format_clock(anchor_ms)}…",
            lambda payload: self._apply_retime_outcome(payload, line_index, anchor_ms),
            "Cached Retime",
        )

    def _apply_retime_outcome(
        self,
        payload: Tuple[object, TimingJobOutcome],
        line_index: int,
        anchor_ms: float,
    ) -> None:
        pipe, outcome = payload
        self.detection_pipeline = pipe
        new_proj = outcome.project

        old_notes = copy.deepcopy(self.project.notes)
        old_lines = copy.deepcopy(self.project.lines)
        old_header_state = capture_header_state(self.project)
        old_analysis = (list(self.project.analysis.rmvpe_pitch), list(self.project.analysis.onsets))

        new_headers = dict(old_header_state[0])
        new_order = list(old_header_state[1])
        new_headers["#BPM"] = new_proj.headers.get("#BPM", self._format_timing_value(new_proj.bpm, 6))
        if "#BPM" not in new_order:
            new_order.append("#BPM")
        if "#GAP" in new_proj.headers or new_proj.gap_ms != 0.0 or "#GAP" in new_headers:
            new_headers["#GAP"] = new_proj.headers.get("#GAP", self._format_timing_value(new_proj.gap_ms, 3))
            if "#GAP" not in new_order:
                new_order.append("#GAP")
        new_header_state = (new_headers, new_order, float(new_proj.bpm), float(new_proj.gap_ms), old_header_state[4])
        new_analysis = (list(new_proj.analysis.rmvpe_pitch), list(new_proj.analysis.onsets))

        def _after_apply() -> None:
            target_notes = self.project.notes_in_line(line_index)
            target_id = target_notes[0].id if target_notes else (self.project.notes[0].id if self.project.notes else None)
            self._refresh_all(select_note_id=target_id, ensure_visible=True)
            if 0 <= line_index < len(self.project.lines):
                self.roll.fit_line(line_index)

        self.undo_stack.push(
            SnapshotProjectCommand(
                self.project,
                old_notes,
                old_lines,
                new_proj.notes,
                new_proj.lines,
                on_applied=_after_apply,
                description=f"Retime with anchor @{format_clock(anchor_ms)}",
                old_header_state=old_header_state,
                new_header_state=new_header_state,
                old_analysis=old_analysis,
                new_analysis=new_analysis,
            )
        )

        # Carry over saved vocals.wav path into the live project and hydrate vocals track
        if (
            new_proj.analysis.audio_vocals_path
            and os.path.isfile(new_proj.analysis.audio_vocals_path)
            and self.project.analysis.audio_vocals_path != new_proj.analysis.audio_vocals_path
        ):
            self.project.analysis.audio_vocals_path = new_proj.analysis.audio_vocals_path
        if outcome.vocals_16k is not None and not self.audio.mixer.has_track("vocals"):
            self._vocals_16k = outcome.vocals_16k
            self.roll.set_decoded_audio_16k(self._mix_16k, outcome.vocals_16k)
            self.audio.set_track_from_16k("vocals", outcome.vocals_16k)
        self._sync_audio_availability()
        self._sync_overlays(auto_enable=("show_rmvpe", "show_onsets", "show_original_ghosts"))
        self.roll.update()

        risk_str = ""
        if 0 <= line_index < len(self.project.lines) and self.project.lines[line_index].risk is not None:
            risk_str = f" (Risk: {int(round(self.project.lines[line_index].risk * 100))}%)"
        self.transport.hide_job(
            f"Song retimed using Line {line_index + 1} anchor @{format_clock(anchor_ms)}{risk_str} • Ctrl+Z to undo"
        )

    def _apply_timing_outcome(self, payload: Tuple[object, TimingJobOutcome]) -> None:
        pipe, outcome = payload
        self.detection_pipeline = pipe
        proj = outcome.project

        self._stop_playback()
        self.undo_stack.clear()
        self._unsaved_new_project = True
        self.project = proj
        self.roll.set_project(proj)

        self._mix_16k = outcome.mix_16k
        self._vocals_16k = outcome.vocals_16k
        self.roll.set_decoded_audio_16k(outcome.mix_16k, outcome.vocals_16k)

        first_uncertain = next((ln.index for ln in proj.lines if ln.is_uncertain), None)
        if first_uncertain is not None:
            line_notes = proj.notes_in_line(first_uncertain)
            sel_id = line_notes[0].id if line_notes else (proj.notes[0].id if proj.notes else None)
        else:
            sel_id = proj.notes[0].id if proj.notes else None

        self._refresh_all(select_note_id=sel_id, ensure_visible=False)
        self._sync_overlays(auto_enable=("show_rmvpe", "show_onsets"))
        self.roll.fit_initial_view()
        self._begin_audio_load(fallback_vocals_16k=outcome.vocals_16k, hydrate_cache=False)

        n_unc = sum(1 for ln in proj.lines if ln.is_uncertain)
        unc_tag = f" • {n_unc} uncertain line(s)" if n_unc else ""
        self.transport.hide_job(
            f"Created from audio file: {len(proj.lines)} lines, {len(proj.notes)} notes{unc_tag} • Ctrl+S to save"
        )

        if outcome.report_lines and (
            outcome.timing_result.left_out
            or outcome.timing_result.added
            or outcome.timing_result.uncertain
        ):
            QMessageBox.information(
                self,
                "Automatic Timing Report",
                "\n".join(outcome.report_lines),
            )

    # ----------------------------------------------------------------------- #
    # File I/O & Dialogs
    # ----------------------------------------------------------------------- #

    def _resolve_pending_lyrics_edit(self) -> bool:
        """If the Lyrics tab has an open Edit session, prompt to Apply/Discard/Cancel before Save or Close (H4)."""
        lp = self.inspector.lyrics_panel
        if not lp.is_editing:
            return True
        if not lp.has_unsaved_edits():
            lp.cancel_edit_mode()
            return True

        can_apply = lp.can_apply_edit()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unapplied Lyrics Edits")
        if can_apply:
            box.setText("The Lyrics tab has unapplied text edits.")
            box.setInformativeText("Apply them to the song notes before continuing?")
            box.setStandardButtons(
                QMessageBox.StandardButton.Apply
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel
            )
            box.setDefaultButton(QMessageBox.StandardButton.Apply)
        else:
            box.setText("The Lyrics tab has unapplied edits with a changed line count.")
            box.setInformativeText("Discard the Lyrics tab edits to continue, or Cancel to fix the line count.")
            box.setStandardButtons(
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel
            )
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        reply = box.exec()
        if reply == QMessageBox.StandardButton.Apply:
            return lp.apply_edit_mode()
        if reply == QMessageBox.StandardButton.Discard:
            lp.cancel_edit_mode()
            return True
        return False

    def _confirm_unsaved_changes(self) -> bool:
        """Ask before discarding unsaved edits. Returns True if caller may proceed."""
        if not self._resolve_pending_lyrics_edit():
            return False
        if not self.project.modified:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved Changes")
        box.setText(f"'{self.project.title_display}' has unsaved changes.")
        box.setInformativeText("Do you want to save your changes before continuing?")
        box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        reply = box.exec()
        if reply == QMessageBox.StandardButton.Save:
            return self._save_file()
        return reply == QMessageBox.StandardButton.Discard

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    ext = os.path.splitext(url.toLocalFile())[1].lower()
                    if ext == ".txt" or ext in _AUDIO_DROP_EXTS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if not os.path.isfile(path):
                continue
            ext = os.path.splitext(path)[1].lower()
            if ext == ".txt":
                event.acceptProposedAction()
                self._load_file_path(path)
                return
            if ext in _AUDIO_DROP_EXTS:
                event.acceptProposedAction()
                self._open_lyrics_dialog(initial_audio=path)
                return

    def closeEvent(self, event) -> None:  # noqa: N802
        # Ask about unsaved changes BEFORE cancelling any active background job (M10)
        if not self._confirm_unsaved_changes():
            event.ignore()
            return
        if self._is_pipeline_running():
            if self._job_dialog is not None:
                self._job_dialog.mark_stopping()
            cancel_all_workers()
            wait_for_active_workers(timeout_ms=15000)
        if self._job_dialog is not None:
            self._job_dialog.finish_and_close()
            self._job_dialog = None
        self._stop_playback()
        self.usdx_preview.stop_mic()
        self.audio.close()
        if self._app_filter_installed:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            self._app_filter_installed = False
        event.accept()

    def _open_file(self) -> None:
        if self._is_pipeline_running():
            QMessageBox.information(self, "Analysis Running", "Please stop or wait for the active analysis first.")
            return
        if not self._confirm_unsaved_changes():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open UltraStar Note File", "", "UltraStar Files (*.txt);;All Files (*)"
        )
        if not path:
            return
        self._load_file_path(path, confirm_unsaved=False)

    def _load_file_path(self, path: str, *, confirm_unsaved: bool = True) -> bool:
        if self._is_pipeline_running():
            QMessageBox.information(self, "Analysis Running", "Please stop or wait for the active analysis first.")
            return False
        if confirm_unsaved and not self._confirm_unsaved_changes():
            return False
        try:
            proj = load_ultrastar_file(path)
        except Exception as err:
            QMessageBox.critical(self, "Error Loading File", f"Could not read file:\n{err}")
            return False
        self._stop_playback()
        self.undo_stack.clear()
        self._unsaved_new_project = False
        self.project = proj
        self.roll.set_project(proj)
        self._refresh_all(select_note_id=proj.notes[0].id if proj.notes else None, ensure_visible=True)
        self._begin_audio_load()
        self._record_recent_file(proj.file_path or path)
        warn_note = f" • {len(proj.parser_warnings)} parser warning(s)" if proj.parser_warnings else ""
        self.transport.hide_job(f"Loaded: {os.path.basename(path)} ({len(proj.notes)} notes{warn_note})")
        return True

    def _record_recent_file(self, path: Optional[str]) -> None:
        if not path:
            return
        add_recent_file(path)
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        self.menu_recent.clear()
        paths = load_recent_files()
        if not paths:
            empty = QAction("(No recent files)", self.menu_recent)
            empty.setEnabled(False)
            self.menu_recent.addAction(empty)
            return
        for idx, p in enumerate(paths, 1):
            parent = os.path.basename(os.path.dirname(p))
            name = os.path.basename(p)
            raw_label = f"{idx}. {parent}/{name}" if parent else f"{idx}. {name}"
            act = QAction(raw_label.replace("&", "&&"), self.menu_recent)
            act.setToolTip(p)
            act.setStatusTip(p)
            act.triggered.connect(lambda _c=False, fp=p: self._open_recent_file(fp))
            self.menu_recent.addAction(act)
        self.menu_recent.addSeparator()
        act_clear = QAction("Clear Recent Files", self.menu_recent)
        act_clear.triggered.connect(self._clear_recent_files)
        self.menu_recent.addAction(act_clear)

    def _open_recent_file(self, path: str) -> None:
        if self._is_pipeline_running():
            QMessageBox.information(self, "Analysis Running", "Please stop or wait for the active analysis first.")
            return
        if not os.path.isfile(path):
            remove_recent_file(path)
            self._rebuild_recent_menu()
            QMessageBox.warning(
                self,
                "File Not Found",
                f"'{path}' no longer exists and has been removed from Open Recent.",
            )
            return
        self._load_file_path(path, confirm_unsaved=True)

    def _clear_recent_files(self) -> None:
        clear_recent_files()
        self._rebuild_recent_menu()
        self.transport.hide_job("Recent files cleared")

    def _load_demo(self) -> None:
        if self._is_pipeline_running():
            QMessageBox.information(self, "Analysis Running", "Please stop or wait for the active analysis first.")
            return
        if not self._confirm_unsaved_changes():
            return
        self._stop_playback()
        self.undo_stack.clear()
        self._unsaved_new_project = False
        self.project = create_demo_song()
        self.roll.set_project(self.project)
        target_id = next((n.id for n in self.project.notes if n.text.strip() == "time"), None)
        self._refresh_all(select_note_id=target_id, ensure_visible=True)
        self._sync_overlays(auto_enable=("show_rmvpe", "show_onsets", "show_original_ghosts"))
        self.roll.px_per_beat = 11.5
        self.roll.center_on_line(2, fit_zoom=False)
        self.roll.set_playhead_ms(self.project.beat_to_ms(124))
        self._update_clock(self.roll.playhead_ms)
        self._begin_audio_load()
        self.transport.hide_job("Demo song loaded")

    def _save_to_path(self, path: str) -> bool:
        if not self._resolve_pending_lyrics_edit():
            return False
        if not self.project.notes:
            QMessageBox.warning(
                self,
                "Cannot Save Empty Song",
                "An UltraStar note file must contain at least one note.\n"
                "Add a note (or undo note deletion with Ctrl+Z) before saving.",
            )
            return False
        apply_fixes = self.inspector.chk_fix_all.isChecked()
        try:
            fixed_count = save_ultrastar_file(self.project, path, apply_drc_fixes=apply_fixes)
        except OSError as err:
            QMessageBox.critical(self, "Error Saving File", f"Could not write '{path}':\n{err}")
            return False
        if fixed_count:
            self.undo_stack.clear()
        else:
            self.undo_stack.setClean()
        self._unsaved_new_project = False
        self._refresh_all(select_note_id=self.roll.selected_note_id)
        self._record_recent_file(self.project.file_path or path)
        fix_note = f" ({fixed_count} DRC fix(es) applied)" if fixed_count else ""
        self.transport.hide_job(f"Saved: {os.path.basename(path)}{fix_note}")
        return True

    def _save_file(self) -> bool:
        if self.project.is_empty:
            self.transport.hide_job("No song loaded to save")
            return False
        if self.project.file_path:
            return self._save_to_path(self.project.file_path)
        return self._save_file_as()

    def _save_file_as(self) -> bool:
        if self.project.is_empty:
            self.transport.hide_job("No song loaded to save")
            return False
        if self.project.file_path:
            suggested = self.project.file_path
        elif self.project.analysis.audio_mix_path:
            suggested = os.path.splitext(self.project.analysis.audio_mix_path)[0] + ".txt"
        else:
            suggested = (
                f"{self.project.headers.get('#ARTIST', 'song')} - {self.project.headers.get('#TITLE', 'notes')}.txt"
            )
        path, _ = QFileDialog.getSaveFileName(self, "Save UltraStar Note File", suggested, "Text Files (*.txt)")
        if not path:
            return False
        return self._save_to_path(path)

    def _export_file(self) -> None:
        self._save_file_as()

    def _open_lyrics_dialog(self, _checked: bool = False, *, initial_audio: str = "") -> None:
        if self._is_pipeline_running():
            return
        audio_prefill = initial_audio or self.project.analysis.audio_mix_path or ""
        dlg = CreateFromLyricsDialog(
            self,
            initial_audio=audio_prefill,
            check_models=(self._timing_pipeline_factory is None),
        )
        if not dlg.exec():
            return
        if not self._confirm_unsaved_changes():
            return
        params = dlg.get_params()
        self.roll._spectrum_cache.clear_images()
        if self.detection_pipeline is not None:
            self.detection_pipeline.release_models()
        else:
            release_memory()
        postproc = self.inspector.chk_postproc.isChecked()
        existing_pipe = self.detection_pipeline
        tp_factory = self._timing_pipeline_factory

        def work(progress):
            pipe = existing_pipe or create_default_detection_pipeline()
            tp = (
                tp_factory(
                    exact_lyrics=bool(params["exact_lyrics"]),
                    cache=bool(params["use_cache"]),
                )
                if tp_factory is not None
                else None
            )
            outcome = run_timing_from_lyrics_job(
                str(params["audio_path"]),
                str(params["artist"]),
                str(params["title"]),
                str(params["language"]),
                str(params["lyrics_text"]),
                exact_lyrics=bool(params["exact_lyrics"]),
                use_cache=bool(params["use_cache"]),
                save_vocals_file=bool(params.get("save_vocals", True)),
                postproc=postproc,
                detection_pipeline=pipe,
                timing_pipeline=tp,
                progress=progress,
            )
            return pipe, outcome

        self._start_worker(
            work,
            "Creating note file from audio file…",
            self._apply_timing_outcome,
            "Create from Audio File",
        )

    def _open_batch_dialog(self) -> None:
        initial_dir = os.path.dirname(self.project.file_path) if self.project.file_path else ""
        dlg = BatchFolderDialog(
            self,
            initial_folder=initial_dir,
            detection_pipeline=self.detection_pipeline,
        )
        opened_path: List[str] = []
        accept_folder: List[str] = []

        def _on_open(p: str) -> None:
            opened_path.append(p)
            dlg.accept()

        def _on_accept_req(f: str) -> None:
            accept_folder.append(f)
            dlg.accept()

        dlg.open_song_requested.connect(_on_open)
        dlg.accept_new_requested.connect(_on_accept_req)
        dlg.exec()
        if dlg._detection_pipeline is not None:
            self.detection_pipeline = dlg._detection_pipeline
        if opened_path:
            self._load_file_path(opened_path[0])
        elif accept_folder:
            self._open_accept_new_dialog(initial_path=accept_folder[0])

    def _open_accept_new_dialog(self, _checked: bool = False, *, initial_path: str = "") -> None:
        target = initial_path or (os.path.dirname(self.project.file_path) if self.project.file_path else "")
        dlg = AcceptNewDialog(self, initial_path=target)
        dlg.exec()

    def _open_models_dialog(self) -> None:
        dlg = ModelsDialog(self)
        dlg.models_changed.connect(self._on_models_or_gpu_changed)
        dlg.exec()
        self._refresh_model_status()

    def _open_missing_models_info(self) -> None:
        """Open the optional-models breakdown dialog on demand from the red toolbar notice."""
        missing = self._missing_models_for_pipeline()
        if not missing:
            self._sync_missing_models_notice()
            return
        dlg = MissingModelsPromptDialog(missing, parent=self)
        dlg.exec()
        if dlg.chk_dont_show.isChecked():
            prefs = load_editor_prefs()
            prefs["hide_missing_models_notice"] = True
            save_editor_prefs(prefs)
            self._sync_missing_models_notice()
        if dlg.open_models_requested:
            self._open_models_dialog()

    def _open_gpu_dialog(self) -> None:
        vocal_m = getattr(self.detection_pipeline, "vocal_model", None) if self.detection_pipeline else None
        rmvpe_m = getattr(self.detection_pipeline, "rmvpe_model", None) if self.detection_pipeline else None
        dlg = GraphicsCardDialog(self, vocal_model=vocal_m, rmvpe_model=rmvpe_m)
        dlg.gpu_changed.connect(self._on_models_or_gpu_changed)
        dlg.exec()

    def _on_models_or_gpu_changed(self) -> None:
        if self.detection_pipeline is not None:
            self.detection_pipeline.release_models()
            cur_voc = getattr(self.detection_pipeline, "vocal_model", None)
            if not cur_voc or not os.path.isfile(cur_voc) or model_download.newer_model(cur_voc) is not None:
                self.detection_pipeline.vocal_model = default_vocal_path()
            cur_rmv = getattr(self.detection_pipeline, "rmvpe_model", None)
            if not cur_rmv or not os.path.isfile(cur_rmv):
                self.detection_pipeline.rmvpe_model = rmvpe_mod.default_model_path()
        self._refresh_model_status()

    # ----------------------------------------------------------------------- #
    # Global Yass-inspired Keyboard Shortcuts (skip when editing text fields)
    # ----------------------------------------------------------------------- #

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.KeyPress:
            if not isinstance(obj, QWidget) or obj.window() is not self:
                return False
            if QApplication.activeModalWidget() is not None:
                return False
            fw = QApplication.focusWidget()
            if fw is not None and obj is not fw:
                return False
            if isinstance(fw, YassLyricsEdit):
                if not fw.isReadOnly():
                    return False
                # In the read-only Lyrics view, let arrows/Shift+arrows/Ctrl+A/C/Enter navigate
                # & select text while keeping Space/B/P/N (with Shift/Ctrl MIDI modifiers) & G/F/R/1/2/3 active!
                key = event.key()
                mods = event.modifiers()
                play_mods = mods & ~(Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)
                if play_mods == Qt.KeyboardModifier.NoModifier and key in (
                    Qt.Key.Key_Space,
                    Qt.Key.Key_B,
                    Qt.Key.Key_P,
                    Qt.Key.Key_N,
                ):
                    return self._handle_editor_key(event)
                if mods == Qt.KeyboardModifier.NoModifier and key in (
                    Qt.Key.Key_G,
                    Qt.Key.Key_F,
                    Qt.Key.Key_R,
                    Qt.Key.Key_W,
                    Qt.Key.Key_H,
                    Qt.Key.Key_C,
                    Qt.Key.Key_I,
                    Qt.Key.Key_K,
                    Qt.Key.Key_1,
                    Qt.Key.Key_2,
                    Qt.Key.Key_3,
                ):
                    return self._handle_editor_key(event)
                return False
            if isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox)):
                return False
            if self._handle_editor_key(event):
                return True
        return super().eventFilter(obj, event)

    @staticmethod
    def _playback_midi_mode(mods: Qt.KeyboardModifier) -> Optional[str]:
        """Yass playback modifiers: Shift -> MIDI only; Ctrl (or Ctrl+Shift) -> Audio + MIDI."""
        has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if has_ctrl:
            return "both"
        if has_shift:
            return "midi"
        return None

    def _handle_usdx_preview_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        mods = event.modifiers()
        play_only_mods = mods & ~(Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)

        if key in (Qt.Key.Key_Escape, Qt.Key.Key_F5) and mods == Qt.KeyboardModifier.NoModifier:
            self.set_usdx_preview_mode(False)
            return True
        if key == Qt.Key.Key_Space and play_only_mods == Qt.KeyboardModifier.NoModifier:
            midi_mode = self._playback_midi_mode(mods)
            if midi_mode is not None:
                midi_ov, audio_ov, _tag = self._resolve_playback_overrides(midi_mode)
                self._start_playback(
                    self.roll.playhead_ms,
                    None,
                    midi_override=midi_ov,
                    audio_override=audio_ov,
                )
            else:
                self._toggle_play()
            return True
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Up) and mods == Qt.KeyboardModifier.NoModifier:
            self.usdx_preview.step_line(-1)
            return True
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Down) and mods == Qt.KeyboardModifier.NoModifier:
            self.usdx_preview.step_line(1)
            return True
        if key == Qt.Key.Key_Home and mods == Qt.KeyboardModifier.NoModifier:
            self.usdx_preview.jump_to_start()
            return True
        if key == Qt.Key.Key_R and mods == Qt.KeyboardModifier.NoModifier:
            self.usdx_preview.restart_current_line()
            return True
        if key == Qt.Key.Key_M and mods == Qt.KeyboardModifier.NoModifier:
            res = self.usdx_preview.toggle_flag_current_line()
            if res is not None:
                li, flagged = res
                self.transport.hide_job(
                    f"Flagged Line {li + 1} for editing" if flagged else f"Unflagged Line {li + 1}"
                )
            return True
        if key == Qt.Key.Key_I and mods == Qt.KeyboardModifier.NoModifier:
            self._set_midi_enabled(not self._midi_enabled)
            return True
        if key == Qt.Key.Key_K and mods == Qt.KeyboardModifier.NoModifier:
            self._set_metronome_enabled(not self._metronome_enabled)
            return True
        return False

    def _handle_editor_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key.Key_F5 and mods == Qt.KeyboardModifier.NoModifier:
            self.set_usdx_preview_mode(not self.is_usdx_preview_active)
            return True
        if self.is_usdx_preview_active:
            return self._handle_usdx_preview_key(event)

        play_only_mods = mods & ~(Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)

        if key == Qt.Key.Key_Space and play_only_mods == Qt.KeyboardModifier.NoModifier:
            midi_mode = self._playback_midi_mode(mods)
            if midi_mode is not None:
                # Shift+Space / Ctrl+Space always plays selection immediately in that MIDI mode
                self._play_selected_notes(midi_mode=midi_mode)
            else:
                self._toggle_play_selection()
            return True
        if key == Qt.Key.Key_B and play_only_mods == Qt.KeyboardModifier.NoModifier:
            self._play_before(midi_mode=self._playback_midi_mode(mods))
            return True
        if key == Qt.Key.Key_P and play_only_mods == Qt.KeyboardModifier.NoModifier:
            self._play_active_line(midi_mode=self._playback_midi_mode(mods))
            return True
        if key == Qt.Key.Key_N and play_only_mods == Qt.KeyboardModifier.NoModifier:
            self._play_after(midi_mode=self._playback_midi_mode(mods))
            return True
        if key == Qt.Key.Key_W and mods == Qt.KeyboardModifier.NoModifier:
            self._cycle_background_mode()
            return True
        if key == Qt.Key.Key_H and mods == Qt.KeyboardModifier.NoModifier:
            self._set_show_harmonics(not self.roll.show_harmonics)
            return True
        if key == Qt.Key.Key_C and mods == Qt.KeyboardModifier.NoModifier:
            self._toggle_overlay("show_pitch_candidates", not self.roll.show_pitch_candidates)
            return True
        if key == Qt.Key.Key_I and mods == Qt.KeyboardModifier.NoModifier:
            self._set_midi_enabled(not self._midi_enabled)
            return True
        if key == Qt.Key.Key_K and mods == Qt.KeyboardModifier.NoModifier:
            self._set_metronome_enabled(not self._metronome_enabled)
            return True
        if key == Qt.Key.Key_Insert and mods == Qt.KeyboardModifier.NoModifier:
            self._insert_note()
            return True

        sel_ids = self.roll.ordered_selected_note_ids()
        note = self.project.note_by_id(self.roll.selected_note_id) if self.roll.selected_note_id else None
        if note is None or not sel_ids:
            return False

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and mods == Qt.KeyboardModifier.NoModifier:
            self._delete_selected_notes()
            return True

        # Keys 1 / 2 / 3 pick Top-1 / Top-2 / Top-3 pitch candidate for the selected note
        if mods == Qt.KeyboardModifier.NoModifier and key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3):
            slot = {Qt.Key.Key_1: 0, Qt.Key.Key_2: 1, Qt.Key.Key_3: 2}[key]
            if slot < len(note.pitch_candidates):
                cand_pitch, cand_prob = note.pitch_candidates[slot]
                self._apply_candidate_pitch(note.id, cand_pitch)
                self.transport.hide_job(
                    f"Candidate #{slot + 1} ({pitch_to_name(cand_pitch)}, {format_prob_pct(cand_prob)}) "
                    f"selected for '{note.text.strip()}'"
                )
                return True
            return False

        sel_set = set(sel_ids)
        old = (note.start, note.duration, note.pitch, note.kind, note.text)

        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = 12 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
            dp = step if key == Qt.Key.Key_Up else -step
            if len(sel_ids) > 1:
                old_notes = copy.deepcopy(self.project.notes)
                new_notes = copy.deepcopy(self.project.notes)
                for n in new_notes:
                    if n.id in sel_set:
                        n.pitch = max(-60, min(84, n.pitch + dp))
                self._commit_notes_batch_edit(old_notes, new_notes, "Change pitch (selection)")
            else:
                new_pitch = max(-60, min(84, note.pitch + dp))
                new = (note.start, note.duration, new_pitch, note.kind, note.text)
                self._commit_note_edit(note.id, old, new, "Change pitch")
                if self._midi_enabled:
                    self.audio.preview_pitch(new_pitch, duration_ms=170.0)
            return True

        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            delta = -1 if key == Qt.Key.Key_Left else 1
            if mods & Qt.KeyboardModifier.AltModifier:
                if len(sel_ids) > 1:
                    old_notes = copy.deepcopy(self.project.notes)
                    new_notes = copy.deepcopy(self.project.notes)
                    for n in new_notes:
                        if n.id in sel_set:
                            n.start = max(0, n.start + delta)
                    self._commit_notes_batch_edit(old_notes, new_notes, "Move notes (selection)")
                else:
                    new = (max(0, note.start + delta), note.duration, note.pitch, note.kind, note.text)
                    self._commit_note_edit(note.id, old, new, "Move note")
                return True
            if mods & Qt.KeyboardModifier.ShiftModifier:
                if len(sel_ids) > 1:
                    old_notes = copy.deepcopy(self.project.notes)
                    new_notes = copy.deepcopy(self.project.notes)
                    for n in new_notes:
                        if n.id in sel_set:
                            n.duration = max(1, n.duration + delta)
                    self._commit_notes_batch_edit(old_notes, new_notes, "Change duration (selection)")
                else:
                    new = (note.start, max(1, note.duration + delta), note.pitch, note.kind, note.text)
                    self._commit_note_edit(note.id, old, new, "Change duration")
                return True
            # Plain Left/Right: select adjacent note
            ordered = sorted(self.project.notes, key=lambda n: (n.line_index, n.start, n.id))
            idx = next((i for i, n in enumerate(ordered) if n.id == note.id), -1)
            nxt = idx + delta
            if 0 <= nxt < len(ordered):
                self.roll.select_note(ordered[nxt].id, ensure_visible=True)
            return True

        for trigger_key, target_kind, desc in (
            (Qt.Key.Key_G, "*", "Toggle Golden"),
            (Qt.Key.Key_F, "F", "Toggle Freestyle"),
            (Qt.Key.Key_R, "R", "Toggle Rap"),
        ):
            if key == trigger_key and mods == Qt.KeyboardModifier.NoModifier:
                if len(sel_ids) > 1:
                    sel_notes = [n for n in self.project.notes if n.id in sel_set]
                    all_same = all(n.kind == target_kind for n in sel_notes)
                    new_kind = ":" if all_same else target_kind
                    old_notes = copy.deepcopy(self.project.notes)
                    new_notes = copy.deepcopy(self.project.notes)
                    for n in new_notes:
                        if n.id in sel_set:
                            n.kind = new_kind
                    self._commit_notes_batch_edit(old_notes, new_notes, f"{desc} (selection)")
                else:
                    new_kind = ":" if note.kind == target_kind else target_kind
                    self._commit_note_edit(
                        note.id, old, (note.start, note.duration, note.pitch, new_kind, note.text), desc
                    )
                return True

        if key == Qt.Key.Key_S and mods == Qt.KeyboardModifier.NoModifier:
            self._split_selected_note()
            return True
        if key == Qt.Key.Key_M and mods == Qt.KeyboardModifier.NoModifier:
            self._merge_selected_note()
            return True
        if key == Qt.Key.Key_F2 and mods == Qt.KeyboardModifier.NoModifier:
            self.roll.edit_selected_note_text()
            return True

        return False


def _save_screenshots(win: SongEditorWindow, out_dir: str) -> None:
    """Capture visual QA screenshots across key views (works with QT_QPA_PLATFORM=offscreen)."""
    os.makedirs(out_dir, exist_ok=True)
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "01_multiline_editor.png"))

    # Switch to Hygiene tab + frame active line
    win.roll.fit_line(win.roll.active_line_index)
    win.inspector.show_hygiene_tab()
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "02_hygiene_tab.png"))

    # Switch to Song & Pipeline tab + show simulated progress bar
    win.inspector.show_song_tab()
    win.transport.show_job("RMVPE Analysis…", 62)
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "03_song_pipeline_job.png"))

    # Switch to Yass Lyrics tab: word selection zoom + multi-line selection framing
    win.transport.hide_job("Ready")
    win.inspector.show_lyrics_tab()
    lyrics_ed = win.inspector.lyrics_panel.editor
    # Highlight a multi-syllable word ("tonight" in demo song, or first multi-syllable word)
    multi_word = next((w for w in lyrics_ed._word_spans if len(w.note_ids) >= 2), None)
    if multi_word is not None:
        win._on_lyrics_selection(list(multi_word.note_ids), "word", True)
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "05_lyrics_tab_word.png"))

    # Highlight lines 2..4 via gutter selection (shows Golden *, Freestyle F, Rap R badges too)
    if len(win.project.lines) >= 3:
        lyrics_ed.select_line_range(1, min(3, len(win.project.lines) - 1))
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "06_lyrics_tab_multiline.png"))

    # Spectrum (Mix) + Top-3 Candidates enabled & Vocal Spectrum with 2x..5x note multiples view
    win.inspector.show_note_tab()
    target = next((n for n in win.project.notes if n.text.strip() == "time"), None) or (
        win.project.notes[0] if win.project.notes else None
    )
    if target is not None:
        win.roll.select_note(target.id, ensure_visible=False)
        win.roll.fit_line(target.line_index)
    win._set_show_harmonics(False)
    win._toggle_overlay("show_pitch_candidates", True)
    win._set_background_mode("spectrum_mix")
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "07_spectrum_mix.png"))

    win._toggle_overlay("show_pitch_candidates", False)
    win._set_background_mode("spectrum_vocals")
    win._set_show_harmonics(True)
    QApplication.processEvents()
    win.grab().save(os.path.join(out_dir, "08_spectrum_vocals.png"))

    # Create-from-Lyrics dialog
    dlg = CreateFromLyricsDialog(win)
    dlg.show()
    QApplication.processEvents()
    dlg.grab().save(os.path.join(out_dir, "04_lyrics_dialog.png"))
    dlg.close()


def launch_editor(
    detection_pipeline=None,
    initial_file: Optional[str] = None,
    screenshot_dir: Optional[str] = None,
) -> int:
    """Create the Qt application and launch the Song Editor window."""
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication.instance() or QApplication(sys.argv)
    apply_dark_theme(app)

    icon_path = _app_icon_path()
    if icon_path:
        app.setWindowIcon(QIcon(icon_path))

    project: Optional[SongProject] = None
    load_error: Optional[str] = None
    if initial_file:
        try:
            project = load_ultrastar_file(initial_file)
        except Exception as err:
            load_error = str(err)
            project = create_empty_project()
    elif screenshot_dir:
        project = create_demo_song()
    else:
        project = create_empty_project()

    win = SongEditorWindow(project=project, detection_pipeline=detection_pipeline)
    if initial_file and not load_error and project.file_path:
        win._record_recent_file(project.file_path)
    win.show()

    if load_error:
        QMessageBox.warning(
            win,
            "Could Not Open Note File",
            f"Could not read '{initial_file}':\n{load_error}\n\nOpened an empty workspace instead.",
        )

    if os.environ.get("ULTRASTAR_PITCH_GUI_SMOKE_TEST", "").strip() == "1":
        import miniaudio  # noqa: F401

        QApplication.processEvents()
        ok = win.isVisible() and not win.grab().isNull()
        win.project.modified = False
        win.close()
        QApplication.processEvents()
        return 0 if ok else 1

    if screenshot_dir:
        QTimer.singleShot(120, lambda: (_save_screenshots(win, screenshot_dir), app.quit()))

    return int(app.exec())


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"ultrastar_pitch {__version__} Song Editor")
    parser.add_argument("song", nargs="?", help="Optional UltraStar .txt note file to open")
    parser.add_argument("--screenshot-dir", help="Render UI screenshots into this directory and exit")
    args = parser.parse_args(list(argv) if argv is not None else None)
    return launch_editor(initial_file=args.song, screenshot_dir=args.screenshot_dir)


if __name__ == "__main__":
    raise SystemExit(main())
