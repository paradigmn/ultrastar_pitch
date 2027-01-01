#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modular dockable panels for the ultrastar_pitch Qt Song Editor mockup:
- LineListPanel (left sidebar, Yass-style line navigator with confidence/diff/error filters)
- LyricsStripPanel (bottom-center syllable strip & quick-edit bar)
- InspectorPanel (right sidebar: Note & Line, Lyrics, Hygiene, Song & Pipeline)
- TransportBar (bottom playback, audio mix, synth toggle, zoom, and async job progress)
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF, QWheelEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import model_download, onnx_providers, webgpu
from .. import rmvpe as rmvpe_mod
from ..line_confidence import RISK_LIMIT
from ..timing_pipeline import default_ctc_path
from ..vocal_separator import default_model_path as default_vocal_path
from .lyrics_panel import YassLyricsPanel
from .models import (
    MIN_CANDIDATE_PROB,
    NOTE_KIND_LABELS,
    PITCH_UNCERTAIN_THRESHOLD,
    HygieneIssue,
    Note,
    SongLine,
    SongProject,
    format_clock,
    format_prob_pct,
    format_time,
    pitch_to_name,
    resolve_header_media_path,
)
from .theme import COLORS


# --------------------------------------------------------------------------- #
# Inspector Tab: Line / Page Navigator
# --------------------------------------------------------------------------- #

class LineListPanel(QWidget):
    """Yass-inspired line list with search & quick filters (All / Uncertain / Diff / Errors)."""

    line_selected = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._project: Optional[SongProject] = None
        self._issues: List[HygieneIssue] = []
        self._filter_mode: str = "all"  # 'all' | 'uncertain' | 'changed' | 'errors'
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        self.title_lbl = QLabel("LINES")
        self.title_lbl.setProperty("role", "section")
        self.count_lbl = QLabel("0")
        self.count_lbl.setProperty("role", "muted")
        header_row.addWidget(self.title_lbl)
        header_row.addStretch(1)
        header_row.addWidget(self.count_lbl)
        layout.addLayout(header_row)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search line or text…")
        self.search_edit.textChanged.connect(self._rebuild_list)
        layout.addWidget(self.search_edit)

        # Filter pills
        pills = QHBoxLayout()
        pills.setSpacing(4)
        self._filter_btns: Dict[str, QPushButton] = {}
        for key, text in (
            ("all", "All"),
            ("uncertain", "Uncertain"),
            ("changed", "Δ Pitch"),
            ("errors", "Errors"),
        ):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setProperty("role", "pill")
            btn.setChecked(key == "all")
            btn.clicked.connect(lambda checked, k=key: self._set_filter(k))
            pills.addWidget(btn)
            self._filter_btns[key] = btn
        layout.addLayout(pills)

        self.list_widget = QListWidget()
        self.list_widget.setWordWrap(True)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_widget.currentRowChanged.connect(self._on_row_changed)
        layout.addWidget(self.list_widget, 1)

    def _set_filter(self, mode: str) -> None:
        self._filter_mode = mode
        for k, btn in self._filter_btns.items():
            btn.setChecked(k == mode)
        self._rebuild_list()

    def refresh(self, project: SongProject, issues: List[HygieneIssue], active_line: int) -> None:
        self._project = project
        self._issues = issues
        self._rebuild_list(select_line=active_line)

    def set_active_line(self, line_index: int, *, scroll_to: bool = False) -> None:
        self._updating = True
        try:
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item.data(Qt.ItemDataRole.UserRole) == line_index:
                    self.list_widget.setCurrentRow(row)
                    if scroll_to:
                        self.list_widget.scrollToItem(item)
                    break
        finally:
            self._updating = False

    def _rebuild_list(self, select_line: Optional[int] = None) -> None:
        if self._project is None:
            return
        self._updating = True
        try:
            if select_line is None and self.list_widget.currentItem() is not None:
                select_line = self.list_widget.currentItem().data(Qt.ItemDataRole.UserRole)
            self.list_widget.clear()

            err_lines: Set[int] = {
                i.line_index for i in self._issues if i.severity == "error" and i.line_index is not None
            }
            query = self.search_edit.text().strip().lower()
            shown = 0

            for line in self._project.lines:
                if self._project.active_voice is not None and line.voice != self._project.active_voice:
                    continue
                notes = self._project.notes_in_line(line.index)
                text = self._project.line_text(line.index) or "(empty)"
                pitch_confs = [
                    n.active_pitch_confidence
                    for n in notes
                    if n.active_pitch_confidence is not None
                ]
                min_pitch_conf = min(pitch_confs) if pitch_confs else None
                has_uncertain_pitch = (
                    min_pitch_conf is not None and min_pitch_conf < PITCH_UNCERTAIN_THRESHOLD
                )
                has_uncertain = line.is_uncertain or has_uncertain_pitch
                has_changed = any(n.pitch_changed for n in notes)
                has_err = line.index in err_lines

                if self._filter_mode == "uncertain" and not has_uncertain:
                    continue
                if self._filter_mode == "changed" and not has_changed:
                    continue
                if self._filter_mode == "errors" and not has_err:
                    continue
                if query and query not in text.lower() and query != str(line.index + 1):
                    continue

                b0, _ = self._project.line_beat_range(line.index)
                t_str = format_time(self._project.beat_to_ms(b0))
                tags: List[str] = []
                if self._project.is_duet and self._project.active_voice is None:
                    tags.append(f"P{line.voice}")
                if has_err:
                    tags.append("● Error")
                if line.is_uncertain and line.risk is not None:
                    tags.append(f"⚠ {int(line.risk * 100)}%")
                if has_uncertain_pitch and min_pitch_conf is not None:
                    tags.append(f"? {format_prob_pct(min_pitch_conf)}")
                if has_changed:
                    tags.append("Δ Pitch")
                if line.anchor_ms is not None:
                    tags.append(f"@{format_clock(line.anchor_ms)}")

                badge_line = "  ".join(tags)
                header = f"{line.index + 1:02d}  [{t_str}]" + (f"   {badge_line}" if badge_line else "")
                item = QListWidgetItem(f"{header}\n{text}")
                item.setData(Qt.ItemDataRole.UserRole, line.index)
                if has_err:
                    item.setForeground(QColor("#fca5a5"))
                elif has_uncertain:
                    item.setForeground(QColor("#fde68a"))
                self.list_widget.addItem(item)
                shown += 1

                if select_line == line.index:
                    self.list_widget.setCurrentItem(item)

            self.count_lbl.setText(f"{shown}/{len(self._project.lines)}")
        finally:
            self._updating = False

    def _on_row_changed(self, row: int) -> None:
        if self._updating or row < 0:
            return
        item = self.list_widget.item(row)
        if item is not None:
            self.line_selected.emit(int(item.data(Qt.ItemDataRole.UserRole)))


# --------------------------------------------------------------------------- #
# Center Bottom: Lyrics & Syllables Strip
# --------------------------------------------------------------------------- #

class _SyllableChip(QPushButton):
    """Clickable syllable chip that supports single-click select and double-click inline text editing."""

    double_clicked = Signal(int)

    def __init__(self, note_id: int, text: str, parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.note_id = note_id
        self.setProperty("role", "chip")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip("Click to select • Double-click to edit syllable text")

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit(self.note_id)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class LyricsStripPanel(QFrame):
    """Yass-style interactive syllable strip for the currently active line."""

    note_clicked = Signal(int)
    note_text_edited = Signal(int, str)  # (note_id, new_text)
    insert_requested = Signal()
    delete_requested = Signal()
    split_requested = Signal()
    merge_requested = Signal()
    snap_rmvpe_requested = Signal()
    set_anchor_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("role", "panel")
        self.setMinimumHeight(112)
        self.setMaximumHeight(148)
        self._project: Optional[SongProject] = None
        self._chip_note_ids: List[int] = []
        self._chip_buttons: Dict[int, _SyllableChip] = {}
        self._inline_edit: Optional[QLineEdit] = None
        self._inline_note_id: Optional[int] = None
        self._inline_canceled: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(6)

        # Top row: active line header + quick actions
        top = QHBoxLayout()
        top.setSpacing(6)
        self.line_title = QLabel("LINE 1")
        self.line_title.setProperty("role", "section")
        self.line_badge = QLabel("")
        self.line_badge.setVisible(False)
        top.addWidget(self.line_title)
        top.addWidget(self.line_badge)
        top.addStretch(1)

        self.btn_insert = QPushButton("+ Note")
        self.btn_insert.setToolTip("Insert a new note after selection / at playhead (Insert)")
        self.btn_insert.clicked.connect(self.insert_requested.emit)

        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setToolTip("Delete selected note(s) (Delete / Backspace)")
        self.btn_delete.clicked.connect(self.delete_requested.emit)

        self.btn_split = QPushButton("Split syllable")
        self.btn_split.setToolTip("Split selected note into two halves (S)")
        self.btn_split.clicked.connect(self.split_requested.emit)

        self.btn_merge = QPushButton("Merge")
        self.btn_merge.setToolTip("Merge selected note with the next note (M)")
        self.btn_merge.clicked.connect(self.merge_requested.emit)

        self.btn_rmvpe = QPushButton("Snap to RMVPE")
        self.btn_rmvpe.setToolTip("Snap pitch of selected note to the RMVPE curve")
        self.btn_rmvpe.clicked.connect(self.snap_rmvpe_requested.emit)

        self.btn_anchor = QPushButton("Set @Anchor")
        self.btn_anchor.setToolTip("Set time anchor (@m:ss) for fast cached retiming")
        self.btn_anchor.clicked.connect(self.set_anchor_requested.emit)

        for b in (self.btn_insert, self.btn_delete, self.btn_split, self.btn_merge, self.btn_rmvpe, self.btn_anchor):
            b.setProperty("role", "pill")
            top.addWidget(b)
        layout.addLayout(top)

        # Middle row: scrollable syllable chips
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFixedHeight(38)

        self._chips_host = QWidget()
        self._chips_layout = QHBoxLayout(self._chips_host)
        self._chips_layout.setContentsMargins(0, 2, 0, 2)
        self._chips_layout.setSpacing(5)
        self.scroll.setWidget(self._chips_host)
        layout.addWidget(self.scroll)

        # Bottom row: full readable lyrics sentence with current syllable highlighted
        self.preview_lbl = QLabel("")
        self.preview_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.preview_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 13px;")
        layout.addWidget(self.preview_lbl)

    def refresh(
        self,
        project: SongProject,
        active_line: int,
        selected_note_id: Optional[int],
        selected_note_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self._project = project
        sel_set: Set[int] = (
            set(selected_note_ids)
            if selected_note_ids is not None
            else ({selected_note_id} if selected_note_id is not None else set())
        )
        line = project.lines[active_line] if 0 <= active_line < len(project.lines) else None
        notes = project.notes_in_line(active_line)
        if project.is_empty:
            self.line_title.setText("NO SONG LOADED")
            self.line_badge.setVisible(False)
        else:
            b0, _ = project.line_beat_range(active_line)
            t_str = format_time(project.beat_to_ms(b0))
            sel_suffix = f"  •  {len(sel_set)} selected" if len(sel_set) > 1 else ""
            voice_suffix = f"  •  P{line.voice}" if (project.is_duet and line is not None) else ""
            self.line_title.setText(
                f"LINE {active_line + 1}{voice_suffix}  •  {t_str}  •  {len(notes)} syllables{sel_suffix}"
            )

        if not project.is_empty and line is not None and line.is_uncertain and line.risk is not None:
            self.line_badge.setText(f"⚠ Uncertain ({int(line.risk * 100)}%)")
            self.line_badge.setProperty("role", "badge-warn")
            self.line_badge.style().unpolish(self.line_badge)
            self.line_badge.style().polish(self.line_badge)
            self.line_badge.setVisible(True)
        elif line is not None and line.anchor_ms is not None:
            self.line_badge.setText(f"Anchor @{format_clock(line.anchor_ms)}")
            self.line_badge.setProperty("role", "badge-info")
            self.line_badge.style().unpolish(self.line_badge)
            self.line_badge.style().polish(self.line_badge)
            self.line_badge.setVisible(True)
        else:
            self.line_badge.setVisible(False)

        note_ids = [n.id for n in notes]
        if note_ids != self._chip_note_ids:
            self._close_inline_editor(commit=False)
            while self._chips_layout.count():
                item = self._chips_layout.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()
            self._chip_buttons.clear()
            self._chip_note_ids = list(note_ids)
            for n in notes:
                chip = _SyllableChip(n.id, "", self._chips_host)
                chip.clicked.connect(lambda checked=False, nid=n.id: self.note_clicked.emit(nid))
                chip.double_clicked.connect(self._start_inline_edit)
                self._chips_layout.addWidget(chip)
                self._chip_buttons[n.id] = chip
            self._chips_layout.addStretch(1)

        html_parts: List[str] = []
        for n in notes:
            txt = n.text if n.text else "·"
            type_tag = "  ★" if n.kind == "*" else (f"  [{n.kind}]" if n.kind in ("F", "R", "G") else "")
            chip = self._chip_buttons.get(n.id)
            is_sel = n.id in sel_set
            if chip is not None:
                chip.setText(f"{txt.strip() or '·'}  ({pitch_to_name(n.pitch)}){type_tag}")
                sel_flag = "true" if is_sel else "false"
                if chip.property("selected") != sel_flag:
                    chip.setProperty("selected", sel_flag)
                    chip.style().unpolish(chip)
                    chip.style().polish(chip)

            esc = (
                txt.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            if is_sel:
                html_parts.append(
                    f"<span style='color:#ffffff; background:{COLORS['accent_soft']}; "
                    f"padding:1px 4px; border-radius:3px; font-weight:600;'>{esc}</span>"
                )
            else:
                html_parts.append(esc)

        if project.is_empty:
            self.preview_lbl.setText(
                f"<span style='color:{COLORS['text_muted']};'>"
                "Open an UltraStar .txt file or create one from an audio file to view &amp; edit syllables here."
                "</span>"
            )
        else:
            self.preview_lbl.setText("".join(html_parts))

        has_song = not project.is_empty
        has_sel = selected_note_id is not None
        self.btn_insert.setEnabled(has_song)
        self.btn_anchor.setEnabled(has_song)
        self.btn_delete.setEnabled(has_sel)
        self.btn_split.setEnabled(has_sel)
        self.btn_merge.setEnabled(has_sel)
        self.btn_rmvpe.setEnabled(has_sel)

    def _start_inline_edit(self, note_id: int) -> None:
        if self._project is None:
            return
        note = self._project.note_by_id(note_id)
        chip = self._chip_buttons.get(note_id)
        if note is None or chip is None:
            return
        self._close_inline_editor(commit=False)
        self._inline_note_id = note_id
        self._inline_canceled = False

        ed = QLineEdit(note.text, self._chips_host)
        ed.setToolTip("Edit syllable text (leading space starts a new word) • Enter to save, Esc to cancel")
        ed.setStyleSheet(
            f"background-color: {COLORS['bg_base']}; color: #ffffff; "
            f"border: 1.5px solid {COLORS['accent']}; border-radius: 4px; padding: 2px 6px; font-size: 12px;"
        )
        geo = chip.geometry()
        ed.setGeometry(geo.x(), geo.y(), max(90, geo.width() + 12), max(26, geo.height()))
        ed.selectAll()
        ed.installEventFilter(self)
        ed.editingFinished.connect(lambda: self._close_inline_editor(commit=not self._inline_canceled))
        self._inline_edit = ed
        ed.show()
        ed.raise_()
        ed.setFocus()

    def _close_inline_editor(self, *, commit: bool) -> None:
        ed = self._inline_edit
        nid = self._inline_note_id
        if ed is None:
            return
        self._inline_edit = None
        self._inline_note_id = None
        new_text = ed.text()
        ed.removeEventFilter(self)
        ed.hide()
        ed.deleteLater()
        if commit and nid is not None:
            self.note_text_edited.emit(nid, new_text)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self._inline_edit and event.type() == event.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self._inline_canceled = True
                self._close_inline_editor(commit=False)
                return True
        return super().eventFilter(obj, event)


# --------------------------------------------------------------------------- #
# Right Sidebar: Inspector (Note & Line | Hygiene | Song & Pipeline)
# --------------------------------------------------------------------------- #

class _CleanDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that displays high-precision floats cleanly without trailing zeros."""

    def textFromValue(self, value: float) -> str:  # noqa: N802
        s = f"{value:.{self.decimals()}f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s


class InspectorPanel(QTabWidget):
    """Right-hand tabbed inspector mirroring Yass Lyrics & ultrastar_pitch's analysis/hygiene capabilities."""

    note_property_changed = Signal(int, tuple, tuple, str)  # note_id, old_state, new_state, desc
    snap_note_to_rmvpe = Signal(int)
    apply_candidate_pitch = Signal(int, int)                # note_id, target_pitch
    revert_note_pitch = Signal(int)
    retime_with_anchor = Signal(int, float)                 # line_index, anchor_ms
    set_anchor_at_playhead_requested = Signal()
    clear_line_anchor = Signal(int)
    linebreak_changed = Signal(int, int)                    # line_index, new_break_beat
    issue_clicked = Signal(object, object)                  # Optional[int] line_idx, Optional[int] note_id
    autofix_requested = Signal()
    header_changed = Signal(str, str)                       # key, value
    browse_media_requested = Signal(str)                    # header key: '#COVER' | '#BACKGROUND' | '#VIDEO'
    bpm_changed = Signal(float)
    gap_changed = Signal(float)
    bpm_gap_changed = Signal(float, float)
    detect_pitches_requested = Signal()
    create_from_lyrics_requested = Signal()
    batch_folder_requested = Signal()
    accept_new_requested = Signal()
    manage_models_requested = Signal()
    graphics_card_requested = Signal()
    options_changed = Signal()
    lyrics_selection_changed = Signal(object, str, bool)    # note_ids, granularity, auto_zoom
    lyrics_edited = Signal(object)                          # Dict[int, str] of note_id -> new_text
    play_selection_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumWidth(348)
        self.setMaximumWidth(480)
        self.tabBar().setUsesScrollButtons(False)

        self._project: Optional[SongProject] = None
        self._current_note_id: Optional[int] = None
        self._candidate_pitches: List[Optional[int]] = [None, None, None]
        self._current_line_idx: int = 0
        self._issues: List[HygieneIssue] = []
        self._issues_sig: Optional[tuple] = None
        self._media_preview_cache: Dict[str, Tuple[Optional[str], float, str]] = {}
        self._updating = False
        self._rmvpe_model_available: Optional[bool] = None
        self._vocals_model_available: Optional[bool] = None

        self._build_note_tab()
        self._build_lines_tab()
        self._build_lyrics_tab()
        self._build_ai_tab()
        self._build_hygiene_tab()
        self._build_song_tab()

    def show_note_tab(self) -> None:
        self.setCurrentWidget(self._note_tab)

    def show_lines_tab(self) -> None:
        self.setCurrentWidget(self.line_panel)

    def show_lyrics_tab(self) -> None:
        self.setCurrentWidget(self.lyrics_panel)

    def show_ai_tab(self) -> None:
        self.setCurrentWidget(self._ai_tab)

    def show_hygiene_tab(self) -> None:
        self.setCurrentWidget(self._hygiene_tab)

    def show_song_tab(self) -> None:
        self.setCurrentWidget(self._song_tab)

    def set_playhead_note(self, note_id: Optional[int]) -> None:
        self.lyrics_panel.set_playhead_note(note_id)

    def set_pipeline_busy(self, busy: bool) -> None:
        self.btn_retime.setEnabled(not busy)
        self.btn_ai_detect.setEnabled(not busy)
        self.btn_ai_from_lyrics.setEnabled(not busy)

    # ---- Tab 1: Note & Line ---------------------------------------------- #

    def _build_note_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        # Group 1: Selected Note
        self._note_grp = QGroupBox("Selected Note")
        form = QFormLayout(self._note_grp)
        form.setSpacing(7)

        self.ed_text = QLineEdit()
        self.ed_text.editingFinished.connect(self._commit_note_fields)
        form.addRow("Syllable:", self.ed_text)

        self.cb_kind = QComboBox()
        for k, lbl in NOTE_KIND_LABELS.items():
            self.cb_kind.addItem(f"{k}  {lbl}", k)
        self.cb_kind.currentIndexChanged.connect(self._commit_note_fields)
        form.addRow("Note type:", self.cb_kind)

        beat_row = QHBoxLayout()
        self.sp_start = QSpinBox()
        self.sp_start.setRange(0, 100000)
        self.sp_start.valueChanged.connect(self._commit_note_fields)
        self.sp_dur = QSpinBox()
        self.sp_dur.setRange(1, 5000)
        self.sp_dur.valueChanged.connect(self._commit_note_fields)
        beat_row.addWidget(QLabel("Start:"))
        beat_row.addWidget(self.sp_start)
        beat_row.addWidget(QLabel("Dur:"))
        beat_row.addWidget(self.sp_dur)
        form.addRow("Timing:", beat_row)

        pitch_row = QHBoxLayout()
        self.sp_pitch = QSpinBox()
        self.sp_pitch.setRange(-60, 84)
        self.sp_pitch.valueChanged.connect(self._commit_note_fields)
        self.lbl_pitch_name = QLabel("C4")
        self.lbl_pitch_name.setProperty("role", "badge-info")
        pitch_row.addWidget(self.sp_pitch)
        pitch_row.addWidget(self.lbl_pitch_name)
        pitch_row.addStretch(1)
        form.addRow("Pitch:", pitch_row)

        # RMVPE comparison row
        rmvpe_row = QHBoxLayout()
        self.lbl_rmvpe = QLabel("–")
        self.lbl_rmvpe.setProperty("role", "muted")
        self.btn_apply_rmvpe = QPushButton("Apply")
        self.btn_apply_rmvpe.setProperty("role", "pill")
        self.btn_apply_rmvpe.clicked.connect(
            lambda: self._current_note_id and self.snap_note_to_rmvpe.emit(self._current_note_id)
        )
        rmvpe_row.addWidget(self.lbl_rmvpe, 1)
        rmvpe_row.addWidget(self.btn_apply_rmvpe)
        form.addRow("RMVPE:", rmvpe_row)

        # Top-3 most likely pitch candidates (clickable pills, keys 1/2/3)
        cand_row = QHBoxLayout()
        cand_row.setSpacing(4)
        self.lbl_no_cands = QLabel("Not analyzed")
        self.lbl_no_cands.setProperty("role", "muted")
        cand_row.addWidget(self.lbl_no_cands)
        self._cand_btns: List[QPushButton] = []
        for slot in range(3):
            b = QPushButton("")
            b.setCheckable(True)
            b.setProperty("role", "pill")
            b.setVisible(False)
            b.clicked.connect(lambda checked=False, idx=slot: self._on_candidate_slot_clicked(idx))
            cand_row.addWidget(b)
            self._cand_btns.append(b)
        cand_row.addStretch(1)
        form.addRow("Top 3:", cand_row)

        # Original pitch diff row
        orig_row = QHBoxLayout()
        self.lbl_orig = QLabel("Unchanged")
        self.lbl_orig.setProperty("role", "muted")
        self.btn_revert_orig = QPushButton("Revert")
        self.btn_revert_orig.setProperty("role", "pill")
        self.btn_revert_orig.clicked.connect(
            lambda: self._current_note_id and self.revert_note_pitch.emit(self._current_note_id)
        )
        orig_row.addWidget(self.lbl_orig, 1)
        orig_row.addWidget(self.btn_revert_orig)
        form.addRow("Original:", orig_row)

        v.addWidget(self._note_grp)

        # Group 2: Active Line (Timing / Retime actions live cleanly in the unified AI tab)
        line_grp = QGroupBox("Active Line")
        lform = QFormLayout(line_grp)
        lform.setSpacing(7)

        self.lbl_line_conf = QLabel("Confident")
        self.lbl_line_conf.setProperty("role", "badge-ok")
        lform.addRow("Confidence:", self.lbl_line_conf)

        self.lbl_line_note = QLabel("–")
        self.lbl_line_note.setWordWrap(True)
        self.lbl_line_note.setProperty("role", "muted")
        lform.addRow("Note:", self.lbl_line_note)

        self.sp_break = QSpinBox()
        self.sp_break.setRange(0, 100000)
        self.sp_break.editingFinished.connect(self._on_break_edited)
        lform.addRow("Break (-):", self.sp_break)

        note_anchor_row = QHBoxLayout()
        self.lbl_note_anchor = QLabel("None")
        self.lbl_note_anchor.setProperty("role", "muted")
        btn_open_ai = QPushButton("AI Timing / Retime →")
        btn_open_ai.setProperty("role", "pill")
        btn_open_ai.clicked.connect(self.show_ai_tab)
        note_anchor_row.addWidget(self.lbl_note_anchor, 1)
        note_anchor_row.addWidget(btn_open_ai)
        lform.addRow("@Anchor:", note_anchor_row)

        v.addWidget(line_grp)
        v.addStretch(1)
        self._note_tab = tab
        idx_note = self.addTab(tab, "Note")
        self.setTabToolTip(idx_note, "Selected note & active line properties")

    # ---- Tab 2: Lines Navigator ------------------------------------------ #

    def _build_lines_tab(self) -> None:
        self.line_panel = LineListPanel(self)
        idx_lines = self.addTab(self.line_panel, "Lines")
        self.setTabToolTip(idx_lines, "Line navigator with search and All / Uncertain / Δ Pitch / Errors filters")

    # ---- Tab 3: Yass-style Lyrics ---------------------------------------- #

    def _build_lyrics_tab(self) -> None:
        self.lyrics_panel = YassLyricsPanel(self)
        self.lyrics_panel.selection_changed.connect(self.lyrics_selection_changed.emit)
        self.lyrics_panel.play_selection_requested.connect(self.play_selection_requested.emit)
        self.lyrics_panel.lyrics_edited.connect(self.lyrics_edited.emit)
        self.addTab(self.lyrics_panel, "Lyrics")

    # ---- Tab 3: Unified AI Workflow (Pitch, Timing, Retime, Batch, Models) #

    def _build_ai_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        # Pitch Detection + all its options right in one place
        pitch_grp = QGroupBox("Pitch Detection")
        pv = QVBoxLayout(pitch_grp)
        pv.setSpacing(6)

        self.lbl_audio_tracks = QLabel("Audio: –")
        self.lbl_audio_tracks.setProperty("role", "muted")
        self.lbl_audio_tracks.setWordWrap(True)
        pv.addWidget(self.lbl_audio_tracks)

        self.chk_postproc = QCheckBox("Post-processing (Key + Context GRU)")
        self.chk_postproc.setChecked(True)
        self.chk_rmvpe_timing = QCheckBox("RMVPE timing offset check")
        self.chk_rmvpe_timing.setChecked(True)
        self.chk_sep_vocals = QCheckBox("Separate vocals && save vocals.wav in song folder")
        self.chk_sep_vocals.setChecked(False)
        self.chk_sep_vocals.setToolTip(
            "Isolate vocals with the separation model if no #VOCALS / vocals.wav exists yet "
            "(slower; an existing vocals.wav in the song folder is always used automatically)"
        )
        for c in (self.chk_postproc, self.chk_rmvpe_timing, self.chk_sep_vocals):
            c.toggled.connect(lambda _checked=False: self.options_changed.emit())
            pv.addWidget(c)

        self.btn_ai_detect = QPushButton("Detect Pitches")
        self.btn_ai_detect.setProperty("role", "primary")
        self.btn_ai_detect.setToolTip("Run pitch detection on the open song using the options above")
        self.btn_ai_detect.clicked.connect(self.detect_pitches_requested.emit)
        pv.addWidget(self.btn_ai_detect)
        v.addWidget(pitch_grp)

        # Automatic Timing (From Lyrics & Cached @Anchor Retiming)
        time_grp = QGroupBox("Automatic Timing && @Anchor Retime")
        tv = QVBoxLayout(time_grp)
        tv.setSpacing(7)

        timing_desc = QLabel(
            "Create a full timed & pitch-detected song from audio + lyrics, "
            "or realign the current song quickly using @Anchor timestamps."
        )
        timing_desc.setWordWrap(True)
        timing_desc.setProperty("role", "muted")
        tv.addWidget(timing_desc)

        self.btn_ai_from_lyrics = QPushButton("Create from Audio File…")
        self.btn_ai_from_lyrics.setToolTip("Align lyrics to an audio file (TimingPipeline) and save vocals.wav in song folder")
        self.btn_ai_from_lyrics.clicked.connect(self.create_from_lyrics_requested.emit)
        tv.addWidget(self.btn_ai_from_lyrics)

        self.lbl_ai_line = QLabel("Active line: Line 1")
        self.lbl_ai_line.setProperty("role", "muted")
        tv.addWidget(self.lbl_ai_line)

        anchor_row = QHBoxLayout()
        anchor_row.setSpacing(4)
        self.ed_anchor = QLineEdit()
        self.ed_anchor.setPlaceholderText("e.g. 0:16.8")
        self.btn_set_anchor_here = QPushButton("Use Playhead")
        self.btn_set_anchor_here.setProperty("role", "pill")
        self.btn_set_anchor_here.setToolTip("Copy the current playhead timestamp into the @Anchor field for this line")
        self.btn_set_anchor_here.clicked.connect(self.set_anchor_at_playhead_requested.emit)
        self.btn_clear_anchor = QPushButton("×")
        self.btn_clear_anchor.setFixedWidth(26)
        self.btn_clear_anchor.setToolTip("Remove anchor on this line")
        self.btn_clear_anchor.clicked.connect(lambda: self.clear_line_anchor.emit(self._current_line_idx))
        anchor_row.addWidget(self.ed_anchor, 1)
        anchor_row.addWidget(self.btn_set_anchor_here)
        anchor_row.addWidget(self.btn_clear_anchor)
        tv.addLayout(anchor_row)

        self.btn_retime = QPushButton("Retime with Anchor (Cache)")
        self.btn_retime.setToolTip(
            "Realign all lines using cached audio analysis (~seconds) and keep Original Diff"
        )
        self.btn_retime.clicked.connect(self._on_retime_clicked)
        tv.addWidget(self.btn_retime)
        v.addWidget(time_grp)

        # Folder Batch & Accept New
        batch_grp = QGroupBox("Folder Batch")
        bh = QHBoxLayout(batch_grp)
        bh.setSpacing(6)
        btn_batch = QPushButton("Batch Folder…")
        btn_batch.setToolTip("Detect pitches or run DRC checks across a folder of songs")
        btn_batch.clicked.connect(self.batch_folder_requested.emit)
        btn_accept = QPushButton("Accept New…")
        btn_accept.setToolTip("Promote reviewed <name>_new.txt files with .bak backups")
        btn_accept.clicked.connect(self.accept_new_requested.emit)
        bh.addWidget(btn_batch)
        bh.addWidget(btn_accept)
        v.addWidget(batch_grp)

        # Models & Hardware (Offline)
        mdl_grp = QGroupBox("Models && Device (Offline)")
        mv = QVBoxLayout(mdl_grp)
        mv.setSpacing(5)
        self.lbl_gpu_device = QLabel("Device: CPU")
        self.lbl_gpu_device.setProperty("role", "muted")
        mv.addWidget(self.lbl_gpu_device)

        self._model_status_rows: List[Tuple[str, QLabel, QLabel]] = []
        for key, name, detail in (
            ("pitchnet", "pitchnet + context_gru", "Bundled • 2.1 MB"),
            ("cuenet", "cuenet + reranker", "Bundled • 9.6 MB"),
            ("rmvpe", "rmvpe.onnx", "Optional • 186 MB"),
            ("vocals", "Vocal Separation", "Optional • 32 MB"),
            ("lyrics", "ctc_lyrics.onnx", "Optional • 189 MB"),
        ):
            row = QHBoxLayout()
            lbl = QLabel(name)
            det = QLabel(detail)
            det.setProperty("role", "muted")
            dot = QLabel("✓")
            dot.setProperty("role", "badge-ok")
            row.addWidget(lbl)
            row.addStretch(1)
            row.addWidget(det)
            row.addWidget(dot)
            mv.addLayout(row)
            self._model_status_rows.append((key, det, dot))
        self.refresh_model_status()

        mdl_btns = QHBoxLayout()
        btn_models = QPushButton("Manage Models…")
        btn_models.clicked.connect(self.manage_models_requested.emit)
        btn_gpu = QPushButton("GPU…")
        btn_gpu.clicked.connect(self.graphics_card_requested.emit)
        mdl_btns.addWidget(btn_models, 2)
        mdl_btns.addWidget(btn_gpu, 1)
        mv.addLayout(mdl_btns)
        v.addWidget(mdl_grp)
        v.addStretch(1)

        scroll.setWidget(inner)
        self._ai_tab = scroll
        idx_ai = self.addTab(scroll, "AI")
        self.setTabToolTip(idx_ai, "Unified AI workflow: Pitch Detection, Timing, Anchors, Batch & Models")

    # ---- Tab 4: DRC (Hygiene & Issues) ----------------------------------- #

    def _build_hygiene_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        summary = QHBoxLayout()
        self.lbl_err_badge = QLabel("0 Errors")
        self.lbl_err_badge.setProperty("role", "badge-error")
        self.lbl_style_badge = QLabel("0 Style")
        self.lbl_style_badge.setProperty("role", "badge-warn")
        summary.addWidget(self.lbl_err_badge)
        summary.addWidget(self.lbl_style_badge)
        summary.addStretch(1)
        v.addLayout(summary)

        self.btn_autofix = QPushButton("Fix all fixable issues")
        self.btn_autofix.setProperty("role", "primary")
        self.btn_autofix.clicked.connect(self.autofix_requested.emit)
        v.addWidget(self.btn_autofix)

        self.chk_fix_all = QCheckBox("Apply DRC fixes automatically on Save")
        self.chk_fix_all.setChecked(False)
        v.addWidget(self.chk_fix_all)

        self.issue_list = QListWidget()
        self.issue_list.setWordWrap(True)
        self.issue_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.issue_list.itemClicked.connect(self._on_issue_item_clicked)
        v.addWidget(self.issue_list, 1)

        hint = QLabel("Click an issue to jump directly to the affected note or line.")
        hint.setWordWrap(True)
        hint.setProperty("role", "muted")
        v.addWidget(hint)

        self._hygiene_tab = tab
        idx = self.addTab(tab, "DRC")
        self.setTabToolTip(idx, "Design Rule Check (structure errors & style rules)")

    # ---- Tab 5: Song Headers --------------------------------------------- #

    def _build_song_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        # Headers
        hdr_grp = QGroupBox("UltraStar Headers")
        hform = QFormLayout(hdr_grp)
        hform.setSpacing(6)
        self._header_edits: Dict[str, QLineEdit] = {}
        for key, label in (
            ("#ARTIST", "Artist:"),
            ("#TITLE", "Title:"),
            ("#LANGUAGE", "Language:"),
            ("#GENRE", "Genre:"),
            ("#YEAR", "Year:"),
            ("#VERSION", "Format:"),
        ):
            ed = QLineEdit()
            ed.editingFinished.connect(lambda k=key, e=ed: self._on_header_edited(k, e.text()))
            hform.addRow(label, ed)
            self._header_edits[key] = ed

        self._audio_header_key = "#MP3"
        self._ed_audio = QLineEdit()
        self._ed_audio.editingFinished.connect(
            lambda: self._on_header_edited(self._audio_header_key, self._ed_audio.text())
        )
        hform.addRow("Audio:", self._ed_audio)

        ed_voc = QLineEdit()
        ed_voc.editingFinished.connect(lambda e=ed_voc: self._on_header_edited("#VOCALS", e.text()))
        hform.addRow("Vocals:", ed_voc)
        self._header_edits["#VOCALS"] = ed_voc

        self.sp_bpm = _CleanDoubleSpinBox()
        self.sp_bpm.setRange(1.0, 10000.0)
        self.sp_bpm.setDecimals(6)
        self.sp_bpm.setSingleStep(1.0)
        self._bpm_displayed: float = 120.0
        self._bpm_dirty: bool = False
        self.sp_bpm.valueChanged.connect(self._on_bpm_value_changed)
        self.sp_bpm.editingFinished.connect(self._on_bpm_edited)
        hform.addRow("#BPM:", self.sp_bpm)

        self.sp_gap = _CleanDoubleSpinBox()
        self.sp_gap.setRange(-600000.0, 3600000.0)
        self.sp_gap.setDecimals(3)
        self.sp_gap.setSingleStep(10.0)
        self.sp_gap.setSuffix(" ms")
        self._gap_displayed: float = 0.0
        self._gap_dirty: bool = False
        self.sp_gap.valueChanged.connect(self._on_gap_value_changed)
        self.sp_gap.editingFinished.connect(self._on_gap_edited)
        hform.addRow("#GAP:", self.sp_gap)
        v.addWidget(hdr_grp)

        # Media & Artwork (#COVER, #BACKGROUND, #VIDEO) with Browse / Clear and live previews
        media_grp = QGroupBox("Media && Artwork")
        mv = QVBoxLayout(media_grp)
        mv.setSpacing(8)
        self._media_status_lbls: Dict[str, QLabel] = {}
        self._media_previews: Dict[str, Tuple[QLabel, int, int]] = {}
        self._media_browse_btns: Dict[str, QPushButton] = {}
        self._media_clear_btns: Dict[str, QPushButton] = {}

        for key, label, placeholder, preview_size in (
            ("#COVER", "Cover Image (#COVER)", "e.g. cover.jpg", (44, 44)),
            ("#BACKGROUND", "Background Image (#BACKGROUND)", "e.g. background.png", (64, 36)),
            ("#VIDEO", "Video (#VIDEO)", "e.g. video.mp4", None),
        ):
            hdr_row = QHBoxLayout()
            hdr_row.setSpacing(6)
            lbl = QLabel(label)
            st = QLabel("Not set")
            st.setProperty("role", "muted")
            hdr_row.addWidget(lbl)
            hdr_row.addStretch(1)
            hdr_row.addWidget(st)
            mv.addLayout(hdr_row)
            self._media_status_lbls[key] = st

            ctrl_row = QHBoxLayout()
            ctrl_row.setSpacing(5)
            if preview_size is not None:
                pw, ph = preview_size
                prev = QLabel("–")
                prev.setFixedSize(pw, ph)
                prev.setAlignment(Qt.AlignmentFlag.AlignCenter)
                prev.setStyleSheet(
                    f"background-color: {COLORS['bg_base']}; border: 1px solid {COLORS['border']}; "
                    f"border-radius: 4px; color: {COLORS['text_muted']}; font-size: 10px;"
                )
                ctrl_row.addWidget(prev)
                self._media_previews[key] = (prev, pw, ph)

            ed = QLineEdit()
            ed.setPlaceholderText(placeholder)
            ed.editingFinished.connect(lambda k=key, e=ed: self._on_header_edited(k, e.text()))
            self._header_edits[key] = ed

            btn_browse = QPushButton("Browse…")
            btn_browse.setProperty("role", "pill")
            btn_browse.setToolTip(
                f"Pick a file for {key} (files outside the song folder are copied into the song folder)"
            )
            btn_browse.clicked.connect(lambda _checked=False, k=key: self.browse_media_requested.emit(k))
            self._media_browse_btns[key] = btn_browse

            btn_clear = QPushButton("×")
            btn_clear.setFixedWidth(26)
            btn_clear.setToolTip(f"Remove {key} header")
            btn_clear.clicked.connect(lambda _checked=False, k=key: self._on_header_edited(k, ""))
            self._media_clear_btns[key] = btn_clear

            ctrl_row.addWidget(ed, 1)
            ctrl_row.addWidget(btn_browse)
            ctrl_row.addWidget(btn_clear)
            mv.addLayout(ctrl_row)

        media_hint = QLabel(
            "Files outside the song folder are copied into the song folder using relative UltraStar paths "
            "(e.g. cover.jpg, background.png)."
        )
        media_hint.setWordWrap(True)
        media_hint.setProperty("role", "muted")
        mv.addWidget(media_hint)
        v.addWidget(media_grp)
        v.addStretch(1)

        scroll.setWidget(inner)
        self._song_tab = scroll
        self.addTab(scroll, "Song")

    def focus_header_field(self, key: str) -> None:
        """Switch to the Song tab and focus the given UltraStar header edit field if present."""
        self.show_song_tab()
        ed = self._header_edits.get(key.upper())
        if ed is not None:
            ed.setFocus()
            ed.selectAll()

    def refresh_model_status(
        self,
        *,
        rmvpe_model: Optional[str] = None,
        vocal_model: Optional[str] = None,
        use_rmvpe: bool = True,
    ) -> None:
        """Update the AI tab's model, device, and model-dependent checkbox states from local files."""
        import os

        if not use_rmvpe:
            rmvpe_path = None
        elif rmvpe_model and os.path.isfile(rmvpe_model):
            rmvpe_path = rmvpe_model
        else:
            rmvpe_path = rmvpe_mod.default_model_path()

        if vocal_model and os.path.isfile(vocal_model):
            vocals_path = vocal_model
        else:
            vocals_path = default_vocal_path()

        ctc_path = default_ctc_path()
        rmvpe_ok = bool(rmvpe_path)
        vocals_ok = bool(vocals_path)
        lyrics_ok = bool(ctc_path and os.path.isfile(ctc_path + ".json"))
        mb = {k: sum(f.size for f in files) / 1e6 for k, files in model_download.MODELS.items()}
        rmvpe_label = (
            "Disabled (--no-rmvpe)"
            if not use_rmvpe
            else f"{'Installed' if rmvpe_ok else 'Not installed'} • {mb['rmvpe']:.0f} MB"
        )
        status_map = {
            "pitchnet": (True, "Bundled • 2.1 MB"),
            "cuenet": (True, "Bundled • 9.6 MB"),
            "rmvpe": (rmvpe_ok, rmvpe_label),
            "vocals": (vocals_ok, f"{'Installed' if vocals_ok else 'Not installed'} • {mb['vocals']:.0f} MB"),
            "lyrics": (lyrics_ok, f"{'Installed' if lyrics_ok else 'Not installed'} • {mb['lyrics']:.0f} MB"),
        }
        for key, det, dot in self._model_status_rows:
            ok, text = status_map[key]
            det.setText(text)
            dot.setText("✓" if ok else "!")
            dot.setProperty("role", "badge-ok" if ok else "badge-warn")
            dot.style().unpolish(dot)
            dot.style().polish(dot)

        # Gate RMVPE & Vocal Separation checkboxes on actual model availability
        prev_rmvpe = self._rmvpe_model_available
        self._rmvpe_model_available = rmvpe_ok
        self.chk_rmvpe_timing.blockSignals(True)
        self.chk_rmvpe_timing.setEnabled(rmvpe_ok)
        if not rmvpe_ok:
            self.chk_rmvpe_timing.setChecked(False)
            self.chk_rmvpe_timing.setToolTip(
                "RMVPE disabled via --no-rmvpe"
                if not use_rmvpe
                else "Requires rmvpe.onnx – install it via 'Manage Models…' below"
            )
        else:
            if prev_rmvpe is False:
                self.chk_rmvpe_timing.setChecked(True)
            self.chk_rmvpe_timing.setToolTip(
                "Check & compensate global timing offset between notes and audio using RMVPE"
            )
        self.chk_rmvpe_timing.blockSignals(False)

        self._vocals_model_available = vocals_ok
        self.chk_sep_vocals.blockSignals(True)
        self.chk_sep_vocals.setEnabled(vocals_ok)
        if not vocals_ok:
            self.chk_sep_vocals.setChecked(False)
            self.chk_sep_vocals.setToolTip(
                "Requires the Vocal Separation model (SC-Former / Demucs) – install it via 'Manage Models…' below"
            )
        else:
            self.chk_sep_vocals.setToolTip(
                "Isolate vocals with the separation model if no #VOCALS / vocals.wav exists yet "
                "(slower; an existing vocals.wav in the song folder is always used automatically)"
            )
        self.chk_sep_vocals.blockSignals(False)

        if onnx_providers.gpu_available():
            dev_txt = "Device: NVIDIA CUDA GPU"
        else:
            installed_paths = [p for p in (rmvpe_path, vocals_path, ctc_path) if p]
            st = webgpu.status(installed_paths)
            if st == webgpu.ON:
                dev_txt = f"Device: WebGPU ({webgpu.tested_card()})"
            elif st == webgpu.CHANGED:
                dev_txt = "Device: CPU (GPU re-test needed)"
            else:
                dev_txt = "Device: CPU"
        self.lbl_gpu_device.setText(dev_txt)

    # ---- Refresh methods ------------------------------------------------- #

    def refresh(
        self,
        project: SongProject,
        selected_note_id: Optional[int],
        active_line: int,
        issues: List[HygieneIssue],
        *,
        selected_note_ids: Optional[Sequence[int]] = None,
        scroll_lyrics: bool = False,
    ) -> None:
        self._project = project
        self._current_note_id = selected_note_id
        self._current_line_idx = active_line
        self._issues = issues
        sel_ids = (
            list(selected_note_ids)
            if selected_note_ids is not None
            else ([selected_note_id] if selected_note_id is not None else [])
        )
        self._updating = True
        try:
            self._refresh_note_section(project, selected_note_id, len(sel_ids))
            self._refresh_line_section(project, active_line)
            self._refresh_hygiene_section(issues)
            self._refresh_song_section(project)
            self.lyrics_panel.refresh(
                project,
                issues,
                sel_ids,
                scroll_to_selection=scroll_lyrics,
            )
        finally:
            self._updating = False

    def _refresh_note_section(
        self, project: SongProject, note_id: Optional[int], selected_count: int = 1
    ) -> None:
        self._note_grp.setTitle(
            f"Selected Note (1 of {selected_count} selected)"
            if selected_count > 1
            else "Selected Note"
        )
        note = project.note_by_id(note_id) if note_id is not None else None
        enabled = note is not None
        for w in (self.ed_text, self.cb_kind, self.sp_start, self.sp_dur, self.sp_pitch):
            w.setEnabled(enabled)
        if note is None:
            self.ed_text.setText("")
            self.lbl_pitch_name.setText("–")
            self.lbl_rmvpe.setText("–")
            self.btn_apply_rmvpe.setEnabled(False)
            self.lbl_no_cands.setText("–")
            self.lbl_no_cands.setVisible(True)
            for slot, b in enumerate(self._cand_btns):
                b.setVisible(False)
                self._candidate_pitches[slot] = None
            self.lbl_orig.setText("–")
            self.btn_revert_orig.setEnabled(False)
            return

        self.ed_text.setText(note.text)
        idx = self.cb_kind.findData(note.kind)
        if idx >= 0:
            self.cb_kind.setCurrentIndex(idx)
        self.sp_start.setValue(note.start)
        self.sp_dur.setValue(max(1, note.duration))
        self.sp_pitch.setValue(note.pitch)
        self.lbl_pitch_name.setText(f"{pitch_to_name(note.pitch)} ({note.pitch})")

        if note.rmvpe_pitch is not None:
            rmvpe_int = int(round(note.rmvpe_pitch))
            diff = note.rmvpe_pitch - note.pitch
            self.lbl_rmvpe.setText(f"{pitch_to_name(rmvpe_int)} ({note.rmvpe_pitch:+.1f} st, Δ {diff:+.1f})")
            self.btn_apply_rmvpe.setEnabled(abs(diff) >= 0.45)
        else:
            self.lbl_rmvpe.setText("Not available")
            self.btn_apply_rmvpe.setEnabled(False)

        if note.has_pitch_candidates:
            self.lbl_no_cands.setVisible(False)
            top3 = [
                (cp, pr)
                for idx, (cp, pr) in enumerate(note.pitch_candidates[:3])
                if idx == 0 or pr >= MIN_CANDIDATE_PROB
            ]
            for slot, b in enumerate(self._cand_btns):
                if slot < len(top3):
                    cand_p, prob = top3[slot]
                    pct_txt = format_prob_pct(prob)
                    self._candidate_pitches[slot] = cand_p
                    b.blockSignals(True)
                    b.setText(f"{pitch_to_name(cand_p)} {pct_txt}")
                    b.setChecked(cand_p == note.pitch)
                    extra = " (all other pitch classes <1%)" if len(top3) == 1 else ""
                    b.setToolTip(
                        f"Candidate #{slot + 1}: {pitch_to_name(cand_p)} (UltraStar {cand_p}) – "
                        f"{pct_txt} probability (key {slot + 1}){extra}"
                    )
                    b.setVisible(True)
                    b.blockSignals(False)
                else:
                    self._candidate_pitches[slot] = None
                    b.setVisible(False)
        else:
            self.lbl_no_cands.setText("Not analyzed")
            self.lbl_no_cands.setVisible(True)
            for slot, b in enumerate(self._cand_btns):
                self._candidate_pitches[slot] = None
                b.setVisible(False)

        if note.pitch_changed and note.original_pitch is not None:
            self.lbl_orig.setText(f"{pitch_to_name(note.original_pitch)} ({note.original_pitch}) → {pitch_to_name(note.pitch)}")
            self.btn_revert_orig.setEnabled(True)
        else:
            self.lbl_orig.setText("Unchanged")
            self.btn_revert_orig.setEnabled(False)

    def _refresh_line_section(self, project: SongProject, line_idx: int) -> None:
        if not (0 <= line_idx < len(project.lines)):
            self.lbl_line_conf.setText("–")
            self.lbl_line_conf.setProperty("role", "muted")
            self.lbl_line_conf.style().unpolish(self.lbl_line_conf)
            self.lbl_line_conf.style().polish(self.lbl_line_conf)
            self.lbl_line_note.setText("No song loaded" if project.is_empty else "–")
            self.sp_break.setEnabled(False)
            self.sp_break.setValue(0)
            self.ed_anchor.setText("")
            self.ed_anchor.setPlaceholderText("e.g. 0:16.8")
            self.lbl_note_anchor.setText("–")
            self.lbl_ai_line.setText("Active line: –")
            self.lbl_audio_tracks.setText(
                "No song loaded (open an UltraStar .txt file or use Create from Audio File…)"
                if project.is_empty
                else "No local audio file linked (#MP3 / #AUDIO)"
            )
            return
        line = project.lines[line_idx]
        if line.risk is None:
            self.lbl_line_conf.setText("Not analyzed")
            self.lbl_line_conf.setProperty("role", "muted")
        elif line.risk >= RISK_LIMIT:
            self.lbl_line_conf.setText(f"Uncertain ({int(line.risk * 100)}% risk)")
            self.lbl_line_conf.setProperty("role", "badge-warn")
        else:
            self.lbl_line_conf.setText(f"Confident ({int((1 - line.risk) * 100)}%)")
            self.lbl_line_conf.setProperty("role", "badge-ok")
        self.lbl_line_conf.style().unpolish(self.lbl_line_conf)
        self.lbl_line_conf.style().polish(self.lbl_line_conf)

        default_hint = (
            "No timing/pitch analysis available yet"
            if line.risk is None
            else "No issues"
        )
        self.lbl_line_note.setText(line.status_note or default_hint)
        self.sp_break.setEnabled(line.index > 0)
        self.sp_break.setValue(line.break_beat if line.break_beat is not None else 0)

        if line.anchor_ms is not None:
            anchor_str = format_time(line.anchor_ms)
            self.ed_anchor.setText(anchor_str)
            self.lbl_note_anchor.setText(f"@{anchor_str}")
        else:
            b0, _ = project.line_beat_range(line.index)
            self.ed_anchor.setText("")
            self.ed_anchor.setPlaceholderText(f"Current: {format_time(project.beat_to_ms(b0))}")
            self.lbl_note_anchor.setText("None")

        # Update AI tab's active line & audio track summary
        conf_suffix = (
            f" • ⚠ {int(line.risk * 100)}% risk"
            if (line.risk is not None and line.risk >= RISK_LIMIT)
            else ""
        )
        self.lbl_ai_line.setText(f"Active line: Line {line.index + 1}{conf_suffix}")
        import os

        mix_ok = bool(project.analysis.audio_mix_path and os.path.isfile(project.analysis.audio_mix_path))
        voc_path = project.analysis.audio_vocals_path
        voc_ok = bool(voc_path and os.path.isfile(voc_path))
        if mix_ok and voc_ok:
            self.lbl_audio_tracks.setText(
                f"✓ Mix + {os.path.basename(voc_path)} ready (both used automatically)"
            )
        elif mix_ok:
            self.lbl_audio_tracks.setText("Mix audio ready (no vocals.wav in song folder yet)")
        elif voc_ok:
            self.lbl_audio_tracks.setText(f"Vocals audio ready ({os.path.basename(voc_path)})")
        else:
            self.lbl_audio_tracks.setText("No local audio file linked (#MP3 / #AUDIO)")

    def _refresh_hygiene_section(self, issues: List[HygieneIssue]) -> None:
        is_empty = self._project is not None and self._project.is_empty
        errs = [i for i in issues if i.severity == "error"]
        styles = [i for i in issues if i.severity == "style"]
        fixable = [i for i in issues if i.fixable]

        self.lbl_err_badge.setText(f"{len(errs)} Error" if len(errs) == 1 else f"{len(errs)} Errors")
        self.lbl_style_badge.setText(f"{len(styles)} Style hint" if len(styles) == 1 else f"{len(styles)} Style hints")
        self.btn_autofix.setEnabled(bool(fixable))
        self.btn_autofix.setText(
            f"Fix all {len(fixable)} fixable issues" if fixable else "No auto-fixes needed"
        )
        hygiene_idx = self.indexOf(self._hygiene_tab)
        if hygiene_idx >= 0:
            if is_empty:
                self.setTabText(hygiene_idx, "DRC")
            else:
                self.setTabText(hygiene_idx, f"DRC ({len(issues)})" if issues else "DRC ✓")

        issues_sig = (
            is_empty,
            tuple((i.severity, i.kind, i.message, i.fixable, i.fix_category) for i in issues),
        )
        if issues_sig == self._issues_sig:
            return
        self._issues_sig = issues_sig

        self.issue_list.clear()
        if is_empty:
            hint = QListWidgetItem("Open a song to run DRC structure and style checks.")
            hint.setForeground(QColor(COLORS["text_muted"]))
            self.issue_list.addItem(hint)
            return
        if not issues:
            ok = QListWidgetItem("✓ No structure or style issues found.")
            ok.setForeground(QColor("#86efac"))
            self.issue_list.addItem(ok)
            return

        for idx, issue in enumerate(issues):
            prefix = "● ERROR" if issue.severity == "error" else "▲ STYLE"
            if issue.fixable:
                fix_tag = f"  [Auto-Fix: {issue.fix_category}]" if issue.fix_category else "  [Auto-Fix]"
            else:
                fix_tag = ""
            item = QListWidgetItem(f"{prefix}{fix_tag}\n{issue.message}")
            item.setData(Qt.ItemDataRole.UserRole, idx)
            item.setForeground(QColor("#fca5a5" if issue.severity == "error" else "#fde68a"))
            self.issue_list.addItem(item)

    def _refresh_song_section(self, project: SongProject) -> None:
        for key, ed in self._header_edits.items():
            ed.setText(project.headers.get(key, ""))
            ed.setCursorPosition(0)
        if project.version_major >= 2 or "#AUDIO" in project.headers:
            self._audio_header_key = "#AUDIO"
        else:
            self._audio_header_key = "#MP3"
        self._ed_audio.setText(project.headers.get(self._audio_header_key, ""))
        self._ed_audio.setCursorPosition(0)
        self.sp_bpm.setValue(project.bpm)
        self._bpm_displayed = self.sp_bpm.value()
        self._bpm_dirty = False
        self.sp_gap.setValue(project.gap_ms)
        self._gap_displayed = self.sp_gap.value()
        self._gap_dirty = False

        has_song = not project.is_empty
        for key in ("#COVER", "#BACKGROUND", "#VIDEO"):
            val = project.headers.get(key, "").strip()
            self._media_browse_btns[key].setEnabled(has_song)
            self._media_clear_btns[key].setEnabled(bool(val))
            st = self._media_status_lbls[key]
            resolved = resolve_header_media_path(project, key) if val else None
            if not val:
                st.setText("Not set")
                st.setProperty("role", "muted")
            elif resolved:
                st.setText("✓ Found")
                st.setProperty("role", "badge-ok")
            else:
                st.setText("⚠ File not found")
                st.setProperty("role", "badge-warn")
            st.style().unpolish(st)
            st.style().polish(st)

            if key in self._media_previews:
                prev, pw, ph = self._media_previews[key]
                mtime = 0.0
                if resolved:
                    try:
                        mtime = os.path.getmtime(resolved)
                    except OSError:
                        mtime = 0.0
                cache_key = (resolved, mtime, val)
                if self._media_preview_cache.get(key) == cache_key:
                    continue
                self._media_preview_cache[key] = cache_key
                pm = QPixmap(resolved) if resolved else QPixmap()
                if not pm.isNull():
                    prev.setPixmap(
                        pm.scaled(
                            pw - 2,
                            ph - 2,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                    prev.setText("")
                else:
                    prev.setPixmap(QPixmap())
                    prev.setText("⚠" if val else "–")

    # ---- Signal handlers ------------------------------------------------- #

    def _commit_note_fields(self) -> None:
        if self._updating or self._project is None or self._current_note_id is None:
            return
        note = self._project.note_by_id(self._current_note_id)
        if note is None:
            return
        old_state = (note.start, note.duration, note.pitch, note.kind, note.text)
        new_state = (
            self.sp_start.value(),
            self.sp_dur.value(),
            self.sp_pitch.value(),
            str(self.cb_kind.currentData()),
            self.ed_text.text(),
        )
        if new_state != old_state:
            self.note_property_changed.emit(note.id, old_state, new_state, "Edit note in Inspector")

    def _on_candidate_slot_clicked(self, slot: int) -> None:
        if self._updating or self._current_note_id is None:
            return
        cand_pitch = self._candidate_pitches[slot]
        if cand_pitch is not None:
            self.apply_candidate_pitch.emit(self._current_note_id, cand_pitch)

    def _on_break_edited(self) -> None:
        if self._updating:
            return
        self.linebreak_changed.emit(self._current_line_idx, self.sp_break.value())

    def _on_retime_clicked(self) -> None:
        if self._project is None:
            return
        raw = self.ed_anchor.text().strip().lstrip("@")
        ms: Optional[float] = None
        if raw:
            try:
                if ":" in raw:
                    m, s = raw.split(":", 1)
                    ms = (int(m) * 60 + float(s.replace(",", "."))) * 1000.0
                else:
                    ms = float(raw.replace(",", ".")) * 1000.0
            except ValueError:
                ms = None
        if ms is None:
            b0, _ = self._project.line_beat_range(self._current_line_idx)
            ms = self._project.beat_to_ms(b0)
        self.retime_with_anchor.emit(self._current_line_idx, ms)

    def _on_issue_item_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is None or not (0 <= idx < len(self._issues)):
            return
        issue = self._issues[idx]
        self.issue_clicked.emit(issue.line_index, issue.note_id)

    def _on_header_edited(self, key: str, value: str) -> None:
        if self._updating:
            return
        if self._project is not None and value.strip() == self._project.headers.get(key, "").strip():
            return
        self.header_changed.emit(key, value)

    def _on_bpm_value_changed(self, _val: float) -> None:
        if not self._updating:
            self._bpm_dirty = True

    def _on_gap_value_changed(self, _val: float) -> None:
        if not self._updating:
            self._gap_dirty = True

    def _on_bpm_edited(self) -> None:
        if self._updating or not self._bpm_dirty:
            return
        val = self.sp_bpm.value()
        self._bpm_dirty = False
        if math.isclose(val, self._bpm_displayed, rel_tol=0.0, abs_tol=1e-9):
            return
        self._bpm_displayed = val
        self.bpm_changed.emit(val)

    def _on_gap_edited(self) -> None:
        if self._updating or not self._gap_dirty:
            return
        val = self.sp_gap.value()
        self._gap_dirty = False
        if math.isclose(val, self._gap_displayed, rel_tol=0.0, abs_tol=1e-9):
            return
        self._gap_displayed = val
        self.gap_changed.emit(val)

    def _on_bpm_gap_edited(self) -> None:
        if self._updating:
            return
        self.bpm_gap_changed.emit(self.sp_bpm.value(), self.sp_gap.value())


# --------------------------------------------------------------------------- #
# Bottom Transport, Playback Mix, Zoom & Job Progress Bar
# --------------------------------------------------------------------------- #

def _make_metronome_icon(color_hex: str, tilt: float = 1.0) -> QIcon:
    """Draw a crisp 14x14 monochrome vector metronome icon (trapezoid body + pendulum)."""
    pm = QPixmap(14, 14)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    col = QColor(color_hex)
    p.setPen(QPen(col, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    # Metronome body (trapezoid)
    body = QPolygonF([QPointF(2.5, 12.2), QPointF(11.5, 12.2), QPointF(8.9, 2.0), QPointF(5.1, 2.0)])
    p.drawPolygon(body)
    # Base tick line
    p.drawLine(QPointF(3.8, 9.8), QPointF(10.2, 9.8))
    # Pendulum arm (tilts right or left on beat pulse)
    tip_x = 7.0 + 4.0 * tilt
    p.drawLine(QPointF(7.0, 10.6), QPointF(tip_x, 3.0))
    # Pendulum weight
    wx = 7.0 + 2.4 * tilt
    p.setBrush(col)
    p.drawEllipse(QPointF(wx, 5.8), 1.3, 1.3)
    p.end()
    return QIcon(pm)


class SpeedSlider(QSlider):
    """Playback speed slider (0.25×..2.00×) with magnetic detents at 0.5×, 0.75×, 1×, and 1.25×."""

    MIN_PCT = 25
    MAX_PCT = 200
    SNAP_VALUES: Tuple[int, ...] = (50, 75, 100, 125)
    SNAP_RADIUS: int = 5
    COARSE_STEP: int = 5

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(self.MIN_PCT, self.MAX_PCT)
        self.setSingleStep(self.COARSE_STEP)
        self.setPageStep(25)
        self.setValue(100)
        self.setFixedWidth(96)
        self.setFixedHeight(26)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(
            "Playback speed (0.25× – 2.0×) • Snaps to 0.5×, 0.75×, 1×, 1.25×\n"
            "Hold Shift for fine 1% steps • Double-click to reset to 1×"
        )
        self._dragging = False

    @classmethod
    def snap_pct(cls, raw_pct: float, *, fine: bool = False) -> int:
        """Apply magnetic detents at presets (unless `fine=True` via Shift) and clamp to [25, 200]."""
        clamped = max(float(cls.MIN_PCT), min(float(cls.MAX_PCT), float(raw_pct)))
        if fine:
            return int(round(clamped))
        for target in cls.SNAP_VALUES:
            if abs(clamped - target) <= cls.SNAP_RADIUS:
                return target
        stepped = int(round(clamped / cls.COARSE_STEP) * cls.COARSE_STEP)
        return max(cls.MIN_PCT, min(cls.MAX_PCT, stepped))

    def rate(self) -> float:
        return self.value() / 100.0

    def set_rate(self, rate: float) -> None:
        pct = max(self.MIN_PCT, min(self.MAX_PCT, int(round(rate * 100.0))))
        self.setValue(pct)

    def _x_to_raw_pct(self, x: float) -> float:
        margin = 6.0
        span = max(1.0, self.width() - 2.0 * margin)
        frac = max(0.0, min(1.0, (x - margin) / span))
        return self.MIN_PCT + frac * (self.MAX_PCT - self.MIN_PCT)

    def _pct_to_x(self, pct: int) -> float:
        margin = 6.0
        span = max(1.0, self.width() - 2.0 * margin)
        frac = (pct - self.MIN_PCT) / float(self.MAX_PCT - self.MIN_PCT)
        return margin + frac * span

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.setValue(self.snap_pct(self._x_to_raw_pct(event.position().x()), fine=fine))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.setValue(self.snap_pct(self._x_to_raw_pct(event.position().x()), fine=fine))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setValue(100)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta == 0:
            return
        step = 1 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else self.COARSE_STEP
        nxt = self.value() + (step if delta > 0 else -step)
        self.setValue(max(self.MIN_PCT, min(self.MAX_PCT, nxt)))
        event.accept()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        y_bot = self.height() - 1
        for snap in self.SNAP_VALUES:
            x = int(round(self._pct_to_x(snap)))
            is_unity = snap == 100
            col = QColor(COLORS["accent"] if is_unity else COLORS["border_strong"])
            p.setPen(QPen(col, 1.5 if is_unity else 1.0))
            tick_h = 5 if is_unity else 3
            p.drawLine(x, y_bot - tick_h, x, y_bot)
        p.end()


class TransportBar(QFrame):
    """Yass-style playback bar with Audio mix, MIDI & Metronome toggles, zoom, and job progress."""

    play_toggle_requested = Signal()
    stop_requested = Signal()
    rewind_line_requested = Signal()
    play_before_requested = Signal()
    play_page_requested = Signal()
    play_after_requested = Signal()
    audio_source_changed = Signal(str)
    midi_toggled = Signal(bool)
    metronome_toggled = Signal(bool)
    speed_changed = Signal(float)
    hzoom_changed = Signal(int)
    vzoom_changed = Signal(int)
    fit_line_requested = Signal()
    cancel_job_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("role", "transport")
        self.setFixedHeight(50)

        h = QHBoxLayout(self)
        h.setContentsMargins(10, 6, 10, 6)
        h.setSpacing(6)

        # Playback controls (Yass shortcuts B / Space / P / N)
        self.btn_rewind = QPushButton("⏮")
        self.btn_rewind.setToolTip("Jump to line start")
        self.btn_rewind.setFixedWidth(32)
        self.btn_rewind.clicked.connect(self.rewind_line_requested.emit)

        self.btn_before = QPushButton("B")
        self.btn_before.setToolTip("Play before selection (B; Shift+B: MIDI; Ctrl+B: Audio + MIDI)")
        self.btn_before.setFixedWidth(30)
        self.btn_before.clicked.connect(self.play_before_requested.emit)

        self.btn_play = QPushButton("▶  Play")
        self.btn_play.setProperty("role", "primary")
        self.btn_play.setToolTip("Play / Pause from playhead (Space plays selection; Shift+Space: MIDI; Ctrl+Space: Audio + MIDI)")
        self.btn_play.setMinimumWidth(82)
        self.btn_play.clicked.connect(self.play_toggle_requested.emit)

        self.btn_page = QPushButton("P")
        self.btn_page.setToolTip("Play entire line (P; Shift+P: MIDI; Ctrl+P: Audio + MIDI)")
        self.btn_page.setFixedWidth(30)
        self.btn_page.clicked.connect(self.play_page_requested.emit)

        self.btn_after = QPushButton("N")
        self.btn_after.setToolTip("Play after selection (N; Shift+N: MIDI; Ctrl+N: Audio + MIDI)")
        self.btn_after.setFixedWidth(30)
        self.btn_after.clicked.connect(self.play_after_requested.emit)

        self.btn_stop = QPushButton("⏹")
        self.btn_stop.setToolTip("Stop")
        self.btn_stop.setFixedWidth(32)
        self.btn_stop.clicked.connect(self.stop_requested.emit)

        for b in (self.btn_rewind, self.btn_before, self.btn_play, self.btn_page, self.btn_after, self.btn_stop):
            h.addWidget(b)

        # Time & beat readout
        self.clock_lbl = QLabel("0:01.80 / 0:48.00   •   Beat 0")
        self.clock_lbl.setStyleSheet(
            f"font-family: 'JetBrains Mono', 'Cascadia Mono', monospace; "
            f"color: {COLORS['text_primary']}; padding: 0 8px;"
        )
        h.addWidget(self.clock_lbl)

        h.addWidget(self._vsep())

        # Audio source XOR segmented buttons (Mix / Vocals / Mute), MIDI & Metronome toggles
        h.addWidget(QLabel("Audio:"))
        self._audio_source: str = "vocals"
        self._audio_group = QButtonGroup(self)
        self._audio_group.setExclusive(True)
        self._audio_buttons: Dict[str, QPushButton] = {}

        audio_seg = QWidget()
        al = QHBoxLayout(audio_seg)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(0)
        for idx, (src_key, label, tip) in enumerate((
            ("mix", "Mix", "Play full song mix audio"),
            ("vocals", "Vocals", "Play isolated vocals track"),
            ("mute", "Mute", "Mute audio track (MIDI / Metronome only)"),
        )):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(src_key == self._audio_source)
            btn.setToolTip(tip)
            if idx == 0:
                radii = "border-top-left-radius: 5px; border-bottom-left-radius: 5px; border-top-right-radius: 0; border-bottom-right-radius: 0;"
                extra_border = ""
            elif idx == 1:
                radii = "border-radius: 0;"
                extra_border = "margin-left: -1px;"
            else:
                radii = "border-top-left-radius: 0; border-bottom-left-radius: 0; border-top-right-radius: 5px; border-bottom-right-radius: 5px;"
                extra_border = "margin-left: -1px;"
            checked_qss = (
                "background-color: #3f1d24; border-color: #ef4444; color: #fecaca;"
                if src_key == "mute"
                else f"background-color: {COLORS['accent_soft']}; border-color: {COLORS['accent']}; color: #ffffff;"
            )
            btn.setStyleSheet(
                f"QPushButton {{ padding: 4px 8px; {radii} {extra_border} }}"
                f"QPushButton:checked {{ {checked_qss} }}"
            )
            btn.clicked.connect(lambda checked=False, k=src_key: self._on_audio_btn_clicked(k))
            self._audio_group.addButton(btn)
            al.addWidget(btn)
            self._audio_buttons[src_key] = btn
        h.addWidget(audio_seg)

        self.btn_midi = QPushButton("♪ MIDI")
        self.btn_midi.setCheckable(True)
        self.btn_midi.setChecked(False)
        self.btn_midi.setToolTip("Toggle MIDI reference note playback (I)")
        self.btn_midi.toggled.connect(self.midi_toggled.emit)
        h.addWidget(self.btn_midi)

        self._metro_icon_idle = _make_metronome_icon(COLORS["text_primary"], tilt=1.0)
        self._metro_icon_left = _make_metronome_icon("#ffffff", tilt=-1.0)
        self._metro_icon_right = _make_metronome_icon("#ffffff", tilt=1.0)
        self._metro_icon_downbeat = _make_metronome_icon(COLORS["warning"], tilt=1.0)
        self._metro_side = 1
        self._metro_reset_timer = QTimer(self)
        self._metro_reset_timer.setSingleShot(True)
        self._metro_reset_timer.setInterval(95)
        self._metro_reset_timer.timeout.connect(self._reset_metronome_icon)

        self.btn_metronome = QPushButton("Metronome")
        self.btn_metronome.setIcon(self._metro_icon_idle)
        self.btn_metronome.setIconSize(QSize(14, 14))
        self.btn_metronome.setCheckable(True)
        self.btn_metronome.setChecked(False)
        self.btn_metronome.setToolTip("Toggle beat metronome click during playback (K)")
        self.btn_metronome.toggled.connect(self.metronome_toggled.emit)
        h.addWidget(self.btn_metronome)

        self.sl_speed = SpeedSlider(self)
        self.sl_speed.valueChanged.connect(self._on_speed_slider_changed)
        h.addWidget(self.sl_speed)

        self.ed_speed = QLineEdit("1×")
        self.ed_speed.setFixedWidth(52)
        self.ed_speed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ed_speed.setStyleSheet(
            f"QLineEdit {{ font-family: 'JetBrains Mono', 'Cascadia Mono', monospace; "
            f"font-size: 11px; border-radius: 10px; padding: 2px 4px; "
            f"background-color: {COLORS['bg_surface']}; }}"
        )
        self.ed_speed.setToolTip(
            "Playback speed (0.25× – 2×) – type a value (e.g. 0.8, 0.85x, 120%) and press Enter\n"
            "Double-click the slider to reset to 1×"
        )
        self.ed_speed.editingFinished.connect(self._on_speed_text_committed)
        self.ed_speed.installEventFilter(self)
        h.addWidget(self.ed_speed)

        h.addWidget(self._vsep())

        # Zoom controls
        h.addWidget(QLabel("Zoom:"))
        self.sl_hzoom = QSlider(Qt.Orientation.Horizontal)
        self.sl_hzoom.setRange(1, 50)
        self.sl_hzoom.setValue(14)
        self.sl_hzoom.setFixedWidth(64)
        self.sl_hzoom.setToolTip("Horizontal zoom (Ctrl + Wheel)")
        self.sl_hzoom.valueChanged.connect(self.hzoom_changed.emit)
        h.addWidget(self.sl_hzoom)

        self.sl_vzoom = QSlider(Qt.Orientation.Horizontal)
        self.sl_vzoom.setRange(8, 40)
        self.sl_vzoom.setValue(22)
        self.sl_vzoom.setFixedWidth(48)
        self.sl_vzoom.setToolTip("Vertical zoom (Ctrl + Shift + Wheel)")
        self.sl_vzoom.valueChanged.connect(self.vzoom_changed.emit)
        h.addWidget(self.sl_vzoom)

        self.btn_fit = QPushButton("Fit line")
        self.btn_fit.setProperty("role", "pill")
        self.btn_fit.clicked.connect(self.fit_line_requested.emit)
        h.addWidget(self.btn_fit)

        # Inline job progress (shown during active background jobs)
        self.job_box = QWidget()
        jl = QHBoxLayout(self.job_box)
        jl.setContentsMargins(0, 0, 0, 0)
        jl.setSpacing(6)
        jl.addStretch(1)
        self.job_lbl = QLabel("")
        self.job_lbl.setProperty("role", "muted")
        self.job_lbl.setMinimumWidth(80)
        self.job_bar = QProgressBar()
        self.job_bar.setFixedWidth(88)
        self.btn_cancel_job = QPushButton("Stop")
        self.btn_cancel_job.setProperty("role", "pill")
        self.btn_cancel_job.clicked.connect(self.cancel_job_requested.emit)
        jl.addWidget(self.job_lbl)
        jl.addWidget(self.job_bar)
        jl.addWidget(self.btn_cancel_job)
        self.job_box.setVisible(False)
        h.addWidget(self.job_box, 1)

        self.status_lbl = QLabel("Ready  •  No song loaded")
        self.status_lbl.setProperty("role", "muted")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.status_lbl.setMinimumWidth(0)
        self.status_lbl.setSizePolicy(
            self.status_lbl.sizePolicy().horizontalPolicy().Ignored,
            self.status_lbl.sizePolicy().verticalPolicy(),
        )
        h.addWidget(self.status_lbl, 1)

    @staticmethod
    def _vsep() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setStyleSheet(f"color: {COLORS['border']};")
        return line

    def set_playing(self, playing: bool) -> None:
        self.btn_play.setText("⏸  Pause" if playing else "▶  Play")
        if not playing:
            self._metro_reset_timer.stop()
            self._reset_metronome_icon()

    def _on_audio_btn_clicked(self, src_key: str) -> None:
        if src_key == self._audio_source:
            return
        self._audio_source = src_key
        self.audio_source_changed.emit(src_key)

    def set_audio_source(self, src_key: str) -> None:
        if src_key not in self._audio_buttons:
            return
        self._audio_source = src_key
        btn = self._audio_buttons[src_key]
        btn.blockSignals(True)
        btn.setChecked(True)
        btn.blockSignals(False)

    def set_audio_availability(self, has_mix: bool, has_vocals: bool) -> None:
        mix_btn = self._audio_buttons["mix"]
        voc_btn = self._audio_buttons["vocals"]
        mix_btn.setEnabled(has_mix)
        mix_btn.setToolTip(
            "Play full song mix audio"
            if has_mix
            else "No mix audio file found (#MP3 / #AUDIO)"
        )
        voc_btn.setEnabled(has_vocals)
        voc_btn.setToolTip(
            "Play isolated vocals track"
            if has_vocals
            else "No vocals track found (#VOCALS / vocals.wav) – enable vocal separation or run 'Create from Audio File…'"
        )

    def set_midi_enabled(self, enabled: bool) -> None:
        self.btn_midi.blockSignals(True)
        self.btn_midi.setChecked(enabled)
        self.btn_midi.blockSignals(False)

    def set_metronome_enabled(self, enabled: bool) -> None:
        self.btn_metronome.blockSignals(True)
        self.btn_metronome.setChecked(enabled)
        self.btn_metronome.blockSignals(False)
        if not enabled:
            self._metro_reset_timer.stop()
            self._reset_metronome_icon()

    def pulse_metronome_beat(self, downbeat: bool = False) -> None:
        self._metro_side = -self._metro_side
        if downbeat:
            self.btn_metronome.setIcon(self._metro_icon_downbeat)
        else:
            self.btn_metronome.setIcon(
                self._metro_icon_left if self._metro_side < 0 else self._metro_icon_right
            )
        self._metro_reset_timer.start()

    def _reset_metronome_icon(self) -> None:
        self.btn_metronome.setIcon(self._metro_icon_idle)

    @staticmethod
    def _format_speed(rate: float) -> str:
        return f"{rate:.2f}".rstrip("0").rstrip(".") + "×"

    @staticmethod
    def parse_speed_text(text: str) -> Optional[float]:
        """Parse typed playback speed ('0.8', '0,85x', '1.25×', '80%') clamped to [0.25, 2.0]."""
        import math

        raw = text.strip().replace(",", ".")
        if not raw:
            return None
        is_pct = raw.endswith("%")
        if is_pct:
            raw = raw[:-1].strip()
        else:
            raw = raw.rstrip("xX×").strip()
        try:
            val = float(raw)
        except ValueError:
            return None
        if not math.isfinite(val) or val <= 0.0:
            return None
        rate = val / 100.0 if is_pct else val
        lo = SpeedSlider.MIN_PCT / 100.0
        hi = SpeedSlider.MAX_PCT / 100.0
        return max(lo, min(hi, rate))

    def _on_speed_slider_changed(self, pct: int) -> None:
        rate = pct / 100.0
        self.ed_speed.blockSignals(True)
        self.ed_speed.setText(self._format_speed(rate))
        self.ed_speed.blockSignals(False)
        self.speed_changed.emit(rate)

    def _on_speed_text_committed(self) -> None:
        parsed = self.parse_speed_text(self.ed_speed.text())
        if parsed is None:
            self.ed_speed.setText(self._format_speed(self.sl_speed.rate()))
        else:
            old_pct = self.sl_speed.value()
            self.sl_speed.set_rate(parsed)
            if self.sl_speed.value() == old_pct:
                self.ed_speed.setText(self._format_speed(self.sl_speed.rate()))
        self.ed_speed.clearFocus()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.ed_speed:
            if event.type() == event.Type.FocusIn:
                QTimer.singleShot(0, self.ed_speed.selectAll)
            elif event.type() == event.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self.ed_speed.setText(self._format_speed(self.sl_speed.rate()))
                self.ed_speed.clearFocus()
                return True
        return super().eventFilter(obj, event)

    def set_speed(self, rate: float) -> None:
        self.sl_speed.blockSignals(True)
        self.sl_speed.set_rate(rate)
        actual = self.sl_speed.rate()
        self.ed_speed.setText(self._format_speed(actual))
        self.sl_speed.blockSignals(False)

    def set_clock(self, ms: float, total_ms: float, beat: float) -> None:
        self.clock_lbl.setText(f"{format_time(ms)} / {format_time(total_ms)}   •   Beat {int(round(beat))}")

    def set_zoom_values(self, px_per_beat: float, px_per_semi: float) -> None:
        self.sl_hzoom.blockSignals(True)
        self.sl_vzoom.blockSignals(True)
        self.sl_hzoom.setValue(int(round(px_per_beat)))
        self.sl_vzoom.setValue(int(round(px_per_semi)))
        self.sl_hzoom.blockSignals(False)
        self.sl_vzoom.blockSignals(False)

    def show_job(self, text: str, percent: int) -> None:
        self.status_lbl.setVisible(False)
        self.job_box.setVisible(True)
        self.job_lbl.setText(text)
        self.job_bar.setValue(percent)

    def hide_job(self, status_text: str) -> None:
        self.job_box.setVisible(False)
        self.status_lbl.setVisible(True)
        self.status_lbl.setText(status_text)
