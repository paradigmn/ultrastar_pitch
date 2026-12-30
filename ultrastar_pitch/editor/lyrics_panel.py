#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Yass-inspired Lyrics panel for the right-hand Inspector tab:
- Displays all lines of the song with subtle syllable separators, note-kind styling,
  and a clickable/draggable line-number gutter showing error/uncertainty/anchor status.
- Bidirectional synchronization with the Piano-Roll:
  * Single-click on a syllable -> selects that note & frames its line
  * Double-click on a word -> selects all syllables of that word & zooms to the word
  * Triple-click / gutter click -> selects the entire line & fits the line
  * Click-drag / Shift+Arrows / gutter drag -> selects arbitrary syllable/word/multi-line ranges
    and dynamically adjusts the Piano-Roll viewport to match the selection.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .models import (
    HygieneIssue,
    Note,
    SongProject,
    format_time,
)
from .theme import COLORS


@dataclass(frozen=True)
class NoteSpan:
    """Character span of a single syllable/note inside the Lyrics document."""

    note_id: int
    line_index: int
    word_index: int
    start_pos: int
    end_pos: int


@dataclass(frozen=True)
class WordSpan:
    """Character span of a full word (one or more syllables) inside a line."""

    line_index: int
    word_index: int
    note_ids: Tuple[int, ...]
    start_pos: int
    end_pos: int


@dataclass(frozen=True)
class LineSpan:
    """Character span of an entire UltraStar lyric line (page)."""

    line_index: int
    note_ids: Tuple[int, ...]
    start_pos: int
    end_pos: int


class _LyricsLineNumberArea(QWidget):
    """Clickable & vertically draggable line-number gutter next to the Lyrics editor."""

    def __init__(self, editor: "YassLyricsEdit"):
        super().__init__(editor)
        self._editor = editor
        self._drag_anchor_line: Optional[int] = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._editor.line_number_area_width(), 0)

    def paintEvent(self, event) -> None:  # noqa: N802
        self._editor.paint_line_number_area(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            line_idx = self._editor.line_index_at_y(event.position().y())
            if line_idx is not None:
                self._drag_anchor_line = line_idx
                self._editor.select_line_range(line_idx, line_idx)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_anchor_line is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            line_idx = self._editor.line_index_at_y(event.position().y())
            if line_idx is not None:
                self._editor.select_line_range(self._drag_anchor_line, line_idx)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_anchor_line = None
        super().mouseReleaseEvent(event)


class YassLyricsEdit(QPlainTextEdit):
    """
    Read-only rich-styled Lyrics view with exact syllable/word/line hit-testing
    and bidirectional selection synchronization.
    """

    # (note_ids: list[int], granularity: 'syllable'|'word'|'range'|'line'|'lines')
    selection_activated = Signal(object, str)
    play_selection_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)
        self.setStyleSheet(
            f"""
            QPlainTextEdit {{
                background-color: {COLORS["bg_base"]};
                color: {COLORS["text_primary"]};
                border: 1px solid {COLORS["border"]};
                border-radius: 5px;
                padding: 4px 6px;
                selection-background-color: {COLORS["accent"]};
                selection-color: #ffffff;
            }}
            """
        )

        font = QFont(self.font())
        font.setPointSize(10)
        self.setFont(font)

        self._project: Optional[SongProject] = None
        self._issues: List[HygieneIssue] = []
        self._show_syllable_sep: bool = True

        self._note_spans: List[NoteSpan] = []
        self._span_by_note_id: Dict[int, NoteSpan] = {}
        self._word_spans: List[WordSpan] = []
        self._line_spans: Dict[int, LineSpan] = {}
        self._error_lines: Set[int] = set()
        self._error_note_ids: Set[int] = set()

        self._selected_note_ids: Set[int] = set()
        self._playhead_note_id: Optional[int] = None
        self._content_signature: Optional[tuple] = None

        self._updating: bool = False
        self._mouse_selecting: bool = False
        self._dragged: bool = False
        self._suppress_until_release: bool = False
        self._last_emitted_key: Optional[Tuple[Tuple[int, ...], str]] = None
        self._last_dblclick_ts: float = 0.0
        self._last_dblclick_pos: QPointF = QPointF()

        self._line_area = _LyricsLineNumberArea(self)
        self.blockCountChanged.connect(self._update_line_number_area_width)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._on_cursor_or_selection_changed)
        self.selectionChanged.connect(self._on_cursor_or_selection_changed)

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    def set_show_syllable_sep(self, enabled: bool) -> None:
        if self._show_syllable_sep != enabled:
            self._show_syllable_sep = enabled
            self._content_signature = None
            if self._project is not None:
                self.refresh(
                    self._project,
                    self._issues,
                    sorted(self._selected_note_ids),
                    scroll_to_selection=False,
                )

    def refresh(
        self,
        project: SongProject,
        issues: List[HygieneIssue],
        selected_note_ids: Sequence[int],
        *,
        scroll_to_selection: bool = False,
    ) -> None:
        self._project = project
        self._issues = issues
        self._error_lines = {
            i.line_index for i in issues if i.severity == "error" and i.line_index is not None
        }
        self._error_note_ids = {
            i.note_id for i in issues if i.severity == "error" and i.note_id is not None
        }

        sig = self._compute_signature(project)
        rebuilt = False
        if sig != self._content_signature:
            self._rebuild_document(project)
            self._content_signature = sig
            rebuilt = True

        self._selected_note_ids = set(selected_note_ids)
        self._apply_extra_selections()
        self._line_area.update()

        if (scroll_to_selection or rebuilt) and not self._mouse_selecting and selected_note_ids:
            self._scroll_to_note(selected_note_ids[0])

    def set_playhead_note(self, note_id: Optional[int]) -> None:
        if note_id != self._playhead_note_id:
            self._playhead_note_id = note_id
            self._apply_extra_selections()

    def describe_selection(self, selected_note_ids: Sequence[int]) -> str:
        """Build a concise human-readable summary of the active selection (syllable/word/line)."""
        if self._project is None or not selected_note_ids:
            return "No selection"
        id_set = set(selected_note_ids)
        spans = [s for s in self._note_spans if s.note_id in id_set]
        if not spans:
            return "No selection"

        lines_hit = sorted({s.line_index for s in spans})
        notes = [self._project.note_by_id(s.note_id) for s in spans]
        valid_notes = [n for n in notes if n is not None]
        if not valid_notes:
            return "No selection"

        t0 = format_time(self._project.beat_to_ms(min(n.start for n in valid_notes)))
        t1 = format_time(self._project.beat_to_ms(max(n.end for n in valid_notes)))

        if len(lines_hit) > 1:
            return (
                f"Lines {lines_hit[0] + 1}–{lines_hit[-1] + 1}  •  "
                f"{len(valid_notes)} notes  •  {t0}–{t1}"
            )

        li = lines_hit[0]
        line_span = self._line_spans.get(li)
        if line_span and len(valid_notes) == len(line_span.note_ids) and len(valid_notes) > 1:
            return f"Line {li + 1}  •  {len(valid_notes)} syllables  •  {t0}–{t1}"

        if len(valid_notes) == 1:
            txt = valid_notes[0].text.strip() or "·"
            return f'Syllable "{txt}"  •  L{li + 1}  •  {t0}–{t1}'

        words_hit = {(s.line_index, s.word_index) for s in spans}
        if len(words_hit) == 1:
            word_txt = "".join(n.text.strip() for n in valid_notes)
            return f'Word "{word_txt}" ({len(valid_notes)} syllables)  •  L{li + 1}  •  {t0}–{t1}'

        return f"Range ({len(valid_notes)} syllables)  •  L{li + 1}  •  {t0}–{t1}"

    # ----------------------------------------------------------------------- #
    # Document construction & mapping
    # ----------------------------------------------------------------------- #

    def _compute_signature(self, project: SongProject) -> tuple:
        note_sig = tuple(
            (n.id, n.line_index, n.start, n.kind, n.text)
            for n in sorted(project.notes, key=lambda x: (x.line_index, x.start, x.id))
        )
        line_sig = tuple(
            (ln.index, ln.is_uncertain, ln.anchor_ms is not None)
            for ln in project.lines
        )
        return (
            self._show_syllable_sep,
            note_sig,
            line_sig,
            tuple(sorted(self._error_note_ids)),
            tuple(sorted(self._error_lines)),
        )

    def _note_char_format(self, note: Note) -> QTextCharFormat:
        fmt = QTextCharFormat()
        if note.kind == "*":
            fmt.setForeground(QColor(COLORS["note_golden_border"]))
            fmt.setFontWeight(QFont.Weight.DemiBold)
        elif note.kind == "F":
            fmt.setForeground(QColor("#b8b2e8"))
            fmt.setFontItalic(True)
        elif note.kind == "R":
            fmt.setForeground(QColor(COLORS["note_rap_border"]))
        elif note.kind == "G":
            fmt.setForeground(QColor(COLORS["note_golden_rap_border"]))
            fmt.setFontWeight(QFont.Weight.DemiBold)
        elif note.text.strip() == "~":
            fmt.setForeground(QColor(COLORS["text_secondary"]))
        else:
            fmt.setForeground(QColor(COLORS["text_primary"]))

        if note.id in self._error_note_ids:
            fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.WaveUnderline)
            fmt.setUnderlineColor(QColor(COLORS["error"]))
        return fmt

    def _rebuild_document(self, project: SongProject) -> None:
        self._updating = True
        try:
            self._note_spans.clear()
            self._span_by_note_id.clear()
            self._word_spans.clear()
            self._line_spans.clear()

            doc = self.document()
            doc.clear()
            cursor = QTextCursor(doc)

            sep_fmt = QTextCharFormat()
            sep_fmt.setForeground(QColor("#8291ad"))

            space_fmt = QTextCharFormat()
            space_fmt.setForeground(QColor(COLORS["text_primary"]))

            empty_fmt = QTextCharFormat()
            empty_fmt.setForeground(QColor(COLORS["text_muted"]))
            empty_fmt.setFontItalic(True)

            block_fmt = QTextBlockFormat()
            block_fmt.setLineHeight(145.0, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            block_fmt.setTopMargin(2.0)
            block_fmt.setBottomMargin(2.0)

            for idx, line in enumerate(project.lines):
                if idx > 0:
                    cursor.insertBlock(block_fmt)
                else:
                    cursor.setBlockFormat(block_fmt)

                line_start = cursor.position()
                line_notes = sorted(
                    project.notes_in_line(line.index),
                    key=lambda n: (n.start, n.id),
                )
                if not line_notes:
                    cursor.insertText("(empty)", empty_fmt)
                    self._line_spans[line.index] = LineSpan(
                        line_index=line.index,
                        note_ids=(),
                        start_pos=line_start,
                        end_pos=cursor.position(),
                    )
                    continue

                word_index = -1
                curr_word_ids: List[int] = []
                curr_word_start: int = line_start
                curr_word_end: int = line_start

                for i, note in enumerate(line_notes):
                    raw = note.text
                    is_melisma = raw.strip() == "~"
                    prev_raw = line_notes[i - 1].text if i > 0 else ""

                    # Determine word boundaries:
                    # - First note always starts word 0.
                    # - Melisma ('~' or ' ~') continues the preceding word so double-clicking
                    #   selects the full sung word including its melisma tail.
                    # - Otherwise a leading space on current note or trailing space on previous
                    #   note marks a new word.
                    if i == 0:
                        starts_new_word = True
                    elif is_melisma:
                        starts_new_word = False
                    else:
                        starts_new_word = raw.startswith(" ") or prev_raw.endswith(" ")

                    if starts_new_word:
                        if curr_word_ids:
                            self._word_spans.append(
                                WordSpan(
                                    line_index=line.index,
                                    word_index=word_index,
                                    note_ids=tuple(curr_word_ids),
                                    start_pos=curr_word_start,
                                    end_pos=curr_word_end,
                                )
                            )
                        if i > 0:
                            cursor.insertText(" ", space_fmt)
                        word_index += 1
                        curr_word_ids = []
                        curr_word_start = cursor.position()
                    else:
                        # Intra-word syllable boundary: optionally show subtle '·' separator
                        # when the previous syllable doesn't already end with '-'.
                        if self._show_syllable_sep and not prev_raw.rstrip().endswith("-"):
                            cursor.insertText("·", sep_fmt)

                    display_txt = raw.strip() or "·"
                    syl_start = cursor.position()
                    cursor.insertText(display_txt, self._note_char_format(note))
                    syl_end = cursor.position()

                    span = NoteSpan(
                        note_id=note.id,
                        line_index=line.index,
                        word_index=word_index,
                        start_pos=syl_start,
                        end_pos=syl_end,
                    )
                    self._note_spans.append(span)
                    self._span_by_note_id[note.id] = span
                    curr_word_ids.append(note.id)
                    curr_word_end = syl_end

                if curr_word_ids:
                    self._word_spans.append(
                        WordSpan(
                            line_index=line.index,
                            word_index=word_index,
                            note_ids=tuple(curr_word_ids),
                            start_pos=curr_word_start,
                            end_pos=curr_word_end,
                        )
                    )

                self._line_spans[line.index] = LineSpan(
                    line_index=line.index,
                    note_ids=tuple(n.id for n in line_notes),
                    start_pos=line_start,
                    end_pos=cursor.position(),
                )

            self._update_line_number_area_width()
        finally:
            self._updating = False

    # ----------------------------------------------------------------------- #
    # ExtraSelections (selected syllables, active line tint, live playhead)
    # ----------------------------------------------------------------------- #

    def _apply_extra_selections(self) -> None:
        extras: List[QTextEdit.ExtraSelection] = []
        doc = self.document()

        # 1. Subtle background tint for lines containing selected notes
        active_lines: Set[int] = {
            self._span_by_note_id[nid].line_index
            for nid in self._selected_note_ids
            if nid in self._span_by_note_id
        }
        for li in sorted(active_lines):
            block = doc.findBlockByNumber(li)
            if block.isValid():
                sel = QTextEdit.ExtraSelection()
                sel.format.setBackground(QColor(76, 141, 255, 24))
                sel.format.setProperty(QTextCharFormat.Property.FullWidthSelection, True)
                c = QTextCursor(block)
                c.clearSelection()
                sel.cursor = c
                extras.append(sel)

        # 2. Highlight every selected note span (so Piano-Roll selection and single-click
        #    syllable selection are always clearly visible inside the Lyrics view)
        for span in self._note_spans:
            if span.note_id not in self._selected_note_ids:
                continue
            sel = QTextEdit.ExtraSelection()
            sel.format.setBackground(QColor(COLORS["accent_soft"]))
            sel.format.setForeground(QColor("#ffffff"))
            sel.format.setFontWeight(QFont.Weight.DemiBold)
            c = QTextCursor(doc)
            c.setPosition(span.start_pos)
            c.setPosition(span.end_pos, QTextCursor.MoveMode.KeepAnchor)
            sel.cursor = c
            extras.append(sel)

        # 3. Live playhead syllable highlight (subtle rose glow while playing/scrubbing)
        if self._playhead_note_id is not None and self._playhead_note_id in self._span_by_note_id:
            pspan = self._span_by_note_id[self._playhead_note_id]
            sel = QTextEdit.ExtraSelection()
            sel.format.setBackground(QColor(244, 63, 94, 72))
            sel.format.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
            sel.format.setUnderlineColor(QColor(COLORS["playhead"]))
            c = QTextCursor(doc)
            c.setPosition(pspan.start_pos)
            c.setPosition(pspan.end_pos, QTextCursor.MoveMode.KeepAnchor)
            sel.cursor = c
            extras.append(sel)

        self.setExtraSelections(extras)

    def _scroll_to_note(self, note_id: int) -> None:
        span = self._span_by_note_id.get(note_id)
        if span is None:
            return
        self._updating = True
        try:
            c = QTextCursor(self.document())
            c.setPosition(span.start_pos)
            self.setTextCursor(c)
            self.ensureCursorVisible()
        finally:
            self._updating = False

    # ----------------------------------------------------------------------- #
    # Span hit-testing & selection resolution
    # ----------------------------------------------------------------------- #

    def _span_at_pos(self, pos: int) -> Optional[NoteSpan]:
        # Prefer exact interior hit [start, end), then right boundary (start, end]
        for s in self._note_spans:
            if s.start_pos <= pos < s.end_pos:
                return s
        for s in self._note_spans:
            if s.start_pos < pos <= s.end_pos:
                return s
        # Fallback: nearest syllable on the same block/line
        block_num = self.document().findBlock(pos).blockNumber()
        line_spans = [s for s in self._note_spans if s.line_index == block_num]
        if not line_spans:
            return None
        return min(line_spans, key=lambda s: min(abs(pos - s.start_pos), abs(pos - s.end_pos)))

    def _word_at_pos(self, pos: int) -> Optional[WordSpan]:
        for w in self._word_spans:
            if w.start_pos <= pos <= w.end_pos:
                return w
        span = self._span_at_pos(pos)
        if span is None:
            return None
        for w in self._word_spans:
            if w.line_index == span.line_index and w.word_index == span.word_index:
                return w
        return None

    def _resolve_range(self, sel_start: int, sel_end: int) -> Tuple[List[int], str]:
        """Resolve a character selection [sel_start, sel_end) into (note_ids, granularity)."""
        if sel_end <= sel_start:
            span = self._span_at_pos(sel_start)
            return ([span.note_id], "syllable") if span is not None else ([], "syllable")

        hit = [s for s in self._note_spans if s.end_pos > sel_start and s.start_pos < sel_end]
        if not hit:
            # User dragged over whitespace or separator only: pick nearest syllable
            span = self._span_at_pos(sel_start)
            return ([span.note_id], "syllable") if span is not None else ([], "syllable")

        note_ids = [s.note_id for s in hit]
        lines_hit = {s.line_index for s in hit}
        if len(lines_hit) >= 2:
            return note_ids, "lines"

        li = next(iter(lines_hit))
        lspan = self._line_spans.get(li)
        if lspan and len(note_ids) == len(lspan.note_ids) and len(note_ids) > 1:
            return note_ids, "line"

        words_hit = {(s.line_index, s.word_index) for s in hit}
        if len(words_hit) == 1:
            return note_ids, "word"
        return note_ids, "range"

    def _emit_selection(self, note_ids: List[int], granularity: str, *, force: bool = False) -> None:
        if not note_ids:
            return
        key = (tuple(note_ids), granularity)
        if not force and key == self._last_emitted_key:
            return
        self._last_emitted_key = key
        self._selected_note_ids = set(note_ids)
        self._apply_extra_selections()
        self._line_area.update()
        self.selection_activated.emit(note_ids, granularity)

    def select_line_range(self, line_a: int, line_b: int) -> None:
        """Select all notes across lines [min(a,b) .. max(a,b)] (used by gutter click/drag)."""
        lo, hi = min(line_a, line_b), max(line_a, line_b)
        spans = [self._line_spans[li] for li in range(lo, hi + 1) if li in self._line_spans]
        if not spans:
            return
        note_ids: List[int] = []
        for sp in spans:
            note_ids.extend(sp.note_ids)
        if not note_ids:
            return

        self._updating = True
        try:
            c = QTextCursor(self.document())
            c.setPosition(spans[0].start_pos)
            c.setPosition(spans[-1].end_pos, QTextCursor.MoveMode.KeepAnchor)
            self.setTextCursor(c)
        finally:
            self._updating = False

        gran = "lines" if lo != hi else "line"
        self._emit_selection(note_ids, gran, force=True)

    # ----------------------------------------------------------------------- #
    # Mouse & keyboard gestures
    # ----------------------------------------------------------------------- #

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            now = time.monotonic()
            dbl_ms = QApplication.doubleClickInterval() / 1000.0
            dist = (event.position() - self._last_dblclick_pos).manhattanLength()
            if (now - self._last_dblclick_ts) <= dbl_ms and dist <= 10.0:
                # Triple-click -> select entire UltraStar line!
                self._last_dblclick_ts = 0.0
                self._suppress_until_release = True
                pos = self.cursorForPosition(event.position().toPoint()).position()
                li = self.document().findBlock(pos).blockNumber()
                self.select_line_range(li, li)
                return

            self._mouse_selecting = True
            self._dragged = False
            self._suppress_until_release = False
            self._last_emitted_key = None

            self._updating = True
            try:
                super().mousePressEvent(event)
            finally:
                self._updating = False

            cur = self.textCursor()
            if cur.hasSelection():
                # Shift+Click extended selection
                note_ids, gran = self._resolve_range(cur.selectionStart(), cur.selectionEnd())
                self._emit_selection(note_ids, gran, force=True)
            else:
                span = self._span_at_pos(cur.position())
                if span is not None:
                    self._emit_selection([span.note_id], "syllable", force=True)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._suppress_until_release:
            return
        if self._mouse_selecting and (event.buttons() & Qt.MouseButton.LeftButton):
            self._updating = True
            try:
                super().mouseMoveEvent(event)
            finally:
                self._updating = False

            cur = self.textCursor()
            if cur.hasSelection():
                self._dragged = True
                note_ids, gran = self._resolve_range(cur.selectionStart(), cur.selectionEnd())
                self._emit_selection(note_ids, gran)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._suppress_until_release:
            self._suppress_until_release = False
            self._mouse_selecting = False
            return
        was_selecting = self._mouse_selecting
        self._mouse_selecting = False
        self._updating = True
        try:
            super().mouseReleaseEvent(event)
        finally:
            self._updating = False

        if was_selecting and self._dragged:
            cur = self.textCursor()
            if cur.hasSelection():
                note_ids, gran = self._resolve_range(cur.selectionStart(), cur.selectionEnd())
                self._emit_selection(note_ids, gran)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_dblclick_ts = time.monotonic()
            self._last_dblclick_pos = event.position()
            self._suppress_until_release = True
            self._mouse_selecting = False

            pos = self.cursorForPosition(event.position().toPoint()).position()
            word = self._word_at_pos(pos)
            if word is not None:
                self._updating = True
                try:
                    c = QTextCursor(self.document())
                    c.setPosition(word.start_pos)
                    c.setPosition(word.end_pos, QTextCursor.MoveMode.KeepAnchor)
                    self.setTextCursor(c)
                finally:
                    self._updating = False
                self._emit_selection(list(word.note_ids), "word", force=True)
                return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.play_selection_requested.emit()
            return
        super().keyPressEvent(event)

    def _on_cursor_or_selection_changed(self) -> None:
        if self._updating or self._mouse_selecting or self._suppress_until_release:
            return
        cur = self.textCursor()
        if cur.hasSelection():
            note_ids, gran = self._resolve_range(cur.selectionStart(), cur.selectionEnd())
            self._emit_selection(note_ids, gran)
        else:
            span = self._span_at_pos(cur.position())
            if span is not None:
                self._emit_selection([span.note_id], "syllable")

    # ----------------------------------------------------------------------- #
    # Line-number gutter painting & geometry
    # ----------------------------------------------------------------------- #

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 16 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_line_number_area_width(self, _count: int = 0) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int) -> None:
        if dy:
            self._line_area.scroll(0, dy)
        else:
            self._line_area.update(0, rect.y(), self._line_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_line_number_area_width()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._line_area.setGeometry(QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height()))

    def line_index_at_y(self, y: float) -> Optional[int]:
        block = self.firstVisibleBlock()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + round(self.blockBoundingRect(block).height())
        last_valid: Optional[int] = None
        while block.isValid():
            last_valid = block.blockNumber()
            if top <= y <= bottom:
                return last_valid
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
        return last_valid

    def paint_line_number_area(self, event) -> None:
        p = QPainter(self._line_area)
        p.fillRect(event.rect(), QColor("#161a22"))
        p.setPen(QColor(COLORS["border"]))
        p.drawLine(
            self._line_area.width() - 1,
            event.rect().top(),
            self._line_area.width() - 1,
            event.rect().bottom(),
        )

        active_lines: Set[int] = {
            self._span_by_note_id[nid].line_index
            for nid in self._selected_note_ids
            if nid in self._span_by_note_id
        }

        font = QFont(self.font())
        font.setPointSize(8)
        p.setFont(font)

        block = self.firstVisibleBlock()
        block_num = block.blockNumber()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + round(self.blockBoundingRect(block).height())

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                is_active = block_num in active_lines
                if is_active:
                    p.fillRect(0, top, self._line_area.width() - 1, bottom - top, QColor(76, 141, 255, 34))

                # Left status stripe (error / uncertain / anchor)
                stripe_color: Optional[QColor] = None
                if block_num in self._error_lines:
                    stripe_color = QColor(COLORS["error"])
                elif self._project and 0 <= block_num < len(self._project.lines):
                    ln = self._project.lines[block_num]
                    if ln.is_uncertain:
                        stripe_color = QColor(COLORS["warning"])
                    elif ln.anchor_ms is not None:
                        stripe_color = QColor(COLORS["anchor"])
                if stripe_color is not None:
                    p.fillRect(1, top + 2, 3, max(8, bottom - top - 4), stripe_color)

                p.setPen(QColor("#ffffff" if is_active else COLORS["text_muted"]))
                p.drawText(
                    5,
                    top,
                    self._line_area.width() - 10,
                    self.fontMetrics().height() + 4,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{block_num + 1:02d}",
                )

            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            block_num += 1


class YassLyricsPanel(QWidget):
    """Complete right-side Lyrics tab combining controls, YassLyricsEdit, and selection footer."""

    # (note_ids: list[int], granularity: str, auto_zoom: bool)
    selection_changed = Signal(object, str, bool)
    play_selection_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(7)

        # Top control strip
        top = QHBoxLayout()
        top.setSpacing(5)

        self.btn_sep = QPushButton("Syllables (·)")
        self.btn_sep.setCheckable(True)
        self.btn_sep.setChecked(True)
        self.btn_sep.setProperty("role", "pill")
        self.btn_sep.setToolTip('Mark syllable boundaries inside words with "·"')
        self.btn_sep.toggled.connect(self._on_sep_toggled)

        self.btn_autozoom = QPushButton("Auto-Zoom")
        self.btn_autozoom.setCheckable(True)
        self.btn_autozoom.setChecked(True)
        self.btn_autozoom.setProperty("role", "pill")
        self.btn_autozoom.setToolTip(
            "Automatically fit the Piano-Roll horizontally to the selected syllable, word, or lines"
        )

        self.btn_play_sel = QPushButton("▶ Selection")
        self.btn_play_sel.setProperty("role", "pill")
        self.btn_play_sel.setToolTip("Play selected syllables, words, or lines (Enter)")
        self.btn_play_sel.clicked.connect(self.play_selection_requested.emit)

        top.addWidget(self.btn_sep)
        top.addWidget(self.btn_autozoom)
        top.addStretch(1)
        top.addWidget(self.btn_play_sel)
        v.addLayout(top)

        # Main Yass Lyrics editor
        self.editor = YassLyricsEdit(self)
        self.editor.selection_activated.connect(self._on_editor_selection)
        self.editor.play_selection_requested.connect(self.play_selection_requested.emit)
        v.addWidget(self.editor, 1)

        # Selection readout + gesture hint
        self.lbl_selection = QLabel("No selection")
        self.lbl_selection.setProperty("role", "badge-info")
        self.lbl_selection.setWordWrap(True)
        v.addWidget(self.lbl_selection)

        hint = QLabel("Click: syllable  •  Double-click: word  •  Gutter / 3×: line  •  Drag: range")
        hint.setWordWrap(True)
        hint.setProperty("role", "muted")
        v.addWidget(hint)

    def refresh(
        self,
        project: SongProject,
        issues: List[HygieneIssue],
        selected_note_ids: Sequence[int],
        *,
        scroll_to_selection: bool = False,
    ) -> None:
        self.editor.refresh(
            project,
            issues,
            selected_note_ids,
            scroll_to_selection=scroll_to_selection,
        )
        self.lbl_selection.setText(self.editor.describe_selection(selected_note_ids))
        self.btn_play_sel.setEnabled(bool(selected_note_ids))

    def set_playhead_note(self, note_id: Optional[int]) -> None:
        self.editor.set_playhead_note(note_id)

    def _on_sep_toggled(self, enabled: bool) -> None:
        self.editor.set_show_syllable_sep(enabled)

    def _on_editor_selection(self, note_ids: List[int], granularity: str) -> None:
        self.lbl_selection.setText(self.editor.describe_selection(note_ids))
        self.btn_play_sel.setEnabled(bool(note_ids))
        self.selection_changed.emit(note_ids, granularity, self.btn_autozoom.isChecked())
