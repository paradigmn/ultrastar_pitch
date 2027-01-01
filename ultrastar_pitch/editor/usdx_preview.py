#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Authentic UltraStar Deluxe (USDX) Preview Stage (Stage 1):
- Renders the active UltraStar song the way it looks while singing in USDX:
  * Full-bleed #BACKGROUND artwork (with cinema scrim) or dark stage backdrop + #COVER badge
  * Exact USDX line-switching timing based on '-' / '- <hide> <show>' line-break beats
  * Auto-scaled note staff per line with classic USDX Normal (:), Golden (*) with sparkles,
    Freestyle (F), Rap (R), and Golden Rap (G) note bars + smooth left-to-right fill sweep
  * Pre-line lead-in countdown bar / 3-2-1 pulse before a line begins
  * 2-line karaoke lyrics display (active line with smooth per-syllable sweep + upcoming line)
  * Duet support (dual P1/P2 staves & lyrics when active_voice is None)
  * Interactive song timeline scrubber with line-break ticks and session line-flag markers
- Extensible for Stage 2 live microphone pitch tracking & 0..10,000 USDX scoring.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .dialogs import load_editor_prefs, save_editor_prefs
from .mic_pitch import (
    DEFAULT_RMS_GATE,
    DIFFICULTY_LABELS,
    MicrophonePitchEngine,
    SungTracePoint,
    UsdxScoreSnapshot,
    UsdxScoringSession,
    line_rating_for_accuracy,
    list_capture_devices,
    rms_to_meter_level,
)
from .models import Note, SongProject, format_clock, pitch_to_name, project_song_dir
from .theme import COLORS


# --------------------------------------------------------------------------- #
# Pure USDX line-window & karaoke-token helpers (unit-testable without Qt)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class UsdxLineWindow:
    """Display window and vertical pitch framing of a single USDX lyric page."""

    line_index: int
    order_index: int  # 0-based index within the voice's non-empty lines
    voice: int
    show_beat: float
    hide_beat: float
    first_beat: float
    last_end_beat: float
    min_pitch: int
    max_pitch: int
    notes: Tuple[Note, ...]


@dataclass(frozen=True)
class UsdxLyricToken:
    """Single rendered karaoke token (syllable or sustained melisma group) on the lyric line."""

    text: str
    kind: str
    leading_space: bool
    start_beat: float
    end_beat: float
    note_ids: Tuple[int, ...]


def compute_usdx_line_windows(
    project: SongProject,
    voice: Optional[int] = None,
) -> List[UsdxLineWindow]:
    """
    Compute exact USDX page visibility intervals [show_beat, hide_beat) for a song/voice.

    Follows UltraStar Deluxe conventions:
    - First non-empty line is shown from song start (-inf) until the 2nd line's '-' break beat.
    - Line i (> 0) appears at its break_beat2 (if '- <hide> <show>' is present) or break_beat,
      and hides at the next line's break_beat.
    - Pitch lanes scale dynamically per line with a minimum 10-semitone vertical window.
    """
    raw_entries: List[Tuple[int, int, Optional[int], Optional[int], Tuple[Note, ...]]] = []
    for line in project.lines:
        if voice is not None and line.voice != voice:
            continue
        notes = tuple(
            sorted(
                (n for n in project.notes_in_line(line.index) if voice is None or n.voice == voice),
                key=lambda n: (n.start, n.id),
            )
        )
        if not notes:
            continue
        raw_entries.append((line.index, line.voice, line.break_beat, line.break_beat2, notes))

    if not raw_entries:
        return []

    ms_per_beat = max(1e-3, project.ms_per_beat)
    tail_pad_beats = max(8.0, 1500.0 / ms_per_beat)

    # Precompute each line's start/end note beats and show beat
    first_beats = [float(e[4][0].start) for e in raw_entries]
    last_ends = [float(max(n.end for n in e[4])) for e in raw_entries]

    show_beats: List[float] = []
    for idx, (_li, _v, brk1, brk2, _notes) in enumerate(raw_entries):
        if idx == 0:
            show_beats.append(-1e9)
        elif brk2 is not None:
            show_beats.append(float(brk2))
        elif brk1 is not None:
            show_beats.append(float(brk1))
        else:
            show_beats.append(0.5 * (last_ends[idx - 1] + first_beats[idx]))

    windows: List[UsdxLineWindow] = []
    for idx, (line_index, line_voice, _brk1, _brk2, notes) in enumerate(raw_entries):
        eff_show = show_beats[idx]
        if idx > 0 and windows:
            # Ensure malformed out-of-order breaks never hide an entire line (M8)
            eff_show = max(eff_show, windows[-1].hide_beat)
        if idx + 1 < len(raw_entries):
            next_brk1 = raw_entries[idx + 1][2]
            hide_beat = float(next_brk1) if next_brk1 is not None else show_beats[idx + 1]
            # Guarantee every non-empty line gets a positive visible window covering its notes (M8)
            if hide_beat <= eff_show or hide_beat <= first_beats[idx]:
                hide_beat = max(last_ends[idx], eff_show + 1.0)
        else:
            hide_beat = max(last_ends[idx] + tail_pad_beats, eff_show + 1.0)

        pitched = [n.pitch for n in notes if n.kind not in ("R", "G")]
        ref_pitches = pitched if pitched else [n.pitch for n in notes]
        lo = min(ref_pitches)
        hi = max(ref_pitches)
        span = hi - lo
        min_span = 10
        if span < min_span:
            extra = min_span - span
            lo -= extra // 2
            hi += extra - (extra // 2)
        lo -= 1
        hi += 1

        windows.append(
            UsdxLineWindow(
                line_index=line_index,
                order_index=idx,
                voice=line_voice,
                show_beat=eff_show,
                hide_beat=hide_beat,
                first_beat=first_beats[idx],
                last_end_beat=last_ends[idx],
                min_pitch=lo,
                max_pitch=hi,
                notes=notes,
            )
        )
    return windows


def resolve_usdx_line_at_beat(
    windows: Sequence[UsdxLineWindow],
    beat: float,
) -> Tuple[Optional[UsdxLineWindow], Optional[UsdxLineWindow], bool]:
    """
    Resolve ``(current_window, next_window, is_gap_or_done)`` for ``beat``.

    - During a line's ``[show_beat, hide_beat)`` interval: returns ``(win, next_win, False)``.
    - During a ``- <hide> <show>`` clear gap between lines: returns ``(None, next_win, True)``.
    - After the final line ends: returns ``(last_win, None, True)``.
    """
    if not windows:
        return None, None, True

    for idx, win in enumerate(windows):
        if win.show_beat <= beat < win.hide_beat:
            nxt = windows[idx + 1] if idx + 1 < len(windows) else None
            return win, nxt, False
        if beat < win.show_beat:
            # Playhead is in a '- <hide> <show>' instrumental pause right before win
            return None, win, True

    return windows[-1], None, True


def build_usdx_lyric_tokens(notes: Sequence[Note]) -> List[UsdxLyricToken]:
    """
    Convert a line's UltraStar notes into karaoke display tokens.

    Follows UltraStar Deluxe behavior:
    - Bare '~' melisma continuations are NOT printed as '~' characters; instead they
      extend the preceding syllable's lit duration smoothly (while remaining visible
      as separate note bars on the pitch staff).
    - Leading or trailing spaces denote word boundaries cleanly.
    """
    ordered = sorted(notes, key=lambda n: (n.start, n.id))
    tokens: List[UsdxLyricToken] = []

    for idx, note in enumerate(ordered):
        raw = note.text
        stripped = raw.strip()
        is_melisma = stripped == "~"
        prev_raw = ordered[idx - 1].text if idx > 0 else ""

        if is_melisma and tokens:
            prev = tokens[-1]
            tokens[-1] = UsdxLyricToken(
                text=prev.text,
                kind=prev.kind,
                leading_space=prev.leading_space,
                start_beat=prev.start_beat,
                end_beat=max(prev.end_beat, float(note.end)),
                note_ids=prev.note_ids + (note.id,),
            )
            continue

        display_txt = stripped if stripped else ("~" if is_melisma else "")
        if not display_txt:
            continue

        if not tokens:
            leading_space = False
        else:
            leading_space = raw.startswith(" ") or prev_raw.endswith(" ")

        tokens.append(
            UsdxLyricToken(
                text=display_txt,
                kind=note.kind,
                leading_space=leading_space,
                start_beat=float(note.start),
                end_beat=float(note.end),
                note_ids=(note.id,),
            )
        )
    return tokens


def format_plain_lyric_line(notes: Sequence[Note]) -> str:
    """Render a clean plain-text preview string for the upcoming USDX lyric line."""
    tokens = build_usdx_lyric_tokens(notes)
    parts: List[str] = []
    for tok in tokens:
        if tok.leading_space and parts:
            parts.append(" ")
        parts.append(tok.text)
    return "".join(parts)


def resolve_project_image_path(project: SongProject, header_key: str) -> Optional[str]:
    """Resolve a #BACKGROUND or #COVER header filename relative to the song directory."""
    raw = project.headers.get(header_key, "").strip()
    if not raw:
        return None
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw
    base_dir = project_song_dir(project)
    if base_dir:
        cand = os.path.join(base_dir, raw)
        if os.path.isfile(cand):
            return cand
        # Case-insensitive fallback (common in community UltraStar packs on Linux)
        low = raw.lower()
        try:
            for entry in os.listdir(base_dir):
                if entry.lower() == low:
                    full = os.path.join(base_dir, entry)
                    if os.path.isfile(full):
                        return full
        except OSError:
            pass
    return None


# --------------------------------------------------------------------------- #
# Compact Live Microphone VU Meter (with noise-gate marker)
# --------------------------------------------------------------------------- #

class _MicLevelMeter(QWidget):
    """Slim live microphone input meter showing VU level and noise-gate threshold."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(76, 16)
        self._level: float = 0.0
        self._gate_level: float = rms_to_meter_level(DEFAULT_RMS_GATE)
        self._active: bool = False
        self.setToolTip("Live microphone level (white tick = noise gate threshold)")

    def set_state(self, level: float, gate_level: float, active: bool) -> None:
        lvl = max(0.0, min(1.0, float(level)))
        glvl = max(0.0, min(1.0, float(gate_level)))
        if (
            abs(lvl - self._level) > 0.004
            or abs(glvl - self._gate_level) > 0.004
            or active != self._active
        ):
            self._level = lvl
            self._gate_level = glvl
            self._active = active
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0.5, 2.0, float(self.width()) - 1.0, float(self.height()) - 4.0)
        p.setPen(QPen(QColor(COLORS["border_strong"] if self._active else COLORS["border"]), 1.0))
        p.setBrush(QColor("#10141c"))
        p.drawRoundedRect(r, 4.0, 4.0)

        inner = r.adjusted(1.5, 1.5, -1.5, -1.5)
        if self._active and self._level > 0.01:
            fw = inner.width() * self._level
            fill_r = QRectF(inner.left(), inner.top(), fw, inner.height())
            if self._level >= 0.92:
                col = QColor(COLORS["error"])
            elif self._level >= 0.74:
                col = QColor(COLORS["warning"])
            elif self._level >= self._gate_level:
                col = QColor(COLORS["success"])
            else:
                col = QColor("#64748b")
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(fill_r, 2.5, 2.5)

        # Noise-gate tick mark
        gx = inner.left() + inner.width() * self._gate_level
        p.setPen(QPen(QColor(255, 255, 255, 210 if self._active else 90), 1.5))
        p.drawLine(QPointF(gx, r.top() + 1.0), QPointF(gx, r.bottom() - 1.0))


# --------------------------------------------------------------------------- #
# Custom 60 fps USDX Stage Canvas
# --------------------------------------------------------------------------- #

class _UsdxStageCanvas(QWidget):
    """High-contrast 60 fps QPainter canvas replicating the UltraStar Deluxe singing screen."""

    seek_requested = Signal(float)  # target_ms

    _SCRUBBER_H = 30.0

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._project: Optional[SongProject] = None
        self._playhead_ms: float = 0.0
        self._playback_speed: float = 1.0
        self._playing: bool = False
        self._flagged_lines: Set[int] = set()

        self._windows_by_voice: Dict[int, List[UsdxLineWindow]] = {}
        self._bg_path: Optional[str] = None
        self._bg_mtime: float = 0.0
        self._bg_pixmap: Optional[QPixmap] = None
        self._scrubbing: bool = False

        # Stage 2 live microphone pitch & USDX scoring state
        self._mic_active: bool = False
        self._scorer: Optional[UsdxScoringSession] = None
        self._score_snap: Optional[UsdxScoreSnapshot] = None

    def set_live_state(
        self,
        scorer: Optional[UsdxScoringSession],
        snap: Optional[UsdxScoreSnapshot],
        *,
        mic_active: bool,
    ) -> None:
        self._scorer = scorer
        self._score_snap = snap
        self._mic_active = mic_active
        self.update()

    def set_project(self, project: SongProject) -> None:
        self._project = project
        self._rebuild_windows()
        self._refresh_background_pixmap()
        self.update()

    def set_playhead_ms(self, ms: float) -> None:
        self._playhead_ms = max(0.0, ms)
        self.update()

    def set_playing(self, playing: bool) -> None:
        if self._playing != playing:
            self._playing = playing
            self.update()

    def set_flagged_lines(self, flagged: Set[int]) -> None:
        self._flagged_lines = set(flagged)
        self.update()

    def _rebuild_windows(self) -> None:
        self._windows_by_voice.clear()
        if self._project is None or self._project.is_empty:
            return
        if self._project.is_duet:
            for v in self._project.voices:
                wins = compute_usdx_line_windows(self._project, voice=v)
                if wins:
                    self._windows_by_voice[v] = wins
        else:
            wins = compute_usdx_line_windows(self._project, voice=None)
            if wins:
                self._windows_by_voice[1] = wins

    def _refresh_background_pixmap(self) -> None:
        if self._project is None:
            self._bg_path = None
            self._bg_pixmap = None
            return
        path = resolve_project_image_path(self._project, "#BACKGROUND")
        if not path:
            self._bg_path = None
            self._bg_pixmap = None
            return
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            self._bg_path = None
            self._bg_pixmap = None
            return
        if path == self._bg_path and mtime == self._bg_mtime and self._bg_pixmap is not None:
            return
        pm = QPixmap(path)
        if pm.isNull():
            self._bg_path = None
            self._bg_pixmap = None
        else:
            self._bg_path = path
            self._bg_mtime = mtime
            self._bg_pixmap = pm

    def active_voices_to_render(self) -> List[int]:
        if self._project is None or not self._windows_by_voice:
            return []
        if self._project.is_duet and self._project.active_voice in self._windows_by_voice:
            return [int(self._project.active_voice)]
        return list(self._windows_by_voice.keys())[:2]

    def primary_windows(self) -> List[UsdxLineWindow]:
        voices = self.active_voices_to_render()
        if not voices:
            return []
        return self._windows_by_voice.get(voices[0], [])

    def current_primary_window(self) -> Tuple[Optional[UsdxLineWindow], Optional[UsdxLineWindow], bool]:
        if self._project is None:
            return None, None, True
        wins = self.primary_windows()
        beat = self._project.ms_to_beat(self._playhead_ms)
        return resolve_usdx_line_at_beat(wins, beat)

    # ----------------------------------------------------------------------- #
    # Scrubber interaction
    # ----------------------------------------------------------------------- #

    def _scrubber_rect(self) -> QRectF:
        w = float(self.width())
        h = float(self.height())
        return QRectF(28.0, h - self._SCRUBBER_H, max(10.0, w - 56.0), self._SCRUBBER_H - 6.0)

    def _ms_for_x(self, x: float) -> float:
        if self._project is None or self._project.total_ms <= 0:
            return 0.0
        r = self._scrubber_rect()
        frac = max(0.0, min(1.0, (x - r.left()) / max(1.0, r.width())))
        return frac * self._project.total_ms

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._project and not self._project.is_empty:
            r = self._scrubber_rect().adjusted(-8.0, -8.0, 8.0, 8.0)
            if r.contains(event.position()):
                self._scrubbing = True
                self.seek_requested.emit(self._ms_for_x(event.position().x()))
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        r = self._scrubber_rect().adjusted(-8.0, -8.0, 8.0, 8.0)
        if self._scrubbing and (event.buttons() & Qt.MouseButton.LeftButton):
            self.seek_requested.emit(self._ms_for_x(event.position().x()))
            return
        if r.contains(event.position()) and self._project and not self._project.is_empty:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            ms = self._ms_for_x(event.position().x())
            beat = self._project.ms_to_beat(ms)
            cur, nxt, _ = resolve_usdx_line_at_beat(self.primary_windows(), beat)
            ref = cur or nxt
            ln_txt = f"  •  Line {ref.line_index + 1}" if ref is not None else ""
            self.setToolTip(f"Seek to {format_clock(ms)}{ln_txt}")
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.setToolTip("")
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._scrubbing = False
        super().mouseReleaseEvent(event)

    # ----------------------------------------------------------------------- #
    # Painting
    # ----------------------------------------------------------------------- #

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        self._paint_backdrop(p, rect)

        if self._project is None or self._project.is_empty or not self._windows_by_voice:
            self._paint_empty_state(p, rect)
            return

        voices = self.active_voices_to_render()
        beat = self._project.ms_to_beat(self._playhead_ms)
        stage_rect = QRectF(
            24.0,
            16.0,
            max(40.0, rect.width() - 48.0),
            max(120.0, rect.height() - self._SCRUBBER_H - 28.0),
        )

        if len(voices) == 1:
            v = voices[0]
            self._paint_singer_stage(
                p,
                stage_rect,
                self._windows_by_voice[v],
                beat,
                voice=v,
                duet_slot=None,
            )
        else:
            gap = 14.0
            half_h = (stage_rect.height() - gap) * 0.5
            top_rect = QRectF(stage_rect.left(), stage_rect.top(), stage_rect.width(), half_h)
            bot_rect = QRectF(stage_rect.left(), stage_rect.top() + half_h + gap, stage_rect.width(), half_h)
            self._paint_singer_stage(p, top_rect, self._windows_by_voice[voices[0]], beat, voice=voices[0], duet_slot=0)
            self._paint_singer_stage(p, bot_rect, self._windows_by_voice[voices[1]], beat, voice=voices[1], duet_slot=1)

        self._paint_scrubber(p, rect)

    def _paint_backdrop(self, p: QPainter, rect: QRectF) -> None:
        if self._bg_pixmap is not None and not self._bg_pixmap.isNull():
            pw = float(self._bg_pixmap.width())
            ph = float(self._bg_pixmap.height())
            if pw > 0 and ph > 0:
                scale = max(rect.width() / pw, rect.height() / ph)
                dw = pw * scale
                dh = ph * scale
                dx = (rect.width() - dw) * 0.5
                dy = (rect.height() - dh) * 0.5
                p.drawPixmap(QRectF(dx, dy, dw, dh), self._bg_pixmap, QRectF(0, 0, pw, ph))

            # Cinematic dark scrim so USDX bars & lyrics stay razor-sharp on bright images
            scrim = QLinearGradient(0.0, 0.0, 0.0, rect.height())
            scrim.setColorAt(0.0, QColor(9, 12, 20, 175))
            scrim.setColorAt(0.55, QColor(9, 12, 20, 155))
            scrim.setColorAt(1.0, QColor(7, 10, 16, 225))
            p.fillRect(rect, scrim)
            return

        # Default atmospheric USDX stage backdrop
        bg = QLinearGradient(0.0, 0.0, 0.0, rect.height())
        bg.setColorAt(0.0, QColor("#0c1222"))
        bg.setColorAt(0.52, QColor("#121c34"))
        bg.setColorAt(1.0, QColor("#090d17"))
        p.fillRect(rect, bg)

        spot = QRadialGradient(rect.width() * 0.5, rect.height() * 0.36, max(rect.width(), rect.height()) * 0.62)
        spot.setColorAt(0.0, QColor(56, 189, 248, 34))
        spot.setColorAt(0.5, QColor(76, 141, 255, 16))
        spot.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(rect, spot)

    def _paint_empty_state(self, p: QPainter, rect: QRectF) -> None:
        font = QFont(self.font())
        font.setPointSize(16)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor(COLORS["text_secondary"]))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Load a song to use USDX Preview")

    def _paint_singer_stage(
        self,
        p: QPainter,
        area: QRectF,
        windows: Sequence[UsdxLineWindow],
        beat: float,
        *,
        voice: int,
        duet_slot: Optional[int],
    ) -> None:
        assert self._project is not None
        cur_win, next_win, is_gap_or_done = resolve_usdx_line_at_beat(windows, beat)
        is_p2 = duet_slot == 1
        base_color = QColor("#f472b6") if is_p2 else QColor("#38bdf8")
        fill_dark = QColor("#db2777") if is_p2 else QColor("#0284c7")

        # Split vertically: note staff (~56% solo / ~54% duet) + 2-line karaoke lyrics below
        compact = duet_slot is not None
        countdown_h = 26.0 if not compact else 20.0
        staff_h = max(84.0, (area.height() - countdown_h - 14.0) * (0.52 if compact else 0.54))
        staff_rect = QRectF(area.left() + 18.0, area.top() + countdown_h, max(40.0, area.width() - 36.0), staff_h)
        lyrics_rect = QRectF(
            area.left() + 12.0,
            staff_rect.bottom() + (8.0 if compact else 18.0),
            max(40.0, area.width() - 24.0),
            max(48.0, area.bottom() - (staff_rect.bottom() + (8.0 if compact else 18.0))),
        )

        # Duet singer tag on top-left of staff
        if duet_slot is not None:
            tag_font = QFont(self.font())
            tag_font.setPointSize(9)
            tag_font.setWeight(QFont.Weight.Bold)
            p.setFont(tag_font)
            p.setPen(base_color)
            p.drawText(
                QRectF(staff_rect.left(), area.top(), 220.0, countdown_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._project.voice_label(voice),
            )

        # Translucent dark glass backing panel for the note staff (classic USDX contrast card)
        card_path = QPainterPath()
        card_path.addRoundedRect(staff_rect, 12.0, 12.0)
        p.fillPath(card_path, QColor(10, 14, 24, 152))
        border_col = QColor(base_color)
        border_col.setAlpha(68)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(border_col, 1.2))
        p.drawPath(card_path)

        # Subtle horizontal USDX pitch guide lines (9 lanes)
        inner = staff_rect.adjusted(22.0, 14.0, -22.0, -14.0)
        n_guides = 9
        for i in range(n_guides):
            gy = inner.top() + (inner.height() * i) / max(1, n_guides - 1)
            alpha = 34 if i % 2 == 0 else 16
            p.setPen(QPen(QColor(255, 255, 255, alpha), 1.0))
            p.drawLine(QPointF(inner.left(), gy), QPointF(inner.right(), gy))

        # Check song completion vs active line vs instrumental clear gap
        song_finished = cur_win is not None and next_win is None and is_gap_or_done
        ref_win = cur_win if (cur_win is not None and not song_finished) else None

        # Pre-line countdown bar & 3-2-1 cue when approaching a line's first note
        countdown_target = ref_win if ref_win is not None else next_win
        if countdown_target is not None and beat < countdown_target.first_beat:
            lead_ms = (countdown_target.first_beat - beat) * self._project.ms_per_beat
            if lead_ms > 120.0:
                self._paint_countdown(
                    p,
                    QRectF(staff_rect.left(), area.top(), staff_rect.width(), countdown_h - 2.0),
                    lead_ms,
                    base_color,
                    duet_slot is not None,
                )

        # Top-right corner badges: Flagged indicator + live USDX line rating pill
        right_cursor = staff_rect.right() - 10.0
        if ref_win is not None and ref_win.line_index in self._flagged_lines:
            flag_w = 96.0
            flag_rect = QRectF(right_cursor - flag_w, staff_rect.top() + 8.0, flag_w, 22.0)
            p.setPen(QPen(QColor(COLORS["warning"]), 1.0))
            p.setBrush(QColor(245, 158, 11, 56))
            p.drawRoundedRect(flag_rect, 11.0, 11.0)
            ff = QFont(self.font())
            ff.setPointSize(9)
            ff.setWeight(QFont.Weight.DemiBold)
            p.setFont(ff)
            p.setPen(QColor("#fde68a"))
            p.drawText(flag_rect, Qt.AlignmentFlag.AlignCenter, "⚑ Flagged")
            p.setBrush(Qt.BrushStyle.NoBrush)
            right_cursor = flag_rect.left() - 8.0

        mic_live = bool(self._mic_active and self._scorer is not None and duet_slot in (None, 0))
        if mic_live and ref_win is not None and self._scorer is not None:
            in_progress = beat < ref_win.last_end_beat
            l_acc = self._scorer.line_accuracy(ref_win.line_index, live_attempted=in_progress)
            rating = line_rating_for_accuracy(l_acc)
            if l_acc is not None and rating is not None:
                badge_txt = f"{rating} {int(round(l_acc * 100))}%"
                rf = QFont(self.font())
                rf.setPointSize(9)
                rf.setWeight(QFont.Weight.Bold)
                p.setFont(rf)
                bw = QFontMetricsF(rf).horizontalAdvance(badge_txt) + 20.0
                r_rect = QRectF(right_cursor - bw, staff_rect.top() + 8.0, bw, 22.0)
                if l_acc >= 0.75:
                    edge_c = QColor(COLORS["success"])
                    fill_c = QColor(34, 197, 94, 52)
                    txt_c = QColor("#bbf7d0")
                elif l_acc >= 0.50:
                    edge_c = QColor(COLORS["accent"])
                    fill_c = QColor(76, 141, 255, 52)
                    txt_c = QColor("#dbeafe")
                else:
                    edge_c = QColor(COLORS["playhead"])
                    fill_c = QColor(244, 63, 94, 52)
                    txt_c = QColor("#fecdd3")
                p.setPen(QPen(edge_c, 1.0))
                p.setBrush(fill_c)
                p.drawRoundedRect(r_rect, 11.0, 11.0)
                p.setPen(txt_c)
                p.drawText(r_rect, Qt.AlignmentFlag.AlignCenter, badge_txt)
                p.setBrush(Qt.BrushStyle.NoBrush)

        # Draw USDX note bars for the active line
        if ref_win is not None:
            self._paint_note_bars(p, inner, ref_win, beat, base_color, fill_dark, mic_live=mic_live)
        elif song_finished:
            done_font = QFont(self.font())
            done_font.setPointSize(16 if not compact else 12)
            done_font.setWeight(QFont.Weight.Bold)
            p.setFont(done_font)
            p.setPen(QColor("#e2e8f0"))
            if mic_live and self._score_snap is not None and self._score_snap.attempted_beats > 0:
                acc_str = (
                    f"{self._score_snap.accuracy_pct:.0f}% accuracy"
                    if self._score_snap.accuracy_pct is not None
                    else ""
                )
                done_msg = (
                    f"Song Complete  •  Score: {self._score_snap.total_score:,} / 10,000"
                    + (f" ({acc_str})" if acc_str else "")
                    + "  •  Home to replay"
                )
            else:
                done_msg = "Song Complete  •  Press Home to replay or Esc to return to Editor"
            p.drawText(inner, Qt.AlignmentFlag.AlignCenter, done_msg)
        else:
            # Instrumental break between '- <hide> <show>' markers
            inst_font = QFont(self.font())
            inst_font.setPointSize(13 if not compact else 10)
            inst_font.setItalic(True)
            p.setFont(inst_font)
            p.setPen(QColor(203, 213, 225, 145))
            p.drawText(inner, Qt.AlignmentFlag.AlignCenter, "♪   Instrumental   ♪")

        # Draw 2-line USDX karaoke lyrics
        self._paint_lyrics_stage(
            p,
            lyrics_rect,
            ref_win,
            next_win if not song_finished else None,
            beat,
            base_color,
            compact=compact,
        )

    def _paint_countdown(
        self,
        p: QPainter,
        rect: QRectF,
        lead_ms: float,
        accent: QColor,
        compact: bool,
    ) -> None:
        max_bar_ms = 4000.0
        sec = lead_ms / 1000.0
        font = QFont(self.font())
        font.setPointSize(9 if compact else 10)
        font.setWeight(QFont.Weight.Bold)
        p.setFont(font)

        if lead_ms <= max_bar_ms:
            count_num = max(1, int(math.ceil(sec)))
            frac = max(0.0, min(1.0, lead_ms / max_bar_ms))
            bar_w = min(220.0, rect.width() * 0.34)
            bar_h = 6.0
            cx = rect.center().x()
            cy = rect.center().y()
            track = QRectF(cx - bar_w * 0.5, cy - bar_h * 0.5, bar_w, bar_h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 36))
            p.drawRoundedRect(track, 3.0, 3.0)

            fill_w = bar_w * frac
            fill_r = QRectF(cx - fill_w * 0.5, cy - bar_h * 0.5, fill_w, bar_h)
            col = QColor("#fbbf24") if count_num <= 1 else accent
            p.setBrush(col)
            p.drawRoundedRect(fill_r, 3.0, 3.0)

            p.setPen(col)
            p.drawText(
                QRectF(track.right() + 10.0, rect.top(), 90.0, rect.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"In {count_num}…",
            )
        else:
            p.setPen(QColor(203, 213, 225, 175))
            p.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                f"Next line in {sec:.1f} s",
            )

    def _paint_note_bars(
        self,
        p: QPainter,
        inner: QRectF,
        win: UsdxLineWindow,
        beat: float,
        base_color: QColor,
        fill_dark: QColor,
        *,
        mic_live: bool = False,
    ) -> None:
        span_beats = max(1.0, win.last_end_beat - win.first_beat)
        # Small horizontal inset so the first and last bars never hug the border
        pad_x = min(24.0, inner.width() * 0.03)
        plot_l = inner.left() + pad_x
        plot_w = max(20.0, inner.width() - 2.0 * pad_x)

        def beat_to_x(b: float) -> float:
            return plot_l + ((b - win.first_beat) / span_beats) * plot_w

        pitch_span = max(1, win.max_pitch - win.min_pitch)
        lane_h = inner.height() / float(pitch_span)
        bar_h = max(10.0, min(24.0, lane_h * 0.82))
        mid_y = inner.center().y()

        def pitch_to_y(pitch: float) -> float:
            frac = (win.max_pitch - pitch) / float(pitch_span)
            return inner.top() + frac * inner.height()

        for note in win.notes:
            x0 = beat_to_x(float(note.start))
            x1 = beat_to_x(float(note.end))
            bw = max(6.0, x1 - x0)
            cy = mid_y if note.kind in ("R", "G") else pitch_to_y(float(note.pitch))
            bar_rect = QRectF(x0, cy - bar_h * 0.5, bw, bar_h)
            radius = min(bar_h * 0.45, bw * 0.45, 9.0)

            # Determine per-kind USDX colors
            if note.kind == "*":
                edge = QColor("#fde047")
                top_fill = QColor("#fde047")
                bot_fill = QColor("#d97706")
                idle_fill = QColor(251, 191, 36, 36)
            elif note.kind == "F":
                edge = QColor("#cbd5e1")
                top_fill = QColor("#cbd5e1")
                bot_fill = QColor("#64748b")
                idle_fill = QColor(148, 163, 184, 28)
            elif note.kind == "R":
                edge = QColor("#fb923c")
                top_fill = QColor("#fdba74")
                bot_fill = QColor("#ea580c")
                idle_fill = QColor(251, 146, 60, 34)
            elif note.kind == "G":
                edge = QColor("#fbbf24")
                top_fill = QColor("#fde047")
                bot_fill = QColor("#ea580c")
                idle_fill = QColor(251, 191, 36, 40)
            else:
                edge = QColor(base_color)
                top_fill = QColor(base_color).lighter(115)
                bot_fill = QColor(fill_dark)
                idle_fill = QColor(base_color.red(), base_color.green(), base_color.blue(), 34)

            # Golden subtle outer glow
            if note.kind in ("*", "G"):
                glow_rect = bar_rect.adjusted(-3.0, -3.0, 3.0, 3.0)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(250, 204, 21, 38))
                p.drawRoundedRect(glow_rect, radius + 3.0, radius + 3.0)

            # Base hollow glass pill
            bar_path = QPainterPath()
            bar_path.addRoundedRect(bar_rect, radius, radius)
            p.fillPath(bar_path, idle_fill)

            # Rap diagonal hatch texture
            if note.kind in ("R", "G"):
                p.save()
                p.setClipPath(bar_path)
                p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
                step = 8.0
                sx = bar_rect.left() - bar_rect.height()
                while sx < bar_rect.right() + bar_rect.height():
                    p.drawLine(QPointF(sx, bar_rect.bottom()), QPointF(sx + bar_rect.height(), bar_rect.top()))
                    sx += step
                p.restore()

            # Swept playback fill (Preview mode) vs Earned Hit fill (Live Mic mode)
            dur = max(1e-3, float(note.duration))
            fill_frac = max(0.0, min(1.0, (beat - float(note.start)) / dur))
            sparkle_frac = fill_frac

            if mic_live and self._scorer is not None and note.kind != "F":
                hit_beats = self._scorer.hit_beats_for_note(note.id)
                sparkle_frac = len(hit_beats) / max(1.0, float(note.duration))
                p.save()
                p.setClipPath(bar_path)
                # Subtle translucent dim progress showing elapsed playback time
                if fill_frac > 0.0:
                    prog_r = QRectF(
                        bar_rect.left(), bar_rect.top(), bar_rect.width() * fill_frac, bar_rect.height()
                    )
                    p.fillRect(prog_r, QColor(255, 255, 255, 22))
                # Vivid glowing fill strictly on beats the singer hit
                if hit_beats:
                    sorted_hits = sorted(hit_beats)
                    spans: List[Tuple[int, int]] = []
                    s0 = prev = sorted_hits[0]
                    for hb in sorted_hits[1:]:
                        if hb == prev + 1:
                            prev = hb
                        else:
                            spans.append((s0, prev + 1))
                            s0 = prev = hb
                    spans.append((s0, prev + 1))

                    grad = QLinearGradient(bar_rect.left(), bar_rect.top(), bar_rect.left(), bar_rect.bottom())
                    grad.setColorAt(0.0, top_fill)
                    grad.setColorAt(1.0, bot_fill)
                    for sb, eb in spans:
                        hx0 = beat_to_x(max(float(note.start), float(sb)))
                        hx1 = beat_to_x(min(float(note.end), float(eb)))
                        hr = QRectF(hx0, bar_rect.top(), max(2.0, hx1 - hx0), bar_rect.height())
                        p.fillRect(hr, grad)
                        sheen = QRectF(hr.left(), hr.top() + 1.0, hr.width(), hr.height() * 0.36)
                        p.fillRect(sheen, QColor(255, 255, 255, 78))
                p.restore()
            elif fill_frac > 0.0:
                p.save()
                p.setClipPath(bar_path)
                fill_rect = QRectF(bar_rect.left(), bar_rect.top(), bar_rect.width() * fill_frac, bar_rect.height())
                grad = QLinearGradient(fill_rect.left(), fill_rect.top(), fill_rect.left(), fill_rect.bottom())
                grad.setColorAt(0.0, top_fill)
                grad.setColorAt(1.0, bot_fill)
                p.fillRect(fill_rect, grad)

                # Glossy upper highlight stripe (classic USDX glass bar sheen)
                sheen = QRectF(fill_rect.left(), fill_rect.top() + 1.0, fill_rect.width(), fill_rect.height() * 0.36)
                p.fillRect(sheen, QColor(255, 255, 255, 70))

                # Leading glow edge while actively singing this note
                if 0.0 < fill_frac < 1.0:
                    ex = fill_rect.right()
                    p.setPen(QPen(QColor(255, 255, 255, 230), 2.0))
                    p.drawLine(QPointF(ex, bar_rect.top() + 1.0), QPointF(ex, bar_rect.bottom() - 1.0))
                p.restore()

            # Crisp outer pill outline (dashed for Freestyle, solid for everything else)
            pen = QPen(edge, 1.8 if (fill_frac > 0.0 and not mic_live) or sparkle_frac > 0.0 else 1.4)
            if note.kind == "F":
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(bar_path)

            # Golden sparkles on '*' and 'G' bars
            if note.kind in ("*", "G") and bw >= 16.0:
                self._paint_golden_sparkles(p, bar_rect, sparkle_frac, beat)

        # Stage 2: Live sung pitch ribbon & voice cursor dot
        if mic_live and self._scorer is not None:
            self._paint_live_pitch_overlay(p, inner, win, beat, plot_l, plot_w, beat_to_x, pitch_to_y)

        # Moving USDX beat sweep cursor across the active line
        if win.first_beat - 0.5 <= beat <= win.last_end_beat + 0.5:
            cx = max(plot_l, min(plot_l + plot_w, beat_to_x(beat)))
            p.setPen(QPen(QColor(255, 255, 255, 42), 7.0))
            p.drawLine(QPointF(cx, inner.top() - 4.0), QPointF(cx, inner.bottom() + 4.0))
            p.setPen(QPen(QColor(255, 255, 255, 225), 2.0))
            p.drawLine(QPointF(cx, inner.top() - 4.0), QPointF(cx, inner.bottom() + 4.0))

    def _paint_live_pitch_overlay(
        self,
        p: QPainter,
        inner: QRectF,
        win: UsdxLineWindow,
        beat: float,
        plot_l: float,
        plot_w: float,
        beat_to_x,
        pitch_to_y,
    ) -> None:
        assert self._scorer is not None
        p.save()
        p.setClipRect(inner.adjusted(-6.0, -6.0, 6.0, 6.0))

        # 1. Recorded sung pitch ribbon for the active line
        pts = self._scorer.trace_for_line(win.line_index)
        if len(pts) >= 2:
            for i in range(1, len(pts)):
                a, b = pts[i - 1], pts[i]
                if (
                    b.beat - a.beat > 0.75
                    or a.note_id != b.note_id
                    or abs(b.folded_pitch - a.folded_pitch) > 3.0
                ):
                    continue
                x0 = max(plot_l, min(plot_l + plot_w, beat_to_x(a.beat)))
                x1 = max(plot_l, min(plot_l + plot_w, beat_to_x(b.beat)))
                y0 = max(inner.top(), min(inner.bottom(), pitch_to_y(a.folded_pitch)))
                y1 = max(inner.top(), min(inner.bottom(), pitch_to_y(b.folded_pitch)))
                if b.is_hit:
                    glow = QColor(52, 211, 153, 95)
                    core = QColor("#6ee7b7")
                else:
                    glow = QColor(251, 113, 133, 85)
                    core = QColor("#fda4af")
                p.setPen(QPen(glow, 7.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
                p.setPen(QPen(core, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(x0, y0), QPointF(x1, y1))

        # 2. Pulsing live voice cursor dot (works while singing AND while paused for pitch warm-up!)
        snap = self._score_snap
        if snap is not None and snap.current_folded_pitch is not None:
            if win.first_beat - 0.5 <= beat <= win.last_end_beat + 0.5:
                vx = max(plot_l, min(plot_l + plot_w, beat_to_x(beat)))
            else:
                vx = plot_l + 6.0
            vy = max(inner.top() + 3.0, min(inner.bottom() - 3.0, pitch_to_y(snap.current_folded_pitch)))

            if snap.current_is_hit:
                dot_col = QColor("#34d399")
                halo_col = QColor(52, 211, 153, 115)
            elif snap.current_note_id is not None:
                dot_col = QColor("#fb7185")
                halo_col = QColor(251, 113, 133, 105)
            else:
                dot_col = QColor("#38bdf8")
                halo_col = QColor(56, 189, 248, 95)

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo_col)
            p.drawEllipse(QPointF(vx, vy), 10.5, 10.5)
            p.setPen(QPen(QColor("#ffffff"), 1.6))
            p.setBrush(dot_col)
            p.drawEllipse(QPointF(vx, vy), 5.5, 5.5)

        p.restore()

    @staticmethod
    def _paint_golden_sparkles(p: QPainter, bar_rect: QRectF, fill_frac: float, beat: float) -> None:
        n_stars = max(1, min(4, int(bar_rect.width() // 28)))
        p.save()
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n_stars):
            frac_x = (i + 0.5) / n_stars
            if frac_x > max(0.25, fill_frac) and fill_frac > 0.0:
                continue
            sx = bar_rect.left() + bar_rect.width() * frac_x
            sy = bar_rect.top() + bar_rect.height() * (0.28 if i % 2 == 0 else 0.72)
            pulse = 0.65 + 0.35 * math.sin(beat * 2.2 + i * 1.7)
            r = (4.2 if fill_frac >= frac_x else 2.8) * pulse
            star = QPainterPath()
            star.moveTo(sx, sy - r)
            star.lineTo(sx + r * 0.28, sy - r * 0.28)
            star.lineTo(sx + r, sy)
            star.lineTo(sx + r * 0.28, sy + r * 0.28)
            star.lineTo(sx, sy + r)
            star.lineTo(sx - r * 0.28, sy + r * 0.28)
            star.lineTo(sx - r, sy)
            star.lineTo(sx - r * 0.28, sy - r * 0.28)
            star.closeSubpath()
            p.setBrush(QColor(255, 253, 220, 230 if fill_frac >= frac_x else 135))
            p.drawPath(star)
        p.restore()

    def _paint_lyrics_stage(
        self,
        p: QPainter,
        rect: QRectF,
        cur_win: Optional[UsdxLineWindow],
        next_win: Optional[UsdxLineWindow],
        beat: float,
        accent: QColor,
        *,
        compact: bool,
    ) -> None:
        # Subtle glass band behind the 2-line lyrics
        band_path = QPainterPath()
        band_path.addRoundedRect(rect, 10.0, 10.0)
        p.fillPath(band_path, QColor(8, 11, 19, 138))

        cur_h = rect.height() * 0.56
        cur_rect = QRectF(rect.left() + 16.0, rect.top() + 4.0, max(20.0, rect.width() - 32.0), cur_h)
        nxt_rect = QRectF(
            rect.left() + 16.0,
            cur_rect.bottom(),
            max(20.0, rect.width() - 32.0),
            max(18.0, rect.bottom() - cur_rect.bottom() - 4.0),
        )

        # 1. Active line with smooth per-syllable karaoke fill sweep
        if cur_win is not None:
            tokens = build_usdx_lyric_tokens(cur_win.notes)
            if tokens:
                self._paint_karaoke_line(p, cur_rect, tokens, beat, accent, compact=compact)

        # 2. Next line preview (muted white underneath)
        if next_win is not None:
            nxt_text = format_plain_lyric_line(next_win.notes)
            if nxt_text:
                nfont = QFont(self.font())
                base_pt = 13 if compact else 17
                nfont.setPointSize(base_pt)
                nfont.setWeight(QFont.Weight.Medium)
                fm = QFontMetricsF(nfont)
                while fm.horizontalAdvance(nxt_text) > nxt_rect.width() and base_pt > 10:
                    base_pt -= 1
                    nfont.setPointSize(base_pt)
                    fm = QFontMetricsF(nfont)
                p.setFont(nfont)
                # Drop shadow
                p.setPen(QColor(0, 0, 0, 170))
                p.drawText(nxt_rect.translated(1.5, 1.5), Qt.AlignmentFlag.AlignCenter, nxt_text)
                p.setPen(QColor(226, 232, 240, 145))
                p.drawText(nxt_rect, Qt.AlignmentFlag.AlignCenter, nxt_text)

    def _paint_karaoke_line(
        self,
        p: QPainter,
        rect: QRectF,
        tokens: Sequence[UsdxLyricToken],
        beat: float,
        accent: QColor,
        *,
        compact: bool,
    ) -> None:
        base_pt = 19 if compact else 27
        font = QFont(self.font())
        font.setPointSize(base_pt)
        font.setWeight(QFont.Weight.Bold)

        def measure_tokens(pt: int) -> Tuple[float, float, List[Tuple[UsdxLyricToken, QFont, float, float]]]:
            f_reg = QFont(font)
            f_reg.setPointSize(pt)
            f_ita = QFont(f_reg)
            f_ita.setItalic(True)
            fm_reg = QFontMetricsF(f_reg)
            sp_w = fm_reg.horizontalAdvance(" ")
            items: List[Tuple[UsdxLyricToken, QFont, float, float]] = []
            x = 0.0
            for tok in tokens:
                if tok.leading_space and items:
                    x += sp_w
                tf = f_ita if tok.kind == "F" else f_reg
                tw = QFontMetricsF(tf).horizontalAdvance(tok.text)
                items.append((tok, tf, x, tw))
                x += tw
            return x, fm_reg.ascent() - fm_reg.descent(), items

        total_w, _h, laid_out = measure_tokens(base_pt)
        while total_w > rect.width() and base_pt > 12:
            base_pt -= 1
            total_w, _h, laid_out = measure_tokens(base_pt)

        start_x = rect.center().x() - total_w * 0.5
        fm_base = QFontMetricsF(laid_out[0][1])
        baseline_y = rect.center().y() + (fm_base.ascent() - fm_base.descent()) * 0.5

        for tok, tf, rel_x, tw in laid_out:
            tx = start_x + rel_x
            p.setFont(tf)

            # Determine active/sung fill color by note kind
            if tok.kind in ("*", "G"):
                lit_col = QColor("#fde047")
            elif tok.kind == "R":
                lit_col = QColor("#fb923c")
            elif tok.kind == "F":
                lit_col = QColor("#c4b5fd")
            else:
                lit_col = QColor(accent)

            dur = max(1e-3, tok.end_beat - tok.start_beat)
            sweep = max(0.0, min(1.0, (beat - tok.start_beat) / dur))

            # Subtle halo hugging the currently active syllable tightly
            if 0.0 < sweep < 1.0:
                glow_col = QColor(lit_col)
                glow_col.setAlpha(36)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(glow_col)
                pad_v = 3.0 if compact else 4.0
                halo_top = baseline_y - fm_base.ascent() - pad_v
                halo_h = fm_base.ascent() + fm_base.descent() + 2.0 * pad_v
                p.drawRoundedRect(
                    QRectF(tx - 6.0, halo_top, tw + 12.0, halo_h),
                    8.0,
                    8.0,
                )
                p.setBrush(Qt.BrushStyle.NoBrush)

            # Drop shadow + base upcoming text (crisp white)
            p.setPen(QColor(0, 0, 0, 200))
            p.drawText(QPointF(tx + 2.0, baseline_y + 2.0), tok.text)
            p.setPen(QColor("#e2e8f0" if tok.kind != "F" else "#cbd5e1"))
            p.drawText(QPointF(tx, baseline_y), tok.text)

            # Smooth left-to-right karaoke sweep overlay
            if sweep > 0.0:
                p.save()
                clip = QRectF(tx - 1.0, rect.top(), (tw + 2.0) * sweep, rect.height())
                p.setClipRect(clip)
                p.setPen(lit_col)
                p.drawText(QPointF(tx, baseline_y), tok.text)
                p.restore()

    def _paint_scrubber(self, p: QPainter, _rect: QRectF) -> None:
        assert self._project is not None
        r = self._scrubber_rect()
        total_ms = max(1.0, self._project.total_ms)
        track_h = 6.0
        track = QRectF(r.left(), r.center().y() - track_h * 0.5, r.width(), track_h)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 34))
        p.drawRoundedRect(track, 3.0, 3.0)

        # Progress fill
        prog = max(0.0, min(1.0, self._playhead_ms / total_ms))
        if prog > 0.0:
            fill = QRectF(track.left(), track.top(), track.width() * prog, track.height())
            p.setBrush(QColor(COLORS["accent"]))
            p.drawRoundedRect(fill, 3.0, 3.0)

        # UltraStar line-break ticks & flagged-line markers
        for win in self.primary_windows():
            t_ms = max(0.0, self._project.beat_to_ms(win.first_beat))
            tx = track.left() + max(0.0, min(1.0, t_ms / total_ms)) * track.width()
            if win.line_index in self._flagged_lines:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(COLORS["warning"]))
                p.drawEllipse(QPointF(tx, track.center().y()), 4.5, 4.5)
            else:
                p.setPen(QPen(QColor(255, 255, 255, 85), 1.0))
                p.drawLine(QPointF(tx, track.top() - 2.0), QPointF(tx, track.bottom() + 2.0))

        # Playhead knob
        kx = track.left() + prog * track.width()
        p.setPen(QPen(QColor("#ffffff"), 1.5))
        p.setBrush(QColor(COLORS["playhead"]))
        p.drawEllipse(QPointF(kx, track.center().y()), 5.5, 5.5)


# --------------------------------------------------------------------------- #
# Complete USDX Preview Widget (HUD bar + 60 fps stage canvas)
# --------------------------------------------------------------------------- #

class UsdxPreviewWidget(QWidget):
    """Complete USDX Preview & Live Test-Sing pane hosted inside SongEditorWindow's main stack."""

    exit_requested = Signal()
    seek_requested = Signal(float)  # target_ms
    flagged_lines_changed = Signal(object)  # Set[int]
    mic_status_message = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._project: Optional[SongProject] = None
        self._playhead_ms: float = 0.0
        self._playback_speed: float = 1.0
        self._playing: bool = False
        self._flagged_lines: Set[int] = set()
        self._cover_path: Optional[str] = None
        self._mic_devices: List[Tuple[str, Optional[object]]] = [("System Default Microphone", None)]
        self._mic_devices_loaded: bool = False

        prefs = load_editor_prefs()
        saved_diff = str(prefs.get("usdx_difficulty", "medium"))
        if saved_diff not in DIFFICULTY_LABELS:
            saved_diff = "medium"
        saved_latency = int(prefs.get("usdx_latency_ms", 0))
        saved_latency = max(-250, min(250, saved_latency))
        saved_gate_pct = int(prefs.get("usdx_mic_gate_pct", max(1, round(DEFAULT_RMS_GATE * 100))))
        saved_gate_pct = max(1, min(25, saved_gate_pct))
        self._preferred_mic_name: str = str(prefs.get("usdx_mic_device", ""))

        self.mic_engine = MicrophonePitchEngine(rms_gate=saved_gate_pct / 100.0)
        self.scorer: Optional[UsdxScoringSession] = None
        self._mic_active: bool = False

        self._mic_timer = QTimer(self)
        self._mic_timer.setInterval(16)  # ~60 fps live pitch & VU polling
        self._mic_timer.timeout.connect(self.tick_mic)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # Row 1: Top HUD strip (scoped QSS so child buttons/badges retain theme styling)
        hud = QWidget()
        hud.setObjectName("usdxHud")
        hud.setStyleSheet(
            f"#usdxHud {{ background-color: {COLORS['bg_panel']}; border-bottom: 1px solid {COLORS['border']}; }}"
        )
        hl = QHBoxLayout(hud)
        hl.setContentsMargins(12, 6, 12, 6)
        hl.setSpacing(8)

        self.lbl_cover = QLabel()
        self.lbl_cover.setFixedSize(30, 30)
        self.lbl_cover.setScaledContents(True)
        self.lbl_cover.setStyleSheet(
            f"border: 1px solid {COLORS['border_strong']}; border-radius: 4px; background: {COLORS['bg_surface']};"
        )
        self.lbl_cover.setVisible(False)
        hl.addWidget(self.lbl_cover)

        self.lbl_mode = QLabel("USDX PREVIEW")
        self.lbl_mode.setProperty("role", "badge-info")
        hl.addWidget(self.lbl_mode)

        self.lbl_line_info = QLabel("Line —")
        self.lbl_line_info.setStyleSheet("font-weight: 600; font-size: 12px;")
        hl.addWidget(self.lbl_line_info)

        self.lbl_hint = QLabel("Space: Play/Pause  •  ←/→: Line  •  R: Restart Line  •  M: Flag  •  Esc: Editor")
        self.lbl_hint.setProperty("role", "muted")
        hl.addWidget(self.lbl_hint)

        hl.addStretch(1)

        self.btn_start = QPushButton("⏮ Start")
        self.btn_start.setProperty("role", "pill")
        self.btn_start.setToolTip("Jump to beginning of song (Home)")
        self.btn_start.clicked.connect(self.jump_to_start)

        self.btn_restart_line = QPushButton("↺ Line")
        self.btn_restart_line.setProperty("role", "pill")
        self.btn_restart_line.setToolTip("Jump to start of current line (R)")
        self.btn_restart_line.clicked.connect(self.restart_current_line)

        self.btn_prev = QPushButton("◀ Prev")
        self.btn_prev.setProperty("role", "pill")
        self.btn_prev.setToolTip("Previous UltraStar line (Left / Up)")
        self.btn_prev.clicked.connect(lambda: self.step_line(-1))

        self.btn_next = QPushButton("Next ▶")
        self.btn_next.setProperty("role", "pill")
        self.btn_next.setToolTip("Next UltraStar line (Right / Down)")
        self.btn_next.clicked.connect(lambda: self.step_line(1))

        self.btn_flag = QPushButton("⚑ Flag Line")
        self.btn_flag.setCheckable(True)
        self.btn_flag.setProperty("role", "pill")
        self.btn_flag.setToolTip("Flag the current line to inspect/fix when returning to the Editor (M)")
        self.btn_flag.clicked.connect(self.toggle_flag_current_line)

        self.btn_back = QPushButton("Back to Editor")
        self.btn_back.setProperty("role", "primary")
        self.btn_back.setToolTip("Return to Piano-Roll Editor (Esc / F5)")
        self.btn_back.clicked.connect(self.exit_requested.emit)

        for btn in (
            self.btn_start,
            self.btn_restart_line,
            self.btn_prev,
            self.btn_next,
            self.btn_flag,
            self.btn_back,
        ):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            hl.addWidget(btn)

        v.addWidget(hud)

        # Row 2: Live Microphone, Calibration & USDX Score Strip (Stage 2)
        mic_bar = QWidget()
        mic_bar.setObjectName("usdxMicBar")
        mic_bar.setStyleSheet(
            f"#usdxMicBar {{ background-color: #161a23; border-bottom: 1px solid {COLORS['border']}; }}"
        )
        ml = QHBoxLayout(mic_bar)
        ml.setContentsMargins(12, 5, 12, 5)
        ml.setSpacing(7)

        self.btn_mic = QPushButton("🎤 Mic: Off")
        self.btn_mic.setCheckable(True)
        self.btn_mic.setChecked(False)
        self.btn_mic.setProperty("role", "pill")
        self.btn_mic.setToolTip("Enable live microphone pitch tracking & USDX 0–10,000 scoring")
        self.btn_mic.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_mic.clicked.connect(self._on_mic_toggled)
        ml.addWidget(self.btn_mic)

        self.cb_mic_device = QComboBox()
        self.cb_mic_device.setMaximumWidth(215)
        self.cb_mic_device.setMinimumWidth(145)
        self.cb_mic_device.addItem("System Default Microphone", None)
        self.cb_mic_device.setToolTip("Select microphone input device")
        self.cb_mic_device.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_mic_device.currentIndexChanged.connect(self._on_mic_device_changed)
        ml.addWidget(self.cb_mic_device)

        self.mic_meter = _MicLevelMeter(self)
        ml.addWidget(self.mic_meter)

        lbl_gate = QLabel("Gate:")
        lbl_gate.setProperty("role", "muted")
        ml.addWidget(lbl_gate)
        self.sp_gate = QSpinBox()
        self.sp_gate.setRange(1, 25)
        self.sp_gate.setValue(saved_gate_pct)
        self.sp_gate.setSuffix("%")
        self.sp_gate.setFixedWidth(58)
        self.sp_gate.setToolTip("Microphone noise-gate threshold (ignore room noise below this level)")
        self.sp_gate.valueChanged.connect(self._on_gate_changed)
        ml.addWidget(self.sp_gate)

        lbl_diff = QLabel("Diff:")
        lbl_diff.setProperty("role", "muted")
        ml.addWidget(lbl_diff)
        self.cb_difficulty = QComboBox()
        for key, label in DIFFICULTY_LABELS.items():
            self.cb_difficulty.addItem(label, key)
        idx_diff = self.cb_difficulty.findData(saved_diff)
        if idx_diff >= 0:
            self.cb_difficulty.setCurrentIndex(idx_diff)
        self.cb_difficulty.setFixedWidth(138)
        self.cb_difficulty.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_difficulty.setToolTip("USDX pitch matching tolerance (octave-invariant)")
        self.cb_difficulty.currentIndexChanged.connect(self._on_difficulty_changed)
        ml.addWidget(self.cb_difficulty)

        lbl_lat = QLabel("Latency:")
        lbl_lat.setProperty("role", "muted")
        ml.addWidget(lbl_lat)
        self.sp_latency = QSpinBox()
        self.sp_latency.setRange(-250, 250)
        self.sp_latency.setSingleStep(10)
        self.sp_latency.setValue(saved_latency)
        self.sp_latency.setSuffix(" ms")
        self.sp_latency.setFixedWidth(78)
        self.sp_latency.setToolTip(
            "Audio/microphone round-trip latency offset (increase if your singing registers slightly late)"
        )
        self.sp_latency.valueChanged.connect(self._on_latency_changed)
        ml.addWidget(self.sp_latency)

        ml.addStretch(1)

        self.lbl_sung_pitch = QLabel("♪ —")
        self.lbl_sung_pitch.setFixedWidth(58)
        self.lbl_sung_pitch.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sung_pitch.setProperty("role", "badge-info")
        self.lbl_sung_pitch.setToolTip("Live detected singing pitch")
        ml.addWidget(self.lbl_sung_pitch)

        self.lbl_score = QLabel("Score: 00000")
        self.lbl_score.setStyleSheet(
            "font-weight: 700; font-size: 13px; color: #fde047; padding: 2px 6px;"
        )
        self.lbl_score.setToolTip("USDX live singing score (0 – 10,000)")
        ml.addWidget(self.lbl_score)

        self.lbl_accuracy = QLabel("—")
        self.lbl_accuracy.setProperty("role", "muted")
        self.lbl_accuracy.setFixedWidth(48)
        self.lbl_accuracy.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_accuracy.setToolTip("Hit accuracy across sung beats so far")
        ml.addWidget(self.lbl_accuracy)

        self.btn_reset_score = QPushButton("↺ Score")
        self.btn_reset_score.setProperty("role", "pill")
        self.btn_reset_score.setToolTip("Reset live singing score and traces")
        self.btn_reset_score.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reset_score.clicked.connect(self.reset_score)
        ml.addWidget(self.btn_reset_score)

        v.addWidget(mic_bar)

        # Main USDX 60 fps canvas
        self.canvas = _UsdxStageCanvas(self)
        self.canvas.seek_requested.connect(self.seek_requested.emit)
        v.addWidget(self.canvas, 1)

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    @property
    def flagged_lines(self) -> Set[int]:
        return set(self._flagged_lines)

    @property
    def is_mic_active(self) -> bool:
        return self._mic_active

    @property
    def difficulty(self) -> str:
        return str(self.cb_difficulty.currentData() or "medium")

    @property
    def latency_ms(self) -> int:
        return int(self.sp_latency.value())

    def refresh_mic_devices(self, *, force: bool = False) -> None:
        if self._mic_devices_loaded and not force:
            return
        self._mic_devices_loaded = True
        cur_name = self.cb_mic_device.currentText() if self.cb_mic_device.count() > 0 else self._preferred_mic_name
        target_name = self._preferred_mic_name or cur_name
        self._mic_devices = list_capture_devices()
        self.cb_mic_device.blockSignals(True)
        self.cb_mic_device.clear()
        selected_idx = 0
        for idx, (name, dev_id) in enumerate(self._mic_devices):
            self.cb_mic_device.addItem(name, dev_id)
            if target_name and name == target_name:
                selected_idx = idx
        self.cb_mic_device.setCurrentIndex(selected_idx)
        self.cb_mic_device.blockSignals(False)

    def start_mic(self) -> bool:
        self.refresh_mic_devices()
        idx = max(0, self.cb_mic_device.currentIndex())
        name, dev_id = self._mic_devices[idx] if idx < len(self._mic_devices) else ("System Default Microphone", None)
        self.mic_engine.set_rms_gate(self.sp_gate.value() / 100.0)
        ok = self.mic_engine.start(device_id=dev_id, device_name=name)
        if not ok:
            self._set_mic_ui_active(False)
            err = self.mic_engine.error_message or "unknown capture error"
            self.mic_status_message.emit(f"Could not open microphone '{name}': {err}")
            return False
        self._activate_live_scoring_state()
        self.mic_status_message.emit(f"Live microphone active: {name} ({DIFFICULTY_LABELS[self.difficulty]})")
        return True

    def enable_offline_mic_mode(self) -> None:
        """Activate live scoring & canvas visualization without opening hardware capture (for tests/offline)."""
        self._activate_live_scoring_state()

    def _activate_live_scoring_state(self) -> None:
        self._mic_active = True
        if self._project is not None and self.scorer is None:
            self._rebuild_scorer()
        self._set_mic_ui_active(True)
        self._mic_timer.start()
        self.tick_mic()

    def stop_mic(self) -> None:
        was_active = self._mic_active
        self._mic_timer.stop()
        self.mic_engine.stop()
        self._mic_active = False
        self._set_mic_ui_active(False)
        self.mic_meter.set_state(0.0, rms_to_meter_level(self.mic_engine.rms_gate), False)
        self.lbl_sung_pitch.setText("♪ —")
        self.canvas.set_live_state(self.scorer, None, mic_active=False)
        if was_active:
            self.mic_status_message.emit("Live microphone stopped")

    def toggle_mic(self) -> None:
        if self._mic_active:
            self.stop_mic()
        else:
            self.start_mic()

    def reset_score(self) -> None:
        if self.scorer is not None:
            self.scorer.reset()
        self._update_score_labels(None)
        self.canvas.set_live_state(
            self.scorer,
            self.scorer.snapshot() if self.scorer is not None else None,
            mic_active=self._mic_active,
        )

    def _set_mic_ui_active(self, active: bool) -> None:
        self.btn_mic.blockSignals(True)
        self.btn_mic.setChecked(active)
        self.btn_mic.setText("🎤 Mic: Live" if active else "🎤 Mic: Off")
        self.btn_mic.blockSignals(False)
        self.lbl_mode.setText("USDX LIVE SING" if active else "USDX PREVIEW")

    def _rebuild_scorer(self) -> None:
        if self._project is None or self._project.is_empty:
            self.scorer = None
            self._update_score_labels(None)
            return
        voices = self.canvas.active_voices_to_render()
        score_voice = voices[0] if (self._project.is_duet and voices) else None
        self.scorer = UsdxScoringSession(
            self._project,
            voice=score_voice,
            difficulty=self.difficulty,
        )
        self._update_score_labels(self.scorer.snapshot())

    def _update_score_labels(self, snap: Optional[UsdxScoreSnapshot]) -> None:
        if snap is None:
            self.lbl_score.setText("Score: 00000")
            self.lbl_score.setToolTip("USDX live singing score (0 – 10,000)")
            self.lbl_accuracy.setText("—")
            return
        self.lbl_score.setText(f"Score: {snap.total_score:05d}")
        self.lbl_score.setToolTip(
            f"Base: {snap.base_score}  •  Golden: {snap.golden_score}  •  Line Bonus: {snap.line_bonus}"
        )
        if snap.accuracy_pct is not None:
            self.lbl_accuracy.setText(f"{int(round(snap.accuracy_pct))}%")
        else:
            self.lbl_accuracy.setText("—")

    def tick_mic(self) -> Optional[UsdxScoreSnapshot]:
        """Poll microphone snapshot once, update live score & meter, and repaint the stage."""
        if not self._mic_active or self._project is None or self._project.is_empty:
            return None
        if self.scorer is None:
            self._rebuild_scorer()
        if self.scorer is None:
            return None

        raw_pitch, voiced, _rms, vu_level, _conf = self.mic_engine.snapshot()
        self.mic_meter.set_state(vu_level, rms_to_meter_level(self.mic_engine.rms_gate), True)

        # Scale hardware wall-clock latency by playback speed to get exact song-time offset
        effective_ms = max(0.0, self._playhead_ms - float(self.latency_ms) * self._playback_speed)
        effective_beat = self._project.ms_to_beat(effective_ms)
        snap = self.scorer.record_sample(
            effective_beat,
            raw_pitch,
            voiced,
            is_playing=self._playing,
        )

        if raw_pitch is not None:
            self.lbl_sung_pitch.setText(f"♪ {pitch_to_name(int(round(raw_pitch)))}")
        elif voiced:
            self.lbl_sung_pitch.setText("♪ Rap")
        else:
            self.lbl_sung_pitch.setText("♪ —")

        self._update_score_labels(snap)
        self.canvas.set_live_state(self.scorer, snap, mic_active=True)
        return snap

    def clear_flags(self) -> None:
        if self._flagged_lines:
            self._flagged_lines.clear()
            self.canvas.set_flagged_lines(self._flagged_lines)
            self._refresh_hud()
            self.flagged_lines_changed.emit(set())

    def set_project(self, project: SongProject) -> None:
        project_changed = self._project is not None and project is not self._project
        self._project = project
        if project_changed:
            self._flagged_lines.clear()
            self.canvas.set_flagged_lines(self._flagged_lines)
        self.canvas.set_project(project)
        self._rebuild_scorer()
        self.canvas.set_live_state(
            self.scorer,
            self.scorer.snapshot() if (self._mic_active and self.scorer is not None) else None,
            mic_active=self._mic_active,
        )
        self._refresh_cover()
        self._refresh_hud()

    def set_playhead_ms(self, ms: float) -> None:
        self._playhead_ms = max(0.0, ms)
        self.canvas.set_playhead_ms(self._playhead_ms)
        self._refresh_hud()

    def set_playing(self, playing: bool) -> None:
        self._playing = playing
        self.canvas.set_playing(playing)

    def set_playback_speed(self, rate: float) -> None:
        self._playback_speed = max(0.25, min(2.0, float(rate)))

    def current_line_index(self) -> Optional[int]:
        cur, nxt, _ = self.canvas.current_primary_window()
        ref = cur or nxt
        return ref.line_index if ref is not None else None

    def jump_to_start(self) -> None:
        if self._mic_active:
            self.reset_score()
        self.seek_requested.emit(0.0)

    def restart_current_line(self) -> None:
        if self._project is None:
            return
        cur, nxt, _ = self.canvas.current_primary_window()
        ref = cur or nxt
        if ref is None:
            return
        if self._mic_active and self.scorer is not None:
            self.scorer.reset_line(ref.line_index)
            self._update_score_labels(self.scorer.snapshot())
        # Jump slightly ahead of the line's first note (0.8 s lead-in or break_beat) for natural singing entry
        lead_beats = 800.0 / max(1e-3, self._project.ms_per_beat)
        target_beat = max(0.0, ref.first_beat - lead_beats)
        if ref.order_index > 0 and ref.show_beat > -1e8:
            target_beat = max(ref.show_beat, target_beat)
        self.seek_requested.emit(max(0.0, self._project.beat_to_ms(target_beat)))

    # ----------------------------------------------------------------------- #
    # Mic / Scoring control callbacks
    # ----------------------------------------------------------------------- #

    def _save_mic_prefs(self) -> None:
        prefs = load_editor_prefs()
        prefs["usdx_difficulty"] = self.difficulty
        prefs["usdx_latency_ms"] = self.latency_ms
        prefs["usdx_mic_gate_pct"] = int(self.sp_gate.value())
        if self.cb_mic_device.count() > 0:
            prefs["usdx_mic_device"] = self.cb_mic_device.currentText()
        save_editor_prefs(prefs)

    def _on_mic_toggled(self, checked: bool) -> None:
        if checked:
            self.start_mic()
        else:
            self.stop_mic()

    def _on_mic_device_changed(self, _index: int) -> None:
        self._preferred_mic_name = self.cb_mic_device.currentText()
        self._save_mic_prefs()
        if self._mic_active and self.mic_engine.is_running:
            self.start_mic()

    def _on_gate_changed(self, pct: int) -> None:
        self.mic_engine.set_rms_gate(pct / 100.0)
        self.mic_meter.set_state(
            self.mic_engine.snapshot()[3] if self._mic_active else 0.0,
            rms_to_meter_level(self.mic_engine.rms_gate),
            self._mic_active,
        )
        self._save_mic_prefs()

    def _on_difficulty_changed(self, _index: int) -> None:
        if self.scorer is not None:
            self.scorer.set_difficulty(self.difficulty)
        self._save_mic_prefs()

    def _on_latency_changed(self, _val: int) -> None:
        self._save_mic_prefs()

    def step_line(self, delta: int) -> None:
        if self._project is None:
            return
        wins = self.canvas.primary_windows()
        if not wins:
            return
        cur, nxt, _ = self.canvas.current_primary_window()
        if cur is not None:
            cur_ord = cur.order_index
        elif nxt is not None:
            cur_ord = nxt.order_index if delta > 0 else max(0, nxt.order_index - 1)
        else:
            cur_ord = 0
        target_ord = max(0, min(len(wins) - 1, cur_ord + delta))
        target_win = wins[target_ord]
        lead_beats = 800.0 / max(1e-3, self._project.ms_per_beat)
        target_beat = max(0.0, target_win.first_beat - lead_beats)
        if target_ord > 0 and target_win.show_beat > -1e8:
            target_beat = max(target_win.show_beat, target_beat)
        self.seek_requested.emit(max(0.0, self._project.beat_to_ms(target_beat)))

    def toggle_flag_current_line(self) -> Optional[Tuple[int, bool]]:
        li = self.current_line_index()
        if li is None:
            return None
        if li in self._flagged_lines:
            self._flagged_lines.remove(li)
            flagged = False
        else:
            self._flagged_lines.add(li)
            flagged = True
        self.canvas.set_flagged_lines(self._flagged_lines)
        self._refresh_hud()
        self.flagged_lines_changed.emit(set(self._flagged_lines))
        return li, flagged

    # ----------------------------------------------------------------------- #
    # Internal HUD helpers
    # ----------------------------------------------------------------------- #

    def _refresh_cover(self) -> None:
        if self._project is None:
            self._cover_path = None
            self.lbl_cover.setVisible(False)
            return
        path = resolve_project_image_path(self._project, "#COVER")
        if path == self._cover_path:
            return
        self._cover_path = path
        if path:
            pm = QPixmap(path)
            if not pm.isNull():
                self.lbl_cover.setPixmap(pm)
                self.lbl_cover.setVisible(True)
                return
        self.lbl_cover.setVisible(False)

    def _refresh_hud(self) -> None:
        wins = self.canvas.primary_windows()
        has_lines = bool(wins)
        for btn in (self.btn_start, self.btn_restart_line, self.btn_prev, self.btn_next, self.btn_flag):
            btn.setEnabled(has_lines)

        if not has_lines:
            self.lbl_line_info.setText("No notes")
            self.btn_flag.blockSignals(True)
            self.btn_flag.setChecked(False)
            self.btn_flag.setText("⚑ Flag Line")
            self.btn_flag.blockSignals(False)
            return

        cur, nxt, is_gap_or_done = self.canvas.current_primary_window()
        ref = cur or nxt
        n_total = len(wins)
        if cur is not None and nxt is None and is_gap_or_done:
            self.lbl_line_info.setText(f"Complete ({n_total} lines)")
        elif cur is None and nxt is not None:
            self.lbl_line_info.setText(f"Break → Line {nxt.order_index + 1} / {n_total}")
        elif ref is not None:
            self.lbl_line_info.setText(f"Line {ref.order_index + 1} / {n_total}")

        cur_li = ref.line_index if ref is not None else None
        is_flagged = cur_li is not None and cur_li in self._flagged_lines
        n_flags = len(self._flagged_lines)
        self.btn_flag.blockSignals(True)
        self.btn_flag.setChecked(is_flagged)
        flag_suffix = f" ({n_flags})" if n_flags > 0 else ""
        self.btn_flag.setText(("⚑ Flagged" if is_flagged else "⚑ Flag Line") + flag_suffix)
        self.btn_flag.blockSignals(False)
