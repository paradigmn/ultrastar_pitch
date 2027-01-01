#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Editable UltraStar song document model backed by ultrastar_pitch's real
ProjectParser (v1/v2/legacy, encodings, duets, atomic save, audio path resolution)
and note_hygiene (DRC checks and auto-fixes).
"""

from __future__ import annotations

import copy
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .. import note_hygiene
from ..detection_pipeline import collect_warnings
from ..line_confidence import RISK_LIMIT
from ..project_parser import ProjectParser, ProjectParserError, set_output_mode
from ..vocal_separator import default_model_path as default_vocal_path


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

MIN_CANDIDATE_PROB = 0.01       # hide runner-up candidates below 1% (never show '0%')
PITCH_UNCERTAIN_THRESHOLD = 0.90  # flag notes with top-1 probability below 90% in 'Uncertain' filter


def format_prob_pct(prob: float) -> str:
    """Format a model probability (0..1) honestly without misleading '100%' or '0%' labels."""
    if prob >= 0.995:
        return ">99%"
    pct = int(round(prob * 100.0))
    if pct <= 0:
        return "<1%"
    return f"{min(99, pct)}%"

NOTE_KIND_LABELS = {
    ":": "Normal",
    "*": "Golden",
    "F": "Freestyle",
    "R": "Rap",
    "G": "Golden Rap",
}

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_HEADER_LINE_RE = re.compile(r"^\s*#\s*(?P<key>[^:]*?)\s*:\s*(?P<value>.*?)\s*$")
_NOTE_LINE_RE = re.compile(
    r"^\s*(?P<type>[:*FRG])\s+(?P<start>-?\d+)\s+(?P<length>-?\d+)\s+(?P<pitch>[+-]?\d+)(?=\s|$)"
)
_BREAK_LINE_RE = re.compile(r"^\s*-\s*(?P<beat>-?\d+)?(?:\s+(?P<beat2>-?\d+))?")
_VOICE_LINE_RE = re.compile(r"^\s*P\s*(?P<voice>\d)\s*$")


def parse_version_tuple(raw: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """Parse '#VERSION' string like '1.1.0' or '2.0.0' into a 3-tuple, or None."""
    if not raw:
        return None
    m = _VERSION_RE.match(raw.strip())
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def pitch_to_name(usdx_pitch: int) -> str:
    """Convert an UltraStar pitch integer (0 = C4 in common convention) to note name."""
    midi = 60 + usdx_pitch
    name = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def format_time(ms: float) -> str:
    """Format milliseconds as m:ss.dd."""
    if ms < 0:
        ms = 0.0
    total_s = ms / 1000.0
    mins = int(total_s // 60)
    secs = total_s - mins * 60
    return f"{mins}:{secs:05.2f}"


def format_clock(ms: float) -> str:
    """Format milliseconds as m:ss for compact anchors/labels."""
    total_s = max(0, int(round(ms / 1000.0)))
    return f"{total_s // 60}:{total_s % 60:02d}"


def _format_number(value: float) -> str:
    """Format BPM/GAP cleanly without trailing '.0' while preserving decimals."""
    if math.isfinite(value) and value == int(value):
        return str(int(value))
    return f"{value:g}"


@dataclass
class Note:
    """Single UltraStar note / syllable."""

    id: int
    kind: str  # ':', '*', 'F', 'R', 'G'
    start: int  # start beat
    duration: int  # duration in beats
    pitch: int  # UltraStar pitch (0 = C4)
    text: str  # syllable text (leading space denotes word start, '~' = melisma)
    line_index: int  # 0-based page/line index
    voice: int = 1  # duet voice number (1 = P1, 2 = P2, ...)
    original_pitch: Optional[int] = None  # pitch prior to pitch detection (for diff view)
    original_start_ms: Optional[float] = None  # start time (ms) prior to retiming (for diff view)
    original_end_ms: Optional[float] = None  # end time (ms) prior to retiming (for diff view)
    rmvpe_pitch: Optional[float] = None  # median continuous RMVPE pitch in UltraStar semitones
    confidence: float = 0.92  # 0..1 legacy note confidence
    # Top-K most likely pitches from pitch detection: [(usdx_pitch, probability 0..1), ...]
    # Sorted descending by probability; empty when unanalyzed.
    pitch_candidates: List[Tuple[int, float]] = field(default_factory=list)

    @property
    def has_pitch_candidates(self) -> bool:
        return len(self.pitch_candidates) > 0

    @property
    def active_pitch_confidence(self) -> Optional[float]:
        """Probability of the note's currently selected pitch (or top-1 if custom pitch)."""
        if not self.pitch_candidates:
            return None
        for p, prob in self.pitch_candidates:
            if p == self.pitch:
                return prob
        return self.pitch_candidates[0][1]

    @property
    def is_pitch_uncertain(self) -> bool:
        """True when pitch detection ran and the active pitch has noticeable competition (<90%)."""
        conf = self.active_pitch_confidence
        return conf is not None and conf < PITCH_UNCERTAIN_THRESHOLD

    @property
    def end(self) -> int:
        return self.start + self.duration

    @property
    def pitch_changed(self) -> bool:
        return self.original_pitch is not None and self.original_pitch != self.pitch


@dataclass
class SongLine:
    """One lyric page / line separated by '-' line breaks in UltraStar."""

    index: int
    break_beat: Optional[int] = None  # beat of the '-' marker BEFORE this line (None for line 0 / voice start)
    break_beat2: Optional[int] = None  # optional 2nd beat in '- <hide> <show>' markers
    voice: int = 1  # duet voice number (1 = P1, 2 = P2, ...)
    risk: Optional[float] = None  # line_confidence risk (0..1), or None if not analyzed yet
    anchor_ms: Optional[float] = None  # optional '@m:ss' manual anchor timestamp
    status_note: str = ""  # e.g., 'added repeat', 'uncertain timing'
    # Structural anomalies preserved for faithful DRC reporting & roundtrip (double/leading '-' lines)
    extra_breaks: List[Tuple[Optional[int], Optional[int]]] = field(default_factory=list)
    # Round-trip preservation of '-' breaks appearing immediately before a P1/P2 marker and body comments
    pre_voice_breaks: List[Tuple[Optional[int], Optional[int]]] = field(default_factory=list)
    prefix_raw_lines: List[str] = field(default_factory=list)

    @property
    def is_uncertain(self) -> bool:
        return self.risk is not None and self.risk >= RISK_LIMIT


@dataclass
class HygieneIssue:
    """DRC issue wrapping ultrastar_pitch.note_hygiene.Issue with editor note/line navigation."""

    kind: str  # 'overlap', 'break_early', 'break_position', 'trailing_space', 'golden', 'no_year', ...
    severity: str  # 'error' or 'style'
    message: str
    line_index: Optional[int] = None
    note_id: Optional[int] = None
    fixable: bool = False
    fix_category: Optional[str] = None  # 'structure' | 'linebreaks' | 'whitespace' | None
    file_line: Optional[int] = None  # 1-based line number in rendered UltraStar file


@dataclass
class AnalysisData:
    """
    Precomputed signal overlays matching timing_pipeline.Analysis:
    sampled on a fixed 10 ms grid (hop_ms = 10.0).
    """

    hop_ms: float = 10.0
    duration_ms: float = 0.0
    waveform_mix: List[float] = field(default_factory=list)  # normalized amplitude 0..1 per hop
    waveform_vocals: List[float] = field(default_factory=list)  # normalized amplitude 0..1 per hop
    # RMVPE continuous pitch in UltraStar pitch units (0 = C4), or None when unvoiced
    rmvpe_pitch: List[Optional[float]] = field(default_factory=list)
    # CueNet onset events: (time_ms, strength 0..1)
    onsets: List[Tuple[float, float]] = field(default_factory=list)
    # Optional local audio files for real STFT spectrograms & waveforms
    audio_mix_path: Optional[str] = None
    audio_vocals_path: Optional[str] = None


@dataclass
class SongProject:
    """Editable in-memory UltraStar song project + optional analysis overlays."""

    file_path: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)
    header_order: List[str] = field(default_factory=list)
    empty_headers: List[str] = field(default_factory=list)
    duplicate_headers: List[Tuple[str, str]] = field(default_factory=list)
    bpm: float = 120.0
    gap_ms: float = 1500.0
    version: Optional[Tuple[int, int, int]] = (1, 1, 0)
    encoding: str = "utf-8"
    notes: List[Note] = field(default_factory=list)
    lines: List[SongLine] = field(default_factory=list)
    voices: List[int] = field(default_factory=lambda: [1])
    explicit_voice_markers: bool = False
    active_voice: Optional[int] = None  # None = all voices; 1/2 = focus duet singer P1/P2
    has_end_marker: bool = True
    trailing_body_lines: List[str] = field(default_factory=list)
    trailing_lines_after_end: List[str] = field(default_factory=list)
    parser_warnings: List[str] = field(default_factory=list)
    analysis: AnalysisData = field(default_factory=AnalysisData)
    modified: bool = False

    @property
    def version_major(self) -> int:
        return self.version[0] if self.version is not None else 1

    @property
    def is_duet(self) -> bool:
        return len(self.voices) > 1

    @property
    def ms_per_beat(self) -> float:
        factor = 60000.0 if self.version_major >= 2 else 15000.0
        return factor / max(1e-6, self.bpm)

    def beat_to_ms(self, beat: float) -> float:
        return self.gap_ms + beat * self.ms_per_beat

    def ms_to_beat(self, ms: float) -> float:
        return (ms - self.gap_ms) / self.ms_per_beat

    @property
    def is_empty(self) -> bool:
        """True for the blank startup workspace before any song or notes are loaded."""
        return not self.notes and self.file_path is None and not self.headers

    @property
    def total_beats(self) -> int:
        if not self.notes:
            return 128
        return max(n.end for n in self.notes) + 24

    @property
    def total_ms(self) -> float:
        if self.is_empty:
            return 0.0
        return max(self.analysis.duration_ms, self.beat_to_ms(self.total_beats))

    @property
    def title_display(self) -> str:
        if self.is_empty:
            return "No Song Loaded"
        artist = self.headers.get("#ARTIST", "").strip() or "Unknown"
        title = self.headers.get("#TITLE", "").strip() or "Untitled"
        return f"{artist} – {title}"

    def voice_label(self, voice: int) -> str:
        """Human-readable label for a duet voice (uses #P1/#P2 header if present)."""
        singer = self.headers.get(f"#P{voice}", "").strip()
        return f"P{voice}: {singer}" if singer else f"P{voice}"

    def notes_in_line(self, line_index: int) -> List[Note]:
        return [n for n in self.notes if n.line_index == line_index]

    def line_text(self, line_index: int) -> str:
        parts = [n.text for n in self.notes_in_line(line_index)]
        return "".join(parts).strip()

    def line_beat_range(self, line_index: int) -> Tuple[int, int]:
        line_notes = self.notes_in_line(line_index)
        if not line_notes:
            return (0, 32)
        return (min(n.start for n in line_notes), max(n.end for n in line_notes))

    def note_by_id(self, note_id: int) -> Optional[Note]:
        for n in self.notes:
            if n.id == note_id:
                return n
        return None

    def note_timing_changed(self, note: Note, tol_ms: float = 15.0) -> bool:
        """True when a note carries pre-retime original timestamps differing by >= tol_ms."""
        if note.original_start_ms is None or note.original_end_ms is None:
            return False
        cur_s = self.beat_to_ms(note.start)
        cur_e = self.beat_to_ms(note.end)
        return abs(cur_s - note.original_start_ms) >= tol_ms or abs(cur_e - note.original_end_ms) >= tol_ms

    def next_note_id(self) -> int:
        return max((n.id for n in self.notes), default=0) + 1

    def export_ultrastar_lines_with_map(
        self,
        *,
        force_utf8_header: bool = False,
    ) -> Tuple[List[str], int, Dict[int, Tuple[Optional[int], Optional[int]]], List[Note]]:
        """
        Render the project as UltraStar lines (with trailing '\\n') and return:
        - lines: list of file lines
        - body_start: 0-based index of the first non-header line
        - line_map: 1-based file line number -> (song_line_index, note_id)
        - rendered_notes: notes in exact rendered file order
        """
        out: List[str] = []
        line_map: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
        rendered_notes: List[Note] = []

        # Preserve original header order first, then standard UltraStar header order
        default_order = [
            "#VERSION", "#TITLE", "#ARTIST", "#LANGUAGE", "#GENRE", "#YEAR",
            "#MP3", "#AUDIO", "#VOCALS", "#COVER", "#BACKGROUND", "#VIDEO",
            "#INSTRUMENTAL", "#P1", "#P2", "#BPM", "#GAP",
        ]
        ordered_keys: List[str] = []
        seen: set[str] = set()
        for k in list(self.header_order) + default_order + list(self.headers.keys()):
            if k not in seen:
                seen.add(k)
                ordered_keys.append(k)

        empty_hdr_set = set(self.empty_headers)
        dup_by_key: Dict[str, List[str]] = {}
        for dk, dv in self.duplicate_headers:
            dup_by_key.setdefault(dk, []).append(dv)

        for k in ordered_keys:
            if k == "#BPM":
                raw_bpm = self.headers.get("#BPM", "")
                val = raw_bpm if raw_bpm and _matches_float(raw_bpm, self.bpm) else _format_number(self.bpm)
                out.append(f"#BPM:{val}\n")
            elif k == "#GAP":
                if "#GAP" in self.headers or self.gap_ms != 0.0:
                    raw_gap = self.headers.get("#GAP", "")
                    val = raw_gap if raw_gap and _matches_float(raw_gap, self.gap_ms) else _format_number(self.gap_ms)
                    out.append(f"#GAP:{val}\n")
                elif k in empty_hdr_set:
                    out.append("#GAP:\n")
            elif k == "#ENCODING" and force_utf8_header and self.encoding.lower() not in ("utf-8", "utf8"):
                if k in self.headers:
                    out.append("#ENCODING:UTF-8\n")
            else:
                v = self.headers.get(k, "")
                if v != "":
                    out.append(f"{k}:{v}\n")
                elif k in empty_hdr_set:
                    out.append(f"{k}:\n")
            for dup_v in dup_by_key.pop(k, ()):
                out.append(f"{k}:{dup_v}\n")
        for dk, dvals in dup_by_key.items():
            for dup_v in dvals:
                out.append(f"{dk}:{dup_v}\n")

        body_start = len(out)

        # Preserve note order within each line so out-of-order notes remain visible to DRC
        by_line: Dict[int, List[Note]] = {}
        for n in self.notes:
            by_line.setdefault(n.line_index, []).append(n)

        def _format_break(b1: Optional[int], b2: Optional[int]) -> str:
            if b1 is None:
                return "-\n"
            if b2 is not None:
                return f"- {b1} {b2}\n"
            return f"- {b1}\n"

        current_voice: Optional[int] = None
        emit_voices = self.is_duet or self.explicit_voice_markers
        for line in self.lines:
            line_notes = by_line.get(line.index, [])
            first_nid = line_notes[0].id if line_notes else None

            for raw_ln in line.prefix_raw_lines:
                out.append(raw_ln if raw_ln.endswith("\n") else raw_ln + "\n")

            for pb1, pb2 in line.pre_voice_breaks:
                out.append(_format_break(pb1, pb2))
                line_map[len(out)] = (line.index, first_nid)

            if emit_voices and line.voice != current_voice:
                out.append(f"P{line.voice}\n")
                line_map[len(out)] = (line.index, first_nid)
                current_voice = line.voice

            if line.break_beat is not None:
                out.append(_format_break(line.break_beat, line.break_beat2))
                line_map[len(out)] = (line.index, first_nid)

            for eb1, eb2 in line.extra_breaks:
                out.append(_format_break(eb1, eb2))
                line_map[len(out)] = (line.index, first_nid)

            for n in line_notes:
                suffix = f" {n.text}" if n.text != "" else ""
                out.append(f"{n.kind} {n.start} {n.duration} {n.pitch}{suffix}\n")
                line_map[len(out)] = (line.index, n.id)
                rendered_notes.append(n)

        for raw_ln in self.trailing_body_lines:
            out.append(raw_ln if raw_ln.endswith("\n") else raw_ln + "\n")

        if self.has_end_marker:
            out.append("E\n")
        for extra in self.trailing_lines_after_end:
            out.append(extra if extra.endswith("\n") else extra + "\n")

        return out, body_start, line_map, rendered_notes

    def export_ultrastar_text(self, *, force_utf8_header: bool = False) -> str:
        """Render the current project as an UltraStar .txt string."""
        lines, _, _, _ = self.export_ultrastar_lines_with_map(force_utf8_header=force_utf8_header)
        return "".join(lines)


def _matches_float(raw: str, value: float) -> bool:
    try:
        return math.isclose(float(raw.replace(",", ".")), value, rel_tol=1e-9, abs_tol=1e-9)
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# Real note_hygiene (DRC) integration
# --------------------------------------------------------------------------- #

def project_song_dir(project: SongProject) -> Optional[str]:
    """Return the song directory on disk (from file_path or linked audio), or None if unsaved/virtual."""
    if project.file_path:
        d = os.path.dirname(os.path.abspath(project.file_path))
        if os.path.isdir(d):
            return d
    if project.analysis.audio_mix_path:
        d = os.path.dirname(os.path.abspath(project.analysis.audio_mix_path))
        if os.path.isdir(d):
            return d
    return None


def resolve_header_media_path(project: SongProject, key: str) -> Optional[str]:
    """Resolve an UltraStar media header (#COVER, #BACKGROUND, #VIDEO) inside the song folder, or None."""
    val = project.headers.get(key, "").strip()
    if not val:
        return None
    proj_dir = project_song_dir(project)
    if not proj_dir:
        return None
    probe = ProjectParser()
    probe.proj_dir = proj_dir
    probe.meta = dict(project.headers)
    try:
        resolved = probe._find_audio_file(key, val)
        return resolved if os.path.isfile(resolved) else None
    except ProjectParserError:
        return None


def _header_file_checker(project: SongProject):
    """Build a ProjectParser-compatible file existence checker for header assets (#COVER, #VIDEO, ...)."""
    proj_dir = project_song_dir(project)
    if not proj_dir:
        return None
    probe = ProjectParser()
    probe.proj_dir = proj_dir
    probe.meta = dict(project.headers)

    def _find(key: str) -> str:
        val = project.headers.get(key, "")
        if not val:
            raise ProjectParserError(f"header {key} is not set")
        return probe._find_audio_file(key, val)

    return _find


def check_hygiene(project: SongProject) -> List[HygieneIssue]:
    """Run ultrastar_pitch's real note_hygiene DRC (structure + style rules) on the editable project."""
    if project.is_empty:
        return []
    lines, body_start, line_map, _ = project.export_ultrastar_lines_with_map()
    raw_issues = note_hygiene.check_lines(lines, body_start, project.ms_per_beat, style=True)

    meta: Dict[str, object] = {k: v for k, v in project.headers.items() if v != ""}
    meta["#BPM"] = project.bpm
    if "#GAP" in project.headers or project.gap_ms != 0.0:
        meta["#GAP"] = project.gap_ms
    raw_issues += note_hygiene.check_header(
        meta,
        project.version,
        encoding=project.encoding,
        find_file=_header_file_checker(project),
    )

    out: List[HygieneIssue] = []
    for issue in raw_issues:
        line_idx: Optional[int] = None
        note_id: Optional[int] = None
        if issue.line is not None and issue.line in line_map:
            line_idx, note_id = line_map[issue.line]

        msg = issue.message
        if line_idx is not None:
            note = project.note_by_id(note_id) if note_id is not None else None
            if issue.kind in ("break_early", "break_late", "break_position", "double_break", "break_without_note"):
                msg = f"Line {line_idx + 1}: {msg}"
            elif note is not None and note.text.strip():
                msg = f"Line {line_idx + 1} ('{note.text.strip()}'): {msg}"
            else:
                msg = f"Line {line_idx + 1}: {msg}"

        out.append(HygieneIssue(
            kind=issue.kind,
            severity=issue.severity,
            message=msg,
            line_index=line_idx,
            note_id=note_id,
            fixable=issue.fix is not None,
            fix_category=issue.fix,
            file_line=issue.line,
        ))
    return out


def apply_hygiene_fixes(
    project: SongProject,
    fixes: Iterable[str] = note_hygiene.FIXES,
) -> int:
    """
    Apply ultrastar_pitch's real note_hygiene.fix_lines() in-place while preserving
    note IDs and all per-note/per-line AI analysis metadata. Returns total fix count.
    """
    lines, body_start, _, rendered_notes = project.export_ultrastar_lines_with_map()
    fixed_lines, done = note_hygiene.fix_lines(lines, body_start, project.ms_per_beat, fixes)
    total_changes = sum(done.values())
    if total_changes == 0:
        return 0

    old_lines_by_idx = {ln.index: ln for ln in project.lines}
    (
        new_notes,
        new_lines,
        new_voices,
        has_end,
        trailing,
        explicit_voices,
        trailing_body,
    ) = _parse_body_lines(
        fixed_lines[body_start:],
        existing_notes=rendered_notes,
        old_lines_by_idx=old_lines_by_idx,
    )
    project.notes = new_notes
    project.lines = new_lines
    project.voices = new_voices
    project.explicit_voice_markers = explicit_voices
    project.has_end_marker = has_end
    project.trailing_body_lines = trailing_body
    project.trailing_lines_after_end = trailing
    project.modified = True
    return total_changes


# --------------------------------------------------------------------------- #
# Body parser & real ProjectParser loader / atomic saver
# --------------------------------------------------------------------------- #

def _parse_body_lines(
    body_lines: Sequence[str],
    *,
    existing_notes: Optional[Sequence[Note]] = None,
    old_lines_by_idx: Optional[Dict[int, SongLine]] = None,
) -> Tuple[List[Note], List[SongLine], List[int], bool, List[str], bool, List[str]]:
    """
    Parse UltraStar body lines into
    (notes, lines, voices, has_end_marker, trailing_lines_after_end, explicit_voice_markers, trailing_body_lines).
    When `existing_notes` is provided (after note_hygiene.fix_lines), preserves each note's ID and
    AI analysis fields (original_pitch, rmvpe_pitch, pitch_candidates, confidence) and each line's
    risk / anchor_ms / status_note.
    """
    notes: List[Note] = []
    song_lines: List[SongLine] = []
    voices_seen: set[int] = set()
    explicit_voice_markers = False
    current_voice = 1
    current_line: Optional[SongLine] = None
    pending_breaks: List[Tuple[Optional[int], Optional[int]]] = []
    pending_pre_voice_breaks: List[Tuple[Optional[int], Optional[int]]] = []
    pending_raw_lines: List[str] = []
    has_end = False
    trailing: List[str] = []
    note_cursor = 0
    next_id = 1

    def _start_line(voice: int) -> SongLine:
        nonlocal pending_breaks, pending_pre_voice_breaks, pending_raw_lines
        idx = len(song_lines)
        b1: Optional[int] = None
        b2: Optional[int] = None
        extra: List[Tuple[Optional[int], Optional[int]]] = []
        pre_v = list(pending_pre_voice_breaks)
        pending_pre_voice_breaks = []
        raw_pref = list(pending_raw_lines)
        pending_raw_lines = []
        if pending_breaks:
            if len(song_lines) == 0 or (song_lines and song_lines[-1].voice != voice):
                # Leading break(s) before first note of song/voice -> keep as extra_breaks for DRC
                extra = list(pending_breaks)
            else:
                b1, b2 = pending_breaks[0]
                extra = list(pending_breaks[1:])
            pending_breaks = []
        ln = SongLine(
            index=idx,
            break_beat=b1,
            break_beat2=b2,
            voice=voice,
            extra_breaks=extra,
            pre_voice_breaks=pre_v,
            prefix_raw_lines=raw_pref,
        )
        song_lines.append(ln)
        return ln

    for raw in body_lines:
        stripped_nl = raw.rstrip("\r\n")
        stripped = stripped_nl.strip()
        if has_end:
            if stripped:
                trailing.append(stripped_nl)
            continue
        if not stripped:
            continue
        if stripped == "E":
            has_end = True
            continue
        kind = stripped[0]
        if kind == "P":
            vm = _VOICE_LINE_RE.match(stripped_nl)
            if vm is not None:
                explicit_voice_markers = True
                if pending_breaks:
                    # Keep breaks that appeared BEFORE P<n> ahead of the voice marker (M4)
                    pending_pre_voice_breaks.extend(pending_breaks)
                    pending_breaks = []
                current_voice = int(vm.group("voice"))
                current_line = None
                continue
        if kind == "-":
            bm = _BREAK_LINE_RE.match(stripped_nl)
            if bm is not None:
                b1 = int(bm.group("beat")) if bm.group("beat") is not None else None
                b2 = int(bm.group("beat2")) if bm.group("beat2") is not None else None
                pending_breaks.append((b1, b2))
                current_line = None
                continue
        if kind in ":*FRG":
            nm = _NOTE_LINE_RE.match(stripped_nl)
            if nm is not None:
                if current_line is None or current_line.voice != current_voice:
                    current_line = _start_line(current_voice)
                start = int(nm.group("start"))
                length = int(nm.group("length"))
                pitch = int(nm.group("pitch"))
                rest = stripped_nl[nm.end("pitch"):]
                text = rest[1:] if rest else ""
                voices_seen.add(current_voice)

                if existing_notes is not None and note_cursor < len(existing_notes):
                    prev = existing_notes[note_cursor]
                    note_cursor += 1
                    note = Note(
                        id=prev.id,
                        kind=nm.group("type"),
                        start=start,
                        duration=length,
                        pitch=pitch,
                        text=text,
                        line_index=current_line.index,
                        voice=current_voice,
                        original_pitch=prev.original_pitch,
                        original_start_ms=prev.original_start_ms,
                        original_end_ms=prev.original_end_ms,
                        rmvpe_pitch=prev.rmvpe_pitch,
                        confidence=prev.confidence,
                        pitch_candidates=list(prev.pitch_candidates),
                    )
                    # Carry over line metadata from the previous SongLine of this note
                    if old_lines_by_idx is not None and prev.line_index in old_lines_by_idx:
                        old_ln = old_lines_by_idx[prev.line_index]
                        if current_line.risk is None:
                            current_line.risk = old_ln.risk
                        if current_line.anchor_ms is None:
                            current_line.anchor_ms = old_ln.anchor_ms
                        if not current_line.status_note:
                            current_line.status_note = old_ln.status_note
                else:
                    note = Note(
                        id=next_id,
                        kind=nm.group("type"),
                        start=start,
                        duration=length,
                        pitch=pitch,
                        text=text,
                        line_index=current_line.index,
                        voice=current_voice,
                        original_pitch=pitch,
                        rmvpe_pitch=None,
                    )
                    next_id += 1
                notes.append(note)
                continue

        # Preserve unknown / comment lines inside the body for lossless round-trip (M4)
        pending_raw_lines.append(stripped_nl)

    # If trailing dangling '-' breaks exist at the end of the body, attach to last line so DRC sees them
    dangling = list(pending_pre_voice_breaks) + list(pending_breaks)
    if dangling:
        if not song_lines:
            song_lines.append(SongLine(index=0, voice=current_voice, extra_breaks=dangling))
        else:
            song_lines[-1].extra_breaks.extend(dangling)

    if not song_lines:
        song_lines.append(SongLine(index=0, voice=current_voice if explicit_voice_markers else 1))
    voices = sorted(voices_seen) if voices_seen else [current_voice if explicit_voice_markers else 1]
    return notes, song_lines, voices, has_end, trailing, explicit_voice_markers, pending_raw_lines


def load_ultrastar_file(path: str) -> SongProject:
    """
    Load any UltraStar .txt note file via ultrastar_pitch's real ProjectParser
    (supports v1.x, v2.x, legacy encodings, duets, and safe relative audio lookup).
    """
    abs_path = os.path.abspath(os.fspath(path))
    parser = ProjectParser()
    with collect_warnings(ProjectParser.__module__) as parser_warnings:
        parser.load_note_file(abs_path)

    # Extract raw headers & preserve exact original header order, empty headers, and duplicates (M4)
    headers: Dict[str, str] = {}
    header_order: List[str] = []
    empty_headers: List[str] = []
    duplicate_headers: List[Tuple[str, str]] = []
    seen_header_keys: set[str] = set()
    for raw_line in parser.file_buffer[:parser.body_start]:
        m = _HEADER_LINE_RE.match(raw_line.rstrip("\r\n"))
        if m is None or not m.group("key"):
            continue
        key = "#" + m.group("key").strip().upper()
        val = m.group("value").strip()
        if key not in seen_header_keys:
            seen_header_keys.add(key)
            header_order.append(key)
            if val:
                headers[key] = val
            else:
                empty_headers.append(key)
        else:
            # Duplicate header key: keep primary value aligned with ProjectParser while preserving duplicates
            if val and key not in headers:
                headers[key] = val
                if key in empty_headers:
                    empty_headers.remove(key)
            else:
                duplicate_headers.append((key, val))

    bpm = float(parser.meta["#BPM"])
    gap = float(parser.meta.get("#GAP", 0.0))

    (
        notes,
        lines,
        voices,
        has_end,
        trailing,
        explicit_voices,
        trailing_body,
    ) = _parse_body_lines(parser.file_buffer[parser.body_start:])

    # Resolve audio files via real ProjectParser rules (missing audio is allowed in editor)
    audio_mix_path: Optional[str] = None
    try:
        _, audio_mix_path = parser._main_audio()
    except ProjectParserError:
        audio_mix_path = None

    audio_vocals_path: Optional[str] = None
    if parser.meta.get("#VOCALS"):
        try:
            audio_vocals_path = parser.find_referenced_file("#VOCALS")
        except ProjectParserError:
            audio_vocals_path = None
    if audio_vocals_path is None:
        vocal_model = default_vocal_path()
        exp_sep = os.path.basename(vocal_model) if vocal_model else None
        audio_vocals_path = parser.find_vocals_file(expected_separator=exp_sep)
    if audio_vocals_path is None:
        # Fallback for manual vocals.ogg / vocals.mp3 next to notes.txt
        folder_files = parser._folder_files()
        for alt in ("vocals.ogg", "vocals.mp3", "vocals.flac", "vocals.opus"):
            if alt in folder_files:
                cand = os.path.join(parser.proj_dir, folder_files[alt])
                if os.path.isfile(cand):
                    audio_vocals_path = cand
                    break

    project = SongProject(
        file_path=abs_path,
        headers=headers,
        header_order=header_order,
        empty_headers=empty_headers,
        duplicate_headers=duplicate_headers,
        bpm=bpm,
        gap_ms=gap,
        version=parser.version,
        encoding=parser.encoding,
        notes=notes,
        lines=lines,
        voices=voices,
        explicit_voice_markers=explicit_voices,
        active_voice=None,
        has_end_marker=has_end,
        trailing_body_lines=trailing_body,
        trailing_lines_after_end=trailing,
        parser_warnings=list(parser_warnings),
    )
    project.analysis = _synthesize_analysis(project, realistic_detune=False, synthesize_ai=False)
    project.analysis.audio_mix_path = audio_mix_path
    project.analysis.audio_vocals_path = audio_vocals_path
    return project


def save_ultrastar_file(
    project: SongProject,
    path: str,
    *,
    apply_drc_fixes: bool = False,
) -> int:
    """
    Atomically save `project` to `path` (UTF-8, LF line endings, preserving POSIX mode).
    If `apply_drc_fixes` is True, applies real note_hygiene fixes on a copy first so a
    failed write never mutates the in-memory project (M3).
    Returns the number of DRC fixes applied (0 if none).
    """
    working = copy.deepcopy(project) if apply_drc_fixes else project
    fixes_applied = apply_hygiene_fixes(working) if apply_drc_fixes else 0
    lines, _, _, _ = working.export_ultrastar_lines_with_map(force_utf8_header=True)
    target = os.path.abspath(os.fspath(path))
    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(target), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(lines)
        set_output_mode(tmp_path, target)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if apply_drc_fixes and fixes_applied > 0:
        project.notes = working.notes
        project.lines = working.lines
        project.voices = working.voices
        project.explicit_voice_markers = working.explicit_voice_markers
        project.has_end_marker = working.has_end_marker
        project.trailing_body_lines = working.trailing_body_lines
        project.trailing_lines_after_end = working.trailing_lines_after_end
    project.file_path = target
    project.encoding = "utf-8"
    if "#ENCODING" in project.headers:
        project.headers["#ENCODING"] = "UTF-8"
    project.modified = False
    return fixes_applied


# --------------------------------------------------------------------------- #
# Rich built-in Demo Song (showcases every ultrastar_pitch & Yass feature!)
# --------------------------------------------------------------------------- #

def _synthesize_analysis(
    project: SongProject,
    realistic_detune: bool = True,
    synthesize_ai: bool = True,
) -> AnalysisData:
    """Generate realistic-looking 10 ms waveform and (optionally for demo) RMVPE/CueNet overlays."""
    hop_ms = 10.0
    duration_ms = project.beat_to_ms(project.total_beats) + 2000.0
    n_frames = max(100, int(duration_ms / hop_ms))

    wave_mix = [0.0] * n_frames
    wave_vocals = [0.0] * n_frames
    rmvpe: List[Optional[float]] = [None] * n_frames
    onsets: List[Tuple[float, float]] = []

    # Subtle instrumental backing envelope across the whole song
    for i in range(n_frames):
        t = i * hop_ms / 1000.0
        beat_phase = (t * project.bpm / 60.0) % 1.0
        kick = math.exp(-beat_phase * 9.0) * 0.32
        pad = 0.16 + 0.07 * math.sin(t * 2.3) + 0.05 * math.sin(t * 5.7 + 0.6)
        wave_mix[i] = min(0.95, pad + kick)
        wave_vocals[i] = 0.02 + 0.01 * abs(math.sin(t * 17.0))

    sorted_notes = sorted(project.notes, key=lambda n: n.start)
    for idx, note in enumerate(sorted_notes):
        s_ms = project.beat_to_ms(note.start)
        e_ms = project.beat_to_ms(note.end)
        s_f = max(0, int(s_ms / hop_ms))
        e_f = min(n_frames - 1, int(e_ms / hop_ms))
        if e_f <= s_f:
            continue

        # CueNet onset right around note start (slightly jittered for realism)
        if synthesize_ai:
            jitter = ((note.id * 37) % 11 - 5) * 4.0 if realistic_detune else 0.0
            onsets.append((s_ms + jitter, 0.72 + ((note.id * 13) % 25) / 100.0))

        target_pitch = note.rmvpe_pitch if note.rmvpe_pitch is not None else float(note.pitch)
        prev_pitch = (
            sorted_notes[idx - 1].rmvpe_pitch
            if idx > 0 and sorted_notes[idx - 1].line_index == note.line_index
            and sorted_notes[idx - 1].rmvpe_pitch is not None
            else target_pitch
        )

        span = max(1, e_f - s_f)
        for f in range(s_f, e_f):
            u = (f - s_f) / span
            attack = min(1.0, u / 0.10) if u < 0.10 else 1.0
            release = min(1.0, (1.0 - u) / 0.16) if u > 0.84 else 1.0
            tex = (
                0.76
                + 0.14 * math.sin(f * 1.9 + note.id)
                + 0.10 * math.cos(f * 3.7 + note.id * 0.7)
            )
            amp = 0.56 * attack * release * tex
            if note.kind == "*":
                amp *= 1.15
            wave_vocals[f] = min(0.92, max(wave_vocals[f], amp))
            wave_mix[f] = min(0.96, max(wave_mix[f], amp * 0.85 + 0.20))

            if synthesize_ai:
                if note.kind in ("R", "G"):
                    rmvpe[f] = target_pitch + 0.4 * (1.0 - u) + 0.18 * math.sin(f * 0.7)
                else:
                    glide = (prev_pitch - target_pitch) * math.exp(-u * 11.0) if u < 0.22 else 0.0
                    vib = 0.14 * math.sin((f - s_f) * 0.34) * (1.0 if span > 22 else 0.3)
                    rmvpe[f] = target_pitch + glide + vib

    return AnalysisData(
        hop_ms=hop_ms,
        duration_ms=duration_ms,
        waveform_mix=wave_mix,
        waveform_vocals=wave_vocals,
        rmvpe_pitch=rmvpe if synthesize_ai else [],
        onsets=onsets,
    )


def create_empty_project() -> SongProject:
    """Create a blank workspace shown when launching the editor without a song file."""
    return SongProject(
        file_path=None,
        headers={},
        header_order=[],
        bpm=120.0,
        gap_ms=0.0,
        version=(1, 1, 0),
        encoding="utf-8",
        notes=[],
        lines=[],
        voices=[1],
        active_voice=None,
        has_end_marker=True,
        analysis=AnalysisData(duration_ms=0.0),
        modified=False,
    )


def create_demo_song() -> SongProject:
    """
    Create an expressive demo song that immediately showcases:
    - Regular, Golden (*), Freestyle (F), Rap (R), and Melisma (~) notes
    - Detected vs. Original pitch diffs (ghost notes)
    - RMVPE pitch mismatch on one note so "Snap to RMVPE" / "Apply" can be tried immediately
    - One uncertain line (line_confidence) with @timestamp anchor workflow
    - Deliberate fixable DRC issues (1 overlap, 1 trailing space, misplaced linebreaks, missing #YEAR)
    """
    headers = {
        "#VERSION": "1.1.0",
        "#TITLE": "Midnight Neon (Demo)",
        "#ARTIST": "Aurora Synth",
        "#LANGUAGE": "English",
        "#GENRE": "Synthpop",
        "#YEAR": "",  # deliberate style hint for DRC tab
        "#MP3": "Aurora Synth - Midnight Neon.mp3",
        "#VOCALS": "vocals.wav",
        "#BPM": "124",
        "#GAP": "1800",
    }

    lines = [
        SongLine(index=0, break_beat=None, risk=0.04),
        SongLine(index=1, break_beat=58, risk=0.08),
        SongLine(
            index=2,
            break_beat=117,  # deliberately suboptimal (optimal is 121) -> clean style hint
            risk=0.76,
            anchor_ms=None,
            status_note="High timing risk (backing vocals detected)",
        ),
        SongLine(index=3, break_beat=186, risk=0.11, status_note="Repeat added automatically"),
        SongLine(index=4, break_beat=250, risk=0.06),
        SongLine(index=5, break_beat=316, risk=0.48, anchor_ms=41200.0, status_note="Uncertain syllable boundary"),
    ]

    # (line, kind, start, dur, pitch, orig_pitch, rmvpe_pitch, text)
    spec = [
        # Line 0: clean intro melody with pitch correction diff & trailing-space style hint
        (0, ":", 0,  4, 4, 4, 4.05, "In"),
        (0, ":", 5,  4, 7, 5, 7.02, " the"),
        (0, ":", 10, 5, 9, 9, 8.95, " qui-"),
        (0, ":", 15, 5, 7, 7, 7.04, "et"),
        (0, ":", 21, 5, 4, 4, 4.00, " night "),    # deliberate trailing space (fixable style hint)
        (0, ":", 27, 8, 12, 11, 11.98, "shi-"),
        (0, ":", 36, 7, 11, 11, 11.02, "ning"),
        (0, ":", 44, 6, 9, 9, 9.00, " so"),
        (0, ":", 50, 5, 7, 7, 6.96, " bright"),

        # Line 1: melisma + deliberate 2-beat overlap to show red error highlight
        (1, ":", 60, 5, 7, 7, 7.02, "O-"),
        (1, ":", 65, 5, 9, 9, 9.05, "ver"),
        (1, ":", 71, 6, 11, 11, 11.00, " ev-"),
        (1, ":", 77, 7, 12, 12, 12.05, "ery"),     # ends 84 -> overlaps next at 82!
        (1, ":", 82, 6, 14, 12, 14.02, " roof"),
        (1, ":", 89, 5, 12, 12, 11.98, " ~"),
        (1, ":", 95, 8, 9, 9, 9.04, " you"),
        (1, ":", 104, 5, 7, 7, 7.00, " feel"),
        (1, ":", 110, 5, 4, 4, 4.00, " me"),

        # Line 2: uncertain line + one note deliberately off from RMVPE curve (pitch 9 vs RMVPE 12!)
        (2, ":", 124, 5, 4, 4, 4.10, "Hold"),
        (2, ":", 130, 5, 7, 7, 7.05, " the"),
        (2, ":", 136, 6, 9, 9, 12.05, " time"),
        (2, ":", 143, 6, 11, 11, 11.02, " right"),
        (2, "*", 150, 9, 14, 14, 13.95, " tight"),
        (2, ":", 160, 6, 12, 10, 12.00, " for"),
        (2, ":", 167, 6, 9, 9, 9.00, " me"),
        (2, "F", 174, 6, 7, 7, 6.80, " oh"),

        # Line 3: Chorus (golden climax)
        (3, "*", 188, 7, 12, 12, 12.02, "Mid-"),
        (3, ":", 196, 7, 14, 14, 14.04, "night"),
        (3, ":", 204, 6, 16, 15, 15.98, " Ne-"),
        (3, ":", 211, 8, 14, 14, 14.00, "on"),
        (3, ":", 220, 6, 12, 12, 12.00, " calls"),
        (3, ":", 227, 6, 11, 11, 11.04, " us"),
        (3, ":", 234, 9, 9, 9, 8.98, " home"),

        # Line 4: Rap bridge + normal transition
        (4, "R", 252, 4, 2, 2, 2.1, "No"),
        (4, "R", 257, 4, 2, 2, 1.9, " look-"),
        (4, "R", 262, 5, 4, 4, 3.8, "ing"),
        (4, "R", 268, 5, 4, 4, 4.1, " back"),
        (4, "G", 274, 6, 5, 5, 5.0, " now"),
        (4, ":", 282, 6, 7, 7, 7.02, " here"),
        (4, ":", 289, 6, 9, 9, 9.00, " we"),
        (4, ":", 296, 8, 12, 12, 12.03, " go"),

        # Line 5: Finale with anchor already set
        (5, ":", 318, 6, 9, 9, 9.00, "Till"),
        (5, ":", 325, 6, 11, 11, 10.98, " the"),
        (5, ":", 332, 7, 12, 12, 12.02, " mor-"),
        (5, ":", 340, 6, 14, 14, 14.05, "ning"),
        (5, "*", 347, 10, 16, 16, 16.00, " glows"),
        (5, ":", 358, 8, 14, 14, 14.00, " ~"),
        (5, ":", 367, 10, 12, 12, 11.97, " free"),
    ]

    notes: List[Note] = []
    for idx, (li, kind, start, dur, pitch, orig, rmvpe_p, txt) in enumerate(spec, start=1):
        notes.append(Note(
            id=idx,
            kind=kind,
            start=start,
            duration=dur,
            pitch=pitch,
            text=txt,
            line_index=li,
            original_pitch=orig,
            rmvpe_pitch=rmvpe_p,
            confidence=0.61 if li == 2 else 0.93,
        ))

    project = SongProject(
        file_path=None,
        headers=headers,
        header_order=list(headers.keys()),
        bpm=124.0,
        gap_ms=1800.0,
        version=(1, 1, 0),
        notes=notes,
        lines=lines,
    )
    populate_mock_pitch_candidates(project, demo_mode=True)
    project.analysis = _synthesize_analysis(project, realistic_detune=True)
    return project


def populate_mock_pitch_candidates(project: SongProject, demo_mode: bool = False) -> None:
    """
    Populate realistic Top-3 most likely pitch candidates [(pitch, probability), ...]
    for the demo song or simulated pitch detection runs.
    """
    for n in project.notes:
        p = n.pitch

        if demo_mode and n.text.strip() == "time":
            n.pitch_candidates = [(12, 0.54), (9, 0.34), (11, 0.09)]
            continue

        if demo_mode and n.text.strip() == "for":
            n.pitch_candidates = [(12, 0.64), (0, 0.24), (10, 0.09)]
            continue

        if demo_mode and n.text.strip() == "the" and n.line_index == 2:
            n.pitch_candidates = [(7, 0.72), (9, 0.19), (5, 0.07)]
            continue

        if n.kind in ("F", "R", "G"):
            n.pitch_candidates = [(p, 0.48), (p + 2, 0.28), (p - 2, 0.17)]
            continue

        h = (n.id * 29 + n.start * 7) % 100
        if n.pitch_changed and n.original_pitch is not None and n.original_pitch != p:
            orig = n.original_pitch
            third = p + (1 if orig < p else -1)
            if third == orig:
                third = p + (2 if orig < p else -2)
            n.pitch_candidates = [(p, 0.71), (orig, 0.21), (third, 0.06)]
        elif h < 14:
            alt = (p - 12) if (h < 5 and p >= 4) else (p + (2 if h % 2 == 0 else -2))
            third = p + (1 if h % 2 == 0 else -1)
            n.pitch_candidates = [(p, 0.66), (alt, 0.23), (third, 0.08)]
        elif h < 32:
            n.pitch_candidates = [(p, 0.84), (p + 1, 0.10), (p - 1, 0.04)]
        else:
            top = round(0.92 + (h % 6) / 100.0, 2)
            rem = round(1.0 - top, 2)
            p2 = round(rem * 0.7, 2)
            p3 = max(0.01, round(rem - p2, 2))
            n.pitch_candidates = [(p, top), (p + 1, p2), (p - 1, p3)]
