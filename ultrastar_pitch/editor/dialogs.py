#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mockup dialogs matching ultrastar_pitch's key workflows:
- CreateFromLyricsDialog (Audio + Lyrics with @m:ss anchors + Language + Exact-Lyrics)
- ModelsDialog (Bundled vs. optional ONNX models, SHA-256 status, obsolete cleanup)
- ShortcutsDialog (Yass-inspired editor hotkeys overview)
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


LANGUAGES = [
    ("en", "English (en)"),
    ("de", "German (de)"),
    ("es", "Spanish (es)"),
    ("fr", "French (fr)"),
    ("it", "Italian (it)"),
    ("ja", "Japanese – romanized (ja)"),
    ("ko", "Korean – romanized (ko)"),
    ("nl", "Dutch (nl)"),
    ("pl", "Polish (pl)"),
    ("pt", "Portuguese (pt)"),
    ("fi", "Finnish (fi)"),
    ("sv", "Swedish (sv)"),
]


class CreateFromLyricsDialog(QDialog):
    """Modern Qt version of the automatic timing ('Create from lyrics') dialog."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Create Note File from Lyrics")
        self.resize(680, 520)

        v = QVBoxLayout(self)
        v.setSpacing(10)

        # File & metadata form
        meta_grp = QGroupBox("Audio && Metadata")
        form = QFormLayout(meta_grp)
        form.setSpacing(7)

        audio_row = QHBoxLayout()
        self.ed_audio = QLineEdit("Aurora Synth - Midnight Neon.mp3")
        btn_audio = QPushButton("Browse…")
        btn_audio.clicked.connect(self._browse_audio)
        audio_row.addWidget(self.ed_audio, 1)
        audio_row.addWidget(btn_audio)
        form.addRow("Audio file:", audio_row)

        meta_row = QHBoxLayout()
        self.ed_artist = QLineEdit("Aurora Synth")
        self.ed_title = QLineEdit("Midnight Neon")
        self.cb_lang = QComboBox()
        for code, label in LANGUAGES:
            self.cb_lang.addItem(label, code)
        meta_row.addWidget(self.ed_artist, 1)
        meta_row.addWidget(QLabel("–"))
        meta_row.addWidget(self.ed_title, 1)
        meta_row.addWidget(self.cb_lang)
        form.addRow("Artist / Title / Language:", meta_row)

        self.chk_exact = QCheckBox("Lyrics are exact (do not skip lines or insert repeats)")
        self.chk_cache = QCheckBox("Use analysis cache (re-running after @anchor edits takes only seconds)")
        self.chk_cache.setChecked(True)
        form.addRow("", self.chk_exact)
        form.addRow("", self.chk_cache)
        v.addWidget(meta_grp)

        # Lyrics editor with @timestamp anchor explanation
        lyr_grp = QGroupBox("Lyrics (one sung line per line, optional time anchors like @0:16.8)")
        lv = QVBoxLayout(lyr_grp)
        self.txt_lyrics = QPlainTextEdit()
        self.txt_lyrics.setPlainText(
            "[Verse 1]\n"
            "In the quiet night shining so bright\n"
            "Over every roof you feel me\n"
            "@0:16.8 Hold the time right tight for me oh\n\n"
            "[Chorus]\n"
            "Midnight Neon calls us home\n"
        )
        lv.addWidget(self.txt_lyrics, 1)

        tip = QLabel(
            "Tip: Pre-hyphenated syllables ('qui-et') and section tags ('[Chorus]', 'x2') are supported. "
            "After creation, the result opens directly in the Song Editor."
        )
        tip.setWordWrap(True)
        tip.setProperty("role", "muted")
        lv.addWidget(tip)
        v.addWidget(lyr_grp, 1)

        buttons = QDialogButtonBox()
        btn_run = buttons.addButton("Create && Open in Editor (Mock)", QDialogButtonBox.ButtonRole.AcceptRole)
        btn_run.setProperty("role", "primary")
        buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def _browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            "",
            "Audio files (*.mp3 *.ogg *.opus *.m4a *.flac *.wav);;All files (*)",
        )
        if path:
            self.ed_audio.setText(path)


class ModelsDialog(QDialog):
    """Offline model overview & download manager mockup."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Manage Models")
        self.resize(650, 360)

        v = QVBoxLayout(self)
        v.setSpacing(10)

        info = QLabel(
            "The compact base models are bundled in the package (~13 MB). "
            "The three larger optional models are stored in your local user directory (100% offline)."
        )
        info.setWordWrap(True)
        info.setProperty("role", "muted")
        v.addWidget(info)

        table = QTableWidget(5, 4)
        table.setHorizontalHeaderLabels(["Model", "Purpose", "Size", "Status"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        rows = [
            ("pitchnet + context_gru", "Base pitch classification + Context GRU", "2.1 MB", "✓ Bundled"),
            ("cuenet + onset_reranker", "Note boundaries, Golden/Freestyle detection", "9.6 MB", "✓ Bundled"),
            ("rmvpe.onnx", "High-resolution F0 pitch curve & timing check", "186 MB", "✓ Installed (SHA-256)"),
            ("Vocal separation (ONNX)", "Vocal stem extraction (vocals.wav)", "91 MB", "✓ Installed (SHA-256)"),
            ("ctc_lyrics.onnx", "Automatic lyrics alignment (12 languages)", "189 MB", "✓ Installed (SHA-256)"),
        ]
        for r, vals in enumerate(rows):
            for c, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if c == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(r, c, item)

        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(table, 1)

        footer = QHBoxLayout()
        btn_dl = QPushButton("Download / Verify Missing Models (Mock)")
        btn_clean = QPushButton("Clean Up Obsolete Models")
        btn_close = QPushButton("Close")
        btn_close.setProperty("role", "primary")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_dl)
        footer.addWidget(btn_clean)
        footer.addStretch(1)
        footer.addWidget(btn_close)
        v.addLayout(footer)


class ShortcutsDialog(QDialog):
    """Quick reference for Yass-inspired keyboard shortcuts."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts (Yass-inspired)")
        self.resize(500, 410)

        v = QVBoxLayout(self)
        table = QTableWidget(18, 2)
        table.setHorizontalHeaderLabels(["Shortcut", "Action"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        shortcuts = [
            ("Space", "Play current selection / Stop"),
            ("Shift + Space / P / B / N", "Play selection / line / before / after with MIDI only"),
            ("Ctrl + Space / P / B / N", "Play selection / line / before / after with Audio + MIDI"),
            ("B / P / N", "Play before selection / entire line / after selection"),
            ("I / K", "Toggle persistent MIDI note playback / Beat metronome"),
            ("↑ / ↓", "Shift pitch by ±1 semitone (+Shift: ±1 octave)"),
            ("← / →", "Select previous / next note"),
            ("Alt + ← / →", "Move note by ±1 beat"),
            ("Shift + ← / →", "Change note duration by ±1 beat"),
            ("Double-click note", "Edit syllable text inline on the canvas"),
            ("G / F / R", "Toggle Golden (*) / Freestyle (F) / Rap (R)"),
            ("S / M", "Split note / Merge with next note"),
            ("1 / 2 / 3", "Apply Top-1 / Top-2 / Top-3 pitch candidate"),
            ("W", "Cycle background (Off → Waveform → Spectrum → Vocal Spectrum)"),
            ("H", "Toggle note multiples on overtones (2–5×)"),
            ("C", "Toggle Top-3 pitch candidates on the Piano-Roll"),
            ("Ctrl + Wheel", "Horizontal zoom (+Shift: vertical zoom; double-click PITCH: reset)"),
            ("Ctrl + Z / Ctrl + Y", "Undo / Redo (QUndoStack)"),
        ]
        for r, (k, desc) in enumerate(shortcuts):
            table.setItem(r, 0, QTableWidgetItem(k))
            table.setItem(r, 1, QTableWidgetItem(desc))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(table, 1)

        btn = QPushButton("Close")
        btn.setProperty("role", "primary")
        btn.clicked.connect(self.accept)
        v.addWidget(btn, alignment=Qt.AlignmentFlag.AlignRight)
