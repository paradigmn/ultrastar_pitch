#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dialogs for the ultrastar_pitch Qt Song Editor:
- CreateFromLyricsDialog (real Audio + Lyrics with @m:ss anchors + live language_check + model check)
- ModelsDialog (Bundled vs. optional ONNX models, status & cleanup — full download flow in Milestone 4)
- ShortcutsDialog (Yass-inspired editor hotkeys overview)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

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
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import language_check
from .. import lyrics as lyrics_mod
from .. import rmvpe as rmvpe_mod
from ..timing_pipeline import TimingPipeline, default_ctc_path
from ..vocal_separator import default_model_path as default_vocal_path


def _ordered_languages() -> List[Tuple[str, str]]:
    """Order LANGUAGE_NAMES with English and German first, followed alphabetically by label."""
    preferred = ["en", "de"]
    rest = sorted(
        (code for code in lyrics_mod.LANGUAGE_NAMES if code not in preferred),
        key=lambda c: lyrics_mod.LANGUAGE_NAMES[c].lower(),
    )
    out: List[Tuple[str, str]] = []
    for code in preferred + rest:
        if code in lyrics_mod.LANGUAGE_NAMES:
            out.append((code, f"{lyrics_mod.LANGUAGE_NAMES[code]} ({code})"))
    return out


def parse_artist_title_from_audio(audio_path: str) -> Tuple[str, str]:
    """Extract (artist, title) from 'Artist - Title.ext', matching CLI artist_title()."""
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    parts = stem.split(" - ", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "", stem.strip()


class CreateFromLyricsDialog(QDialog):
    """Real Qt workflow for automatic timing ('Create Note File from Lyrics')."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        initial_audio: str = "",
        check_models: bool = True,
    ):
        super().__init__(parent)
        self.setWindowTitle("Create Note File from Lyrics")
        self.resize(700, 560)
        self._check_models = check_models
        self._suggested_lang: Optional[str] = None

        v = QVBoxLayout(self)
        v.setSpacing(10)

        # Missing models banner (shown only when required TimingPipeline models are absent)
        self._missing_models = TimingPipeline().missing_models() if check_models else []
        self.lbl_models_warn = QLabel("")
        self.lbl_models_warn.setWordWrap(True)
        self.lbl_models_warn.setProperty("role", "badge-warn")
        if self._missing_models:
            self.lbl_models_warn.setText(
                f"⚠ Missing optional models for automatic timing: {', '.join(self._missing_models)}. "
                "Download them first via 'ultrastar-pitch --download-models' (or Analysis → Manage Models…)."
            )
            v.addWidget(self.lbl_models_warn)
        else:
            self.lbl_models_warn.setVisible(False)

        # File & metadata form
        meta_grp = QGroupBox("Audio && Metadata")
        form = QFormLayout(meta_grp)
        form.setSpacing(7)

        audio_row = QHBoxLayout()
        self.ed_audio = QLineEdit()
        self.ed_audio.setPlaceholderText("Select an audio file (e.g. Artist - Title.mp3)…")
        self.ed_audio.editingFinished.connect(self._autofill_from_audio_path)
        btn_audio = QPushButton("Browse…")
        btn_audio.clicked.connect(self._browse_audio)
        audio_row.addWidget(self.ed_audio, 1)
        audio_row.addWidget(btn_audio)
        form.addRow("Audio file:", audio_row)

        meta_row = QHBoxLayout()
        self.ed_artist = QLineEdit()
        self.ed_artist.setPlaceholderText("Artist")
        self.ed_title = QLineEdit()
        self.ed_title.setPlaceholderText("Title")
        self.cb_lang = QComboBox()
        for code, label in _ordered_languages():
            self.cb_lang.addItem(label, code)
        self.cb_lang.currentIndexChanged.connect(self._update_language_warning)
        meta_row.addWidget(self.ed_artist, 1)
        meta_row.addWidget(QLabel("–"))
        meta_row.addWidget(self.ed_title, 1)
        meta_row.addWidget(self.cb_lang)
        form.addRow("Artist / Title / Language:", meta_row)

        self.chk_exact = QCheckBox("Lyrics are exact (do not skip lines or insert repeats)")
        self.chk_exact.toggled.connect(self._update_language_warning)
        self.chk_cache = QCheckBox("Use analysis cache (re-running after @anchor edits takes only seconds)")
        self.chk_cache.setChecked(True)
        form.addRow("", self.chk_exact)
        form.addRow("", self.chk_cache)
        v.addWidget(meta_grp)

        # Lyrics editor with @timestamp anchor explanation + Load from file button
        lyr_grp = QGroupBox("Lyrics (one sung line per line, optional time anchors like @0:16.8)")
        lv = QVBoxLayout(lyr_grp)

        lyr_top = QHBoxLayout()
        btn_load_txt = QPushButton("Load Lyrics File…")
        btn_load_txt.setProperty("role", "pill")
        btn_load_txt.clicked.connect(self._browse_lyrics_file)
        lyr_top.addWidget(btn_load_txt)
        lyr_top.addStretch(1)
        lv.addLayout(lyr_top)

        self.txt_lyrics = QPlainTextEdit()
        self.txt_lyrics.setPlaceholderText(
            "Paste or load song lyrics here…\n\n"
            "[Verse 1]\n"
            "First sung line\n"
            "@0:16.8 Optional anchored line"
        )
        self.txt_lyrics.textChanged.connect(self._update_language_warning)
        lv.addWidget(self.txt_lyrics, 1)

        # Live language_check warning row
        lang_warn_row = QHBoxLayout()
        self.lbl_lang_warn = QLabel("")
        self.lbl_lang_warn.setWordWrap(True)
        self.lbl_lang_warn.setProperty("role", "badge-warn")
        self.btn_switch_lang = QPushButton("")
        self.btn_switch_lang.setProperty("role", "pill")
        self.btn_switch_lang.clicked.connect(self._apply_suggested_language)
        lang_warn_row.addWidget(self.lbl_lang_warn, 1)
        lang_warn_row.addWidget(self.btn_switch_lang)
        self._lang_warn_host = QWidget()
        self._lang_warn_host.setLayout(lang_warn_row)
        lang_warn_row.setContentsMargins(0, 0, 0, 0)
        self._lang_warn_host.setVisible(False)
        lv.addWidget(self._lang_warn_host)

        tip = QLabel(
            "Tip: Pre-hyphenated syllables ('qui-et') and section tags ('[Chorus]', 'x2') are supported. "
            "After creation, the result opens directly in the Song Editor with RMVPE, CueNet onsets, "
            "and Top-3 pitch candidates."
        )
        tip.setWordWrap(True)
        tip.setProperty("role", "muted")
        lv.addWidget(tip)
        v.addWidget(lyr_grp, 1)

        buttons = QDialogButtonBox()
        self.btn_run = buttons.addButton("Create && Open in Editor", QDialogButtonBox.ButtonRole.AcceptRole)
        self.btn_run.setProperty("role", "primary")
        buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

        if initial_audio:
            self.ed_audio.setText(initial_audio)
            self._autofill_from_audio_path()

    def _autofill_from_audio_path(self) -> None:
        path = self.ed_audio.text().strip()
        if not path:
            return
        artist, title = parse_artist_title_from_audio(path)
        if artist and not self.ed_artist.text().strip():
            self.ed_artist.setText(artist)
        if title and not self.ed_title.text().strip():
            self.ed_title.setText(title)

    def _browse_audio(self) -> None:
        start_dir = os.path.dirname(self.ed_audio.text().strip()) if self.ed_audio.text().strip() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            start_dir,
            "Audio files (*.mp3 *.ogg *.opus *.m4a *.flac *.wav *.aac *.wma);;All files (*)",
        )
        if path:
            self.ed_audio.setText(path)
            artist, title = parse_artist_title_from_audio(path)
            if artist:
                self.ed_artist.setText(artist)
            if title:
                self.ed_title.setText(title)

    def _browse_lyrics_file(self) -> None:
        start_dir = os.path.dirname(self.ed_audio.text().strip()) if self.ed_audio.text().strip() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Lyrics Text File",
            start_dir,
            "Text files (*.txt *.lrc);;All files (*)",
        )
        if not path:
            return
        try:
            text = lyrics_mod.read_lyrics_file(path)
        except Exception as err:
            QMessageBox.warning(self, "Could Not Read Lyrics", f"Could not load '{path}':\n{err}")
            return
        self.txt_lyrics.setPlainText(text)

    def _update_language_warning(self) -> None:
        raw = self.txt_lyrics.toPlainText().strip()
        lang = str(self.cb_lang.currentData() or "en")
        if not raw:
            self._suggested_lang = None
            self._lang_warn_host.setVisible(False)
            return
        check_text = raw if self.chk_exact.isChecked() else lyrics_mod.clean_lyrics(raw, lang).text
        other = language_check.other_language(check_text, lang)
        if other and other in lyrics_mod.LANGUAGE_NAMES:
            self._suggested_lang = other
            other_name = lyrics_mod.LANGUAGE_NAMES[other]
            curr_name = lyrics_mod.LANGUAGE_NAMES.get(lang, lang)
            self.lbl_lang_warn.setText(
                f"⚠ Lyrics look like {other_name} ({other}), but {curr_name} is selected."
            )
            self.btn_switch_lang.setText(f"Switch to {other_name}")
            self._lang_warn_host.setVisible(True)
        else:
            self._suggested_lang = None
            self._lang_warn_host.setVisible(False)

    def _apply_suggested_language(self) -> None:
        if not self._suggested_lang:
            return
        idx = self.cb_lang.findData(self._suggested_lang)
        if idx >= 0:
            self.cb_lang.setCurrentIndex(idx)

    def _validate_and_accept(self) -> None:
        audio = self.ed_audio.text().strip()
        if not audio or not os.path.isfile(audio):
            QMessageBox.warning(self, "Audio File Required", "Please select an existing audio file.")
            self.ed_audio.setFocus()
            return
        if not self.ed_artist.text().strip() or not self.ed_title.text().strip():
            QMessageBox.warning(
                self, "Artist & Title Required", "Please enter both Artist and Title for the UltraStar header."
            )
            return
        if not self.txt_lyrics.toPlainText().strip():
            QMessageBox.warning(self, "Lyrics Required", "Please paste or load the song lyrics.")
            self.txt_lyrics.setFocus()
            return
        if self._check_models:
            missing = TimingPipeline().missing_models()
            if missing:
                QMessageBox.warning(
                    self,
                    "Models Missing",
                    "Automatic timing requires these optional models:\n"
                    f"  {', '.join(missing)}\n\n"
                    "Please download them first with:\n"
                    "  ultrastar-pitch --download-models",
                )
                return
        self.accept()

    def get_params(self) -> Dict[str, object]:
        return {
            "audio_path": self.ed_audio.text().strip(),
            "artist": self.ed_artist.text().strip(),
            "title": self.ed_title.text().strip(),
            "language": str(self.cb_lang.currentData() or "en"),
            "lyrics_text": self.txt_lyrics.toPlainText(),
            "exact_lyrics": self.chk_exact.isChecked(),
            "use_cache": self.chk_cache.isChecked(),
        }


class ModelsDialog(QDialog):
    """Offline model overview (real local installation status; full downloader in Milestone 4)."""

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

        rmvpe_ok = bool(rmvpe_mod.default_model_path())
        vocals_ok = bool(default_vocal_path())
        ctc_path = default_ctc_path()
        lyrics_ok = bool(ctc_path and os.path.isfile(ctc_path + ".json"))

        table = QTableWidget(5, 4)
        table.setHorizontalHeaderLabels(["Model", "Purpose", "Size", "Status"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        rows = [
            ("pitchnet + context_gru", "Base pitch classification + Context GRU", "2.1 MB", "✓ Bundled"),
            ("cuenet + onset_reranker", "Note boundaries, Golden/Freestyle detection", "9.6 MB", "✓ Bundled"),
            ("rmvpe.onnx", "High-resolution F0 pitch curve & timing check", "186 MB",
             "✓ Installed" if rmvpe_ok else "Missing (--download-models rmvpe)"),
            ("Vocal separation (ONNX)", "Vocal stem extraction (vocals.wav)", "91 MB",
             "✓ Installed" if vocals_ok else "Missing (--download-models vocals)"),
            ("ctc_lyrics.onnx", "Automatic lyrics alignment (12 languages)", "189 MB",
             "✓ Installed" if lyrics_ok else "Missing (--download-models lyrics)"),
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
        btn_dl = QPushButton("Download / Verify Missing Models")
        btn_dl.setEnabled(False)
        btn_dl.setToolTip("In-app model downloader coming in the next milestone; use 'ultrastar-pitch --download-models'")
        btn_clean = QPushButton("Clean Up Obsolete Models")
        btn_clean.setEnabled(False)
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
