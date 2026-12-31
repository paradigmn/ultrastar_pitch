#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dialogs for the ultrastar_pitch Qt Song Editor:
- CreateFromLyricsDialog (real Audio + Lyrics with @m:ss anchors + live language_check + model check)
- ModelsDialog (Bundled vs. optional ONNX models, status & cleanup — full download flow in Milestone 4)
- ShortcutsDialog (Yass-inspired editor hotkeys overview)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt, QTimer, Signal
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
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import language_check
from .. import lyrics as lyrics_mod
from .. import model_download
from .. import onnx_providers
from .. import rmvpe as rmvpe_mod
from .. import webgpu
from .. import webgpu_check
from ..model_files import user_model_dir
from ..timing_pipeline import TimingPipeline, default_ctc_path
from ..vocal_separator import default_model_path as default_vocal_path
from .workers import PipelineWorker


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
    """Real Qt workflow for automatic timing ('Create Note File from Audio File')."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        initial_audio: str = "",
        check_models: bool = True,
    ):
        super().__init__(parent)
        self.setWindowTitle("Create Note File from Audio File")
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
        self.chk_save_vocals = QCheckBox("Save separated vocals as vocals.wav in song folder")
        self.chk_save_vocals.setChecked(True)
        form.addRow("", self.chk_exact)
        form.addRow("", self.chk_cache)
        form.addRow("", self.chk_save_vocals)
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
            "save_vocals": self.chk_save_vocals.isChecked(),
        }


class JobProgressDialog(QDialog):
    """Fixed, window-modal progress popup for long-running AI jobs (pitch, vocal separation, timing)."""

    cancel_requested = Signal()

    def __init__(
        self,
        job_title: str,
        initial_text: str = "Starting…",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(
            parent,
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint,
        )
        self.setWindowTitle(job_title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setSizeGripEnabled(False)
        self.setFixedWidth(460)
        self._allow_close = False
        self._stopping = False
        self._start_ts = time.monotonic()

        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 16)
        v.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.lbl_title = QLabel(job_title)
        self.lbl_title.setStyleSheet("font-size: 13px; font-weight: 700;")
        self.lbl_elapsed = QLabel("0:00")
        self.lbl_elapsed.setProperty("role", "muted")
        head.addWidget(self.lbl_title)
        head.addStretch(1)
        head.addWidget(self.lbl_elapsed)
        v.addLayout(head)

        self.lbl_stage = QLabel(initial_text)
        self.lbl_stage.setWordWrap(True)
        v.addWidget(self.lbl_stage)

        self.bar = QProgressBar()
        self.bar.setFixedHeight(22)
        self.bar.setRange(0, 0)  # animated busy marquee until first numeric percentage arrives
        self.bar.setTextVisible(True)
        v.addWidget(self.bar)

        hint = QLabel("You can stop at any time — no files are overwritten until you save.")
        hint.setWordWrap(True)
        hint.setProperty("role", "muted")
        v.addWidget(hint)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setMinimumWidth(96)
        self.btn_stop.clicked.connect(self._on_stop_clicked)
        footer.addWidget(self.btn_stop)
        v.addLayout(footer)

        self.adjustSize()
        self.setFixedSize(460, max(172, self.sizeHint().height()))

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._update_elapsed)
        self._elapsed_timer.start()

    def _update_elapsed(self) -> None:
        sec = max(0, int(time.monotonic() - self._start_ts))
        mins, rem = divmod(sec, 60)
        self.lbl_elapsed.setText(f"{mins}:{rem:02d}")

    def update_progress(self, text: str, percent: int) -> None:
        if self._stopping:
            return
        if text:
            self.lbl_stage.setText(text)
        pct = max(0, min(100, int(percent)))
        if pct <= 0:
            if self.bar.maximum() != 0:
                self.bar.setRange(0, 0)
        else:
            if self.bar.maximum() == 0:
                self.bar.setRange(0, 100)
            self.bar.setValue(pct)

    def mark_stopping(self) -> None:
        self._stopping = True
        self.btn_stop.setEnabled(False)
        self.btn_stop.setText("Stopping…")
        self.lbl_stage.setText("Stopping after current step…")

    def _on_stop_clicked(self) -> None:
        if self._stopping:
            return
        self.mark_stopping()
        self.cancel_requested.emit()

    def finish_and_close(self) -> None:
        self._elapsed_timer.stop()
        self._allow_close = True
        self.hide()
        self.close()

    def reject(self) -> None:  # noqa: N802
        if self._allow_close:
            super().reject()
        else:
            self._on_stop_clicked()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._allow_close:
            self._elapsed_timer.stop()
            event.accept()
        else:
            event.ignore()
            self._on_stop_clicked()


class MissingModelsPromptDialog(QDialog):
    """Startup notice explaining optional offline AI models available to download or sideload."""

    _MODEL_FEATURES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
        "rmvpe": (
            "RMVPE Pitch Model (rmvpe.onnx)",
            (
                "Higher-accuracy pitch detection (RMVPE + Pitchnet ensemble)",
                "Continuous RMVPE pitch contour overlay in the Piano Roll",
                "Global timing offset check (RMVPE timing offset check)",
                "Required for Create from Audio File… (automatic timing)",
            ),
        ),
        "vocals": (
            "SC-Former Vocal Separation (scformer_vocals_2026_12_25.onnx)",
            (
                "Isolate & save vocals.wav during single-song and batch pitch detection",
                "Vocals-only playback and Vocal Spectrum background",
                "Required for Create from Audio File… (automatic timing)",
            ),
        ),
        "lyrics": (
            "Lyrics Alignment CTC Model (ctc_lyrics_2026_12_14.onnx + .json)",
            (
                "Create from Audio File… — automatic note timing from audio + lyrics (12 languages)",
                "Fast cached @Anchor retiming (Retime with Anchor)",
            ),
        ),
    }

    def __init__(self, missing_keys: Sequence[str], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Optional AI Models Available")
        self.setMinimumWidth(640)
        self.missing_keys = [k for k in missing_keys if k in self._MODEL_FEATURES]
        self.open_models_requested = False

        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)

        intro = QLabel(
            "Some optional offline AI models are not installed yet. "
            "Basic editing, DRC checks, and base pitch detection already work out of the box — "
            "downloading or sideloading these models unlocks additional features:"
        )
        intro.setWordWrap(True)
        v.addWidget(intro)

        for key in self.missing_keys:
            title, bullets = self._MODEL_FEATURES[key]
            size_mb = sum(f.size for f in model_download.MODELS[key]) / 1e6
            grp = QGroupBox(f"{title}  •  ~{size_mb:.0f} MB")
            gv = QVBoxLayout(grp)
            gv.setContentsMargins(10, 12, 10, 10)
            gv.setSpacing(4)
            for bullet in bullets:
                bullet_lbl = QLabel(f"• {bullet}")
                bullet_lbl.setWordWrap(True)
                gv.addWidget(bullet_lbl)
            v.addWidget(grp)

        sideload = QLabel(
            "You can download & verify (SHA-256) these models directly via 'Manage Models…', "
            f"or sideload them manually into:\n{user_model_dir()}"
        )
        sideload.setWordWrap(True)
        sideload.setProperty("role", "muted")
        sideload.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(sideload)

        self.chk_dont_show = QCheckBox("Hide notice in toolbar")
        v.addWidget(self.chk_dont_show)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.btn_later = QPushButton("Close")
        self.btn_later.clicked.connect(self.reject)
        self.btn_manage = QPushButton("Manage Models…")
        self.btn_manage.setProperty("role", "primary")
        self.btn_manage.setDefault(True)
        self.btn_manage.clicked.connect(self._on_manage_clicked)
        footer.addWidget(self.btn_later)
        footer.addWidget(self.btn_manage)
        v.addLayout(footer)
        self.adjustSize()

    def _on_manage_clicked(self) -> None:
        self.open_models_requested = True
        self.accept()


def missing_models_tooltip(missing_keys: Sequence[str]) -> str:
    """Build a concise multi-line tooltip summarizing missing optional models & unlocked features."""
    lines = ["Optional offline AI models not installed yet (click for details / sideloading):"]
    for key in missing_keys:
        info = MissingModelsPromptDialog._MODEL_FEATURES.get(key)
        if not info:
            continue
        title, bullets = info
        size_mb = sum(f.size for f in model_download.MODELS[key]) / 1e6
        lines.append(f"\n• {title} (~{size_mb:.0f} MB):")
        for bullet in bullets:
            lines.append(f"   – {bullet}")
    return "\n".join(lines)


EDITOR_PREFS_FILE = "editor_prefs.json"
MAX_RECENT_FILES = 10


def _editor_prefs_path() -> str:
    return os.path.join(user_model_dir(), EDITOR_PREFS_FILE)


def load_editor_prefs() -> Dict[str, object]:
    """Read lightweight JSON editor UI preferences from user_model_dir()."""
    path = _editor_prefs_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_editor_prefs(prefs: Dict[str, object]) -> None:
    """Atomically save editor UI preferences into user_model_dir()."""
    path = _editor_prefs_path()
    target_dir = os.path.dirname(path)
    tmp_path: Optional[str] = None
    try:
        os.makedirs(target_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".editor_prefs_", suffix=".tmp", dir=target_dir)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(prefs, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except OSError:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_recent_files() -> List[str]:
    """Return recently opened/saved UltraStar file paths (most recent first)."""
    raw = load_editor_prefs().get("recent_files", [])
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        norm = os.path.normcase(os.path.abspath(item))
        if norm not in seen:
            seen.add(norm)
            out.append(os.path.abspath(item))
        if len(out) >= MAX_RECENT_FILES:
            break
    return out


def add_recent_file(path: str) -> List[str]:
    """Prepend `path` to persisted recent files (deduplicated, capped at MAX_RECENT_FILES)."""
    abs_path = os.path.abspath(os.fspath(path))
    target_key = os.path.normcase(abs_path)
    existing = [p for p in load_recent_files() if os.path.normcase(p) != target_key]
    updated = [abs_path] + existing[: MAX_RECENT_FILES - 1]
    prefs = load_editor_prefs()
    prefs["recent_files"] = updated
    save_editor_prefs(prefs)
    return updated


def remove_recent_file(path: str) -> List[str]:
    """Remove `path` from persisted recent files."""
    target_key = os.path.normcase(os.path.abspath(os.fspath(path)))
    updated = [p for p in load_recent_files() if os.path.normcase(p) != target_key]
    prefs = load_editor_prefs()
    prefs["recent_files"] = updated
    save_editor_prefs(prefs)
    return updated


def clear_recent_files() -> None:
    """Clear all persisted recent file entries."""
    prefs = load_editor_prefs()
    prefs["recent_files"] = []
    save_editor_prefs(prefs)


def missing_optional_models(
    *,
    rmvpe_model: Optional[str] = None,
    vocal_model: Optional[str] = None,
    use_rmvpe: bool = True,
) -> List[str]:
    """Return ordered list of missing optional model keys among ('rmvpe', 'vocals', 'lyrics')."""
    missing: List[str] = []
    if use_rmvpe:
        rmvpe_ok = bool(
            (rmvpe_model and os.path.isfile(rmvpe_model)) or rmvpe_mod.default_model_path()
        )
        if not rmvpe_ok:
            missing.append("rmvpe")
    vocals_ok = bool((vocal_model and os.path.isfile(vocal_model)) or default_vocal_path())
    if not vocals_ok:
        missing.append("vocals")
    ctc_path = default_ctc_path()
    lyrics_ok = bool(ctc_path and os.path.isfile(ctc_path + ".json"))
    if not lyrics_ok:
        missing.append("lyrics")
    return missing


class ModelsDialog(QDialog):
    """Offline model manager: inspect bundled & optional models, download with SHA-256 verification, and clean obsolete files."""

    models_changed = Signal()
    _dl_progress = Signal(str, int)

    _OPTIONAL_SPECS: Tuple[Tuple[str, str, str], ...] = (
        ("rmvpe", "rmvpe.onnx", "High-resolution F0 pitch curve & timing check"),
        ("vocals", "SC-Former Vocals (ONNX)", "Vocal stem extraction (vocals.wav) & automatic timing"),
        ("lyrics", "ctc_lyrics.onnx", "Automatic lyrics alignment (12 languages)"),
    )

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Manage Models")
        self.resize(700, 420)
        self._worker: Optional[PipelineWorker] = None
        self._dl_progress.connect(self._on_download_progress)

        v = QVBoxLayout(self)
        v.setSpacing(10)

        info = QLabel(
            "The compact base models are bundled in the package (~12 MB). "
            "Select optional models below to download and verify (SHA-256) into your local user directory (100% offline)."
        )
        info.setWordWrap(True)
        info.setProperty("role", "muted")
        v.addWidget(info)

        self.table = QTableWidget(5, 4)
        self.table.setHorizontalHeaderLabels(["Model", "Purpose", "Size", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        v.addWidget(self.table, 1)

        self.lbl_folder = QLabel(f"Model directory: {user_model_dir()}")
        self.lbl_folder.setProperty("role", "muted")
        self.lbl_folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lbl_folder)

        # Inline download progress bar (hidden while idle)
        self._prog_host = QWidget()
        pl = QHBoxLayout(self._prog_host)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(8)
        self.lbl_prog = QLabel("")
        self.lbl_prog.setProperty("role", "muted")
        self.bar_prog = QProgressBar()
        self.bar_prog.setRange(0, 100)
        self.bar_prog.setFixedWidth(160)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setProperty("role", "pill")
        self.btn_stop.clicked.connect(self._cancel_download)
        pl.addWidget(self.lbl_prog, 1)
        pl.addWidget(self.bar_prog)
        pl.addWidget(self.btn_stop)
        self._prog_host.setVisible(False)
        v.addWidget(self._prog_host)

        self.lbl_status = QLabel("")
        self.lbl_status.setProperty("role", "muted")
        v.addWidget(self.lbl_status)

        footer = QHBoxLayout()
        self.btn_dl = QPushButton("Download Selected")
        self.btn_dl.setProperty("role", "primary")
        self.btn_dl.clicked.connect(self._start_download)
        self.btn_clean = QPushButton("Clean Up Obsolete Models")
        self.btn_clean.clicked.connect(self._clean_obsolete)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_dl)
        footer.addWidget(self.btn_clean)
        footer.addStretch(1)
        footer.addWidget(self.btn_close)
        v.addLayout(footer)

        self.refresh_status()

    def _model_size_mb(self, key: str) -> float:
        return sum(f.size for f in model_download.MODELS[key]) / 1e6

    def refresh_status(self) -> None:
        """Populate model installation status and obsolete cleanup availability from disk."""
        self.table.setRowCount(5)
        bundled = [
            ("pitchnet + context_gru", "Base pitch classification + Context GRU", "2.1 MB", "✓ Bundled"),
            ("cuenet + onset_reranker", "Note boundaries, Golden/Freestyle detection", "9.6 MB", "✓ Bundled"),
        ]
        for r, vals in enumerate(bundled):
            for c, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if c == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)

        rmvpe_path = rmvpe_mod.default_model_path()
        vocals_path = default_vocal_path()
        ctc_path = default_ctc_path()
        custom_paths = {
            "rmvpe": rmvpe_path,
            "vocals": vocals_path,
            "lyrics": ctc_path if (ctc_path and os.path.isfile(ctc_path + ".json")) else None,
        }

        for offset, (key, title, purpose) in enumerate(self._OPTIONAL_SPECS):
            row = 2 + offset
            size_mb = self._model_size_mb(key)
            size_txt = f"{size_mb:.0f} MB"
            installed_in_dir = model_download.is_installed(key)
            upgrade = model_download.newer_model(vocals_path) if key == "vocals" else None

            if installed_in_dir:
                status_txt = "✓ Installed (SHA-256)"
                default_checked = False
            elif upgrade is not None:
                status_txt = f"⚠ Older Demucs installed (SC-Former {size_txt} available)"
                default_checked = True
            elif custom_paths[key]:
                status_txt = "✓ Installed (custom path)"
                default_checked = False
            else:
                status_txt = "Missing"
                default_checked = True

            name_item = QTableWidgetItem(title)
            name_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            name_item.setCheckState(Qt.CheckState.Checked if default_checked else Qt.CheckState.Unchecked)
            name_item.setData(Qt.ItemDataRole.UserRole, key)

            purpose_item = QTableWidgetItem(purpose)
            size_item = QTableWidgetItem(size_txt)
            size_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            status_item = QTableWidgetItem(status_txt)

            self.table.setItem(row, 0, name_item)
            self.table.setItem(row, 1, purpose_item)
            self.table.setItem(row, 2, size_item)
            self.table.setItem(row, 3, status_item)

        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)

        obs = model_download.obsolete_files()
        if obs:
            mb = sum(sz for _, sz in obs) / 1e6
            self.btn_clean.setText(f"Clean Up Obsolete ({mb:.0f} MB)")
            self.btn_clean.setEnabled(not self._is_running())
        else:
            self.btn_clean.setText("Clean Up Obsolete Models")
            self.btn_clean.setEnabled(False)

    def selected_model_names(self) -> List[str]:
        names: List[str] = []
        for row in range(2, self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                key = item.data(Qt.ItemDataRole.UserRole)
                if key:
                    names.append(str(key))
        return names

    def _is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _set_busy(self, busy: bool) -> None:
        self.btn_dl.setEnabled(not busy)
        self.btn_clean.setEnabled((not busy) and bool(model_download.obsolete_files()))
        self.table.setEnabled(not busy)
        self._prog_host.setVisible(busy)

    def _on_download_progress(self, text: str, pct: int) -> None:
        self.lbl_prog.setText(text)
        self.bar_prog.setValue(max(0, min(100, pct)))

    def _start_download(self) -> None:
        if self._is_running():
            return
        names = self.selected_model_names()
        if not names:
            QMessageBox.information(
                self,
                "No Models Selected",
                "Check at least one optional model in the table to download or verify.",
            )
            return

        total_bytes = max(1, sum(f.size for n in names for f in model_download.MODELS[n]))
        file_progress: Dict[str, int] = {}

        def work(progress):
            def on_chunk(file_name: str, done: int, total: int) -> None:
                progress.check()
                file_progress[file_name] = done
                agg = sum(file_progress.values())
                pct = int(round(min(1.0, agg / total_bytes) * 100.0))
                txt = f"{file_name} ({done / 1e6:.1f} / {max(total, 1) / 1e6:.1f} MB)"
                try:
                    self._dl_progress.emit(txt, pct)
                except RuntimeError:
                    pass

            return model_download.download_models(names, progress=on_chunk)

        worker = PipelineWorker(work, initial_text="Connecting to GitHub releases…", parent=self)

        def _done() -> None:
            if self._worker is worker:
                self._worker = None
            self._set_busy(False)
            self.refresh_status()

        def _on_ok(_paths) -> None:
            _done()
            self.lbl_status.setText("✓ Selected models downloaded and verified (SHA-256).")
            self.models_changed.emit()

        def _on_fail(msg: str) -> None:
            _done()
            self.lbl_status.setText(f"Download failed: {msg}")
            QMessageBox.warning(self, "Model Download Failed", msg)

        def _on_cancel() -> None:
            _done()
            self.lbl_status.setText("Download canceled (incomplete files removed).")

        worker.finished_ok.connect(_on_ok)
        worker.failed.connect(_on_fail)
        worker.cancelled.connect(_on_cancel)

        self._worker = worker
        self._set_busy(True)
        self.lbl_status.setText("")
        self._on_download_progress("Starting download…", 0)
        worker.start()

    def _cancel_download(self) -> None:
        if self._is_running() and self._worker is not None:
            self._worker.cancel()
            self.lbl_prog.setText("Stopping download…")

    def _clean_obsolete(self) -> None:
        files = model_download.obsolete_files()
        if not files:
            self.refresh_status()
            return
        lines, note = model_download.describe_obsolete(files)
        body = "Delete these obsolete model files?\n\n" + "\n".join(f"• {ln}" for ln in lines)
        if note:
            body += f"\n\nNote: {note}."
        reply = QMessageBox.question(
            self,
            "Clean Up Obsolete Models",
            body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        failures = model_download.remove_files([p for p, _ in files])
        failed_paths = {p for p, _ in failures}
        freed_mb = sum(sz for p, sz in files if p not in failed_paths) / 1e6
        deleted = len(files) - len(failures)
        self.refresh_status()
        self.models_changed.emit()
        if failures:
            err_lines = "\n".join(f"{os.path.basename(p)}: {e}" for p, e in failures)
            QMessageBox.warning(
                self,
                "Some Files Could Not Be Deleted",
                f"Deleted {deleted} file(s) ({freed_mb:.0f} MB freed), but some failed:\n{err_lines}",
            )
        else:
            self.lbl_status.setText(f"✓ Deleted {deleted} obsolete file(s), {freed_mb:.0f} MB freed.")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._is_running() and self._worker is not None:
            self._worker.cancel()
            self._worker.wait(5000)
        super().closeEvent(event)


class GraphicsCardDialog(QDialog):
    """Test and enable/disable WebGPU graphics card acceleration (webgpu_check.py)."""

    gpu_changed = Signal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        vocal_model: Optional[str] = None,
        rmvpe_model: Optional[str] = None,
        ctc_model: Optional[str] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Graphics Card (GPU)")
        self.resize(620, 440)
        self._vocal_model = vocal_model
        self._rmvpe_model = rmvpe_model
        self._ctc_model = ctc_model
        self._worker: Optional[PipelineWorker] = None

        v = QVBoxLayout(self)
        v.setSpacing(10)

        # Status group
        grp = QGroupBox("Current Acceleration Status")
        gv = QVBoxLayout(grp)
        gv.setSpacing(6)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_models = QLabel("")
        self.lbl_models.setWordWrap(True)
        self.lbl_models.setProperty("role", "muted")
        gv.addWidget(self.lbl_status)
        gv.addWidget(self.lbl_models)
        v.addWidget(grp)

        self.lbl_explain = QLabel("")
        self.lbl_explain.setWordWrap(True)
        self.lbl_explain.setProperty("role", "muted")
        v.addWidget(self.lbl_explain)

        # Test result readout (populated once a test completes)
        self.txt_result = QPlainTextEdit()
        self.txt_result.setReadOnly(True)
        self.txt_result.setVisible(False)
        v.addWidget(self.txt_result, 1)

        # Progress bar row (visible during test)
        self._prog_host = QWidget()
        pl = QHBoxLayout(self._prog_host)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(8)
        self.lbl_prog = QLabel("")
        self.lbl_prog.setProperty("role", "muted")
        self.bar_prog = QProgressBar()
        self.bar_prog.setRange(0, 100)
        self.bar_prog.setFixedWidth(150)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setProperty("role", "pill")
        self.btn_stop.clicked.connect(self._cancel_test)
        pl.addWidget(self.lbl_prog, 1)
        pl.addWidget(self.bar_prog)
        pl.addWidget(self.btn_stop)
        self._prog_host.setVisible(False)
        v.addWidget(self._prog_host)

        footer = QHBoxLayout()
        self.btn_test = QPushButton("Test Graphics Card…")
        self.btn_test.setProperty("role", "primary")
        self.btn_test.clicked.connect(self._start_test)
        self.btn_off = QPushButton("Switch Off (Use CPU)")
        self.btn_off.clicked.connect(self._switch_off)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_test)
        footer.addWidget(self.btn_off)
        footer.addStretch(1)
        footer.addWidget(self.btn_close)
        v.addLayout(footer)

        self.refresh_status()

    def _installed_models(self) -> Dict[str, str]:
        return webgpu_check.installed_models(
            self._vocal_model or default_vocal_path(),
            self._rmvpe_model or rmvpe_mod.default_model_path(),
            self._ctc_model or default_ctc_path(),
        )

    def refresh_status(self) -> None:
        models = self._installed_models()
        problem = webgpu.unsupported()

        if onnx_providers.gpu_available():
            self.lbl_status.setText("✓ NVIDIA CUDA GPU active (onnxruntime-gpu)")
            self.lbl_status.setProperty("role", "badge-ok")
            self.lbl_models.setText("CUDA acceleration is used automatically for all large ONNX models.")
            self.lbl_explain.setText(problem or "")
            self.btn_test.setEnabled(False)
            self.btn_off.setEnabled(False)
        else:
            st = webgpu.status(list(models.values()))
            if st == webgpu.ON:
                self.lbl_status.setText(f"✓ Graphics card active: {webgpu.tested_card()} (WebGPU)")
                self.lbl_status.setProperty("role", "badge-ok")
            elif st == webgpu.CHANGED:
                self.lbl_status.setText(f"⚠ Re-test required: {webgpu_check.reason_to_repeat()}")
                self.lbl_status.setProperty("role", "badge-warn")
            else:
                self.lbl_status.setText("CPU mode (graphics card is switched off)")
                self.lbl_status.setProperty("role", "muted")

            if models:
                names = ", ".join(webgpu_check.NETWORKS[k].text for k in models)
                self.lbl_models.setText(f"Installed large models to test: {names}")
            else:
                self.lbl_models.setText(webgpu_check.NO_MODELS)

            if problem:
                self.lbl_explain.setText(problem)
                self.btn_test.setEnabled(False)
            else:
                self.lbl_explain.setText(webgpu_check.explanation())
                self.btn_test.setEnabled(bool(models) and not self._is_running())
            self.btn_off.setEnabled(st != webgpu.OFF and not self._is_running())

        self.lbl_status.style().unpolish(self.lbl_status)
        self.lbl_status.style().polish(self.lbl_status)

    def _is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _set_busy(self, busy: bool) -> None:
        self._prog_host.setVisible(busy)
        self.btn_test.setEnabled(not busy)
        self.btn_off.setEnabled(not busy)

    def _start_test(self) -> None:
        if self._is_running():
            return
        models = self._installed_models()
        problem = webgpu.unsupported() or (None if models else webgpu_check.NO_MODELS)
        if problem:
            QMessageBox.information(self, "Graphics Card Test", problem)
            return

        worker = PipelineWorker(
            lambda prog: webgpu_check.run_test(models, prog),
            initial_text="Starting graphics card test…",
            parent=self,
        )

        def _done() -> None:
            if self._worker is worker:
                self._worker = None
            self._set_busy(False)
            self.refresh_status()

        def _on_ok(result: webgpu_check.Result) -> None:
            _done()
            msg = webgpu_check.describe(result)
            self.txt_result.setPlainText(f"{msg.heading}\n\n{msg.text}")
            self.txt_result.setVisible(True)
            if msg.question:
                default_btn = (
                    QMessageBox.StandardButton.Yes if msg.recommended else QMessageBox.StandardButton.No
                )
                reply = QMessageBox.question(
                    self,
                    msg.heading,
                    f"{msg.text}\n\n{msg.question}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    default_btn,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    webgpu_check.switch_on(result, models)
                else:
                    webgpu.switch_off()
                self.refresh_status()
                self.gpu_changed.emit()

        def _on_fail(err: str) -> None:
            _done()
            QMessageBox.warning(self, "Graphics Card Test Failed", err)

        def _on_cancel() -> None:
            _done()
            self.txt_result.setPlainText("Graphics card test was canceled. Settings unchanged.")
            self.txt_result.setVisible(True)

        worker.progress_changed.connect(
            lambda t, p: (self.lbl_prog.setText(t), self.bar_prog.setValue(max(0, min(100, p))))
        )
        worker.finished_ok.connect(_on_ok)
        worker.failed.connect(_on_fail)
        worker.cancelled.connect(_on_cancel)

        self._worker = worker
        self._set_busy(True)
        self.lbl_prog.setText("Starting graphics card test…")
        self.bar_prog.setValue(0)
        worker.start()

    def _cancel_test(self) -> None:
        if self._is_running() and self._worker is not None:
            self._worker.cancel()
            self.lbl_prog.setText("Stopping test…")

    def _switch_off(self) -> None:
        webgpu.switch_off()
        self.refresh_status()
        self.gpu_changed.emit()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._is_running() and self._worker is not None:
            self._worker.cancel()
            self._worker.wait(5000)
        super().closeEvent(event)


class ShortcutsDialog(QDialog):
    """Quick reference for Yass-inspired keyboard shortcuts."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts (Yass-inspired)")
        self.resize(500, 410)

        v = QVBoxLayout(self)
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
            ("Insert / Delete", "Insert a new note / Delete selected note(s)"),
            ("Drag L2/L3 in Ruler", "Move line break (-) marker horizontally"),
            ("Double-click note", "Split note at cursor position (Alt+Double-click or F2: edit text)"),
            ("Double-click empty canvas", "Move red playhead line to clicked position"),
            ("Double-click syllable chip", "Edit syllable text inline in the bottom strip"),
            ("G / F / R", "Toggle Golden (*) / Freestyle (F) / Rap (R)"),
            ("S / M", "Split note in half / Merge with next note"),
            ("1 / 2 / 3", "Apply Top-1 / Top-2 / Top-3 pitch candidate"),
            ("W", "Cycle background (Off → Waveform → Spectrum → Vocal Spectrum)"),
            ("F5", "Toggle USDX Preview Mode (Space: Play, ←/→: Line, R: Restart, M: Flag, Esc: Exit)"),
            ("H", "Toggle note multiples on overtones (2–5×)"),
            ("C", "Toggle Top-3 pitch candidates on the Piano-Roll"),
            ("Ctrl + Wheel", "Horizontal zoom (+Shift: vertical zoom; double-click PITCH: reset)"),
            ("Ctrl + Z / Ctrl + Y", "Undo / Redo (QUndoStack)"),
        ]
        table = QTableWidget(len(shortcuts), 2)
        table.setHorizontalHeaderLabels(["Shortcut", "Action"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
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
