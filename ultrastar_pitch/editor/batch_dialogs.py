#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch folder processing and "Accept New Files" dialogs for the ultrastar_pitch Qt Song Editor:
- BatchFolderDialog: batch pitch detection (song_folder.py) and batch DRC check-only across folders
- AcceptNewDialog: review and promote <name>_new.txt / notes_new.txt via accept_new.py with .bak backups
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import accept_new, note_hygiene, song_folder
from ..detection_pipeline import check_note_file, find_note_files
from ..project_parser import ProjectParserError
from ..vocal_separator import default_model_path as default_vocal_path
from .workers import PipelineWorker, WorkerDialogController, create_default_detection_pipeline


class BatchFolderDialog(QDialog):
    """Run pitch detection or DRC checks over a whole folder of UltraStar songs."""

    open_song_requested = Signal(str)
    accept_new_requested = Signal(str)
    _row_reported = Signal(str, str, str, str)  # (rel_path, abs_path, kind, details)
    _manual_progress = Signal(str, int)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        initial_folder: str = "",
        detection_pipeline=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Batch Process Folder")
        self.resize(780, 540)
        self._detection_pipeline = detection_pipeline
        self._worker_ctrl = WorkerDialogController(
            self,
            on_busy=self._set_busy,
            on_stopping=lambda msg: self.lbl_prog.setText(msg),
        )
        self._partial_results: List[song_folder.SongResult] = []
        self._partial_total: int = 0

        self._row_reported.connect(self._append_result_row)
        self._manual_progress.connect(self._on_progress)

        v = QVBoxLayout(self)
        v.setSpacing(10)

        # Folder & Mode controls
        cfg_grp = QGroupBox("Folder && Mode")
        form = QFormLayout(cfg_grp)
        form.setSpacing(7)

        folder_row = QHBoxLayout()
        self.ed_folder = QLineEdit()
        self.ed_folder.setPlaceholderText("Select a folder containing UltraStar songs (subfolders included)…")
        self.ed_folder.editingFinished.connect(self.scan_folder)
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse_folder)
        folder_row.addWidget(self.ed_folder, 1)
        folder_row.addWidget(btn_browse)
        form.addRow("Songs folder:", folder_row)

        self.cb_mode = QComboBox()
        self.cb_mode.addItem("Detect Pitches (writes <name>_new.txt, resumes automatically)", "detect")
        self.cb_mode.addItem("Check Only – DRC / Hygiene (optional <name>_fixed.txt)", "check")
        self.cb_mode.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Action:", self.cb_mode)

        opts_row = QHBoxLayout()
        self.chk_postproc = QCheckBox("Post-processing (Key + Context GRU)")
        self.chk_postproc.setChecked(True)
        self.chk_sep_vocals = QCheckBox("Separate vocals (vocals.wav)")
        self.chk_sep_vocals.setChecked(False)
        pipe_voc = getattr(self._detection_pipeline, "vocal_model", None) if self._detection_pipeline else None
        self._vocals_model_available = bool(
            (pipe_voc and os.path.isfile(pipe_voc)) or default_vocal_path()
        )
        self.chk_sep_vocals.setEnabled(self._vocals_model_available)
        self.chk_sep_vocals.setToolTip(
            "Isolate vocals for songs without a vocals.wav yet (slower)"
            if self._vocals_model_available
            else "Requires the Vocal Separation model (SC-Former / Demucs) – install it via 'Manage Models…'"
        )
        self.chk_style = QCheckBox("Include style hints")
        self.chk_style.setChecked(False)
        self.chk_fixes = QCheckBox("Apply DRC auto-fixes")
        self.chk_fixes.setChecked(False)
        for chk in (self.chk_postproc, self.chk_sep_vocals, self.chk_style, self.chk_fixes):
            opts_row.addWidget(chk)
        opts_row.addStretch(1)
        form.addRow("Options:", opts_row)

        self.lbl_scan = QLabel("Choose a folder to scan.")
        self.lbl_scan.setProperty("role", "muted")
        form.addRow("Scan:", self.lbl_scan)
        v.addWidget(cfg_grp)

        # Live results table
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Song", "Status", "Details"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)

        hint = QLabel("Tip: Double-click any song row to open it in the Song Editor.")
        hint.setProperty("role", "muted")
        v.addWidget(hint)

        # Progress bar row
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
        self.btn_stop.clicked.connect(self._cancel_batch)
        pl.addWidget(self.lbl_prog, 1)
        pl.addWidget(self.bar_prog)
        pl.addWidget(self.btn_stop)
        self._prog_host.setVisible(False)
        v.addWidget(self._prog_host)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setProperty("role", "muted")
        v.addWidget(self.lbl_summary)

        footer = QHBoxLayout()
        self.btn_run = QPushButton("Start Batch")
        self.btn_run.setProperty("role", "primary")
        self.btn_run.clicked.connect(self._start_batch)
        self.btn_accept = QPushButton("Accept New Files…")
        self.btn_accept.clicked.connect(self._request_accept_new)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_run)
        footer.addWidget(self.btn_accept)
        footer.addStretch(1)
        footer.addWidget(self.btn_close)
        v.addLayout(footer)

        self._on_mode_changed()
        if initial_folder and os.path.isdir(initial_folder):
            self.ed_folder.setText(initial_folder)
            self.scan_folder()

    def _mode(self) -> str:
        return str(self.cb_mode.currentData() or "detect")

    def _on_mode_changed(self) -> None:
        is_detect = self._mode() == "detect"
        self.chk_postproc.setVisible(is_detect)
        self.chk_sep_vocals.setVisible(is_detect)
        self.chk_style.setVisible(not is_detect)
        self.chk_fixes.setText(
            "Apply DRC fixes to _new.txt" if is_detect else "Write fixed copies (<name>_fixed.txt)"
        )
        self.scan_folder()

    def _browse_folder(self) -> None:
        start = self.ed_folder.text().strip() or ""
        folder = QFileDialog.getExistingDirectory(self, "Select UltraStar Songs Folder", start)
        if folder:
            self.ed_folder.setText(folder)
            self.scan_folder()

    def scan_folder(self) -> None:
        folder = self.ed_folder.text().strip()
        if not folder or not os.path.isdir(folder):
            self.lbl_scan.setText("Select an existing folder to scan.")
            self.btn_run.setEnabled(False)
            self.btn_accept.setEnabled(False)
            return
        if self._mode() == "detect":
            songs = song_folder.find_songs(folder)
            done = len(songs.files) - len(songs.missing)
            skip = f" • {songs.skipped} non-song .txt skipped" if songs.skipped else ""
            self.lbl_scan.setText(
                f"{len(songs.files)} song(s) found • {len(songs.missing)} pending • {done} already processed{skip}"
            )
            self.btn_run.setEnabled(len(songs.missing) > 0 and not self._is_running())
        else:
            files, skipped = find_note_files(folder)
            skip = f" • {skipped} non-song .txt skipped" if skipped else ""
            self.lbl_scan.setText(f"{len(files)} note file(s) found{skip}")
            self.btn_run.setEnabled(len(files) > 0 and not self._is_running())
        self.btn_accept.setEnabled(not self._is_running())

    @property
    def _worker(self) -> Optional[PipelineWorker]:
        return self._worker_ctrl.worker

    def _is_running(self) -> bool:
        return self._worker_ctrl.is_running()

    def _set_busy(self, busy: bool) -> None:
        self.ed_folder.setEnabled(not busy)
        self.cb_mode.setEnabled(not busy)
        for chk in (self.chk_postproc, self.chk_style, self.chk_fixes):
            chk.setEnabled(not busy)
        self.chk_sep_vocals.setEnabled((not busy) and self._vocals_model_available)
        self.btn_run.setEnabled(not busy)
        self.btn_accept.setEnabled(not busy)
        self._prog_host.setVisible(busy)

    def _on_progress(self, text: str, pct: int) -> None:
        self.lbl_prog.setText(text)
        self.bar_prog.setValue(max(0, min(100, pct)))

    def _append_result_row(self, rel_path: str, abs_path: str, kind: str, details: str) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        song_item = QTableWidgetItem(rel_path)
        song_item.setData(Qt.ItemDataRole.UserRole, abs_path)
        status_labels = {"ok": "✓ OK", "warn": "⚠ Warning", "error": "✗ Error", "fixed": "✓ Fixed"}
        status_item = QTableWidgetItem(status_labels.get(kind, kind))
        colors = {
            "ok": QColor("#86efac"),
            "fixed": QColor("#7dd3fc"),
            "warn": QColor("#fde68a"),
            "error": QColor("#fca5a5"),
        }
        if kind in colors:
            status_item.setForeground(colors[kind])
        detail_item = QTableWidgetItem(details)
        self.table.setItem(row, 0, song_item)
        self.table.setItem(row, 1, status_item)
        self.table.setItem(row, 2, detail_item)
        self.table.resizeColumnToContents(0)
        self.table.resizeColumnToContents(1)
        self.table.scrollToBottom()

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item is None:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        if path and os.path.isfile(path):
            self.open_song_requested.emit(str(path))

    def _request_accept_new(self) -> None:
        folder = self.ed_folder.text().strip()
        if folder and os.path.isdir(folder):
            self.accept_new_requested.emit(folder)

    def _start_batch(self) -> None:
        if self._is_running():
            return
        folder = self.ed_folder.text().strip()
        if not folder or not os.path.isdir(folder):
            return

        mode = self._mode()
        postproc = self.chk_postproc.isChecked()
        sep_vocals = self.chk_sep_vocals.isEnabled() and self.chk_sep_vocals.isChecked()
        include_style = self.chk_style.isChecked()
        fixes = note_hygiene.FIXES if self.chk_fixes.isChecked() else ()
        existing_pipe = self._detection_pipeline

        self.table.setRowCount(0)
        self.lbl_summary.setText("")
        self._partial_results = []
        self._partial_total = 0

        if mode == "detect":
            def work(progress):
                songs = song_folder.find_songs(folder, progress)
                if not songs.missing:
                    return ("detect", [], 0, existing_pipe)
                pipe = existing_pipe or create_default_detection_pipeline()
                old_fixes = pipe.fixes
                results: List[song_folder.SongResult] = []
                self._partial_total = len(songs.missing)
                try:
                    pipe.fixes = fixes
                    for path in songs.missing:
                        progress.next_song(len(songs.missing))
                        res = song_folder.detect_song(pipe, path, postproc, sep_vocals, progress)
                        results.append(res)
                        self._partial_results.append(res)
                        rel = os.path.relpath(path, folder)
                        if res.error:
                            kind, detail = "error", res.error
                        elif res.warnings:
                            kind, detail = "warn", "; ".join(res.warnings)
                        else:
                            kind, detail = "ok", "Wrote <name>_new.txt"
                        try:
                            self._row_reported.emit(rel, path, kind, detail)
                        except RuntimeError:
                            pass
                finally:
                    pipe.fixes = old_fixes
                return ("detect", results, len(songs.missing), pipe)

            initial_txt = "Starting batch pitch detection…"
        else:
            def work(progress):
                files, _skipped = find_note_files(folder, progress)
                total = len(files)
                counts: Dict[str, int] = {"ok": 0, "errors": 0, "style": 0, "unreadable": 0, "written": 0}
                for idx, path in enumerate(files, start=1):
                    progress.check()
                    rel = os.path.relpath(path, folder)
                    try:
                        self._manual_progress.emit(f"Checking {idx}/{total}: {rel}", int(round(100 * idx / max(1, total))))
                    except RuntimeError:
                        pass
                    res = check_note_file(path, style=include_style, fixes=fixes)
                    report = res.report()
                    if res.error:
                        counts["unreadable"] += 1
                        kind = "error"
                    elif any(i.severity == note_hygiene.ERROR for i in res.issues):
                        counts["errors"] += 1
                        kind = "fixed" if res.written else "error"
                    elif any(i.severity == note_hygiene.STYLE for i in res.issues):
                        counts["style"] += 1
                        kind = "fixed" if res.written else "warn"
                    else:
                        counts["ok"] += 1
                        kind = "ok"
                    if res.written:
                        counts["written"] += 1
                    detail = "; ".join(report) if report else "No issues"
                    try:
                        self._row_reported.emit(rel, path, kind, detail)
                    except RuntimeError:
                        pass
                return ("check", counts, total, None)

            initial_txt = "Checking note files…"

        def _on_ok(payload) -> None:
            kind, data, total, pipe = payload
            if pipe is not None:
                self._detection_pipeline = pipe
            if kind == "detect":
                self.lbl_summary.setText(song_folder.summary(data, total) if total else "All songs already processed.")
            else:
                parts = [f"{total} note file(s) checked", f"{data['errors']} with errors", f"{data['unreadable']} unreadable"]
                if include_style:
                    parts.append(f"{data['style']} with style hints")
                if fixes:
                    parts.append(f"{data['written']} fixed copies written")
                self.lbl_summary.setText(", ".join(parts))

        def _on_fail(msg: str) -> None:
            self.lbl_summary.setText(f"Batch failed: {msg}")
            QMessageBox.warning(self, "Batch Processing Failed", msg)

        def _on_cancel() -> None:
            if self._partial_results and self._partial_total:
                self.lbl_summary.setText(
                    "Stopped: " + song_folder.summary(self._partial_results, self._partial_total)
                    + " (re-run to resume)"
                )
            else:
                self.lbl_summary.setText("Batch processing canceled.")

        started = self._worker_ctrl.start(
            work,
            initial_txt,
            on_ok=_on_ok,
            on_fail=_on_fail,
            on_cancel=_on_cancel,
            on_done=self.scan_folder,
            on_progress=self._on_progress if mode == "detect" else None,
        )
        if not started:
            QMessageBox.information(self, "Job Already Running", "Please stop or wait for the active background job first.")
            return
        self._on_progress(initial_txt, 0)

    def _cancel_batch(self) -> None:
        self._worker_ctrl.cancel("Stopping after current step…")

    def reject(self) -> None:  # noqa: N802
        self._worker_ctrl.handle_reject(super().reject)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._worker_ctrl.handle_close_event(event, super().closeEvent)


class AcceptNewDialog(QDialog):
    """Review and accept <name>_new.txt / notes_new.txt files (backing up originals to _old.txt.bak)."""

    def __init__(self, parent: Optional[QWidget] = None, *, initial_path: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Accept New Note Files")
        self.resize(760, 440)
        self._found: List[accept_new.NewFile] = []

        v = QVBoxLayout(self)
        v.setSpacing(10)

        info = QLabel(
            "Promote reviewed <name>_new.txt / notes_new.txt files to replace the original note files "
            "(removing '(new)' from #TITLE and keeping backups as <name>_old.txt.bak)."
        )
        info.setWordWrap(True)
        info.setProperty("role", "muted")
        v.addWidget(info)

        path_row = QHBoxLayout()
        self.ed_path = QLineEdit()
        self.ed_path.setPlaceholderText("Select a song folder or a single note file…")
        self.ed_path.editingFinished.connect(self.scan)
        btn_dir = QPushButton("Folder…")
        btn_dir.clicked.connect(self._browse_folder)
        btn_file = QPushButton("File…")
        btn_file.clicked.connect(self._browse_file)
        path_row.addWidget(self.ed_path, 1)
        path_row.addWidget(btn_dir)
        path_row.addWidget(btn_file)
        v.addLayout(path_row)

        self.chk_force = QCheckBox("Include files where the original was edited later (--force)")
        self.chk_force.toggled.connect(self.scan)
        v.addWidget(self.chk_force)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["New File", "Replaces", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)

        self.lbl_status = QLabel("")
        self.lbl_status.setProperty("role", "muted")
        v.addWidget(self.lbl_status)

        footer = QHBoxLayout()
        self.btn_rescan = QPushButton("Rescan")
        self.btn_rescan.clicked.connect(self.scan)
        self.btn_accept = QPushButton("Accept Selected")
        self.btn_accept.setProperty("role", "primary")
        self.btn_accept.clicked.connect(self._accept_selected)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_rescan)
        footer.addWidget(self.btn_accept)
        footer.addStretch(1)
        footer.addWidget(self.btn_close)
        v.addLayout(footer)

        if initial_path and os.path.exists(initial_path):
            self.ed_path.setText(initial_path)
            self.scan()
        else:
            self.btn_accept.setEnabled(False)

    def _browse_folder(self) -> None:
        start = self.ed_path.text().strip()
        if start and os.path.isfile(start):
            start = os.path.dirname(start)
        folder = QFileDialog.getExistingDirectory(self, "Select Songs Folder", start)
        if folder:
            self.ed_path.setText(folder)
            self.scan()

    def _browse_file(self) -> None:
        start = self.ed_path.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Note File", start, "UltraStar Files (*.txt);;All Files (*)"
        )
        if path:
            self.ed_path.setText(path)
            self.scan()

    def scan(self) -> None:
        target = self.ed_path.text().strip()
        self.table.setRowCount(0)
        self._found = []
        if not target or not os.path.exists(target):
            self.lbl_status.setText("Choose a song folder or note file to scan.")
            self.btn_accept.setEnabled(False)
            return

        base_dir = target if os.path.isdir(target) else (os.path.dirname(target) or ".")
        self._found = accept_new.find_new_files(target, force=self.chk_force.isChecked())

        ready_count = 0
        for idx, new in enumerate(self._found):
            row = self.table.rowCount()
            self.table.insertRow(row)
            rel_new = os.path.relpath(new.path, base_dir)
            rel_old = os.path.relpath(new.old, base_dir) if new.old else "–"

            new_item = QTableWidgetItem(rel_new)
            new_item.setData(Qt.ItemDataRole.UserRole, idx)
            if not new.problem:
                ready_count += 1
                new_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                new_item.setCheckState(Qt.CheckState.Checked)
                status_item = QTableWidgetItem("✓ Ready")
                status_item.setForeground(QColor("#86efac"))
            else:
                new_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                status_item = QTableWidgetItem(f"⚠ {new.problem}")
                status_item.setForeground(QColor("#fde68a"))

            self.table.setItem(row, 0, new_item)
            self.table.setItem(row, 1, QTableWidgetItem(rel_old))
            self.table.setItem(row, 2, status_item)

        self.table.resizeColumnToContents(0)
        self.table.resizeColumnToContents(1)
        left = len(self._found) - ready_count
        if not self._found:
            self.lbl_status.setText("No new note files (<name>_new.txt or notes_new.txt) found.")
        else:
            self.lbl_status.setText(f"{ready_count} ready to accept • {left} left alone")
        self.btn_accept.setEnabled(ready_count > 0)

    def selected_new_files(self) -> List[accept_new.NewFile]:
        chosen: List[accept_new.NewFile] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                idx = item.data(Qt.ItemDataRole.UserRole)
                if idx is not None and 0 <= idx < len(self._found):
                    chosen.append(self._found[idx])
        return chosen

    def _accept_selected(self) -> None:
        chosen = self.selected_new_files()
        if not chosen:
            return
        reply = QMessageBox.question(
            self,
            "Accept New Note Files",
            f"Replace {len(chosen)} original note file(s) with the new version?\n\n"
            "The previous files will be kept as <name>_old.txt.bak.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        accepted = 0
        errors: List[Tuple[str, str]] = []
        for new in chosen:
            try:
                accept_new.accept(new)
                accepted += 1
            except ProjectParserError as err:
                errors.append((os.path.basename(new.path), str(err)))

        self.scan()
        if errors:
            msg = "\n".join(f"{name}: {err}" for name, err in errors)
            QMessageBox.warning(
                self,
                "Accept Completed with Errors",
                f"Accepted {accepted} of {len(chosen)} file(s).\n\nErrors:\n{msg}",
            )
        else:
            self.lbl_status.setText(f"✓ Accepted {accepted} new note file(s) (originals backed up to .bak).")
