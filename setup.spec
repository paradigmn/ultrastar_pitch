#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          setup.spec
@brief         specification file for pyinstaller
@author        paradigm

Windows: one file, dist/ultrastar_pitch.exe. Linux: a folder, dist/ultrastar_pitch/, that
.github/scripts/build_appimage.sh packs into an AppImage (the folder starts without unpacking anything).
"""

import os
import sys

from PyInstaller.utils.hooks import collect_data_files

MODULE = "ultrastar_pitch_runner.py"
NAME = "ultrastar_pitch"
WINDOWS = sys.platform == "win32"
FFMPEG_BIN = "ffmpeg.exe" if WINDOWS else "ffmpeg"
FFMPEG_DIR = os.path.join("ffmpeg", "bin")
MODEL_ONNX = "pitchnet_2026_12_29.onnx"
CONTEXT_ONNX = "context_v2_ensemble_2026_12_29.onnx"
# automatic timing: cuenet, the onset reranker and the syllable dictionary (the large models are downloads)
TIMING_FILES = (
    "cuenet_combo_2026_11_28.onnx",
    "cuenet_kinds_2026_11_28.onnx",
    "onset_reranker_v2_2026_12_29.onnx",
    "syllable_dict.json",
)
# the hyphenation dictionaries lyrics.py uses, with their license texts; pyphen has more than 40 others, some of them
# under the GPL
HYPH_DIR = "pyphen/dictionaries/"
HYPH_FILES = ("hyph_en_US.dic", "README_hyph_en_US.txt", "hyph_de_DE.dic", "README_hyph_de.txt")
# the window icon (editor/window.py): icon.ico on Windows, icon.png on the other systems
ICON_BIN = "icon.ico" if WINDOWS else "icon.png"
BIN_DIR = os.path.join("ultrastar_pitch", "binaries")
# Linux: runs before the program and lets graphics drivers find a C++ library that is new enough
HOOKS = [] if WINDOWS else [os.path.join(".github", "scripts", "system_libraries.py")]

# Editor window and miniaudio are imported lazily so CLI-only installs stay lean; list them explicitly for PyInstaller
HIDDEN_IMPORTS = [
    "ultrastar_pitch.editor.window",
    "miniaudio",
    "_miniaudio",
    "_cffi_backend",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
]

# Drop legacy Tkinter and heavy unused Qt modules (keep QtDBus/QtOpenGL/QtSvg which Linux XCB/Wayland plugins use)
EXCLUDES = [
    "tkinter",
    "_tkinter",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtXml",
    "PySide6.QtNetwork",
    "PySide6.QtPrintSupport",
    "PySide6.QtConcurrent",
]

a = Analysis(
    [MODULE],
    pathex=[os.getcwd()],
    binaries=[],
    datas=collect_data_files("pyphen"),     # the hyphenation dictionaries of pyphen, reduced to HYPH_FILES below
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    runtime_hooks=HOOKS,
    excludes=EXCLUDES,
    noarchive=False,
)

# after the analysis, because the pyphen hook of PyInstaller collects the dictionaries of all languages again
a.datas = [entry for entry in a.datas
           if not entry[0].replace("\\", "/").startswith(HYPH_DIR) or os.path.basename(entry[0]) in HYPH_FILES]

pyz = PYZ(a.pure, a.zipped_data)

files = (
    [(FFMPEG_BIN, os.path.join(FFMPEG_DIR, FFMPEG_BIN), "BINARY")]
    + [(MODEL_ONNX, os.path.join(BIN_DIR, MODEL_ONNX), "BINARY")]
    + [(CONTEXT_ONNX, os.path.join(BIN_DIR, CONTEXT_ONNX), "BINARY")]
    + [(name, os.path.join(BIN_DIR, name), "BINARY") for name in TIMING_FILES]
    + [(ICON_BIN, os.path.join(BIN_DIR, ICON_BIN), "BINARY")]
)

if WINDOWS:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries + files,
        a.zipfiles,
        a.datas,
        [],
        name=NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,  # UPX corrupts Qt 6 / PySide6 DLLs on Windows and triggers false antivirus warnings
        runtime_tmpdir=None,
        console=False,
        icon=os.path.join(BIN_DIR, ICON_BIN),
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
    )
    coll = COLLECT(
        exe,
        a.binaries + files,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        name=NAME,
    )
