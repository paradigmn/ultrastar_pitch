#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          setup.spec
@brief         specification file for pyinstaller
@author        paradigm
"""

import os

from PyInstaller.utils.hooks import collect_data_files

MODULE = "ultrastar_pitch_runner.py"
FFMPEG_BIN = "ffmpeg.exe"
FFMPEG_DIR = os.path.join("ffmpeg", "bin")
MODEL_ONNX = "pitchnet_2026_12_12.onnx"
CONTEXT_ONNX = "context_gru_ensemble_2026_12_12.onnx"
# automatic timing: cuenet, the onset reranker and the syllable dictionary (the large models are downloads)
TIMING_FILES = (
    "cuenet_combo_2026_11_28.onnx",
    "cuenet_kinds_2026_11_28.onnx",
    "onset_reranker_2026_12_13.npz",
    "syllable_dict.json",
)
ICON_BIN = "icon.ico"
BIN_DIR = os.path.join("ultrastar_pitch", "binaries")

a = Analysis(
    [MODULE],
    pathex=[os.getcwd()],
    binaries=[],
    datas=collect_data_files("pyphen"),     # the hyphenation dictionaries of pyphen
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries
    + [(FFMPEG_BIN, os.path.join(FFMPEG_DIR, FFMPEG_BIN), "BINARY")]
    + [(MODEL_ONNX, os.path.join(BIN_DIR, MODEL_ONNX), "BINARY")]
    + [(CONTEXT_ONNX, os.path.join(BIN_DIR, CONTEXT_ONNX), "BINARY")]
    + [(name, os.path.join(BIN_DIR, name), "BINARY") for name in TIMING_FILES]
    + [(ICON_BIN, os.path.join(BIN_DIR, ICON_BIN), "BINARY")],
    a.zipfiles,
    a.datas,
    [],
    name="ultrastar_pitch",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    runtime_tmpdir=None,
    console=False,
    icon=os.path.join(BIN_DIR, ICON_BIN),
)
