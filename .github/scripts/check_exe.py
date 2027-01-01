#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          check_exe.py
@brief         check the contents of the PyInstaller build before it is published (nothing is executed)
@author        paradigm

    python .github/scripts/check_exe.py dist/ultrastar_pitch.exe --ffmpeg ffmpeg/bin/ffmpeg.exe --onnxruntime 1.31.1
    python .github/scripts/check_exe.py dist/ultrastar_pitch --ffmpeg ffmpeg/bin/ffmpeg --onnxruntime 1.31.1

The build is the one-file program of Windows or the folder of the Linux build (the content of the AppImage). Run the
check with the interpreter that built it, on the same system. Checks:
- the Python runtime of that interpreter (pythonXY.dll, libpythonX.Y.so.1.0),
- ffmpeg and the model and data files that setup.spec adds, byte-identical to the files they were built from (in a
  folder ffmpeg must also be executable),
- the CPU package of onnxruntime in the expected version (no provider for graphics cards; the user can download the plugin
  for them, ultrastar_pitch/webgpu.py),
- the pyphen hyphenation dictionaries of English and German with their license texts, and no others (some are under the
  GPL),
- PySide6-Essentials (Qt 6 core/gui/widgets extensions and platform plugins) and miniaudio (_miniaudio / _cffi_backend)
  for the Qt Song Editor, plus `ultrastar_pitch.editor.window` in the PYZ archive, with no legacy Tcl/Tk files.

Exit code 1 on any failure. Needs PyInstaller (for its archive reader).
"""

import argparse
import hashlib
import os
import re
import sys

from PyInstaller.archive.readers import CArchiveReader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


WINDOWS = sys.platform == "win32"
# names of the build interpreter's runtime library, of ffmpeg and of the onnxruntime library in the build
PYTHON_LIB = ("python{0}{1}.dll" if WINDOWS else "libpython{0}.{1}.so.1.0").format(*sys.version_info[:2])
FFMPEG = "ffmpeg.exe" if WINDOWS else "ffmpeg"
ORT_LIB = r"^onnxruntime/capi/onnxruntime\.dll$" if WINDOWS else r"^onnxruntime/capi/onnxruntime_pybind11_state\.[^/]+\.so$"
HYPH_DIR = "pyphen/dictionaries/"
HYPH_FILES = {"hyph_en_US.dic", "README_hyph_en_US.txt", "hyph_de_DE.dic", "README_hyph_de.txt"}


def spec_files():
    """ the files setup.spec adds next to the program: name in the build -> source file (the window icon is icon.ico on
        Windows and icon.png on the other systems) """
    with open(os.path.join(ROOT, "setup.spec"), encoding="utf-8") as handle:
        names = re.findall(r'"([\w.]+\.(?:onnx|npz|json|ico|png))"', handle.read())
    other_icon = "icon.png" if WINDOWS else "icon.ico"
    return {name: os.path.join(ROOT, "ultrastar_pitch", "binaries", name) for name in names if name != other_icon}


class OneFile:
    """ the one-file program: everything is in the archive appended to the program """

    def __init__(self, path):
        self.archive = CArchiveReader(path)
        self.entries = {name.replace("\\", "/"): name for name in self.archive.toc}
        self.size = os.path.getsize(path)

    def read(self, name):
        return self.archive.extract(self.entries[name])

    def executable(self, name):     # pylint: disable=unused-argument
        return True                 # the archive keeps no file modes; the program unpacks binaries executable


class Folder:
    """ the onedir build: the program file holds the Python modules (PYZ), the folder _internal everything else """

    def __init__(self, path):
        self.archive = CArchiveReader(os.path.join(path, os.path.basename(os.path.normpath(path))))
        internal = os.path.join(path, "_internal")
        self.entries = {}
        self.size = 0
        for folder, _, files in os.walk(path):
            for name in files:
                full = os.path.join(folder, name)
                self.size += os.lstat(full).st_size     # a symlink counts as itself, not as its target
                if full.startswith(internal + os.sep):
                    self.entries[os.path.relpath(full, internal).replace(os.sep, "/")] = full

    def read(self, name):
        with open(self.entries[name], "rb") as handle:
            return handle.read()

    def executable(self, name):
        return os.access(self.entries[name], os.X_OK)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def qt_gui_and_audio(build, pyz_toc):
    """ (ok, description) checks for PySide6-Essentials Qt GUI, platform plugins, and miniaudio """
    entries = build.entries
    checks = []

    qt_ext = r"^PySide6/QtWidgets(\.[^/]+)?\.(pyd|so)$"
    qt_mods = [name for name in entries if re.search(qt_ext, name)]
    checks.append((bool(qt_mods), "PySide6 QtWidgets extension" + (": " + qt_mods[0] if qt_mods else "")))

    if WINDOWS:
        plat_pat = r"^PySide6/(Qt/)?plugins/platforms/qwindows\.dll$"
    else:
        plat_pat = r"^PySide6/(Qt/)?plugins/platforms/libq(xcb|offscreen)\.so$"
    plats = sorted(name for name in entries if re.search(plat_pat, name))
    checks.append((bool(plats), "Qt platform plugin(s)" + (": " + ", ".join(plats) if plats else "")))

    audio_ext = [name for name in entries if re.search(r"(^|/)_miniaudio(\.[^/]+)?\.(pyd|so)$", name)]
    cffi_ext = [name for name in entries if re.search(r"(^|/)_cffi_backend(\.[^/]+)?\.(pyd|so)$", name)]
    checks.append((bool(audio_ext), "miniaudio CFFI extension" + (": " + audio_ext[0] if audio_ext else "")))
    checks.append((bool(cffi_ext), "_cffi_backend extension" + (": " + cffi_ext[0] if cffi_ext else "")))
    checks.append(("ultrastar_pitch.editor.window" in pyz_toc, "ultrastar_pitch.editor.window in PYZ archive"))

    stale_tk = [name for name in entries if name.startswith(("_tcl_data/", "_tk_data/"))]
    checks.append((not stale_tk, "no legacy Tcl/Tk script folders"))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("build", help="the one-file program (.exe) or the folder of the onedir build")
    parser.add_argument("--ffmpeg", required=True, help="the ffmpeg that was built into the program")
    parser.add_argument("--onnxruntime", required=True, help="the expected version of onnxruntime")
    args = parser.parse_args()
    build = Folder(args.build) if os.path.isdir(args.build) else OneFile(args.build)
    entries = build.entries
    problems = []

    def check(ok, text):
        print("{0:4s} {1}".format("ok" if ok else "FAIL", text))
        if not ok:
            problems.append(text)

    check(PYTHON_LIB in entries, "Python runtime " + PYTHON_LIB)

    with open(args.ffmpeg, "rb") as handle:
        built = handle.read()
    check(FFMPEG in entries and sha256(build.read(FFMPEG)) == sha256(built),
          "{0} identical to {1} ({2}...)".format(FFMPEG, args.ffmpeg, sha256(built)[:16]))
    check(FFMPEG in entries and build.executable(FFMPEG), FFMPEG + " executable")
    for name, source in sorted(spec_files().items()):
        with open(source, "rb") as handle:
            expected = sha256(handle.read())
        check(name in entries and sha256(build.read(name)) == expected,
              "{0} identical to ultrastar_pitch/binaries/{0}".format(name))

    ort_files = [name for name in entries if name.startswith("onnxruntime/")]
    ort_lib = [name for name in ort_files if re.search(ORT_LIB, name)]
    check(bool(ort_lib), "onnxruntime library present" + (": " + ort_lib[0] if ort_lib else ""))
    gpu = [name for name in entries if re.search(r"providers_(cuda|tensorrt|webgpu)|dxcompiler|D3D12Core", name)]
    check(not gpu, "no GPU provider of onnxruntime" + (": " + ", ".join(gpu) if gpu else ""))
    pyz_name = [name for name in build.archive.toc if name.endswith(".pyz")]
    info = b""
    pyz_toc = set()
    if pyz_name:
        pyz = build.archive.open_embedded_archive(pyz_name[0])
        pyz_toc = set(pyz.toc)
        if "onnxruntime.capi.build_and_package_info" in pyz.toc:
            info = pyz.extract("onnxruntime.capi.build_and_package_info", raw=True)
    check(bool(info) and b"onnxruntime-gpu" not in info and b"cuda_version" not in info,
          "onnxruntime package is the CPU build")
    check(args.onnxruntime.encode() in info, "onnxruntime version " + args.onnxruntime)

    hyph = {name[len(HYPH_DIR):] for name in entries if name.startswith(HYPH_DIR)}
    check(hyph >= HYPH_FILES, "pyphen dictionaries of English and German with their license texts")
    check(hyph <= HYPH_FILES, "no other files of the pyphen dictionaries"
          + (": " + ", ".join(sorted(hyph - HYPH_FILES)) if hyph - HYPH_FILES else ""))
    for ok, desc in qt_gui_and_audio(build, pyz_toc):
        check(ok, desc)

    print("{0}: {1:.1f} MB, {2} entries".format(args.build, build.size / 1e6, len(entries)))
    if problems:
        print("FAILED: {0} check(s)".format(len(problems)))
        return 1
    print("binary check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
