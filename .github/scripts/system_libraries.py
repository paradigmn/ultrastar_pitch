#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          system_libraries.py
@brief         runtime hook of PyInstaller for the Linux binary: the C++ library of the system, where it is newer
@author        paradigm

The AppImage is built on an old system, so PyInstaller puts an old libstdc++ next to the program. For the program that is
enough, but not for a graphics driver of the user's system: that of Mesa (AMD, Intel) needs the newer libstdc++ it was built
with, and a process has only one, the one that is loaded first. A newer libstdc++ does everything the older ones do. So this
file, which runs before anything else of the program (setup.spec), loads the libraries of the system if they are newer.
Without it the program finds no graphics card with such a driver (tests/test_system_libraries.py).
"""

import ctypes
import os
import re
import sys

FOLDERS = ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/lib/x86_64-linux-gnu", "/lib64", "/usr/lib", "/lib")
LIBRARIES = (("libgcc_s.so.1", b"GCC"), ("libstdc++.so.6", b"GLIBCXX"))


def interface_version(path: str, name: bytes) -> tuple:
    """ the newest version of its interface that a library offers: (3, 4, 30) for GLIBCXX_3.4.30 """
    with open(path, "rb") as file:
        found = re.findall(rb"\0" + name + rb"_(\d+(?:\.\d+)+)(?=\0)", file.read())
    return max((tuple(map(int, version.split(b"."))) for version in found), default=())


def prefer_system(library: str, name: bytes, folders=FOLDERS) -> str:
    """ load the library of the system if it is newer than the one in the program; its path, or "" """
    for path in (os.path.join(folder, library) for folder in folders):
        try:
            if interface_version(path, name) > interface_version(os.path.join(sys._MEIPASS, library), name):
                ctypes.CDLL(path)           # what is loaded later finds it by its name
                return path
        except OSError:                     # not there, or for another processor
            continue
    return ""


if hasattr(sys, "_MEIPASS"):
    for entry in LIBRARIES:
        prefer_system(*entry)
