#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          analysis_cache.py
@brief         keeps what the networks computed for the last songs (automatic timing)
@author        paradigm

The networks of the automatic timing only need the audio file, not the lyrics. Their results are kept, so a second run
with corrected lyrics takes seconds instead of minutes. One file per song (the separated vocals and the outputs of the
networks, about 30 MB for four minutes) in cache_dir, the KEEP_SONGS songs used last stay there.
"""

import contextlib
import hashlib
import logging
import os
import sys
import tempfile
import time
from typing import Dict, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

KEEP_SONGS = 5
SUFFIX = ".npz"
STALE_S = 24 * 3600             # leftovers of an interrupted run are deleted after a day


def cache_dir() -> str:
    """ %LOCALAPPDATA%/ultrastar_pitch/cache or ~/.cache/ultrastar_pitch """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "ultrastar_pitch", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "ultrastar_pitch")


def newest_source(folder: str = os.path.dirname(os.path.abspath(__file__))) -> int:
    """ time of the last change of a module of the package (0 in the binaries, which do not contain the sources) """
    try:
        return max((entry.stat().st_mtime_ns for entry in os.scandir(folder) if entry.name.endswith(".py")), default=0)
    except OSError:
        return 0


def song_key(audio_path: str, model_paths: Sequence[str], *more: str) -> str:
    """ name of the song in the cache; it changes with the content of the audio file, with the models, with the code of
        the package (somebody who works on it must not get old results) and with more (the version of the program) """
    digest = hashlib.sha256()
    with open(audio_path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    for path in model_paths:
        stat = os.stat(path)
        digest.update(repr((os.path.basename(path), stat.st_size, stat.st_mtime_ns)).encode())
    digest.update(repr((newest_source(),) + more).encode())
    return digest.hexdigest()[:32]


def load(key: str) -> Optional[Dict[str, np.ndarray]]:
    """ the arrays of a song, None if it is not in the cache (or its file is damaged) """
    path = os.path.join(cache_dir(), key + SUFFIX)
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}
    except Exception as err:                            # numpy, zipfile and zlib have many different ones for damages
        logger.warning("the kept analysis %s cannot be read, computing it again (%s)", path, err)
        return None
    with contextlib.suppress(OSError):
        os.utime(path)                                  # used just now
    return arrays


def save(key: str, arrays: Dict[str, np.ndarray]) -> None:
    """ keep the arrays of a song and delete the ones used longest ago; a full disk is only reported """
    folder, tmp = cache_dir(), None
    try:
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        with os.fdopen(fd, "wb") as file:
            np.savez_compressed(file, **arrays)
        os.replace(tmp, os.path.join(folder, key + SUFFIX))
        tmp = None
        _clean(folder)
    except OSError as err:
        logger.warning("the analysis of the song cannot be kept for another run: %s", err)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)


def _clean(folder: str) -> None:
    """ only the songs used last stay """
    songs = []
    for entry in list(os.scandir(folder)):
        used = entry.stat().st_mtime
        if entry.name.endswith(SUFFIX):
            songs.append((used, entry.path))
        elif entry.name.endswith(".tmp") and time.time() - used > STALE_S:
            os.remove(entry.path)
    for _, path in sorted(songs, reverse=True)[KEEP_SONGS:]:
        os.remove(path)
