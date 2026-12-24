#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          song_folder.py
@brief         the pitch detection for all songs of a folder
@author        paradigm

Every note file of the folder and its subfolders gets a new one next to it (<name>_new.txt, with "(new)" behind the
title), the old one stays as it is.
Songs that have a new file already, or one that was accepted (accept_new.py), are left out, so a run that was stopped goes
on where it ended. A song that fails (e.g. its audio file is missing) does not stop the others.
"""

import os
import tempfile
from typing import List, NamedTuple, Optional, Sequence

from . import note_hygiene
from .detection_pipeline import DetectionPipeline, backup_file_name, find_note_files, new_file_name
from .progress import Progress
from .project_parser import FFmpegNotFoundError, NoteFileError


class Songs(NamedTuple):
    files: List[str]            # note files
    missing: List[str]          # those without a new file, unless one was accepted
    skipped: int                # other .txt files


class SongResult(NamedTuple):
    path: str                   # the old note file
    error: str = ""             # why there is no new one
    warnings: Sequence[str] = ()


def find_songs(folder: str, progress: Optional[Progress] = None) -> Songs:
    """ the note files of a folder and its subfolders """
    files, skipped = find_note_files(folder, progress)
    return Songs(files, [path for path in files if not os.path.exists(new_file_name(path))
                         and not os.path.exists(backup_file_name(path))], skipped)


def song_warnings(pipeline: DetectionPipeline) -> List[str]:
    """ what the pitch detection found in its last song: a wrong timing, errors in the structure of the note file """
    warnings = list(pipeline.last_timing.warnings) if pipeline.last_timing else []
    errors = note_hygiene.summarize(pipeline.last_hygiene, note_hygiene.ERROR, pipeline.fixes)
    return warnings + ["note file: " + error for error in errors]


def _check_writable(folder: str) -> None:
    """ before the song is computed for nothing """
    try:
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as err:
        raise NoteFileError("can't write into the folder of the song: {0}".format(err.strerror or err)) from err


def detect_song(pipeline: DetectionPipeline, path: str, postproc: bool, separate_vocals: bool,
                progress: Progress) -> SongResult:
    """ the new note file of one song of a folder """
    try:
        _check_writable(os.path.dirname(os.path.abspath(path)))
        pipeline.transform(path, new_file_name(path), postproc, separate_vocals=separate_vocals, progress=progress,
                           mark_title=True)
    except FFmpegNotFoundError:                 # no song would work
        raise
    except Exception as err:                    # onnxruntime raises a variety of exception types
        progress.song_done(failed=True)
        return SongResult(path, str(err) or type(err).__name__)
    progress.song_done()
    return SongResult(path, "", song_warnings(pipeline))


def summary(results: Sequence[SongResult], songs: int) -> str:
    """ one line about a run with this number of songs, also if it was stopped """
    failed = sum(bool(result.error) for result in results)
    warned = sum(bool(result.warnings) for result in results)
    parts = ["{0} of {1} new note files written (<name>_new.txt next to the old ones)".format(
        len(results) - failed, songs)]
    if failed:
        parts.append("{0} failed".format(failed))
    if warned:
        parts.append("{0} with warnings".format(warned))
    return ", ".join(parts)


def problems(results: Sequence[SongResult], folder: str) -> List[str]:
    """ lines about the songs that failed and those with warnings, empty if there are none """
    lines = []  # type: List[str]
    for title, texts in (("Failed:", lambda result: [result.error] if result.error else []),
                         ("Please check:", lambda result: result.warnings)):
        listed = [result for result in results if texts(result)]
        if listed:
            lines += [""] * bool(lines) + [title]
        for result in listed:
            lines += [os.path.relpath(result.path, folder)] + ["  - " + text for text in texts(result)]
    return lines
