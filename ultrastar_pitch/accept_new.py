#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          accept_new.py
@brief         new note files take the place of the old ones
@author        paradigm

The pitch detection writes a new file next to the old one (<name>_new.txt, for a single song notes_new.txt) and puts
"(new)" behind its title. When it has been checked, accept() gives it the name and the title of the old file, which stays
next to it as <name>_old.txt.bak. The game reads only .txt files, so it lists the song only once again.
"""

import itertools
import os
from typing import Dict, List, NamedTuple, Optional

from .detection_pipeline import (
    NEW_FILE_NAME,
    NEW_TITLE_MARK,
    backup_file_name,
    collect_warnings,
    find_note_files,
    new_file_name,
)
from .progress import Progress
from .project_parser import NoteFileError, ProjectParser, ProjectParserError


class NewFile(NamedTuple):
    path: str
    old: str = ""               # the note file it belongs to, "" if that is not clear
    problem: str = ""           # why it is left alone
    late: bool = False          # the old file was changed later


def _belongs(new: Dict[str, object], old: Dict[str, object]) -> bool:
    """ headers of two files: the same artist and title, apart from the mark of a new file """
    title = old.get("#TITLE")
    return new.get("#ARTIST") == old.get("#ARTIST") and new.get("#TITLE") in (title, str(title) + NEW_TITLE_MARK)


def _check(path: str, songs: List[str], force: bool) -> NewFile:
    """ which of these note files does the new file belong to, and can it take its place? """
    only = songs[0] if len(songs) == 1 else ""
    try:
        header = ProjectParser.read_header(path)
    except ProjectParserError as err:
        return NewFile(path, only, str(err))
    olds = []
    for song in songs:
        try:
            if _belongs(header, ProjectParser.read_header(song)):
                olds.append(song)
        except ProjectParserError as err:       # no new file can come from it, so it is not in the way of the others
            if only:
                return NewFile(path, only, str(err))
    old = olds[0] if len(olds) == 1 else only
    late = len(olds) == 1 and os.path.getmtime(old) > os.path.getmtime(path)
    problem = ""
    if not olds:
        problem = "its artist or title is not that of the old file"
    elif len(olds) > 1:
        problem = "it may belong to {0}, choose the one it belongs to".format(" or ".join(map(os.path.basename, olds)))
    elif late and not force:
        problem = "the old file was changed later"
    return NewFile(path, old, problem, late)


def _new_files(songs: List[str], force: bool) -> List[NewFile]:
    """ the new files next to these note files of one folder """
    candidates = {}  # type: Dict[str, List[str]]       # new file -> the note files it may belong to
    single = os.path.join(os.path.dirname(songs[0]), NEW_FILE_NAME)     # of one song, not only of notes.txt
    if os.path.isfile(single) and not any(os.path.samefile(single, song) for song in songs):
        candidates[single] = list(songs)
    for song in songs:
        path = new_file_name(song)
        if os.path.isfile(path) and not (single in candidates and os.path.samefile(path, single)):
            candidates.setdefault(path, []).append(song)
    found = [_check(path, olds, force) for path, olds in sorted(candidates.items())]
    good = [new.old for new in found if not new.problem]
    return [new._replace(problem="there are two new files for this song, delete one of them")
            if not new.problem and good.count(new.old) > 1 else new for new in found]


def find_new_files(path: str, force: bool = False, progress: Optional[Progress] = None) -> List[NewFile]:
    """ the new files of all songs in a folder and its subfolders, or of one song (path: its old or its new file).
        force: also if the old file was changed later """
    whole = os.path.isdir(path)
    songs = {}  # type: Dict[str, List[str]]            # folder -> its note files
    found = []  # type: List[NewFile]
    for song in find_note_files(path if whole else os.path.dirname(path) or ".", progress, subfolders=whole)[0]:
        songs.setdefault(os.path.dirname(song), []).append(song)
    with collect_warnings(ProjectParser.__module__):    # said when the new files were written
        for files in songs.values():
            if progress is not None:
                progress.check()
            named = [song for song in files if not whole and os.path.samefile(path, song)]
            found += [new for new in _new_files(named or files, force)
                      if whole or named or os.path.samefile(path, new.path)]
    return found


def _without_mark(title: str) -> str:
    return title[:-len(NEW_TITLE_MARK)] if title.endswith(NEW_TITLE_MARK) else title


def accept(new: NewFile) -> str:
    """ the new file gets the name and the title of the old one; returns the name that the old one has now. If the new
        file cannot be read or written, everything stays as it was """
    parser = ProjectParser()
    with collect_warnings(ProjectParser.__module__):
        title = parser.read_header(new.old).get("#TITLE")
        parser.load_note_file(new.path)
    marked = parser.meta.get("#TITLE") != title
    names = (backup_file_name(new.old, number) for number in itertools.count(1))
    backup = next(name for name in names if not os.path.lexists(name))      # an earlier backup is not replaced
    parser.save_note_file(new.old, parser.render_lines(_without_mark if marked else None), backup)
    try:
        os.remove(new.path)
    except OSError as err:
        raise NoteFileError("it is accepted, but '{0}' can't be deleted: {1}".format(new.path, err)) from err
    return backup
