"""the pitch detection for a folder (song_folder.py): which files, what a song that fails does"""

import os

import pytest
import synth
from conftest import needs_ffmpeg, posix_only, read, write, write_wav
from test_pipelines import detection, song_folder

from ultrastar_pitch import project_parser
from ultrastar_pitch.progress import Progress
from ultrastar_pitch.project_parser import FFmpegNotFoundError
from ultrastar_pitch.song_folder import SongResult, detect_song, find_songs, problems, summary

HEAD = "#TITLE:a\n#ARTIST:b\n"


def files(folder, *names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        write(folder / name, HEAD)


def found(folder):
    songs = find_songs(str(folder))
    return [[os.path.relpath(p, str(folder)).replace(os.sep, "/") for p in x] for x in songs[:2]] + [songs.skipped]


def test_files_of_the_tool_are_no_songs(tmp_path):
    files(tmp_path, "A/Song.txt", "A/Song_new.txt", "A/Song_fixed.txt",         # done
          "B/Other - Song.txt", "B/notes_new.txt",                              # done as a single song, not as a folder
          "C/notes.txt", "C/notes_new.txt",                                     # done
          "D/Brand_new.txt", "E/notes_new.txt",                                 # songs of their own
          "F/Song.txt", "F/Song_old.txt.bak",                                   # done, the new file was accepted
          "G/Song.txt", "G/Song.txt.bak", "G/Song.bak", "G/Song_old.bak")       # backups of other programs
    write(tmp_path / "A" / "readme.txt", "no note file")
    write(tmp_path / "E" / "license.txt", "no note file")
    songs, missing, skipped = found(tmp_path)
    assert songs == ["A/Song.txt", "B/Other - Song.txt", "C/notes.txt", "D/Brand_new.txt", "E/notes_new.txt",
                     "F/Song.txt", "G/Song.txt"]
    assert missing == ["B/Other - Song.txt", "D/Brand_new.txt", "E/notes_new.txt", "G/Song.txt"] and skipped == 2


@pytest.fixture
def song(tmp_path):
    notes = synth.sing(synth.ENGLISH[:2])
    song_folder(tmp_path, notes)
    return str(tmp_path / "notes.txt"), notes


@needs_ffmpeg
def test_a_song(song, tmp_path):
    before = read(song[0])
    progress = Progress(gpu=False)
    progress.next_song(1)
    result = detect_song(detection(), song[0], True, False, progress)
    assert result == SongResult(song[0], "", []) and read(song[0]) == before and "#TITLE:Test Song\n" in before
    assert "#TITLE:Test Song (new)\n" in read(tmp_path / "notes_new.txt") and find_songs(str(tmp_path)).missing == []


@needs_ffmpeg
def test_warnings_belong_to_their_song(song, tmp_path, monkeypatch):
    pipe = detection()
    write(song[0], read(song[0]).replace("\nE\n", "\nE\nafter the end\n"))
    first = detect_song(pipe, song[0], True, False, Progress(gpu=False))
    os.remove(tmp_path / "song.wav")
    ended = []
    progress = Progress(gpu=False)
    monkeypatch.setattr(progress, "song_done", lambda failed=False: ended.append(failed))
    second = detect_song(pipe, song[0], True, False, progress)
    assert ended == [True]                          # it says nothing about the time of the others
    assert not first.error and "note file: " in first.warnings[0]
    assert "song.wav" in second.error and not second.warnings
    write_wav(tmp_path / "song.wav", synth.tones(song[1], song[1][-1].end + 1.0))
    write(song[0], read(song[0]).replace("after the end\n", ""))
    assert detect_song(pipe, song[0], True, False, Progress(gpu=False)) == SongResult(song[0], "", [])


def test_without_ffmpeg_the_run_ends(song, monkeypatch):
    pipe = detection()

    def missing(*_args, **_kwargs):
        raise FFmpegNotFoundError("can't execute ffmpeg")
    monkeypatch.setattr(project_parser.ProjectParser, "load_main_audio", missing)
    with pytest.raises(FFmpegNotFoundError):
        detect_song(pipe, song[0], True, False, Progress(gpu=False))


@posix_only
def test_a_folder_that_cannot_be_written(song, tmp_path, monkeypatch):
    """is known before the song is computed"""
    pipe = detection()
    monkeypatch.setattr(pipe, "transform", lambda *_a, **_k: pytest.fail("computed for nothing"))
    os.chmod(tmp_path, 0o500)
    try:
        if os.access(tmp_path, os.W_OK):
            pytest.skip("the administrator can write everywhere")
        result = detect_song(pipe, song[0], True, False, Progress(gpu=False))
    finally:
        os.chmod(tmp_path, 0o700)
    assert "can't write into the folder" in result.error and "tmp" not in result.error


def test_report():
    path = os.path.join("songs", "{0}", "{0}.txt").format
    results = [SongResult(path("A")), SongResult(path("B"), "no audio"),
               SongResult(path("C"), "", ["wrong #GAP", "note file: x"])]
    assert summary(results, 5) == ("2 of 5 new note files written (<name>_new.txt next to the old ones), 1 failed, "
                                   "1 with warnings")
    assert problems(results, "songs") == ["Failed:", os.path.join("B", "B.txt"), "  - no audio", "", "Please check:",
                                          os.path.join("C", "C.txt"), "  - wrong #GAP", "  - note file: x"]
    assert problems(results[:1], "songs") == []
