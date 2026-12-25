"""note files: reading, writing back, encodings, formats, errors (project_parser.py)"""

import contextlib
import os
import stat

import numpy as np
import pytest
from conftest import posix_only, read

from ultrastar_pitch import project_parser
from ultrastar_pitch.project_parser import (
    AudioFileNotFoundError, EmptySongError, InvalidHeaderError, MissingHeaderError, NoteFileError, NoteSyntaxError,
    PitchUpdateError, ProjectParser, UnsafeFileReferenceError, UnsupportedFeatureError, UnsupportedVersionError)

HEAD = "#TITLE:Test Song\n#ARTIST:Test Artist\n#MP3:song.mp3\n#BPM:300\n#GAP:1000\n"
BODY = ": 0 4 0 Hel\n: 4 4 14 lo \n* 8 4 -3 world\n- 14\nF 16 4 5 spo\nR 20 4 6 ken\nG 24 4 7 word\n: 30 2 11 end\nE\n"


def load(tmp_path, text, name="notes.txt"):
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    parser = ProjectParser()
    parser.load_note_file(str(path))
    return parser


def test_notes_and_times(tmp_path):
    parser = load(tmp_path, HEAD + BODY)
    assert [n["pitch_file"] for n in parser.singable] == [0, 14, -3, 11]
    assert parser.dump_pitches() == [0, 2, 9, 11]
    assert [n["text"] for n in parser.singable] == ["Hel", "lo ", "world", "end"]
    assert [(n["kind"], n["pitch_file"]) for n in parser.unpitched] == [("F", 5), ("R", 6), ("G", 7)]
    assert parser.ms_per_beat == 50.0
    assert parser.note_segments()[1] == pytest.approx((1.2, 1.4))
    assert parser.note_bounds(16000)[1] == (19200, 22400)
    assert parser.note_bounds(16000, offset_s=-1.1)[0] == (0, 1600)       # never a negative index
    assert parser.note_context()["phrases"] == [0, 0, 0, 1]


def test_version_2_has_the_real_tempo(tmp_path):
    parser = load(tmp_path, HEAD.replace("#MP3", "#AUDIO") .replace("#BPM:300", "#VERSION:2.0.0\n#BPM:1200") + BODY)
    assert parser.version == (2, 0, 0) and parser.ms_per_beat == 50.0


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_only_the_pitch_column_changes(tmp_path, newline):
    text = HEAD + "#COMMENT:  keep  me \n" + ":  0  4   0  Hel\n:\t4 4 +14 lo \n* 8 4 -3  world\n- 14 15\n: 30 2 11 end\nE\nrest\n"
    parser = load(tmp_path, text.replace("\n", newline))
    parser.update_pitches([1, 2, 9, 11])
    out = tmp_path / "out.txt"
    parser.save_note_file(str(out))
    assert read(out) == text.replace(":  0  4   0  Hel", ":  0  4   1  Hel")


@pytest.mark.parametrize("line, marked", [
    ("#TITLE:Test Song", "#TITLE:Test Song (new)"),
    (" # title : Tr\u00e4ume: 2 (Live) \t", " # title : Tr\u00e4ume: 2 (Live) (new) \t"),
    ("#TITLE:a\n#TITLE:b", "#TITLE:a (new)\n#TITLE:b (new)"),             # the game takes the last one
    ("#TITLE:", "#TITLE:"),
    ("#COMMENT:#TITLE:a", "#COMMENT:#TITLE:a"),
])
def test_mark_behind_the_title(tmp_path, line, marked):
    head = HEAD.replace("#TITLE:Test Song", "{0}")
    text = head + BODY + "#TITLE:behind the end\n"
    parser = load(tmp_path, text.format(line))
    assert "".join(parser.render_lines(lambda title: title + " (new)")) == text.format(marked)
    assert "".join(parser.render_lines()) == text.format(line)
    back = load(tmp_path, text.format(marked)).render_lines(lambda title: title[:-len(" (new)")])
    assert "".join(back) == text.format(line)


def test_new_pitches_keep_the_octave(tmp_path):
    parser = load(tmp_path, HEAD + BODY)
    parser.update_pitches([11, 1, 9, 0])
    assert [n["pitch_out"] for n in parser.singable] == [-1, 13, -3, 12]
    parser.update_pitches([11, 1, 9, 0], keep_octave=False)
    assert [n["pitch_out"] for n in parser.singable] == [11, 1, 9, 0]
    parser.update_pitches([4, 5, 6], unpitched=True)
    assert [n["pitch_out"] for n in parser.unpitched] == [4, 5, 6]
    with pytest.raises(PitchUpdateError):
        parser.update_pitches([1, 2])


@pytest.mark.parametrize("raw, encoding", [
    ("\ufeff".encode("utf-8") + (HEAD + ": 0 4 0 Träume\nE\n").encode("utf-8"), "utf-8"),
    ((HEAD + ": 0 4 0 Träume\nE\n").encode("cp1252"), "cp1252"),
    (("#ENCODING:cp1250\n" + HEAD + ": 0 4 0 źdźbło\nE\n").encode("cp1250"), "cp1250"),
])
def test_encodings(tmp_path, raw, encoding):
    parser = load(tmp_path, raw)
    assert parser.encoding == encoding
    assert parser.singable[0]["text"] in ("Träume", "źdźbło")
    out = tmp_path / "out.txt"
    parser.save_note_file(str(out))
    written = read(out)                                                   # always written as UTF-8
    assert parser.singable[0]["text"] in written
    assert encoding == "utf-8" or "#ENCODING:cp1250" not in written


@pytest.mark.parametrize("text, error", [
    (HEAD.replace("#BPM:300\n", "") + BODY, MissingHeaderError),
    (HEAD.replace("300", "fast") + BODY, InvalidHeaderError),
    (HEAD.replace("300", "0") + BODY, InvalidHeaderError),
    ("#VERSION:3.0.0\n" + HEAD + BODY, UnsupportedVersionError),
    ("#VERSION:one\n" + HEAD + BODY, InvalidHeaderError),
    ("#RELATIVE:YES\n" + HEAD + BODY, UnsupportedFeatureError),
    (HEAD + ": 0 4 0 a\nB 4 200\nE\n", UnsupportedFeatureError),
    (HEAD + "- 4\nE\n", EmptySongError),
    ((HEAD + BODY).encode("utf-16"), NoteFileError),
])
def test_unusable_files(tmp_path, text, error):
    with pytest.raises(error):
        load(tmp_path, text)


def test_a_broken_note_is_reported_with_its_line(tmp_path):
    with pytest.raises(NoteSyntaxError, match="line 7"):
        load(tmp_path, HEAD + ": 0 4 0 a\n: 4 x 0 b\nE\n")


def test_decimal_comma_and_duet(tmp_path):
    parser = load(tmp_path, HEAD.replace("300", "299,5") + "P1\n: 0 4 0 a\nP2\n: 0 4 0 b\nE\n")
    assert parser.meta["#BPM"] == 299.5 and parser.is_duet and parser.voices == [1, 2]


def test_a_failed_file_leaves_nothing_of_the_one_before(tmp_path):
    parser = load(tmp_path, HEAD + BODY)
    with pytest.raises(NoteFileError):
        parser.load_note_file(str(tmp_path / "missing.txt"))
    with pytest.raises(EmptySongError):
        parser.render_lines()


@posix_only
def test_file_modes(tmp_path, monkeypatch):
    """a new file gets the usual mode, a replaced file keeps its own (up to 2.1.0 both were 0600)"""
    monkeypatch.setattr(project_parser, "_UMASK", 0o027)
    parser = load(tmp_path, HEAD + BODY)
    new, old = tmp_path / "new.txt", tmp_path / "old.txt"
    old.write_text("x", encoding="utf-8")
    old.chmod(0o604)
    parser.save_note_file(str(new))
    parser.save_note_file(str(old))
    assert stat.S_IMODE(new.stat().st_mode) == 0o640
    assert stat.S_IMODE(old.stat().st_mode) == 0o604


@posix_only
def test_a_drive_without_file_modes(tmp_path, monkeypatch):
    """e.g. a windows partition that is mounted for all users: files can be written there, but their mode stays"""
    def refused(_path, _mode):
        raise PermissionError(1, "Operation not permitted")
    parser = load(tmp_path, HEAD + BODY)
    monkeypatch.setattr(os, "chmod", refused)
    parser.save_note_file(str(tmp_path / "new.txt"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.txt", "notes.txt"]
    assert (tmp_path / "new.txt").read_bytes() == (tmp_path / "notes.txt").read_bytes()


def test_a_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    parser = load(tmp_path, HEAD + BODY)
    target = tmp_path / "old.txt"
    target.write_text("old", encoding="utf-8")

    def broken(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(NoteFileError):
        parser.save_note_file(str(target))
    assert target.read_text(encoding="utf-8") == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "old.txt"]


def test_audio_references(tmp_path):
    parser = load(tmp_path, HEAD + BODY)
    with pytest.raises(AudioFileNotFoundError):
        parser.find_audio_file()
    (tmp_path / "Song.MP3").write_bytes(b"x")                              # written on windows: another case
    key, found = parser.find_audio_file()
    assert key == "#MP3" and os.path.samefile(found, tmp_path / "Song.MP3")
    for reference in ("/etc/passwd", "C:\\song.mp3"):
        with pytest.raises(UnsafeFileReferenceError):
            load(tmp_path, HEAD.replace("song.mp3", reference) + BODY).find_audio_file()


def test_ffmpeg_opens_no_console_window(tmp_path, monkeypatch):
    """the windows binary has no console: without the flag, ffmpeg opens a window for a moment in every call"""
    flags = []
    monkeypatch.setattr(project_parser.subprocess, "run", lambda *_args, **options: flags.append(options["creationflags"]))
    load(tmp_path, HEAD + BODY)._run_ffmpeg([], "song.mp3")
    assert flags == [0x08000000 if os.name == "nt" else 0]


def test_saved_vocals_belong_to_their_audio_file(tmp_path):
    (tmp_path / "song.mp3").write_bytes(b"12345")
    parser = load(tmp_path, HEAD + BODY)
    assert not parser.has_vocal_audio()
    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"x")
    assert parser.find_vocals_file() == str(vocals)                       # made by hand: trusted
    (tmp_path / "vocals.wav.json").write_text('{"audio": "song.mp3", "size": 5}', encoding="utf-8")
    assert parser.find_vocals_file() == str(vocals)
    (tmp_path / "vocals.wav.json").write_text('{"audio": "song.mp3", "size": 4}', encoding="utf-8")
    assert parser.find_vocals_file() is None                              # the audio file has changed
    (tmp_path / "vocals.wav.json").write_text('{"audio": "other.mp3", "size": 5}', encoding="utf-8")
    assert parser.find_vocals_file() is None


@pytest.mark.parametrize("error", [KeyboardInterrupt, project_parser.AudioConversionError])
def test_an_interrupted_save_of_the_vocals_leaves_nothing(tmp_path, monkeypatch, caplog, error):
    (tmp_path / "song.mp3").write_bytes(b"12345")
    parser = load(tmp_path, HEAD + BODY)

    def ffmpeg(args, _source):
        with open(args[-1], "wb") as file:
            file.write(b"half")
        raise error("stopped")
    monkeypatch.setattr(parser, "_run_ffmpeg", ffmpeg)
    with pytest.raises(KeyboardInterrupt) if error is KeyboardInterrupt else contextlib.nullcontext():
        parser._save_vocals("vocals.f32", str(tmp_path / "song.mp3"), None)
    assert not parser.has_vocal_audio()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "song.mp3"]
    assert ("can't save the vocals" in caplog.text) == (error is not KeyboardInterrupt)


@pytest.mark.parametrize("failure", ["ffmpeg", "vocals.wav", "vocals.wav.json", None])
def test_old_vocals_are_never_taken_for_those_of_a_new_audio_file(tmp_path, monkeypatch, failure):
    """the audio file was replaced, and saving its vocals fails, e.g. because vocals.wav is open in a player (windows)"""
    (tmp_path / "song.mp3").write_bytes(b"another version")
    (tmp_path / "vocals.wav").write_bytes(b"old")
    (tmp_path / "vocals.wav.json").write_text('{"audio": "song.mp3", "size": 5}', encoding="utf-8")
    parser, replace = load(tmp_path, HEAD + BODY), os.replace

    def ffmpeg(args, _source):
        if failure == "ffmpeg":
            raise project_parser.AudioConversionError("stopped")
        with open(args[-1], "wb") as file:
            file.write(b"new")

    def move(source, target):
        if os.path.basename(target) == failure:
            raise PermissionError(13, "used by another process", target)
        replace(source, target)
    monkeypatch.setattr(parser, "_run_ffmpeg", ffmpeg)
    monkeypatch.setattr(project_parser.os, "replace", move)
    parser._save_vocals("vocals.f32", str(tmp_path / "song.mp3"), None)
    assert parser.has_vocal_audio() == (failure is None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "song.mp3", "vocals.wav", "vocals.wav.json"]
    assert (tmp_path / "vocals.wav").read_bytes() == (b"old" if failure in ("ffmpeg", "vocals.wav") else b"new")


def test_nearest_octave():
    for reference in range(-20, 20):
        for pitch in range(12):
            new = ProjectParser.nearest_octave(pitch, reference)
            assert new % 12 == pitch and -6 <= new - reference <= 5
    assert np.array_equal([ProjectParser.nearest_octave(p, 14) for p in (2, 1, 8)], [14, 13, 8])
