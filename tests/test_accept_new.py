"""new note files take the place of the old ones (accept_new.py): which files belong together, and nothing gets lost"""

import os
import stat

import pytest
from conftest import posix_only

from ultrastar_pitch import accept_new
from ultrastar_pitch.accept_new import accept, find_new_files
from ultrastar_pitch.detection_pipeline import find_note_files
from ultrastar_pitch.progress import Cancelled, Progress
from ultrastar_pitch.project_parser import NoteFileError, NoteSyntaxError, ProjectParser

WRITTEN = 1600000000                    # when the old files were written, the new ones a minute later


def song(title="a", artist="b", pitch=0, notes=": 0 4 {0} la\n"):
    return "#TITLE:{0}\n#ARTIST:{1}\n#MP3:a.mp3\n#BPM:300\n".format(title, artist) + notes.format(pitch) + "E\n"


OLD, NEW = song(), song("a (new)", pitch=7)


def put(folder, late=(), **files):
    """name=text ("__" is a dot in the name); late: files written last"""
    for name, text in files.items():
        path = folder / name.replace("__", ".")
        path.write_bytes(text.encode("utf-8"))
        time = WRITTEN + 60 * ("_new" in name) + 3600 * (name in late)
        os.utime(path, (time, time))


def content(folder):
    return {path.name: path.read_bytes().decode("utf-8") for path in folder.iterdir()}


def names(found, folder):
    """new file -> (its old file, the problem)"""
    return {os.path.relpath(new.path, str(folder)): (os.path.basename(new.old), new.problem) for new in found}


def test_the_new_file_takes_the_place_of_the_old_one(tmp_path):
    old = OLD.replace("\n", "\r\n")
    put(tmp_path, x__txt=old, x_new__txt=NEW)
    [new] = find_new_files(str(tmp_path))
    assert (new.old, new.problem) == (str(tmp_path / "x.txt"), "")
    assert accept(new) == str(tmp_path / "x_old.txt.bak")
    assert content(tmp_path) == {"x.txt": song(pitch=7), "x_old.txt.bak": old}
    assert (tmp_path / "x_old.txt.bak").stat().st_mtime == WRITTEN


def test_an_earlier_backup_stays(tmp_path):
    put(tmp_path, x__txt=OLD, x_old__txt__bak="the first one", x_old2__txt__bak="the second one", x_new__txt=NEW)
    assert accept(find_new_files(str(tmp_path))[0]).endswith("x_old3.txt.bak")
    assert content(tmp_path) == {"x.txt": song(pitch=7), "x_old.txt.bak": "the first one", "x_old2.txt.bak": "the second one",
                                 "x_old3.txt.bak": OLD}


@pytest.mark.parametrize("old, new", [
    ("a", "a (new)"),
    ("a", "a"),                         # written with -o or by version 2.1.0, or "(new)" is taken out already
    ("a (new)", "a (new) (new)"),
    ("a (new)", "a (new)"),
    ("", ""),
    ("a\n#TITLE:c", "a (new)\n#TITLE:c (new)"),
    ("a\n#TITLE:c", "a\n#TITLE:c (new)"),
])
def test_the_title_of_the_old_file_is_kept(tmp_path, old, new):
    put(tmp_path, x__txt=song(old), x_new__txt=song(new, pitch=7))
    [found] = find_new_files(str(tmp_path))
    accept(found)
    assert not found.problem and content(tmp_path)["x.txt"] == song(old, pitch=7)


@pytest.mark.parametrize("new", [song("c (new)"), song("a (new)", "c"), song("a (new) c"), song("", "b"), "no note file"])
def test_another_song_is_left_alone(tmp_path, new):
    put(tmp_path, x__txt=OLD, x_new__txt=new)
    for late in ([], ["x__txt"]):
        put(tmp_path, late, x__txt=OLD)
        [found] = find_new_files(str(tmp_path))
        assert os.path.basename(found.old) == "x.txt" and "artist or title" in found.problem and not found.late


def test_an_old_file_that_was_changed_later(tmp_path):
    put(tmp_path, ["x__txt"], x__txt=OLD, x_new__txt=NEW)
    [new] = find_new_files(str(tmp_path))
    assert new.problem == "the old file was changed later" and new.late
    assert find_new_files(str(tmp_path), force=True) == [new._replace(problem="")]


@pytest.mark.parametrize("songs, old, problem", [
    (dict(x__txt=OLD), "x.txt", ""),                                        # a single song of any name
    (dict(Notes__txt=OLD), "Notes.txt", ""),                                # windows: this is its <name>_new.txt
    (dict(x__txt=OLD, y__txt=song("c"), z__txt=song("a", "c")), "x.txt", ""),
    (dict(x__txt=OLD, notes__txt=song("c")), "x.txt", ""),
    (dict(x__txt=song("c"), notes__txt=OLD), "notes.txt", ""),
    (dict(x__txt=OLD, y__txt=OLD, z__txt=song("c")), "", "x.txt or y.txt"),
    (dict(x__txt=OLD, notes__txt=OLD), "", "notes.txt or x.txt"),
    (dict(x__txt=song("c"), y__txt=song("d")), "", "artist or title"),
    (dict(x__txt=song("c")), "x.txt", "artist or title"),
])
def test_new_file_of_a_single_song(tmp_path, songs, old, problem):
    put(tmp_path, notes_new__txt=NEW, **songs)
    [found] = names(find_new_files(str(tmp_path)), tmp_path).values()
    assert found[0] == old and problem in found[1] and bool(problem) == bool(found[1])
    assert names(find_new_files(str(tmp_path / "notes_new.txt")), tmp_path) == {"notes_new.txt": found}
    for name, text in songs.items():                                        # the name of the old file decides
        name = name.replace("__", ".")
        [(chosen, why)] = names(find_new_files(str(tmp_path / name)), tmp_path).values()
        assert chosen == name and bool(why) == (text != OLD)


def test_the_search_can_be_cancelled(tmp_path):
    put(tmp_path, x__txt=OLD, x_new__txt=NEW)
    cancelled = Progress()
    assert len(find_new_files(str(tmp_path), progress=cancelled)) == 1
    cancelled.cancel()
    with pytest.raises(Cancelled):
        find_new_files(str(tmp_path), progress=cancelled)


def test_a_new_file_alone_is_a_song(tmp_path):
    put(tmp_path, notes_new__txt=NEW)
    assert find_new_files(str(tmp_path)) == [] == find_new_files(str(tmp_path / "notes_new.txt"))


def test_two_new_files_for_one_song(tmp_path):
    put(tmp_path, x__txt=OLD, x_new__txt=NEW, notes_new__txt=NEW)
    found = find_new_files(str(tmp_path))
    assert len(found) == 2 and all("two new files" in new.problem for new in found)
    put(tmp_path, x_new__txt=song("c (new)"))                               # not a version of this song
    assert [(os.path.basename(new.path), new.old) for new in find_new_files(str(tmp_path)) if not new.problem] == [
        ("notes_new.txt", str(tmp_path / "x.txt"))]


def test_folder_or_one_song(tmp_path):
    (tmp_path / "sub").mkdir()
    put(tmp_path, x__txt=OLD, x_new__txt=NEW, y__txt=song("c"), y_new__txt=song("c (new)"), notes_new__txt=song("d"))
    put(tmp_path / "sub", z__txt=OLD, z_new__txt=NEW)
    in_sub = os.path.join("sub", "z_new.txt")
    assert set(names(find_new_files(str(tmp_path)), tmp_path)) == {"x_new.txt", "y_new.txt", "notes_new.txt", in_sub}
    assert names(find_new_files(str(tmp_path / "x_new.txt")), tmp_path) == {"x_new.txt": ("x.txt", "")}
    found = names(find_new_files(str(tmp_path / "x.txt")), tmp_path)
    assert found.pop("notes_new.txt")[1] and found == {"x_new.txt": ("x.txt", "")}


def test_the_subfolders_of_one_song_are_not_searched(tmp_path, monkeypatch):
    """it may lie in a folder with thousands of others"""
    (tmp_path / "sub").mkdir()
    put(tmp_path, x__txt=OLD, x_new__txt=NEW)
    put(tmp_path / "sub", z__txt=OLD)
    seen = []
    monkeypatch.setattr(accept_new, "find_note_files", lambda *args, **options: seen.append(
        find_note_files(*args, **options)) or seen[-1])
    find_new_files(str(tmp_path / "x.txt"))
    find_new_files(str(tmp_path))
    assert [[os.path.basename(path) for path in files] for files, _ in seen] == [["x.txt"], ["x.txt", "z.txt"]]


def test_path_without_a_folder(tmp_path, monkeypatch):
    put(tmp_path, x__txt=OLD, x_new__txt=NEW)
    monkeypatch.chdir(tmp_path)
    accept(find_new_files("x.txt")[0])
    assert content(tmp_path) == {"x.txt": song(pitch=7), "x_old.txt.bak": OLD}


@pytest.mark.parametrize("function", ["rename", "replace"])
@pytest.mark.parametrize("error, raised", [(OSError("disk full"), NoteFileError), (KeyboardInterrupt(), KeyboardInterrupt)])
def test_an_error_changes_nothing(tmp_path, monkeypatch, function, error, raised):
    """the note file is never missing, whatever fails"""
    put(tmp_path, x__txt=OLD, x_new__txt=NEW)
    before = content(tmp_path)
    [new] = find_new_files(str(tmp_path))
    original = getattr(os, function)

    def broken(src, dst):
        if not str(dst).endswith("x.txt") and function == "replace" or str(src).endswith(".bak"):
            return original(src, dst)
        raise error
    monkeypatch.setattr(os, function, broken)
    with pytest.raises(raised):
        accept(new)
    assert content(tmp_path) == before


def test_an_unreadable_new_file_replaces_nothing(tmp_path):
    put(tmp_path, x__txt=OLD, x_new__txt=song("a (new)", notes=": 0 x 0 la\n"), y__txt=song("c"), y_new__txt="\0")
    before = content(tmp_path)
    broken, binary = find_new_files(str(tmp_path))
    assert "not an utf-8 text file" in binary.problem and os.path.basename(binary.old) == "y.txt"
    with pytest.raises(NoteSyntaxError):
        accept(broken)
    assert content(tmp_path) == before


def test_an_unreadable_file_next_to_a_song(tmp_path):
    """no new file can come from it, so it is not in the way"""
    put(tmp_path, x__txt=OLD, y__txt=song("c"), notes_new__txt=NEW)
    (tmp_path / "info.txt").write_bytes("about this song".encode("utf-16"))
    for path in (tmp_path, tmp_path / "notes_new.txt", tmp_path / "x.txt"):
        assert names(find_new_files(str(path)), tmp_path) == {"notes_new.txt": ("x.txt", "")}
    os.remove(tmp_path / "x.txt")
    assert "artist or title" in find_new_files(str(tmp_path))[0].problem
    os.remove(tmp_path / "y.txt")
    assert "info.txt' is not an utf-8 text file" in find_new_files(str(tmp_path))[0].problem


def test_a_note_file_that_is_gone(tmp_path):
    """an earlier backup does not take its place"""
    put(tmp_path, x__txt=OLD, x_old__txt__bak="an earlier one")
    parser = ProjectParser()
    parser.load_note_file(str(tmp_path / "x.txt"))
    os.remove(tmp_path / "x.txt")
    with pytest.raises(NoteFileError):
        parser.save_note_file(str(tmp_path / "x.txt"), backup=str(tmp_path / "x_old2.txt.bak"))
    assert content(tmp_path) == {"x_old.txt.bak": "an earlier one"}


def test_a_new_file_that_cannot_be_deleted(tmp_path, monkeypatch):
    """e.g. on windows while an editor has it open"""
    put(tmp_path, x__txt=OLD, x_new__txt=NEW)
    [new] = find_new_files(str(tmp_path))

    def locked(path):
        raise OSError("in use")
    monkeypatch.setattr(accept_new.os, "remove", locked)
    with pytest.raises(NoteFileError, match="is accepted, but .*x_new.txt.*in use"):
        accept(new)
    assert content(tmp_path) == {"x.txt": song(pitch=7), "x_old.txt.bak": OLD, "x_new.txt": NEW}


@posix_only
def test_the_file_mode_is_kept(tmp_path):
    put(tmp_path, x__txt=OLD, x_new__txt=NEW)
    (tmp_path / "x.txt").chmod(0o604)
    accept(find_new_files(str(tmp_path))[0])
    assert [stat.S_IMODE((tmp_path / name).stat().st_mode) for name in ("x.txt", "x_old.txt.bak")] == [0o604, 0o604]


def test_warnings_of_the_parser_are_not_repeated(tmp_path, caplog):
    twice = "#GENRE:a\n#GENRE:b\n"
    put(tmp_path, x__txt=twice + OLD, x_new__txt=twice + NEW)
    accept(find_new_files(str(tmp_path))[0])
    assert not caplog.records
