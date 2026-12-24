"""the kept analysis of the last songs (analysis_cache.py)"""

import os

import numpy as np
import pytest

from ultrastar_pitch import analysis_cache
from ultrastar_pitch.analysis_cache import KEEP_SONGS, cache_dir, load, save, song_key

ARRAYS = {"vocals": np.arange(-5, 5, dtype=np.int16), "probs": np.eye(3, dtype=np.float32),
          "emission": np.zeros((2, 0), dtype=np.float16)}


def files():
    return sorted(os.listdir(cache_dir())) if os.path.isdir(cache_dir()) else []


def test_arrays_come_back_as_they_were():
    assert load("song") is None and files() == []
    save("song", ARRAYS)
    back = load("song")
    assert files() == ["song.npz"] and set(back) == set(ARRAYS)
    for name, array in ARRAYS.items():
        assert back[name].dtype == array.dtype and back[name].shape == array.shape and np.array_equal(back[name], array)


def test_only_the_songs_used_last_are_kept():
    for k in range(KEEP_SONGS):
        save(str(k), ARRAYS)
        os.utime(os.path.join(cache_dir(), str(k) + ".npz"), (1000 + k, 1000 + k))
    assert load("0") is not None                            # used again: now the newest
    save("new", ARRAYS)
    assert files() == sorted(str(k) + ".npz" for k in range(KEEP_SONGS) if k != 1) + ["new.npz"]


def test_leftovers_are_deleted_and_other_files_stay():
    os.makedirs(cache_dir())
    for name, age in (("old.tmp", 1000), ("new.tmp", None), ("notes.txt", 1000)):
        path = os.path.join(cache_dir(), name)
        open(path, "w").close()
        if age:
            os.utime(path, (age, age))
    save("song", ARRAYS)
    assert files() == ["new.tmp", "notes.txt", "song.npz"]


@pytest.mark.parametrize("content", [b"", b"no zip file", None])
def test_a_damaged_file_is_ignored(caplog, content):
    save("song", ARRAYS)
    path = os.path.join(cache_dir(), "song.npz")
    raw = open(path, "rb").read()
    with open(path, "wb") as file:
        file.write(raw[:len(raw) // 2] if content is None else content)
    assert load("song") is None and "computing it again" in caplog.text


def test_a_single_wrong_byte_is_ignored(caplog):
    """the zip module has many different exceptions for this"""
    save("song", ARRAYS)
    path = os.path.join(cache_dir(), "song.npz")
    raw = bytearray(open(path, "rb").read())
    raw[raw.index(b"PK\x01\x02") + 10] = 99                             # the compression method of the first array
    with open(path, "wb") as file:
        file.write(raw)
    assert load("song") is None and "computing it again" in caplog.text


def test_a_cache_that_can_only_be_read(monkeypatch):
    save("song", ARRAYS)

    def fail(*_args):
        raise PermissionError("read-only file system")
    monkeypatch.setattr(analysis_cache.os, "utime", fail)
    assert load("song") is not None


def test_a_folder_that_cannot_be_written(monkeypatch, tmp_path, caplog):
    (tmp_path / "file").write_text("no folder")
    monkeypatch.setattr(analysis_cache, "cache_dir", lambda: str(tmp_path / "file" / "cache"))
    save("song", ARRAYS)
    assert "cannot be kept" in caplog.text and load("song") is None


def test_an_interrupted_run_leaves_no_file(monkeypatch):
    def fail(file, **_arrays):
        file.write(b"half")
        raise OSError("no space left on device")
    monkeypatch.setattr(np, "savez_compressed", fail)
    save("song", ARRAYS)
    assert files() == []


def test_the_key_changes_with_song_models_code_and_version(tmp_path, monkeypatch):
    song, model = tmp_path / "song.mp3", tmp_path / "model.onnx"
    song.write_bytes(b"audio")
    model.write_bytes(b"network")
    keys = {song_key(str(song), [str(model)], "1.0"), song_key(str(song), [str(model)], "1.1")}
    copy = tmp_path / "renamed.mp3"
    copy.write_bytes(b"audio")
    assert song_key(str(copy), [str(model)], "1.0") in keys and len(keys) == 2      # the name does not matter
    song.write_bytes(b"other")
    keys.add(song_key(str(song), [str(model)], "1.0"))
    model.write_bytes(b"new network")
    keys.add(song_key(str(song), [str(model)], "1.0"))
    monkeypatch.setattr(analysis_cache, "newest_source", lambda: 1)
    keys.add(song_key(str(song), [str(model)], "1.0"))
    assert len(keys) == 5


def test_a_change_of_the_code_is_noticed(tmp_path):
    """somebody who works on the program must not get the results of the old code"""
    assert analysis_cache.newest_source(str(tmp_path)) == analysis_cache.newest_source(str(tmp_path / "none")) == 0
    for name, age in (("a.py", 1000), ("b.py", 2000), ("notes.txt", 3000)):
        (tmp_path / name).write_text("")
        os.utime(tmp_path / name, (age, age))
    assert analysis_cache.newest_source(str(tmp_path)) == 2000 * 10 ** 9 < analysis_cache.newest_source()
