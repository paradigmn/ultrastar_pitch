"""the downloads: checksums, old files, search order (model_download.py, model_files.py)"""

import hashlib
import io
import os
import urllib.request

import pytest

from ultrastar_pitch import model_download, model_files
from ultrastar_pitch.model_download import (ModelDownloadError, ModelFile, describe_obsolete, download_model,
                                            newer_model, obsolete_files)
from ultrastar_pitch.progress import Cancelled

CONTENT = b"network" * 1000


class Response(io.BytesIO):
    headers = {"Content-Length": str(len(CONTENT))}


@pytest.fixture
def server(monkeypatch):
    """a small release: every file has the same content; requests are recorded"""
    digest = hashlib.sha256(CONTENT).hexdigest()
    monkeypatch.setattr(model_download, "MODELS", {
        "vocals": (ModelFile("new.onnx", digest, len(CONTENT), "vocals", release="models-v9"),),
        "lyrics": (ModelFile("ctc.onnx", digest, len(CONTENT), "a"), ModelFile("ctc.onnx.json", digest, len(CONTENT), "b"))})
    state = {"requests": [], "content": CONTENT}

    def urlopen(request, timeout=None):
        state["requests"].append(request.full_url)
        if state["content"] is None:
            raise OSError("no connection")
        return Response(state["content"])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return state


def test_download_and_check(server, tmp_path):
    seen = []
    path = download_model("lyrics", str(tmp_path), progress=lambda *x: seen.append(x))
    assert path == str(tmp_path / "ctc.onnx") and sorted(os.listdir(tmp_path)) == ["ctc.onnx", "ctc.onnx.json"]
    assert [u.rsplit("/", 2)[1:] for u in server["requests"]] == [["models-v1", "ctc.onnx"], ["models-v1", "ctc.onnx.json"]]
    assert seen[-1] == ("ctc.onnx.json", len(CONTENT), len(CONTENT))
    download_model("lyrics", str(tmp_path))                                # installed: nothing is loaded again
    assert len(server["requests"]) == 2
    (tmp_path / "ctc.onnx").write_bytes(CONTENT[:-1] + b"x")               # damaged: only this file again
    download_model("lyrics", str(tmp_path))
    assert len(server["requests"]) == 3 and (tmp_path / "ctc.onnx").read_bytes() == CONTENT


@pytest.mark.parametrize("content", [b"error page", None])
def test_a_failed_download_leaves_the_old_file(server, tmp_path, content):
    (tmp_path / "new.onnx").write_bytes(b"old")
    server["content"] = content
    with pytest.raises(ModelDownloadError):
        download_model("vocals", str(tmp_path))
    assert os.listdir(tmp_path) == ["new.onnx"] and (tmp_path / "new.onnx").read_bytes() == b"old"


def test_a_cancelled_download_leaves_nothing(server, tmp_path):
    def stop(*_args):
        raise Cancelled()
    with pytest.raises(Cancelled):                                         # not reported as an error of the connection
        download_model("vocals", str(tmp_path), progress=stop)
    assert os.listdir(tmp_path) == []


def test_old_files_are_offered_only_if_their_replacement_is_there(server, tmp_path, monkeypatch):
    old, part, mine = (tmp_path / name for name in ("htdemucs_vocals.onnx", "new.onnx.ab12.part", "my_model.onnx"))
    for path in (old, part, mine):
        path.write_bytes(b"x" * 10)
    os.utime(part, (0, 0))
    assert obsolete_files(str(tmp_path)) == [(str(part), 10)]              # the new model is not installed yet
    download_model("vocals", str(tmp_path))
    assert obsolete_files(str(tmp_path)) == [(str(old), 10), (str(part), 10)]
    monkeypatch.setenv(model_files.VOCAL_MODEL_ENV_VAR, str(old))          # still in use
    assert obsolete_files(str(tmp_path)) == [(str(part), 10)]
    assert model_download.remove_files([str(part)]) == [] and mine.exists() and not part.exists()


def test_the_note_names_the_versions_that_still_use_a_file(server, tmp_path):
    for name in model_files.VOCAL_MODEL_FILE_NAMES:
        (tmp_path / name).write_bytes(b"x" * 10)
    download_model("vocals", str(tmp_path))
    lines, note = describe_obsolete(obsolete_files(str(tmp_path)))
    assert lines == ["htdemucs_vocals.onnx (< 1 MB)", "htdemucs_vocals_nostft_2026_12_15.onnx (< 1 MB)"]
    assert note == ("earlier versions still use htdemucs_vocals.onnx (version 2.0) and htdemucs_vocals_nostft_2026_12_15.onnx "
                    "(version 2.1 and 2.2) and would download them again")
    assert describe_obsolete([(str(tmp_path / "new.onnx.ab12.part"), 10 ** 6)]) == (
        ["new.onnx.ab12.part (1 MB, interrupted download)"], None)


def test_the_model_of_an_earlier_version_has_a_newer_one(isolated, tmp_path, monkeypatch):
    new, *earlier = model_files.VOCAL_MODEL_FILE_NAMES
    for name in earlier:
        path = os.path.join(model_files.user_model_dir(), name)
        assert newer_model(path) == model_download.MODELS["vocals"][0] and newer_model(path).file_name == new
        assert newer_model(str(tmp_path / name)) is None                   # a download would not replace this one
        monkeypatch.setenv(model_files.VOCAL_MODEL_ENV_VAR, path)          # chosen by the user
        assert newer_model(path) is None
        monkeypatch.delenv(model_files.VOCAL_MODEL_ENV_VAR)
    assert newer_model(os.path.join(model_files.user_model_dir(), new)) is newer_model("") is newer_model(None) is None


def test_a_running_download_is_not_offered(server, tmp_path):
    part = tmp_path / "new.onnx.ab12.part"
    part.write_bytes(b"x")
    assert obsolete_files(str(tmp_path)) == []


def test_search_order(isolated, tmp_path, monkeypatch):
    folder = isolated / "ultrastar_pitch"
    folder.mkdir()
    new, old, oldest = model_files.VOCAL_MODEL_FILE_NAMES
    find = lambda: model_files.find_model(model_files.VOCAL_MODEL_FILE_NAMES, model_files.VOCAL_MODEL_ENV_VAR)  # noqa: E731
    assert find() is None
    (folder / oldest).write_bytes(b"x")
    assert find() == str(folder / oldest)                                  # the files of earlier versions still work
    (folder / old).write_bytes(b"x")
    assert find() == str(folder / old)
    (folder / new).write_bytes(b"x")
    assert find() == str(folder / new)
    own = tmp_path / "own.onnx"
    monkeypatch.setenv(model_files.VOCAL_MODEL_ENV_VAR, str(own))
    assert find() == str(folder / new)                                     # points to a missing file
    own.write_bytes(b"x")
    assert find() == str(own)


def test_the_list_of_downloads():
    for files in model_download.MODELS.values():
        for model in files:
            assert len(model.sha256) == 64 and model.size > 0 and model.release in ("models-v1", "models-v3", "models-v4")
