"""fixtures of all tests: no network, no installed models, no settings of the user"""

import os
import shutil
import socket
import wave

import numpy as np
import pytest

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from ultrastar_pitch import model_files  # noqa: E402

ENV_VARS = (model_files.VOCAL_MODEL_ENV_VAR, model_files.RMVPE_MODEL_ENV_VAR, model_files.CTC_MODEL_ENV_VAR)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
# the downloaded models of this computer, searched before the fixture below hides them
INSTALLED = {
    "vocals": model_files.find_model(model_files.VOCAL_MODEL_FILE_NAMES, model_files.VOCAL_MODEL_ENV_VAR),
    "rmvpe": model_files.find_model(model_files.RMVPE_MODEL_FILE_NAME, model_files.RMVPE_MODEL_ENV_VAR),
    "lyrics": model_files.find_model(model_files.CTC_MODEL_FILE_NAME, model_files.CTC_MODEL_ENV_VAR),
}

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
posix_only = pytest.mark.skipif(os.name != "posix", reason="file modes of linux and macOS")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path_factory):
    """the user data folder is an empty folder, models next to the sources are not found, no connections"""
    home = tmp_path_factory.mktemp("user_data")
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(home))
    monkeypatch.setattr(model_files, "model_candidates",
                        lambda file_name: [os.path.join(model_files.user_model_dir(), file_name)])

    def refuse(*_args, **_kwargs):
        raise AssertionError("a test must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return home


@pytest.fixture
def data():
    """path of a file in tests/data"""
    return lambda name: os.path.join(DATA, name)


def read(path) -> str:
    with open(path, encoding="utf-8", newline="") as file:
        return file.read()


def write(path, text: str):
    """a text file with the line ends of linux on every system, like the files the tool writes"""
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def write_wav(path, samples: np.ndarray, rate: int = 16000) -> str:
    """mono 16 bit wav from float samples (-1 .. 1)"""
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


class FakeSession:
    """stands in for onnxruntime.InferenceSession: shapes, metadata and a python function as the network"""

    def __init__(self, inputs, outputs, run, meta=None, providers=("CPUExecutionProvider",)):
        self._inputs = [_Port(*x) for x in inputs]
        self._outputs = [_Port(*x) for x in outputs]
        self._run, self._meta, self._providers = run, meta or {}, list(providers)

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return self._providers

    def get_modelmeta(self):
        return _Meta(self._meta)

    def run(self, names, feeds):
        return self._run(names, feeds)


class _Port:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _Meta:
    def __init__(self, meta):
        self.custom_metadata_map = meta


@pytest.fixture
def golden(data):
    """compare a text with a fixed example file. UPDATE_GOLDEN=1 writes the files instead: only after a change of the
    results that is wanted, and look at the difference before it is committed"""
    def check(name: str, text: str):
        path = data(name)
        if os.environ.get("UPDATE_GOLDEN") == "1":
            write(path, text)
        assert text == read(path), "the result differs from tests/data/" + name
    return check


@pytest.fixture
def ctc(tmp_path):
    """the character set of the CTC model without its network"""
    import json
    import synth
    from ultrastar_pitch.ctc_aligner import CtcModel
    path = tmp_path / "characters.onnx"
    (tmp_path / "characters.onnx.json").write_text(json.dumps(synth.META), encoding="utf-8")
    return CtcModel(str(path))
