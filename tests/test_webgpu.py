"""the graphics card with the plugin of ONNX Runtime (webgpu.py) and its test (webgpu_check.py). No test needs a graphics card
or a network connection: the plugin is a small file, its sessions are python functions, the test process is a small script"""

import csv
import hashlib
import io
import json
import logging
import math
import os
import subprocess
import sys
import textwrap
import types
import urllib.request
import zipfile

import numpy as np
import onnxruntime
import pytest
from conftest import FakeSession

from ultrastar_pitch import onnx_providers, webgpu, webgpu_check
from ultrastar_pitch.model_download import ModelDownloadError
from ultrastar_pitch.onnx_providers import CPU, CUDA, WEBGPU
from ultrastar_pitch.progress import Cancelled, Progress
from ultrastar_pitch.webgpu import CHANGED, OFF, ON
from ultrastar_pitch.webgpu_check import (CRASHED, FAILED, FASTER, NO_CARD, SIMILAR, SLOWER, TOO_SLOW, WRONG, Result, describe,
                                          judge)

LIBRARY = webgpu.LIBRARIES.get(webgpu.system().split("-")[0], "library.so")
FILES = {LIBRARY: b"library" * 100, "D3D12/D3D12Core.dll": b"more", "README.md": b"text"}


def device(vendor=0x10DE, number=0x1EB0, **metadata):
    hardware = types.SimpleNamespace(vendor_id=vendor, device_id=number, metadata=metadata)
    return types.SimpleNamespace(ep_name=WEBGPU, device=hardware)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """nothing loaded, nothing failed, a version of ONNX Runtime that works with the plugin, the CPU package"""
    for name in ("testing", "_device", "_failure"):
        monkeypatch.setattr(webgpu, name, None)
    monkeypatch.setattr(onnxruntime, "__version__", "1.31.1")
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CPU])
    monkeypatch.setenv("VK_LOADER_DRIVERS_DISABLE", "")     # set by the program, restored after the test
    monkeypatch.delenv("VK_LOADER_DRIVERS_DISABLE")


@pytest.fixture
def package(monkeypatch):
    """the plugin on PyPI; state["content"] can be changed"""
    names = {"onnxruntime_ep_webgpu/" + name: content for name, content in FILES.items()}
    names["onnxruntime_ep_webgpu/__init__.py"] = b"code"
    info = "onnxruntime_ep_webgpu-0.6.0.dist-info/"
    names[info + "licenses/LICENSE"] = b"MIT"
    record = io.StringIO()
    csv.writer(record).writerows([(name, "sha256=x", len(content)) for name, content in names.items()])
    csv.writer(record).writerow((info + "RECORD", "", ""))
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        archive.writestr("onnxruntime_ep_webgpu/", b"")
        for name, content in dict(names, **{info + "RECORD": record.getvalue().encode()}).items():
            archive.writestr(name, content)
    state = {"content": memory.getvalue(), "requests": []}
    monkeypatch.setitem(webgpu.PLUGINS, webgpu.system(), webgpu.Plugin(
        "a/plugin.whl", hashlib.sha256(state["content"]).hexdigest(), len(state["content"])))

    class Response(io.BytesIO):
        headers = {}

    def urlopen(request, timeout=None):
        state["requests"].append(request.full_url)
        if state["content"] is None:
            raise OSError("no connection")
        return Response(state["content"])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return state


def in_user_folder():
    folder = webgpu.user_model_dir()
    return sorted(os.path.relpath(os.path.join(place, name), folder).replace(os.sep, "/")
                  for place, _, names in os.walk(folder) for name in names)


def test_the_plugin_is_downloaded_once_with_all_its_files(package):
    seen = []
    webgpu.download(lambda *x: seen.append(x))
    folder = "webgpu-0.6.0/"
    assert in_user_folder() == sorted([folder + name for name in FILES] + [folder + "LICENSE", folder + "RECORD"])
    with open(os.path.join(webgpu.plugin_dir(), LIBRARY), "rb") as file:
        assert file.read() == FILES[LIBRARY]
    assert package["requests"] == [webgpu.PYPI + "a/plugin.whl"] and seen[-1] == (len(package["content"]),) * 2
    webgpu.download()
    assert len(package["requests"]) == 1 and webgpu.is_downloaded()


@pytest.mark.parametrize("damage", ["missing", "shorter", "no list"])
def test_an_incomplete_plugin_is_not_loaded_but_repaired(package, damage):
    """the driver interface of windows ends the whole program if one of the files is missing"""
    webgpu.download()
    name = {"missing": "D3D12/D3D12Core.dll", "shorter": LIBRARY, "no list": "RECORD"}[damage]
    path = os.path.join(webgpu.plugin_dir(), name)
    os.remove(path) if damage != "shorter" else open(path, "wb").close()
    assert not webgpu.is_downloaded()
    with pytest.raises(webgpu.CardError, match="not complete"):
        webgpu.card()
    webgpu.download()
    assert webgpu.is_downloaded() and len(package["requests"]) == 2


@pytest.mark.parametrize("content", [b"something else", None])
def test_a_failed_download_leaves_nothing(package, content):
    package["content"] = content
    with pytest.raises(ModelDownloadError):
        webgpu.download()
    assert in_user_folder() == [] and not webgpu.is_downloaded()


def test_a_cancelled_download_leaves_nothing(package):
    def stop(*_):
        raise Cancelled()
    with pytest.raises(Cancelled):
        webgpu.download(stop)
    assert in_user_folder() == []


def test_an_interrupted_unpacking_is_noticed(package, monkeypatch):
    """the list of the files comes last: with it, everything is there"""
    original = zipfile.ZipFile.read

    def read(archive, name, *args):
        if name.endswith("LICENSE") or name.endswith("README.md"):
            raise OSError("no space left")
        return original(archive, name, *args)
    monkeypatch.setattr(zipfile.ZipFile, "read", read)
    with pytest.raises(ModelDownloadError, match="no space left"):
        webgpu.download()
    assert not webgpu.is_downloaded() and "webgpu-0.6.0/RECORD" not in in_user_folder()


def test_the_real_addresses():
    """they are fixed: other versions than the tested one need other checksums"""
    for name, plugin in webgpu.PLUGINS.items():
        assert "-{0}-py3-none-".format(webgpu.VERSION) in plugin.path and len(plugin.sha256) == 64 and plugin.size > 5e6
        assert webgpu.LIBRARIES[name.split("-")[0]] and plugin.path.startswith(tuple("0123456789abcdef"))


@pytest.mark.parametrize("platform, build, machine, expected", [
    ("win32", "win-amd64", "ARM64", "windows-x86_64"), ("win32", "win-arm64", "ARM64", "windows-arm64"),
    ("linux", "linux-x86_64", "x86_64", "linux-x86_64"), ("linux", "", "aarch64", "linux-arm64"),
    ("darwin", "macosx-11.0-arm64", "arm64", "macos-arm64")])
def test_the_plugin_fits_the_program(monkeypatch, platform, build, machine, expected):
    """an ARM computer with windows also runs our x64 binary, which needs the x64 plugin"""
    monkeypatch.setattr(webgpu.sys, "platform", platform)
    monkeypatch.setattr(webgpu.sysconfig, "get_platform", lambda: build)
    monkeypatch.setattr(webgpu.platform, "machine", lambda: machine)
    assert webgpu.system() == expected and expected in webgpu.PLUGINS


@pytest.mark.parametrize("version, providers, system, expected", [
    ("1.31.1", [CPU], "linux-x86_64", None), ("1.24.4", [CPU], "windows-x86_64", None),
    ("1.24.3", [CPU], "linux-x86_64", "Python 3.11"), ("1.9.0", [CPU], "linux-x86_64", "installed is 1.9.0"),
    ("1.31.1", [CUDA, CPU], "linux-x86_64", "onnxruntime-gpu"), ("1.31.1", [CPU], "macos-x86_64", "no plugin")])
def test_installations_without_a_test(monkeypatch, version, providers, system, expected):
    monkeypatch.setattr(onnxruntime, "__version__", version)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: providers)
    monkeypatch.setattr(webgpu, "system", lambda: system)
    problem = webgpu.unsupported()
    assert problem is None if expected is None else expected in problem


# --------------------------------------------------------------------------- #
# which models run on the graphics card
# --------------------------------------------------------------------------- #
@pytest.fixture
def models(tmp_path):
    """name -> file of the three large models"""
    paths = {}
    for number, name in enumerate(webgpu_check.NETWORKS):
        paths[name] = str(tmp_path / (name + ".onnx"))
        with open(paths[name], "wb") as file:
            file.write(b"x" * (10 + number))
    return paths


@pytest.fixture
def plugin(monkeypatch, package):
    """the plugin is there and finds state["devices"]; sessions are recorded as (file, device), state["run"][device] computes"""
    webgpu.download()
    state = {"devices": [device()], "sessions": [], "registered": [], "error": None, "active": True,
             "run": {CPU: lambda *_: [np.zeros(3)], WEBGPU: lambda *_: [np.ones(3)]}}
    monkeypatch.setattr(onnxruntime, "register_execution_provider_library",
                        lambda name, path: state["registered"].append(path), raising=False)
    monkeypatch.setattr(onnxruntime, "get_ep_devices",
                        lambda: [types.SimpleNamespace(ep_name=CPU)] + state["devices"], raising=False)

    class Options:
        def __init__(self):
            self.log_severity_level, self.enable_mem_pattern, self.intra_op_num_threads, self.card = 2, True, 0, None

        def add_provider_for_devices(self, devices, settings):
            self.card = devices, settings

    def session(path, options, providers=None, enable_fallback=1):
        where = WEBGPU if options.card else CPU
        assert (providers == [CPU]) is (where == CPU) and enable_fallback == (where == CPU)
        if where == WEBGPU and state["error"]:
            raise RuntimeError(state["error"])
        state["sessions"].append((os.path.basename(path), where, options))
        active = [WEBGPU, CPU] if where == WEBGPU and state["active"] else [CPU]
        return FakeSession([], [], lambda *args: state["run"][where](*args), providers=active)
    monkeypatch.setattr(onnxruntime, "SessionOptions", Options)
    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    return state


def compute(path):
    options = onnxruntime.SessionOptions()
    options.enable_mem_pattern, options.intra_op_num_threads = False, 7
    return onnx_providers.make_session(path, options, onnx_providers.default_providers(path))


def used(state):
    return [where for _, where, _ in state["sessions"]]


def test_nothing_happens_without_the_user(plugin, models):
    assert webgpu.status() == OFF and not webgpu.in_use() and not onnx_providers.on_gpu()
    assert compute(models["vocals"]).get_providers() == [CPU] and not plugin["registered"] and used(plugin) == [CPU]


def test_only_the_tested_files_run_on_the_graphics_card(plugin, models, tmp_path):
    webgpu.switch_on("10de:1eb0", "a card", [models["vocals"], models["rmvpe"]])
    assert webgpu.status([models["vocals"], models["rmvpe"]]) == ON and webgpu.tested_card() == "a card"
    assert onnx_providers.on_gpu() and onnx_providers.gpu_in_use()
    session = compute(models["vocals"])
    assert session.get_providers() == [WEBGPU, CPU] and session.run(None, {})[0].tolist() == [1, 1, 1]
    [(_, _, options)] = plugin["sessions"]
    assert (options.enable_mem_pattern, options.intra_op_num_threads) == (False, 7)
    assert options.card == (plugin["devices"], {"powerPreference": "high-performance", "forceCpuNodeNames": webgpu.CPU_NODES})
    assert compute(models["rmvpe"]).get_providers() == [WEBGPU, CPU] and len(plugin["registered"]) == 1
    assert compute(models["lyrics"]).get_providers() == [CPU] and webgpu.status(models.values()) == CHANGED
    assert onnx_providers.default_providers() == [CPU]          # the built-in pitch model
    webgpu.switch_off()
    assert webgpu.status() == OFF and compute(models["vocals"]).get_providers() == [CPU]
    assert webgpu.STATE_FILE not in in_user_folder()


def test_another_file_with_the_same_name_was_not_tested(plugin, models):
    webgpu.switch_on("10de:1eb0", "a card", models.values())
    with open(models["vocals"], "ab") as file:
        file.write(b"newer")
    assert not webgpu.covers(models["vocals"]) and webgpu.covers(models["rmvpe"]) and webgpu.status(models.values()) == CHANGED
    os.remove(models["rmvpe"])
    assert not webgpu.covers(models["rmvpe"])


@pytest.mark.parametrize("change", ["onnxruntime", "plugin", "card", "damaged state"])
def test_a_change_after_the_test(plugin, models, monkeypatch, caplog, change):
    """results and speed can be others then: the CPU until the next test"""
    webgpu.switch_on("10de:1eb0", "a card", models.values())
    if change == "onnxruntime":
        monkeypatch.setattr(onnxruntime, "__version__", "1.32.0")
    elif change == "plugin":
        monkeypatch.setattr(webgpu, "VERSION", "0.7.0")
    elif change == "card":
        plugin["devices"] = [device(0x1002, 0x731F)]
    else:
        with open(os.path.join(webgpu.user_model_dir(), webgpu.STATE_FILE), "w", encoding="utf-8") as file:
            file.write("{")
    assert compute(models["vocals"]).get_providers() == [CPU] and WEBGPU not in used(plugin)
    assert webgpu.status() == (OFF if change == "damaged state" else CHANGED)
    assert len(caplog.records) == (change == "card")
    assert ("not the graphics card that was tested" in caplog.text) is (change == "card")


def test_cuda_comes_first(plugin, models, monkeypatch):
    webgpu.switch_on("10de:1eb0", "a card", models.values())
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CUDA, CPU])
    assert onnx_providers.default_providers(models["vocals"]) == [CUDA, CPU]


@pytest.mark.parametrize("devices, number", [
    ([device(0x8086, 1, Discrete="0"), device(0x1002, 2, Discrete="1")], "1002:0002"),
    ([device(0x8086, 1, Discrete="0")], "8086:0001"), ([device(0x8086, 1), device(0x10DE, 2)], "8086:0001")])
def test_the_faster_one_of_two(plugin, devices, number):
    plugin["devices"] = devices
    assert webgpu.card_id() == number
    assert os.environ["VK_LOADER_DRIVERS_DISABLE"] == "*lvp*"           # never the software driver


def test_names_of_graphics_cards(plugin, monkeypatch):
    for card, name in ((device(Description="NVIDIA GeForce RTX 3060"), "NVIDIA GeForce RTX 3060"),
                       (device(0x1002), "AMD graphics card"), (device(0x1234), "graphics card")):
        monkeypatch.setattr(webgpu, "_device", card)
        assert webgpu.card_name() == name


# --------------------------------------------------------------------------- #
# the graphics card fails
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("problem", ["error", "no device", "not used"])
def test_the_graphics_card_cannot_be_used(plugin, models, caplog, problem):
    webgpu.switch_on("10de:1eb0", "a card", models.values())
    if problem == "error":
        plugin["error"] = "out of memory"
    elif problem == "no device":
        plugin["devices"] = []
    else:
        plugin["active"] = False
    assert compute(models["vocals"]).get_providers() == [CPU]
    assert [r.levelno for r in caplog.records] == [logging.WARNING] and webgpu.failure()
    plugin.update(error=None, devices=[device()], active=True)          # not tried again with every model
    assert compute(models["rmvpe"]).get_providers() == [CPU] and len(caplog.records) == 1
    assert not onnx_providers.on_gpu() and webgpu.status() == CHANGED


@pytest.mark.parametrize("problem", ["error", "nan"])
def test_the_cpu_goes_on_with_the_song(plugin, models, caplog, problem):
    webgpu.switch_on("10de:1eb0", "a card", models.values())
    session, calls = compute(models["vocals"]), []

    def card(names, feeds):
        calls.append(feeds["x"])
        if len(calls) < 3:
            return [np.ones(3), np.zeros(1)]
        if problem == "error":
            raise RuntimeError("device lost\nat line 5")
        return [np.ones(3), np.array([np.nan])]
    plugin["run"][WEBGPU] = card
    plugin["run"][CPU] = lambda names, feeds: [np.full(3, feeds["x"])]
    results = [session.run(["y"], {"x": n})[0].tolist() for n in range(5)]
    assert results == [[1, 1, 1], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]] and calls == [0, 1, 2]
    assert used(plugin) == [WEBGPU, CPU] and plugin["sessions"][1][2].enable_mem_pattern is False
    assert len(caplog.records) == 1 and session.get_providers() == [CPU]
    assert webgpu.failure() == ("device lost at line 5" if problem == "error" else "it computed values that are not numbers")
    assert compute(models["rmvpe"]).get_providers() == [CPU]
    webgpu.switch_on("10de:1eb0", "a card", models.values())           # after another test it is used again
    assert webgpu.failure() is None and compute(models["rmvpe"]).get_providers() == [WEBGPU, CPU]


@pytest.mark.parametrize("text, short", [
    ("[ONNXRuntimeError] : 11 : EP_FAIL : /a/b.cc:302 name(const x&) a == b::c was false. No supported\nadapters",
     "No supported adapters"),
    ("/a/b.cc:302 name(const x&) a == b was false. ", "/a/b.cc:302 name(const x&) a == b was false."),
    ("device lost", "device lost"), ("", "ValueError"), ("x" * 90 + " word" * 70, "..." + " word" * 60),
    # the graphics memory was full
    ("[ONNXRuntimeError] : 1 : FAIL : WebGPU error scope failed. type=2. [Invalid Buffer (unlabeled)] is invalid due to a "
     "previous error.\n - While validating entries[1] against { binding: 1 }.\n - While calling [Device].CreateBindGroup().\n",
     "probably not enough free graphics memory (WebGPU error scope failed. type=2. [Invalid Buffer (unlabeled)] is invalid "
     "due to a previous error.)"),
    ("inference failed: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : device lost", "inference failed: device lost"),
    ("Failed to allocate: Out of memory", "probably not enough free graphics memory (Failed to allocate: Out of memory)")])
def test_messages_of_onnxruntime(text, short):
    assert webgpu.short_message(ValueError(text)) == short


def test_not_a_number_from_the_cpu_is_passed_on(plugin, models):
    """the sound itself has them: no reason to compute it for ever"""
    webgpu.switch_on("10de:1eb0", "a card", models.values())
    plugin["run"] = {WEBGPU: lambda *_: [np.array([np.nan])], CPU: lambda *_: [np.array([np.nan])]}
    assert np.isnan(compute(models["vocals"]).run(None, {})[0]).all()


# --------------------------------------------------------------------------- #
# the process of the test
# --------------------------------------------------------------------------- #
class Exited(BaseException):
    pass


def work(monkeypatch, tmp_path, models, networks=None):
    """the reports of the test process, which is this one here"""
    def leave(code):
        raise Exited(code)
    monkeypatch.setattr(webgpu_check.os, "_exit", leave)
    if networks:
        monkeypatch.setattr(webgpu_check, "_load", networks)
    report = str(tmp_path / "report.txt")
    with pytest.raises(Exited):
        webgpu_check.worker([report] + ["{0}={1}".format(*item) for item in models.items()])
    return webgpu_check._read(report)


def test_the_test_compares_every_network(plugin, models, monkeypatch, tmp_path):
    order, right = [], np.arange(1, 5.0)

    def load(name, path):
        order.append((name, webgpu.testing, path == models[name]))
        return lambda: right * (1 + 1e-6 * webgpu.testing)
    events = work(monkeypatch, tmp_path, models, load)
    assert order == [(name, card, True) for name in models for card in (False, True)]
    parts = [(event["part"], event.get("card")) for event in events if "part" in event]
    assert parts == [("start", None)] + [(name, card) for name in models for card in (False, True)]
    assert events[1] == {"name": "NVIDIA graphics card", "card_id": "10de:1eb0"} and events[-1] == {"done": True}
    assert [event["agreement"] for event in events if "network" in event] == pytest.approx([120.0] * 3)
    assert used(plugin) == [WEBGPU]                                     # a small network first: is there a card at all?


@pytest.mark.parametrize("call", [0, 1])
def test_every_result_of_the_graphics_card_is_compared(monkeypatch, call):
    """the first one, for which the programs of the graphics card are translated, and a later one"""
    events, calls = [], []

    def load(_name, _path):
        def compute():
            calls.append(webgpu.testing)
            return np.ones(3) * (2 if len(calls) == 2 + call else 1)
        return compute
    monkeypatch.setattr(webgpu_check, "_load", load)
    webgpu_check.compare("vocals", "x", lambda **event: events.append(event))
    assert calls == [False, True, True] and events[-1]["agreement"] == pytest.approx(0.0)


def test_the_test_does_not_go_on_with_the_cpu(plugin, models, monkeypatch):
    monkeypatch.setattr(webgpu, "testing", True)
    session = compute(models["vocals"])
    plugin["run"][WEBGPU] = lambda *_: [np.array([np.nan])]
    assert np.isnan(session.run(None, {})[0]).all()

    def lost(*_):
        raise RuntimeError("device lost")
    plugin["run"][WEBGPU] = lost
    with pytest.raises(RuntimeError, match="device lost"):
        session.run(None, {})
    assert used(plugin) == [WEBGPU] and webgpu.failure() is None


@pytest.mark.parametrize("when, verdict", [("start", NO_CARD), ("vocals", FAILED)])
def test_an_error_is_a_result(plugin, models, monkeypatch, tmp_path, when, verdict):
    """and not hidden by the CPU, as it is when a song is computed"""
    if when == "start":
        plugin["error"] = "No supported adapters"

    def load(name, path):
        if webgpu.testing:
            raise MemoryError("device lost")
        return lambda: np.ones(3)
    events = work(monkeypatch, tmp_path, models, load)
    result = judge(events, "done")
    assert result.verdict == verdict and ("No supported adapters" if when == "start" else "device lost") in result.detail
    assert used(plugin) == ([] if when == "start" else [WEBGPU]) and webgpu.failure() is None


def test_the_loaded_networks_are_those_of_the_program(plugin, models, monkeypatch):
    """each gets one piece of sound, the longest that the program gives it"""
    from ultrastar_pitch import ctc_aligner, rmvpe, vocal_separator
    seen = {}

    class Separator:
        SAMPLE_RATE = 44100

        def __init__(self, path):
            seen["vocals"] = [path]

        def separate(self, sound):
            seen["vocals"].append(sound.shape)

    class Rmvpe:
        def __init__(self, path):
            seen["rmvpe"] = [path]

        def salience(self, sound):
            seen["rmvpe"].append(sound.shape)

    class Ctc:
        def __init__(self, path, providers):
            seen["lyrics"] = [path, providers]

        def _load(self):
            seen["lyrics"].append("loaded")

        def _forward(self, sound):
            seen["lyrics"].append(sound.shape)
    monkeypatch.setattr(vocal_separator, "VocalSeparator", Separator)
    monkeypatch.setattr(rmvpe, "Rmvpe", Rmvpe)
    monkeypatch.setattr(ctc_aligner, "CtcModel", Ctc)
    monkeypatch.setattr(webgpu, "testing", True)
    for name in models:
        webgpu_check._load(name, models[name])()
    stride = (1 - vocal_separator.DEFAULT_OVERLAP) * 44100 * np.array([7.8, 8.0])      # chunk of the old and the new model
    [_, (channels, samples)] = seen["vocals"]
    assert channels == 2 and 0.9 * stride.max() < samples < stride.min()                # exactly one chunk
    assert seen["rmvpe"] == [models["rmvpe"], (20 * 16000,)]
    longest = ctc_aligner.CHUNK_S + 2 * ctc_aligner.PAD_S
    assert seen["lyrics"] == [models["lyrics"], [WEBGPU, CPU], "loaded", (longest * 16000,)]
    song = webgpu_check.SONG_S
    assert webgpu_check.NETWORKS["vocals"].calls == math.ceil(song * 44100 / stride.max())
    assert webgpu_check.NETWORKS["rmvpe"].calls == 2 * math.ceil(song / 16)
    assert webgpu_check.NETWORKS["lyrics"].calls == math.ceil(song / ctc_aligner.CHUNK_S)


def test_agreement():
    x = np.sin(np.arange(1000.0))
    assert webgpu_check.agreement_db(x, x * 1.01) == pytest.approx(40.0) and webgpu_check.agreement_db(x, x) > 200
    assert webgpu_check.agreement_db(x, np.zeros(1000)) == pytest.approx(0.0)
    assert webgpu_check.agreement_db(x, np.where(x > 0.9, np.nan, x)) == webgpu_check.agreement_db(x, x[:-1]) == -math.inf


@pytest.mark.parametrize("rate, seconds", [(44100, 7.6), (16000, 20.0)])
def test_the_artificial_sound(rate, seconds):
    sound = webgpu_check.artificial_sound(rate, seconds)
    assert sound.shape == (round(rate * seconds),) and sound.dtype == np.float32 and 0.05 < sound.std() < 0.3
    assert np.array_equal(sound, webgpu_check.artificial_sound(rate, seconds)) and np.abs(sound).max() <= 0.9


# --------------------------------------------------------------------------- #
# the result
# --------------------------------------------------------------------------- #
STARTED = [{"part": "start", "limit": 60}, {"name": "AMD Radeon RX 5700 XT", "card_id": "1002:731f"}]


def reports(cpu_s=120.0, card_s=20.0, agreement=94.0, networks=("vocals", "rmvpe")):
    events = list(STARTED)
    for name in networks:
        events += [{"part": name, "card": False, "limit": 900}, {"part": name, "card": True, "limit": 130},
                   {"network": name, "agreement": agreement, "cpu_s": cpu_s / len(networks), "card_s": card_s / len(networks)}]
    return events + [{"done": True}]


@pytest.mark.parametrize("events, end, verdict, detail", [
    (reports(), "done", FASTER, ""),
    (reports(card_s=80.1), "done", SIMILAR, ""), (reports(card_s=80.0), "done", FASTER, ""),
    (reports(card_s=120.0), "done", SIMILAR, ""), (reports(card_s=120.1), "done", SLOWER, ""),
    (reports(agreement=39.9), "done", WRONG, "vocal separation (40 dB), sung pitch (40 dB)"),
    (reports(agreement=float("nan")), "done", WRONG, "vocal separation"),
    (reports(agreement=-math.inf)[:5] + [{"error": "x"}], "done", WRONG, "vocal separation"),
    (STARTED[:1] + [{"error": "Fail: No supported adapters"}], "done", NO_CARD, "No supported adapters"),
    (reports()[:4] + [{"error": "device lost"}], "done", FAILED, "vocal separation on the graphics card: device lost"),
    (reports()[:3] + [{"error": "not a model"}], "done", FAILED, "vocal separation on the CPU: not a model"),
    (reports()[:4], TOO_SLOW, TOO_SLOW, "vocal separation on the graphics card: no result after 130 s"),
    (STARTED[:1], TOO_SLOW, TOO_SLOW, "start: no result after 60 s"),
    (reports()[:4], "exit code -11", CRASHED, "vocal separation on the graphics card, exit code -11: last words"),
    ([], "exit code 1", CRASHED, "exit code 1: last words"),
    (reports()[:-1], "exit code 3", CRASHED, "sung pitch on the graphics card, exit code 3")])
def test_judgement(events, end, verdict, detail):
    result = judge(events, end, "last\n words\n")
    assert result.verdict == verdict and detail in result.detail


def test_the_times_of_a_song():
    result = judge(reports(100.0, 25.0), "done")
    assert (result.cpu_s, result.card_s, result.name, result.card) == (100.0, 25.0, "AMD Radeon RX 5700 XT", "1002:731f")
    assert result.networks == ["vocals", "rmvpe"]


@pytest.mark.parametrize("seconds, text", [(0.2, "1 s"), (7.4, "7 s"), (23, "25 s"), (89, "90 s"), (100, "1.5 min"),
                                           (125, "2 min"), (160, "2.5 min"), (569, "9.5 min"), (601, "10 min")])
def test_durations(seconds, text):
    assert webgpu_check._duration(seconds) == "about " + text


TIMES = {FASTER: (150, 25), SIMILAR: (150, 130), SLOWER: (150, 300), WRONG: (1, 1)}
RESULTS = {verdict: Result(verdict, "AMD Radeon RX 5700 XT", "1002:731f", ["vocals", "rmvpe"], *TIMES.get(verdict, (0, 0)),
                           detail="the reason")
           for verdict in (FASTER, SIMILAR, SLOWER, WRONG, NO_CARD, FAILED, CRASHED, TOO_SLOW)}


@pytest.mark.parametrize("verdict", list(RESULTS))
def test_what_the_user_reads(verdict):
    message = describe(RESULTS[verdict])
    assert bool(message.question) is (verdict in (FASTER, SIMILAR)) and message.recommended is (verdict == FASTER)
    assert message.warning is (verdict in (WRONG, FAILED, CRASHED, TOO_SLOW))
    text = message.heading + "\n" + message.text
    if message.question:
        for part in ("graphics memory", "beta", "switch the graphics card off", "about 2.5 min", "CPU"):
            assert part in text
    else:
        assert "The CPU goes on computing as before." in text and "What it means if you use it" not in text
    assert ("the reason" in text) is (verdict not in (FASTER, SIMILAR, SLOWER)) and "None" not in text and "{" not in text


@pytest.mark.parametrize("cpu_s, card_s, heading", [
    (150, 25, "about 6 times as fast"), (100, 50, "about 2 times as fast"), (100, 60, "is faster than"),
    (100, 95, "is hardly faster than")])
def test_the_speed_in_the_heading(cpu_s, card_s, heading):
    result = RESULTS[FASTER]._replace(verdict=FASTER if cpu_s >= 1.5 * card_s else SIMILAR, cpu_s=cpu_s, card_s=card_s)
    assert heading in describe(result).heading


# --------------------------------------------------------------------------- #
# the program and the process of the test
# --------------------------------------------------------------------------- #
@pytest.fixture
def process(plugin, monkeypatch):
    """the process of the test is this script; tell(...) writes a report, processes keeps the started ones"""
    processes, original = [], subprocess.Popen

    def script(text):
        code = textwrap.dedent("""
            import json, os, sys, time
            def tell(**event):
                with open(sys.argv[2], "a") as file: file.write(json.dumps(event) + "\\n")
            """) + textwrap.dedent(text)

        def start(command, **options):
            arguments = command[command.index(webgpu_check.WORKER_OPTION):]
            processes.append(original([sys.executable, "-c", code] + arguments, **options))
            return processes[-1]
        monkeypatch.setattr(webgpu_check.subprocess, "Popen", start)
        return processes
    return script


def test_run_test(process, models, package):
    seen = []
    processes = process("\n".join("tell(**{0!r}); time.sleep(0.02)".format(event) for event in reports()))
    result = webgpu_check.run_test(models, Progress(lambda p: seen.append(p.current), gpu=False))
    assert result.verdict == FASTER and processes[0].poll() is not None and len(package["requests"]) == 1
    assert list(dict.fromkeys(seen)) == ["starting the graphics card"] + [
        "testing the {0}: {1}".format(where, what) for what in ("vocal separation", "sung pitch")
        for where in ("CPU", "graphics card")]


def test_the_download_is_a_step_of_the_test(process, models, package):
    os.remove(os.path.join(webgpu.plugin_dir(), "RECORD"))
    seen = []
    process("tell(error='no card')")
    result = webgpu_check.run_test(models, Progress(lambda p: seen.append(p.current), gpu=False))
    assert result.verdict == NO_CARD and seen[0] == "downloading the plugin for the graphics card" and webgpu.is_downloaded()


@pytest.mark.parametrize("text, verdict, detail", [
    ("tell(part='vocals', card=True, limit=9); print('Aborted (driver)', flush=True); os._exit(7)", CRASHED,
     "vocal separation on the graphics card, exit code 7: Aborted (driver)"),
    ("tell(part='vocals', card=True, limit=0.3); time.sleep(60)", TOO_SLOW, "graphics card: no result after 0 s"),
    ("pass", CRASHED, "exit code 0")])
def test_a_driver_that_crashes_or_hangs(process, models, tmp_path, text, verdict, detail):
    processes = process(text)
    result = webgpu_check.run_test(models)
    assert result.verdict == verdict and detail in result.detail and processes[0].poll() is not None
    assert webgpu.status() == OFF


def test_a_process_that_cannot_be_ended(process, models, monkeypatch):
    """stuck inside the driver: the program goes on without it"""
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)
    monkeypatch.setattr(webgpu_check, "END_LIMIT_S", 0.1)
    processes = process("tell(part='vocals', card=True, limit=0.1); time.sleep(60)")
    assert webgpu_check.run_test(models).verdict == TOO_SLOW and processes[0].poll() is None
    processes[0].terminate()
    processes[0].wait()


def test_cancel_of_the_test(process, models, monkeypatch, tmp_path):
    monkeypatch.setattr(webgpu_check.tempfile, "tempdir", str(tmp_path / "temp"))
    os.mkdir(str(tmp_path / "temp"))
    processes = process("tell(part='vocals', card=False, limit=900); time.sleep(60)")
    progress = Progress(gpu=False)
    progress._show = lambda p: p.cancel() if "CPU" in p.current else None
    with pytest.raises(Cancelled):
        webgpu_check.run_test(models, progress)
    assert processes[0].poll() is not None and os.listdir(str(tmp_path / "temp")) == []


def test_a_report_that_is_being_written(tmp_path):
    path = tmp_path / "report.txt"
    assert webgpu_check._read(str(path)) == []
    path.write_text('{"part": "start"}\n{"na', encoding="utf-8")
    assert webgpu_check._read(str(path)) == [{"part": "start"}]


@pytest.mark.parametrize("frozen", [False, True])
def test_the_program_calls_itself(monkeypatch, frozen, tmp_path):
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    command = webgpu_check._command("report.txt", {"vocals": "C:\\my models\\ä=1.onnx"})
    assert command[-3:] == [webgpu_check.WORKER_OPTION, "report.txt", "vocals=C:\\my models\\ä=1.onnx"]
    assert command[0] == sys.executable and len(command) == (4 if frozen else 6)


def test_the_real_process(plugin, models, tmp_path):
    """the plugin of these tests is no library, and the process hides no error"""
    result = webgpu_check.run_test(models)
    assert result.verdict == NO_CARD and result.detail and "Traceback" not in result.detail


def test_the_reason_for_another_test(monkeypatch):
    assert "has changed since the last test" in webgpu_check.reason_to_repeat()
    monkeypatch.setattr(webgpu, "_failure", "device lost")
    assert "has failed" in webgpu_check.reason_to_repeat()


def test_installed_models(models, tmp_path, monkeypatch):
    assert webgpu_check.installed_models(models["vocals"], models["rmvpe"], models["lyrics"]) == models
    assert webgpu_check.installed_models(None, "", str(tmp_path / "missing")) == {}
    monkeypatch.setenv(webgpu_check.CTC_MODEL_ENV_VAR, models["lyrics"])
    assert webgpu_check.installed_models(str(tmp_path / "missing"), None) == {"lyrics": models["lyrics"]}


def test_switch_on_after_the_test(plugin, models):
    webgpu_check.switch_on(RESULTS[FASTER], models)                     # tested without the lyrics model
    state = json.loads(open(os.path.join(webgpu.user_model_dir(), webgpu.STATE_FILE), encoding="utf-8").read())
    assert state == {"plugin": "0.6.0", "onnxruntime": "1.31.1", "card": "1002:731f", "name": "AMD Radeon RX 5700 XT",
                     "models": {"vocals.onnx": 10, "rmvpe.onnx": 11}}
