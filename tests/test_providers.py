"""CPU or graphics card: what the models ask ONNX Runtime for, and what the user is told. The packages onnxruntime (CPU) and
onnxruntime-gpu differ only in the providers they list, so every test runs with either of them installed"""

import importlib.metadata
import logging
import types

import onnxruntime
import pytest
from conftest import FakeSession

from ultrastar_pitch import onnx_providers, timing_pipeline
from ultrastar_pitch.onnx_providers import CPU, CUDA
from ultrastar_pitch.progress import Progress, Step
from ultrastar_pitch.pitch_classifier import PitchClassifier
from ultrastar_pitch.rmvpe import Rmvpe
from ultrastar_pitch.vocal_separator import VocalSeparator

CPU_PACKAGE = ["AzureExecutionProvider", CPU]
GPU_PACKAGE = ["TensorrtExecutionProvider", CUDA, CPU]
SHAPES = {"pitch": ([("power", [1, None, 536])], [("logprob", [1, None, 12]), ("voicing", [1, None])]),
          "separator": ([("input", [1, 2, 9000])], [("output", [1, 4, 2, 9000])]),
          "rmvpe": ([("waveform", [1, None])], [("salience", [1, None, 360])])}


@pytest.fixture
def load(monkeypatch, tmp_path):
    """load(name, package, works): the providers a model asked for; works: the graphics card can be used"""
    path = tmp_path / "model.onnx"
    path.write_bytes(b"")
    models = {"pitch": lambda: PitchClassifier(str(path)), "separator": lambda: VocalSeparator(str(path)),
              "rmvpe": lambda: Rmvpe(str(path))}

    def load_model(name, package, works=True):
        asked = []

        def session(_path, _options, providers):
            asked.extend(p if isinstance(p, str) else p[0] for p in providers)
            return FakeSession(*SHAPES[name], None, providers=[p for p in asked if works or p != CUDA])
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: list(package))
        monkeypatch.setattr(onnxruntime, "InferenceSession", session)
        models[name]()
        return asked
    return load_model


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_cpu_package_is_not_asked_for_the_graphics_card(load, caplog, name):
    """it would print a warning each time, and there is nothing to warn about"""
    assert load(name, CPU_PACKAGE) == [CPU] and not caplog.records


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_gpu_package_uses_the_graphics_card(load, caplog, name):
    assert load(name, GPU_PACKAGE) == [CUDA, CPU] and not caplog.records


@pytest.mark.parametrize("name", ["pitch", "separator"])
def test_a_graphics_card_that_does_not_work_is_reported(load, caplog, name):
    """the GPU package without driver, CUDA or cuDNN: onnxruntime goes on with the CPU, which takes much longer"""
    assert load(name, GPU_PACKAGE, works=False) == [CUDA, CPU]
    assert [r.levelno for r in caplog.records] == [logging.WARNING] and "only the CPU for model.onnx" in caplog.text


@pytest.mark.parametrize("package, gpu", [(CPU_PACKAGE, False), (GPU_PACKAGE, True)])
def test_the_automatic_timing_follows_the_package(monkeypatch, package, gpu):
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: list(package))
    assert timing_pipeline.TimingPipeline().gpu is gpu
    assert timing_pipeline.TimingPipeline(gpu=False).gpu is False


@pytest.mark.parametrize("installed, both", [
    ({"onnxruntime": "a"}, False), ({"onnxruntime-gpu": "a"}, False), ({}, False),
    ({"onnxruntime": "a", "onnxruntime-gpu": "a"}, True),           # what pip leaves behind when it updates version 2.1.0
    ({"onnxruntime": "a", "onnxruntime-gpu": "b"}, False)])         # uv run --with onnxruntime-gpu
def test_both_packages_together(monkeypatch, tmp_path, installed, both):
    for name, folder in installed.items():
        info = tmp_path / folder / (name.replace("-", "_") + "-1.0.dist-info")
        info.mkdir(parents=True)
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: {0}\nVersion: 1.0\n".format(name), encoding="utf-8")
    monkeypatch.setattr(onnx_providers.sys, "path", [str(tmp_path / "b"), str(tmp_path / "a")])
    text = onnx_providers.package_conflict()
    assert bool(text) is both and (not both or "pip uninstall -y onnxruntime onnxruntime-gpu" in text)
    monkeypatch.setattr(onnx_providers.sys, "frozen", True, raising=False)
    assert onnx_providers.package_conflict() is None        # the binaries have no packages


def test_the_time_left_follows_the_device_that_is_used(monkeypatch):
    """onnxruntime-gpu on a computer without a usable graphics card: the models run on the CPU"""
    monkeypatch.setattr(onnx_providers, "gpu_available", lambda: True)
    monkeypatch.setattr(onnx_providers, "_model_on_gpu", None)

    def share():
        progress, steps = Progress(), [Step("a", 3.0, 1.0), Step("b", 1.0, 1.0)]
        progress.plan(steps)
        progress.step(steps[0])
        progress.part(1, 1)
        return progress.share

    assert share() == pytest.approx(1 / 2)
    for active, expected in ([CPU], 3 / 4), ([CUDA, CPU], 1 / 2):
        session = types.SimpleNamespace(get_providers=lambda: active)
        onnx_providers.log_device(logging.getLogger("test"), "model.onnx", session, [CUDA, CPU])
        assert share() == pytest.approx(expected)
