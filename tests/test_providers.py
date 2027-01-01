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


def test_default_cpu_threads_leaves_headroom_and_respects_env(monkeypatch):
    monkeypatch.delenv(onnx_providers.THREADS_ENV_VAR, raising=False)
    for cpus, expected in ((1, 1), (2, 1), (4, 2), (8, 4), (16, 8), (32, 8)):
        monkeypatch.setattr(onnx_providers.os, "cpu_count", lambda c=cpus: c)
        assert onnx_providers.default_cpu_threads() == expected
    monkeypatch.setenv(onnx_providers.THREADS_ENV_VAR, "3")
    assert onnx_providers.default_cpu_threads() == 3


def test_low_memory_machine_threshold_and_env(monkeypatch):
    monkeypatch.delenv(onnx_providers.LOW_MEMORY_ENV_VAR, raising=False)
    monkeypatch.setattr(onnx_providers, "total_memory_gib", lambda: 7.7)
    assert onnx_providers.low_memory_machine() is True
    monkeypatch.setattr(onnx_providers, "total_memory_gib", lambda: 15.5)
    assert onnx_providers.low_memory_machine() is False
    monkeypatch.setenv(onnx_providers.LOW_MEMORY_ENV_VAR, "1")
    assert onnx_providers.low_memory_machine() is True
    monkeypatch.setenv(onnx_providers.LOW_MEMORY_ENV_VAR, "0")
    monkeypatch.setattr(onnx_providers, "total_memory_gib", lambda: 3.8)
    assert onnx_providers.low_memory_machine() is False


def test_configure_session_options_cli_max_perf_vs_gui_throttled(monkeypatch):
    monkeypatch.delenv(onnx_providers.THREADS_ENV_VAR, raising=False)
    monkeypatch.delenv(onnx_providers.LOW_MEMORY_ENV_VAR, raising=False)
    monkeypatch.setattr(onnx_providers.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(onnx_providers, "total_memory_gib", lambda: 16.0)

    # M1: CLI mode (throttling OFF) preserves full ONNX Runtime CPU defaults and FFT workers
    prev = onnx_providers.background_throttling_enabled()
    try:
        onnx_providers.set_background_throttling(False)
        cli_opts = onnxruntime.SessionOptions()
        onnx_providers.configure_session_options(cli_opts)
        assert cli_opts.intra_op_num_threads == 0
        assert cli_opts.enable_mem_pattern is True
        assert cli_opts.enable_cpu_mem_arena is True
        assert onnx_providers.fft_cpu_workers() == 8

        # GUI mode (throttling ON) bounds threads, disables spinning & CPU arena for responsiveness
        onnx_providers.set_background_throttling(True)
        gui_opts = onnxruntime.SessionOptions()
        onnx_providers.configure_session_options(gui_opts)
        assert gui_opts.intra_op_num_threads == 4
        assert gui_opts.inter_op_num_threads == 1
        assert gui_opts.execution_mode == onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        assert gui_opts.enable_mem_pattern is False
        assert gui_opts.enable_cpu_mem_arena is False
        assert onnx_providers.fft_cpu_workers() == 4
        onnx_providers.release_memory()
    finally:
        onnx_providers.set_background_throttling(prev)


def test_m2_low_memory_chunks_disabled_on_gpu_and_reflected_in_cache_key(monkeypatch, tmp_path):
    from ultrastar_pitch import analysis_cache

    monkeypatch.setenv(onnx_providers.LOW_MEMORY_ENV_VAR, "1")
    tp_gpu = timing_pipeline.TimingPipeline(gpu=True)
    tp_cpu = timing_pipeline.TimingPipeline(gpu=False)
    assert tp_gpu._use_low_memory_chunks() is False
    assert tp_cpu._use_low_memory_chunks() is True

    # Cache keys differ between normal and low-memory chunking modes so caches never collide
    f = tmp_path / "a.wav"
    f.write_bytes(b"abc")
    k_std = analysis_cache.song_key(str(f), [], "c", "k", "3.0")
    k_low = analysis_cache.song_key(str(f), [], "c", "k", "3.0", "lowmem")
    assert k_std != k_low
