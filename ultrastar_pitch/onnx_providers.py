#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          onnx_providers.py
@brief         CPU or graphics card: what the installed package of ONNX Runtime can use
@author        paradigm

ultrastar_pitch depends on the package onnxruntime, which computes on the CPU. For an NVIDIA graphics card it is replaced
with onnxruntime-gpu (README, installation). Both packages install the same files into the same folder, so only one of
them may be installed. For graphics cards of any make there is a third way, which needs no other package: webgpu.py, on
request of the user.
"""

import ctypes
import gc
import importlib.metadata
import os
import sys
from typing import List, Optional, Sequence

CUDA = "CUDAExecutionProvider"
WEBGPU = "WebGpuExecutionProvider"
CPU = "CPUExecutionProvider"
PACKAGES = ("onnxruntime", "onnxruntime-gpu")
THREADS_ENV_VAR = "ULTRASTAR_PITCH_THREADS"
LOW_MEMORY_ENV_VAR = "ULTRASTAR_PITCH_LOW_MEMORY"
# laptops with <= 8 GB RAM often report ~7.6–7.8 GiB in /proc/meminfo
LOW_MEMORY_GIB = 8.5
_model_on_gpu = None  # type: Optional[bool]        # where the model that was loaded last runs, see log_device
_background_throttling = False                      # enabled by the Qt Editor; CLI keeps full CPU performance (M1)


def set_background_throttling(enabled: bool) -> None:
    """Enable/disable desktop-friendly CPU throttling for ONNX Runtime & SciPy FFT (used by the Qt Editor)."""
    global _background_throttling
    _background_throttling = bool(enabled)


def background_throttling_enabled() -> bool:
    """True when desktop-friendly CPU throttling is active (Qt Editor), False for max-performance CLI runs."""
    return _background_throttling


def _env_thread_override() -> Optional[int]:
    raw = os.environ.get(THREADS_ENV_VAR, "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def total_memory_gib() -> Optional[float]:
    """ total physical RAM of the machine in GiB, or None if it cannot be determined """
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys / float(1024 ** 3)
        except Exception:
            return None
        return None
    try:
        with open("/proc/meminfo", encoding="ascii", errors="ignore") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return kib / float(1024 ** 2)
    except (OSError, ValueError, IndexError):
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / float(1024 ** 3)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def low_memory_machine() -> bool:
    """ True on machines with <= 8.5 GiB RAM (or when ULTRASTAR_PITCH_LOW_MEMORY=1) """
    env = os.environ.get(LOW_MEMORY_ENV_VAR, "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    mem = total_memory_gib()
    return mem is not None and mem <= LOW_MEMORY_GIB


def default_cpu_threads() -> int:
    """ responsive CPU thread budget for ONNX Runtime and SciPy FFT when desktop throttling is active:
        uses half the logical cores (capped at 8, at least 1) so the OS desktop, audio playback and
        Qt GUI never freeze """
    env_val = _env_thread_override()
    if env_val is not None:
        return env_val
    n_cpus = os.cpu_count() or 2
    return min(8, max(1, n_cpus // 2))


def fft_cpu_workers() -> int:
    """ SciPy FFT worker count: throttled in the Qt Editor, full CPU cores in the CLI (M1) """
    env_val = _env_thread_override()
    if env_val is not None:
        return env_val
    if _background_throttling:
        return default_cpu_threads()
    return os.cpu_count() or 1


def configure_session_options(options, *, num_threads: int = 0, low_memory: Optional[bool] = None) -> None:
    """ configure an onnxruntime.SessionOptions:
        - CLI (background_throttling=False): full ONNX Runtime CPU speed (unless ULTRASTAR_PITCH_THREADS
          or low_memory_machine() requests memory-arena trimming).
        - Qt Editor (background_throttling=True): bounded CPU threads, sequential execution, no busy-spin
          waiting, and no persistent CPU memory arena so the desktop and audio stay responsive. """
    options.log_severity_level = 3
    throttled = _background_throttling
    env_threads = _env_thread_override()
    if num_threads > 0:
        options.intra_op_num_threads = num_threads
    elif env_threads is not None:
        options.intra_op_num_threads = env_threads
    elif throttled:
        options.intra_op_num_threads = default_cpu_threads()

    if throttled:
        if hasattr(options, "inter_op_num_threads"):
            options.inter_op_num_threads = 1
        if hasattr(options, "execution_mode"):
            try:
                import onnxruntime as ort
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            except Exception:
                pass
        if hasattr(options, "add_session_config_entry"):
            try:
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                pass

    trim_arena = (throttled or low_memory_machine()) if low_memory is None else bool(low_memory)
    if trim_arena:
        options.enable_mem_pattern = False
        if hasattr(options, "enable_cpu_mem_arena"):
            options.enable_cpu_mem_arena = False


def release_memory() -> None:
    """ run garbage collection and ask Linux glibc to return freed ONNX/NumPy heap pages to the OS """
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def gpu_available() -> bool:
    """ the installed package can use a graphics card with CUDA (whether driver, CUDA and cuDNN are there shows only when a
        model is loaded) """
    import onnxruntime as ort  # imported here, so the module stays cheap to import
    return CUDA in ort.get_available_providers()


def gpu_in_use() -> bool:
    """ the large models run on a graphics card, with CUDA or because the user has switched it on (webgpu.py) """
    from . import webgpu  # imported here, it needs this module
    return gpu_available() or webgpu.in_use()


def on_gpu() -> bool:
    """ where the large models run: with CUDA like the one that was loaded last, before the first one what the package can
        use """
    return gpu_in_use() if _model_on_gpu is None or not gpu_available() else _model_on_gpu


def default_providers(model_path: Optional[str] = None) -> List[str]:
    """ the graphics card where the package can use one (CUDA) or where the user has switched it on for this model file
        (webgpu.py), else the CPU (which prints a warning when it is asked for CUDA) """
    from . import webgpu
    if gpu_available():
        return [CUDA, CPU]
    return [WEBGPU, CPU] if model_path and webgpu.covers(model_path) else [CPU]


def make_session(model_path: str, options, providers: Sequence):
    """ the InferenceSession of a model for these providers """
    import onnxruntime as ort
    if WEBGPU in providers:
        from . import webgpu
        return webgpu.session(model_path, options)
    return ort.InferenceSession(model_path, options, providers=providers)


def log_device(logger, model_name: str, session, requested: Sequence) -> None:
    """ log where a model runs (and keep it for on_gpu); a warning only if the graphics card was asked for and is not
        used """
    global _model_on_gpu
    active = session.get_providers()
    _model_on_gpu = CUDA in active
    names = [p if isinstance(p, str) else p[0] for p in requested]
    if CUDA in names and CUDA not in active:
        logger.warning("ONNX Runtime uses only the CPU for %s, %s could not be activated (NVIDIA driver, CUDA and cuDNN "
                       "installed?); active providers: %s", model_name, CUDA, active)
    else:
        logger.info("ONNX Runtime providers for %s: %s", model_name, active)


def package_conflict() -> Optional[str]:
    """ what to do if both packages are installed, else None. pip leaves both behind when it updates version 2.0 or 2.1,
        which depended on onnxruntime-gpu: the files of the package installed last win (the graphics card is not used any
        more), and removing only one of them deletes files the other one needs """
    if getattr(sys, "frozen", False):
        return None
    try:
        folders = {str(importlib.metadata.distribution(name).locate_file("")) for name in PACKAGES}
    except importlib.metadata.PackageNotFoundError:
        return None
    if len(folders) > 1:            # one on top of the other (uv run --with onnxruntime-gpu), nothing is overwritten
        return None
    return ("the packages onnxruntime and onnxruntime-gpu are both installed and overwrite each other. With pip: remove "
            "both (pip uninstall -y onnxruntime onnxruntime-gpu), then install the one you need (pip install "
            "onnxruntime-gpu for an NVIDIA graphics card, else pip install onnxruntime). With uv: see \"NVIDIA graphics "
            "card\" in the README")
