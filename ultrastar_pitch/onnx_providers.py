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

import importlib.metadata
import sys
from typing import List, Optional, Sequence

CUDA = "CUDAExecutionProvider"
WEBGPU = "WebGpuExecutionProvider"
CPU = "CPUExecutionProvider"
PACKAGES = ("onnxruntime", "onnxruntime-gpu")
_model_on_gpu = None  # type: Optional[bool]        # where the model that was loaded last runs, see log_device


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
