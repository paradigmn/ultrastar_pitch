#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          model_download.py
@brief         download the optional onnx models from the GitHub pre-releases "models-v1" and "models-v3"
@author        paradigm

The files are written to the user data folder (see model_files.user_model_dir), where the
pipeline finds them without any configuration. Every file is checked against its SHA-256
checksum before it replaces an existing file; a file that is already present and correct is
not downloaded again.

The vocal model is htdemucs_vocals_nostft_2026_12_15.onnx of the release models-v3: the network of
htdemucs_vocals_fp16.onnx (models-v1) without the STFT, which vocal_separator.py computes with numpy
(91 instead of 154 MB). The files of models-v1 stay unchanged for older versions, which check their
checksums: ultrastar_pitch 2.0.0 downloads the float32 file htdemucs_vocals.onnx, later 2.0 versions
htdemucs_vocals_fp16.onnx saved as htdemucs_vocals.onnx. An installed htdemucs_vocals.onnx is still used
when the new file is missing.
"""

import hashlib
import logging
import os
import tempfile
import urllib.request
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from .model_files import CTC_MODEL_FILE_NAME, RMVPE_MODEL_FILE_NAME, VOCAL_MODEL_FILE_NAME, user_model_dir
from .version import __version__

logger = logging.getLogger(__name__)

RELEASE_URL = "https://github.com/paradigmn/ultrastar_pitch/releases/download/"


class ModelFile(NamedTuple):
    file_name: str
    sha256: str
    size: int
    description: str
    asset: str = ""             # name of the file in the release, if it differs from file_name
    release: str = "models-v1"  # tag of the release that holds the file


# the files of every optional model (the first one is the model, the others belong next to it)
MODELS: Dict[str, Tuple[ModelFile, ...]] = {
    "rmvpe": (ModelFile(
        RMVPE_MODEL_FILE_NAME,
        "648e1a7bf3795f39498841d35c2a100ab4997c045e7d5ed555b02aef0f3dfa32",
        185845903,
        "RMVPE pitch model (better pitch detection, needed by the automatic timing)",
    ),),
    "vocals": (ModelFile(
        VOCAL_MODEL_FILE_NAME,
        "66a5bf41101b097f2e1041bcd90eac16929ec10b776485b5f7a84dcc0c4570bf",
        90652467,
        "Demucs vocal separation model (option -s, needed by the automatic timing)",
        release="models-v3",
    ),),
    "lyrics": (ModelFile(
        CTC_MODEL_FILE_NAME,
        "f826070a56bb81e9cf8e056ad12ac9f0ad3d378aac460b6d905bac25a6df51de",
        189257043,
        "lyrics alignment model (automatic timing, option --lyrics)",
        release="models-v3",
    ), ModelFile(
        CTC_MODEL_FILE_NAME + ".json",
        "61e0ad4feb6ee145080969ccc39495904154a3edcd015bb10b84841df33a16d3",
        972,
        "characters of the lyrics alignment model",
        release="models-v3",
    )),
}


class ModelDownloadError(Exception):
    """ the download failed or the downloaded file has the wrong checksum """


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_installed(model: ModelFile, target_dir: str) -> bool:
    path = os.path.join(target_dir, model.file_name)
    return os.path.isfile(path) and os.path.getsize(path) == model.size and file_sha256(path) == model.sha256


def is_installed(name: str, target_dir: Optional[str] = None) -> bool:
    """ True, if all files of the model are in the target folder with the expected size and checksum """
    return all(_file_installed(model, target_dir or user_model_dir()) for model in MODELS[name])


def download_model(
    name: str,
    target_dir: Optional[str] = None,
    progress: Optional[Callable[[str, int, int], None]] = None,
    base_url: str = RELEASE_URL,
    timeout: float = 60.0,
) -> str:
    """ download one model ("rmvpe", "vocals" or "lyrics") into target_dir (default: user data folder)
        and return the path of the model file. progress(file_name, bytes_done, bytes_total) is called
        while loading """
    if name not in MODELS:
        raise ValueError("unknown model {0!r}, expected one of {1}".format(name, ", ".join(MODELS)))
    target_dir = target_dir or user_model_dir()
    os.makedirs(target_dir, exist_ok=True)
    paths = [_download_file(model, target_dir, progress, base_url, timeout) for model in MODELS[name]]
    return paths[0]


def _download_file(
    model: ModelFile,
    target_dir: str,
    progress: Optional[Callable[[str, int, int], None]],
    base_url: str,
    timeout: float,
) -> str:
    """ one file of a model (see download_model) """
    target = os.path.join(target_dir, model.file_name)
    if _file_installed(model, target_dir):
        logger.info("%s is already installed: %s", model.file_name, target)
        if progress:
            progress(model.file_name, model.size, model.size)
        return target
    url = base_url + model.release + "/" + (model.asset or model.file_name)
    request = urllib.request.Request(url, headers={"User-Agent": "ultrastar_pitch/" + __version__})
    # load into a temporary file in the target folder, so the final rename is atomic
    fd, tmp_path = tempfile.mkstemp(prefix=model.file_name + ".", suffix=".part", dir=target_dir)
    digest = hashlib.sha256()
    done = 0
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=timeout) as response:
            total = int(response.headers.get("Content-Length") or model.size)
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(model.file_name, done, total)
        if digest.hexdigest() != model.sha256:
            raise ModelDownloadError(
                "checksum mismatch for {0} (got {1}), the download is corrupt".format(model.file_name, digest.hexdigest())
            )
        os.replace(tmp_path, target)
    except ModelDownloadError:
        raise
    except Exception as err:
        raise ModelDownloadError("download of {0} failed: {1}".format(url, err)) from err
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    logger.info("downloaded %s (%d bytes) to %s", model.file_name, done, target)
    return target


def download_models(
    names: List[str],
    target_dir: Optional[str] = None,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> List[str]:
    """ download several models, see download_model """
    return [download_model(name, target_dir, progress) for name in names]
