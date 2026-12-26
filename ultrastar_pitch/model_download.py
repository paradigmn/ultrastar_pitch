#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          model_download.py
@brief         download the optional onnx models from the GitHub pre-releases "models-v1", "models-v3" and "models-v4"
@author        paradigm

The files are written to the user data folder (see model_files.user_model_dir), where the
pipeline finds them without any configuration. Every file is checked against its SHA-256
checksum before it replaces an existing file; a file that is already present and correct is
not downloaded again.

The vocal model is scformer_vocals_2026_12_25.onnx of the release models-v4 (SC-Former Small, 32 MB). It
replaces the Demucs models of earlier versions, whose files stay in their releases, because these versions
download them and check their checksums: 2.1 and 2.2 use htdemucs_vocals_nostft_2026_12_15.onnx (models-v3),
2.0.0 the float32 file htdemucs_vocals.onnx (models-v1), which later 2.0 versions fill with
htdemucs_vocals_fp16.onnx. An installed Demucs file is still used when the new file is missing.

Files of earlier versions are never deleted on their own: obsolete_files lists the ones the current models
replace (and leftovers of interrupted downloads), the GUI and --remove-old-models delete them after a question.
"""

import hashlib
import logging
import os
import re
import tempfile
import time
import urllib.request
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from .model_files import (
    CTC_MODEL_ENV_VAR,
    CTC_MODEL_FILE_NAME,
    RMVPE_MODEL_ENV_VAR,
    RMVPE_MODEL_FILE_NAME,
    VOCAL_MODEL_ENV_VAR,
    VOCAL_MODEL_FILE_NAME,
    VOCAL_MODEL_FILE_NAME_V1,
    VOCAL_MODEL_FILE_NAME_V3,
    user_model_dir,
)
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
        "750aad8bf0a6213895a9f70a63b640ef242542399fa2b04e4424be934b4c51da",
        31843696,
        "SC-Former vocal separation model (option -s, needed by the automatic timing)",
        release="models-v4",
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
    download_file(url, target, model.sha256, model.size,
                  progress and (lambda done, total: progress(model.file_name, done, total)), timeout)
    return target


def download_file(url: str, target: str, sha256: str, size: int, progress: Optional[Callable[[int, int], None]] = None,
                  timeout: float = 60.0) -> None:
    """ download a file with a known checksum. progress(bytes_done, bytes_total) is called while loading. After an error or
        a cancel nothing is left behind, and an older file stays as it is """
    name = os.path.basename(target)
    request = urllib.request.Request(url, headers={"User-Agent": "ultrastar_pitch/" + __version__})
    # load into a temporary file in the target folder, so the final rename is atomic
    fd, tmp_path = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=os.path.dirname(target))
    digest = hashlib.sha256()
    done = 0
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=timeout) as response:
            total = int(response.headers.get("Content-Length") or size)
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if digest.hexdigest() != sha256:
            raise ModelDownloadError(
                "checksum mismatch for {0} (got {1}), the download is corrupt".format(name, digest.hexdigest())
            )
        os.replace(tmp_path, target)
    except ModelDownloadError:
        raise
    except Exception as err:
        raise ModelDownloadError("download of {0} failed: {1}".format(url, err)) from err
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    logger.info("downloaded %s (%d bytes) to %s", name, done, target)


def download_models(
    names: List[str],
    target_dir: Optional[str] = None,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> List[str]:
    """ download several models, see download_model """
    return [download_model(name, target_dir, progress) for name in names]


class ReplacedFile(NamedTuple):
    """ a file that earlier versions downloaded into the user data folder; it is obsolete once the current files of
        its model are installed in the same folder. The versions named here still use it (and download it again) """
    file_name: str
    model: str
    versions: str


REPLACED_FILES: Tuple[ReplacedFile, ...] = (
    ReplacedFile(VOCAL_MODEL_FILE_NAME_V1, "vocals", "2.0"),
    ReplacedFile(VOCAL_MODEL_FILE_NAME_V3, "vocals", "2.1 and 2.2"),
)
# a leftover <file name>.<random>.part of an interrupted download counts as obsolete after this time; a running
# download keeps its file
PART_FILE_MIN_AGE_S = 3600.0


def _downloaded_names() -> List[str]:
    """ names of all files this and earlier versions download """
    names = {model.file_name for files in MODELS.values() for model in files}
    names.update(file.file_name for file in REPLACED_FILES)
    names.add(RMVPE_MODEL_FILE_NAME)
    return sorted(names)


def obsolete_files(target_dir: Optional[str] = None, now: Optional[float] = None) -> List[Tuple[str, int]]:
    """ (path, size) of the files in the user data folder that no model of this version needs: files of earlier
        versions whose replacement is installed (REPLACED_FILES), and leftovers of interrupted downloads older than
        PART_FILE_MIN_AGE_S. Nothing else is listed: no other file of the folder, no file outside it and no file
        that the environment variable of a model points to """
    target_dir = target_dir or user_model_dir()
    if not os.path.isdir(target_dir):
        return []
    in_use = {
        os.path.normcase(os.path.realpath(os.environ[var]))
        for var in (VOCAL_MODEL_ENV_VAR, RMVPE_MODEL_ENV_VAR, CTC_MODEL_ENV_VAR)
        if os.environ.get(var)
    }
    now = time.time() if now is None else now
    names = [
        file.file_name for file in REPLACED_FILES
        if os.path.isfile(os.path.join(target_dir, file.file_name)) and is_installed(file.model, target_dir)
    ]
    known = "|".join([*map(re.escape, _downloaded_names()), r"webgpu-[\d.]+\.whl"])     # the last: webgpu.py
    part_file = re.compile(r"^(?:{0})\.[A-Za-z0-9_]+\.part$".format(known))
    for name in sorted(os.listdir(target_dir)):
        path = os.path.join(target_dir, name)
        if part_file.match(name) and os.path.isfile(path) and now - os.path.getmtime(path) >= PART_FILE_MIN_AGE_S:
            names.append(name)
    files = []
    for name in names:
        path = os.path.join(target_dir, name)
        if os.path.normcase(os.path.realpath(path)) not in in_use:
            files.append((path, os.path.getsize(path)))
    return files


def newer_model(path: Optional[str]) -> Optional[ModelFile]:
    """ the file of this version if path is the one of an earlier version in the user data folder: it is in use because
        its replacement isn't downloaded yet. None for all other files, also if an environment variable points to path """
    for file in REPLACED_FILES:
        if path == os.path.join(user_model_dir(), file.file_name) and path != os.environ.get(VOCAL_MODEL_ENV_VAR):
            return MODELS[file.model][0]
    return None


def describe_obsolete(files: List[Tuple[str, int]]) -> Tuple[List[str], Optional[str]]:
    """ one line per file of obsolete_files, and a note about the earlier versions that still use one of them """
    lines = []
    for path, size in files:
        name = os.path.basename(path)
        kind = ", interrupted download" if name.endswith(".part") else ""
        megabytes = "{0:.0f} MB".format(size / 1e6) if size >= 5e5 else "< 1 MB"
        lines.append("{0} ({1}{2})".format(name, megabytes, kind))
    found = {os.path.basename(path) for path, _ in files}
    old = ["{0} (version {1})".format(file.file_name, file.versions) for file in REPLACED_FILES if file.file_name in found]
    again = "it" if len(old) == 1 else "them"
    return lines, "earlier versions still use {0} and would download {1} again".format(" and ".join(old), again) if old else None


def remove_files(paths: List[str]) -> List[Tuple[str, str]]:
    """ delete the files (from obsolete_files) and return the failures as (path, error) """
    failures = []
    for path in paths:
        try:
            os.remove(path)
            logger.info("removed %s", path)
        except OSError as err:
            failures.append((path, str(err)))
    return failures
