#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          model_files.py
@brief         locate the optional (large) onnx models, which are not shipped with the package
@author        paradigm
"""

import logging
import os
import sys
from typing import List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

# environment variables and file names of the optional models
VOCAL_MODEL_ENV_VAR = "ULTRASTAR_PITCH_VOCAL_MODEL"
# the vocal separation: SC-Former Small (dev/export_scformer_vocals.py, release models-v4). The Demucs files of
# earlier versions are still used when the new file is missing: the one without STFT (versions 2.1 and 2.2, release
# models-v3), then the one with the STFT inside (version 2.0, release models-v1). A file name never changes its
# content: every version checks the checksum of the names it knows.
VOCAL_MODEL_FILE_NAME = "scformer_vocals_2026_12_25.onnx"
VOCAL_MODEL_FILE_NAME_V3 = "htdemucs_vocals_nostft_2026_12_15.onnx"
VOCAL_MODEL_FILE_NAME_V1 = "htdemucs_vocals.onnx"
VOCAL_MODEL_FILE_NAMES = (VOCAL_MODEL_FILE_NAME, VOCAL_MODEL_FILE_NAME_V3, VOCAL_MODEL_FILE_NAME_V1)
RMVPE_MODEL_ENV_VAR = "ULTRASTAR_PITCH_RMVPE_MODEL"
RMVPE_MODEL_FILE_NAME = "rmvpe.onnx"
# character CTC model of the automatic timing (release models-v3), with its sidecar <name>.json
CTC_MODEL_ENV_VAR = "ULTRASTAR_PITCH_CTC_MODEL"
CTC_MODEL_FILE_NAME = "ctc_lyrics_2026_12_14.onnx"


def user_model_dir() -> str:
    """ folder for downloaded models: %LOCALAPPDATA%/ultrastar_pitch or ~/.local/share/ultrastar_pitch """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "ultrastar_pitch")


def model_candidates(file_name: str) -> List[str]:
    """ places a model file is looked for, in this order: folder of the executable (pyinstaller),
        user data folder, models/ folder next to the source tree (development) """
    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(sys.executable), file_name))
    candidates.append(os.path.join(user_model_dir(), file_name))
    candidates.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", file_name))
    return candidates


def find_model(file_names: Union[str, Sequence[str]], env_var: str) -> Optional[str]:
    """ path of the model or None: the environment variable wins, then the candidate folders
        (all file names in the first folder, then the next folder) """
    from_env = os.environ.get(env_var)
    if from_env:
        if os.path.isfile(from_env):
            return from_env
        logger.warning("%s points to a missing file: %s", env_var, from_env)
    names = [file_names] if isinstance(file_names, str) else list(file_names)
    per_name = [model_candidates(name) for name in names]
    for folder_idx in range(len(per_name[0])):
        for candidates in per_name:
            if os.path.isfile(candidates[folder_idx]):
                return candidates[folder_idx]
    return None
