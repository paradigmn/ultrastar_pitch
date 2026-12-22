#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          __init__.py
@brief         wrapper module for importing submodules
@author        paradigm
"""

import os

# the telemetry of ONNX Runtime is on by default in its official builds (Privacy.md in its package). It reads this switch
# when it is loaded, so it has to be set before the imports below; a value set by the user stays
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from .project_parser import ProjectParser
from .audio_preprocessor import AudioPreprocessor
from .pitch_classifier import PitchClassifier
from .stochastic_postprocessor import StochasticPostprocessor
from .detection_pipeline import DetectionPipeline
from .vocal_separator import VocalSeparator
