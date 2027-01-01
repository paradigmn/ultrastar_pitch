#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qt (PySide6-Essentials) Song Editor package for ultrastar_pitch.

Kept strictly lazy-loaded so CLI and Python API consumers can install and run
`ultrastar-pitch` without installing PySide6-Essentials or miniaudio.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence

GUI_INSTALL_HINT = (
    "the graphical editor requires the optional 'gui' dependencies (PySide6-Essentials, miniaudio). "
    "Install them with: pip install \"ultrastar-pitch[gui]\" (or: uv sync --extra gui)"
)


class GuiDependencyError(RuntimeError):
    """Raised when launching the GUI without the optional [gui] dependencies installed."""


def _import_window_module():
    try:
        from . import window
    except ModuleNotFoundError as err:
        if err.name and (err.name == "PySide6" or err.name.startswith("PySide6.")):
            raise GuiDependencyError(GUI_INSTALL_HINT) from err
        raise
    except ImportError as err:
        if err.name and (err.name == "PySide6" or err.name.startswith("PySide6.")):
            raise GuiDependencyError(
                f"could not load PySide6 ({err}). If the optional GUI extra is not installed: {GUI_INSTALL_HINT}"
            ) from err
        raise
    return window


def launch_editor(
    detection_pipeline=None,
    initial_file: Optional[str] = None,
    screenshot_dir: Optional[str] = None,
) -> int:
    """Launch the Qt Song Editor window and run the Qt event loop."""
    window_mod = _import_window_module()
    return window_mod.launch_editor(
        detection_pipeline=detection_pipeline,
        initial_file=initial_file,
        screenshot_dir=screenshot_dir,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone entry point for `ultrastar-pitch-gui` and `python -m ultrastar_pitch.editor`."""
    try:
        window_mod = _import_window_module()
    except GuiDependencyError as err:
        sys.exit(f"error: {err}")
    return window_mod.main(argv)


__all__ = ["GUI_INSTALL_HINT", "GuiDependencyError", "launch_editor", "main"]
