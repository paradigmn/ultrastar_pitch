#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          locked_version.py
@brief         print the version uv.lock pins for a package under the running interpreter
@author        paradigm

    python .github/scripts/locked_version.py uv.lock onnxruntime-gpu

The builds and the tests install the CPU package onnxruntime in the version uv.lock pins for onnxruntime-gpu. Needs
the packaging module (installed with pyinstaller and with pytest), with Python 3.10 also tomli (installed with pytest).
"""

import sys

from packaging.markers import Marker

try:
    import tomllib
except ImportError:                 # Python 3.10
    import tomli as tomllib


def locked_versions(lock_path, package):
    """ the versions of the package whose resolution markers match the running interpreter """
    with open(lock_path, "rb") as handle:
        lock = tomllib.load(handle)
    return sorted({entry["version"] for entry in lock["package"]
                   if entry["name"] == package and "version" in entry
                   and (not entry.get("resolution-markers")
                        or any(Marker(marker).evaluate() for marker in entry["resolution-markers"]))})


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: locked_version.py UV_LOCK PACKAGE")
    versions = locked_versions(sys.argv[1], sys.argv[2])
    if len(versions) != 1:
        sys.exit("expected one locked version of {0} for this interpreter, found {1}".format(sys.argv[2], versions))
    print(versions[0])


if __name__ == "__main__":
    main()
