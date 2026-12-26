"""the runtime hook of the linux binary (.github/scripts/system_libraries.py): which C++ library the program loads"""

import importlib.util
import os
import sys

import pytest

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "scripts", "system_libraries.py")


@pytest.fixture
def hook(monkeypatch, tmp_path):
    """the hook, and a function that makes a library with these interface versions in a folder"""
    spec = importlib.util.spec_from_file_location("system_libraries", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)                 # does nothing outside of a binary
    loaded = []
    monkeypatch.setattr(module.ctypes, "CDLL", loaded.append)

    def library(folder, *versions):
        (tmp_path / folder).mkdir(exist_ok=True)
        content = b"\x7fELF" + b"".join(b"\0" + version.encode() for version in versions) + b"\0end"
        (tmp_path / folder / "libstdc++.so.6").write_bytes(content)
        return str(tmp_path / folder)
    monkeypatch.setattr(sys, "_MEIPASS", library("program", "GLIBCXX_3.4", "GLIBCXX_3.4.9", "GLIBCXX_3.4.25"), raising=False)
    return module, library, loaded


@pytest.mark.parametrize("versions, newer", [
    (("GLIBCXX_3.4.9", "GLIBCXX_3.4.30", "GLIBCXX_3.4.4"), True), (("GLIBCXX_3.4.25",), False), (("GLIBCXX_3.4.9",), False),
    (("CXXABI_1.3.99", "GLIBCXX_3.4.30_DEBUG", "GLIBCXX_DEBUG_9.9"), False), ((), False)])
def test_the_library_of_the_system_only_if_it_is_newer(hook, versions, newer):
    """numbers, not letters: 3.4.30 is newer than 3.4.9, and only the interface with this name counts"""
    module, library, loaded = hook
    folder = library("system", *versions)
    path = os.path.join(folder, "libstdc++.so.6") if newer else ""
    assert module.prefer_system("libstdc++.so.6", b"GLIBCXX", [folder]) == path and loaded == ([path] if newer else [])


def test_no_library_or_one_for_another_processor(hook, monkeypatch, tmp_path):
    module, library, loaded = hook
    assert module.prefer_system("libstdc++.so.6", b"GLIBCXX", [str(tmp_path / "missing")]) == "" and not loaded
    other, right = library("other", "GLIBCXX_3.4.30"), library("right", "GLIBCXX_3.4.31")

    def load(path):
        if path.startswith(other):
            raise OSError("wrong ELF class")
        loaded.append(path)
    monkeypatch.setattr(module.ctypes, "CDLL", load)
    path = os.path.join(right, "libstdc++.so.6")
    assert module.prefer_system("libstdc++.so.6", b"GLIBCXX", [other, right]) == path and loaded == [path]


def test_nothing_is_loaded_twice(hook):
    """the first folder that has a newer one is enough"""
    module, library, loaded = hook
    folders = [library("one", "GLIBCXX_3.4.30"), library("two", "GLIBCXX_3.4.35")]
    module.prefer_system("libstdc++.so.6", b"GLIBCXX", folders)
    assert loaded == [os.path.join(folders[0], "libstdc++.so.6")]


def test_the_binary_runs_the_hook():
    with open(os.path.join(os.path.dirname(PATH), "..", "..", "setup.spec"), encoding="utf-8") as file:
        text = file.read()
    assert '"system_libraries.py"' in text and "runtime_hooks=HOOKS" in text
