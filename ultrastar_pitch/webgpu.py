#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          webgpu.py
@brief         the large networks on graphics cards of any make, with the WebGPU plugin of ONNX Runtime
@author        paradigm

The package onnxruntime computes on the CPU. With Microsoft's plugin onnxruntime-ep-webgpu (MIT license, a beta version) it
can use graphics cards of NVIDIA, AMD, Intel and Apple through their normal driver (Direct3D 12, Vulkan, Metal), without
CUDA. The plugin is not a part of ultrastar_pitch: it is downloaded from PyPI when the user asks for the test of the
graphics card (webgpu_check.py), and it is used only if the user agrees after that test. From then on
  - the model files that were tested run on the graphics card (vocal separation, RMVPE, lyrics alignment; the small networks
    would gain less than two seconds per song), until the user switches it off. The CPU computes again if something is not
    as it was in the test: the versions of ONNX Runtime and of the plugin, the graphics card, a model file;
  - if the graphics card fails while a song is computed, the CPU goes on with it (CardSession).
"""

import contextlib
import csv
import json
import logging
import os
import platform
import re
import sys
import sysconfig
import tempfile
import zipfile
from typing import Callable, Dict, NamedTuple, Optional, Sequence

import numpy as np

from .model_download import ModelDownloadError, download_file
from .model_files import user_model_dir
from .onnx_providers import CPU, WEBGPU, gpu_available

logger = logging.getLogger(__name__)

VERSION = "0.6.0"                           # of the plugin; a newer one gets its own folder, nothing removes the old one yet
MIN_ONNXRUNTIME = (1, 24, 4)                # the plugin needs this version or a newer one
STATE_FILE = "graphics_card.json"           # in the user data folder: what was tested, only while it is switched on
PACKAGE = "onnxruntime_ep_webgpu"           # folder of the plugin in its package


class Plugin(NamedTuple):
    """ the package of the plugin for one system, on PyPI """
    path: str
    sha256: str
    size: int


PYPI = "https://files.pythonhosted.org/packages/"
PLUGINS: Dict[str, Plugin] = {
    "windows-x86_64": Plugin(
        "0e/12/25312b2220bdf969a6cdc937e0faad9d6456cadbd602e88bced36f1011af/onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64.whl",
        "00853e242f74f4b9072e1620bce9222547c2f988265eb674b5749680c8d62fb9", 18122790),
    "windows-arm64": Plugin(
        "22/bf/4633c7635bdc690ac881ac6a7ae56975721753aad3742d2b5a750d77575f/onnxruntime_ep_webgpu-0.6.0-py3-none-win_arm64.whl",
        "f7a32f04edd5cb9d2b43f60f64d6f186ac93f32029b066f243c04b6e4bac24a3", 18903622),
    "linux-x86_64": Plugin(
        "98/57/656e7b4071d754674fc9f749bcd9dc0229efc685b084ca71932a34d7cad4/"
        "onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_x86_64.whl",
        "791d991f2779ae23cdd273d4689413e798080cfa4b736012ec53da8cd14a7c79", 7244584),
    "linux-arm64": Plugin(
        "0b/03/9386f307447c5805774f8a870bd1eb0e853db0848a3213d419e17f6f113c/"
        "onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_aarch64.whl",
        "974d8d2cdc280bdb962ef19a306e5bd98ed17bfdfd40c8f540010fb48283740a", 6404194),
    "macos-arm64": Plugin(
        "b7/36/87398c782af00f7f49efbff0b2e17f650b22788939e9b440a3e576ff73db/"
        "onnxruntime_ep_webgpu-0.6.0-py3-none-macosx_14_0_universal2.whl",
        "a4cb7f57f74dcebf6b420413dbc6c7624fa8153ff546dbff2a21109935274cc5", 5069045),
}
LIBRARIES = {"windows": "onnxruntime_providers_webgpu.dll", "linux": "libonnxruntime_providers_webgpu.so",
             "macos": "libonnxruntime_providers_webgpu.dylib"}
VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel", 0x106B: "Apple", 0x5143: "Qualcomm"}
# layers of the tested networks that stay on the CPU: a recurrent layer is computed step by step on the graphics card, RMVPE
# took ten times as long with it
CPU_NODES = "/net/fc/fc.0/gru/GRU"

OFF, ON, CHANGED = "off", "on", "changed"

# None in the program. In the process of the test (webgpu_check.py): which of the two computes, whatever the state says, and an
# error of the graphics card is raised, because it is what the test looks for
testing = None  # type: Optional[bool]
_device = None                              # the graphics card, once the plugin is loaded
_failure = None  # type: Optional[str]      # why the graphics card isn't used any more until the next start


class CardError(Exception):
    """ the graphics card can't be used """


def short_message(problem: object) -> str:
    """ what ONNX Runtime says about a problem, without the place in its source code ("/a/b.cc:302 name(...) x == y was
        false. No supported adapters") and without the steps that led to it (" - While validating ...") """
    text = " ".join(str(problem).split()).rsplit(" was false. ", 1)[-1].split(" - While ", 1)[0]
    text = re.sub(r"\[ONNXRuntimeError\] : \d+ : \w+ : ", "", text) or type(problem).__name__
    if len(text) > 300:
        text = "... " + text[-300:].split(" ", 1)[-1]
    if re.search("invalid buffer|out ?of ?memory", text, re.IGNORECASE):    # a buffer is invalid if it got no memory
        text = "probably not enough free graphics memory ({0})".format(text)
    return text


# --------------------------------------------------------------------------- #
# the plugin
# --------------------------------------------------------------------------- #
def system() -> str:
    """ "windows-x86_64", "linux-arm64", ...: what this Python was built for """
    name = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    # a computer with an ARM processor also runs Python for x64, which then needs the plugin for x64
    machine = sysconfig.get_platform().rsplit("-", 1)[-1] if name == "windows" else platform.machine()
    return name + "-" + {"amd64": "x86_64", "aarch64": "arm64"}.get(machine.lower(), machine.lower())


def unsupported() -> Optional[str]:
    """ why a test makes no sense with this installation, else None """
    import onnxruntime as ort  # imported here, so the module stays cheap to import
    if gpu_available():
        return ("This installation has the package onnxruntime-gpu: it computes on NVIDIA graphics cards with CUDA, which is "
                "faster than what this test is about.")
    if system() not in PLUGINS:
        return "There is no plugin of ONNX Runtime for the graphics card on this system ({0}).".format(system())
    if tuple(int(x) for x in re.findall(r"\d+", ort.__version__)[:3]) < MIN_ONNXRUNTIME:
        return ("The graphics card needs ONNX Runtime {0} or newer, installed is {1}. Newer versions need Python 3.11 or "
                "newer.".format(".".join(map(str, MIN_ONNXRUNTIME)), ort.__version__))
    return None


def plugin_dir() -> str:
    """ the folder of the plugin in the user data folder """
    return os.path.join(user_model_dir(), "webgpu-" + VERSION)


def is_downloaded() -> bool:
    """ True if all files of the plugin are there with their size (RECORD is the list of files of its package). An
        incomplete plugin is not loaded: without some of its files the driver interface ends the whole program """
    try:
        with open(os.path.join(plugin_dir(), "RECORD"), encoding="utf-8", newline="") as file:
            for name, _, size in csv.reader(file):
                folder, _, rest = name.partition("/")
                if (folder == PACKAGE and not name.endswith(".py")
                        and os.path.getsize(os.path.join(plugin_dir(), *rest.split("/"))) != int(size)):
                    return False
    except (OSError, ValueError):
        return False
    return True


def download(progress: Optional[Callable[[int, int], None]] = None) -> None:
    """ the plugin for this system, unless it is there. progress(bytes_done, bytes_total) is called while loading. The files
        keep their places next to each other: on windows the plugin looks for the others beside itself """
    if is_downloaded():
        return
    plugin, folder = PLUGINS[system()], plugin_dir()
    wheel = folder + ".whl"
    try:
        os.makedirs(user_model_dir(), exist_ok=True)
        download_file(PYPI + plugin.path, wheel, plugin.sha256, plugin.size, progress)
        with zipfile.ZipFile(wheel) as archive:
            files = {}
            for name in archive.namelist():
                top, _, rest = name.partition("/")
                if name.endswith("/"):
                    continue
                if top == PACKAGE and not name.endswith(".py"):
                    files[rest] = name
                elif "/licenses/" in name or rest == "RECORD":
                    files[name.rsplit("/", 1)[-1]] = name
            for target in sorted(files, key=lambda target: target == "RECORD"):     # last: now everything is there
                path = os.path.join(folder, *target.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as file:
                    file.write(archive.read(files[target]))
    except (OSError, zipfile.BadZipFile) as err:
        raise ModelDownloadError("can't unpack the plugin into {0}: {1}".format(folder, err)) from err
    finally:
        if os.path.exists(wheel):
            os.remove(wheel)


def card():
    """ the graphics card; loads the plugin (once per process), CardError or an exception of ONNX Runtime if that fails """
    global _device
    if _device is None:
        import onnxruntime as ort
        if not is_downloaded():
            raise CardError("the plugin is missing or not complete")
        # linux: without a usable graphics card the software driver of Mesa would compute, far slower than ONNX Runtime does
        # on the CPU. The interface of the drivers reads this variable when it is loaded
        os.environ.setdefault("VK_LOADER_DRIVERS_DISABLE", "*lvp*")
        ort.register_execution_provider_library(PACKAGE, os.path.join(plugin_dir(), LIBRARIES[system().split("-")[0]]))
        devices = [device for device in ort.get_ep_devices() if device.ep_name == WEBGPU]
        if not devices:
            raise CardError("ONNX Runtime finds no graphics card")
        # with two of them the plugin takes the faster one (powerPreference below), not the one built into the processor
        _device = max(devices, key=lambda device: device.device.metadata.get("Discrete") == "1")
    return _device


def card_id() -> str:
    """ maker and model of the graphics card, "10de:1eb0" """
    return "{0:04x}:{1:04x}".format(card().device.vendor_id, card().device.device_id)


def card_name() -> str:
    """ "NVIDIA GeForce RTX 3060" on windows, on the other systems only "NVIDIA graphics card" """
    vendor = VENDORS.get(card().device.vendor_id)
    return card().device.metadata.get("Description") or (vendor + " graphics card" if vendor else "graphics card")


# --------------------------------------------------------------------------- #
# what the user has decided
# --------------------------------------------------------------------------- #
def _state_path() -> str:
    return os.path.join(user_model_dir(), STATE_FILE)


def _state() -> dict:
    try:
        with open(_state_path(), encoding="utf-8") as file:
            state = json.load(file)
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) and isinstance(state.get("models"), dict) else {}


def _versions() -> Dict[str, str]:
    import onnxruntime as ort
    return {"plugin": VERSION, "onnxruntime": ort.__version__}


def _tested(state: dict, model_path: str) -> bool:
    name = os.path.basename(model_path)
    return name in state["models"] and os.path.isfile(model_path) and state["models"][name] == os.path.getsize(model_path)


def switch_on(card_number: str, name: str, model_paths: Sequence[str]) -> None:
    """ these model files run on this graphics card from now on """
    global _failure
    state = dict(_versions(), card=card_number, name=name,
                 models={os.path.basename(path): os.path.getsize(path) for path in model_paths})
    os.makedirs(user_model_dir(), exist_ok=True)
    with open(_state_path(), "w", encoding="utf-8") as file:
        json.dump(state, file, indent=1)
    _failure = None


def switch_off() -> None:
    """ the CPU computes everything from now on; the plugin stays for another test """
    if os.path.exists(_state_path()):
        os.remove(_state_path())


def in_use() -> bool:
    """ the graphics card computes the models that were tested """
    state = _state()
    return bool(state) and _failure is None and all(state.get(key) == value for key, value in _versions().items())


def covers(model_path: str) -> bool:
    """ the graphics card computes this model file """
    return testing if testing is not None else in_use() and _tested(_state(), model_path)


def status(model_paths: Sequence[str] = ()) -> str:
    """ OFF, ON, or CHANGED: the user has switched it on, but at least one of these models runs on the CPU until the next
        test, because something is not as it was in the last one """
    state = _state()
    if not state:
        return OFF
    return ON if in_use() and all(_tested(state, path) for path in model_paths) else CHANGED


def tested_card() -> str:
    """ the name of the graphics card that is switched on """
    return str(_state().get("name") or "graphics card")


def failure() -> Optional[str]:
    """ what went wrong with the graphics card since the start of the program, None if nothing did """
    return _failure


# --------------------------------------------------------------------------- #
# computing
# --------------------------------------------------------------------------- #
def _copy_options(options):
    """ the settings our models use, in an object of its own: one that names the graphics card can't be used for the CPU """
    import onnxruntime as ort
    copy = ort.SessionOptions()
    for name in ("log_severity_level", "enable_mem_pattern", "intra_op_num_threads"):
        setattr(copy, name, getattr(options, name))
    for opt_name in ("enable_cpu_mem_arena", "inter_op_num_threads", "execution_mode"):
        if hasattr(options, opt_name) and hasattr(copy, opt_name):
            setattr(copy, opt_name, getattr(options, opt_name))
    if hasattr(copy, "add_session_config_entry"):
        try:
            copy.add_session_config_entry("session.intra_op.allow_spinning", "0")
            copy.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass
    return copy


@contextlib.contextmanager
def _driver_messages():
    """ what plugin and driver print on the console while they start, notes for developers, goes to the debug log """
    try:
        console = sys.__stderr__.fileno()
        kept = os.dup(console)
    except (AttributeError, OSError, ValueError):       # no console (windows binary)
        yield
        return
    with tempfile.TemporaryFile() as file:
        sys.__stderr__.flush()
        os.dup2(file.fileno(), console)
        try:
            yield
        finally:
            os.dup2(kept, console)
            os.close(kept)
            file.seek(0)
            text = file.read().decode("utf-8", "replace").strip()
            if text:
                logger.debug("graphics driver: %s", text)


def _open(model_path: str, options):
    """ a session on the graphics card, else an exception """
    import onnxruntime as ort
    device = card()
    if testing is None and card_id() != _state().get("card"):
        raise CardError("this is not the graphics card that was tested")
    options = _copy_options(options)
    options.add_provider_for_devices([device], {"powerPreference": "high-performance", "forceCpuNodeNames": CPU_NODES})
    # without enable_fallback=0 ONNX Runtime goes on with the CPU after an error and prints a long message
    session = ort.InferenceSession(model_path, options, enable_fallback=0)
    if WEBGPU not in session.get_providers():
        raise CardError("ONNX Runtime does not use it")
    return session


def _give_up(problem: object) -> None:
    global _failure
    _failure = short_message(problem)
    logger.warning("the graphics card failed, the CPU computes until the next start of the program: %s", _failure)


class CardSession:
    """ an InferenceSession on the graphics card. If it fails (out of memory, a driver that gave up, results that are not
        numbers), the CPU computes this part again and everything after it """

    def __init__(self, model_path: str, options):
        self._model_path, self._options = model_path, options
        self._session = _open(model_path, options)

    def __getattr__(self, name: str):                   # get_inputs, get_outputs, get_providers, get_modelmeta
        return getattr(self._session, name)

    def run(self, names, feeds):
        """ like InferenceSession.run """
        if testing is not None or WEBGPU not in self._session.get_providers():
            return self._session.run(names, feeds)
        try:
            results = self._session.run(names, feeds)
            if all(np.isfinite(result).all() for result in results):
                return results
            problem = "it computed values that are not numbers"  # type: object
        except Exception as err:  # onnxruntime raises a variety of exception types
            problem = err
        _give_up(problem)
        self._session = _cpu_session(self._model_path, self._options)
        return self._session.run(names, feeds)


def _cpu_session(model_path: str, options):
    import onnxruntime as ort
    return ort.InferenceSession(model_path, options, providers=[CPU])


def session(model_path: str, options):
    """ a session on the graphics card, or on the CPU if the graphics card can't be used """
    if testing is not None:
        return CardSession(model_path, options)
    try:
        with _driver_messages():
            return CardSession(model_path, options)
    except Exception as err:  # the plugin does not load, no driver, out of memory, ...
        _give_up(err)
        return _cpu_session(model_path, options)
