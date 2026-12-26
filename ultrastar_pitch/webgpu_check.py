#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          webgpu_check.py
@brief         the test of the graphics card: are its results right, and is it faster than the CPU?
@author        paradigm

The user starts it (button "Test graphics card...", option --graphics-card), and decides after it. run_test() downloads the
plugin (webgpu.py) and starts this program once more as a process of its own, because a graphics driver can crash or hang.
That process (worker) computes the networks that are installed, first on the CPU, then on the graphics card, each with the
longest piece of sound the program gives it, and writes to a file what it is doing. judge() makes a result of that, describe()
the text for the user: what the result means, and a question if the graphics card is worth using.
"""

import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

import numpy as np

from . import webgpu
from .model_files import CTC_MODEL_ENV_VAR, CTC_MODEL_FILE_NAME, find_model
from .progress import Progress, Step

WORKER_OPTION = "--graphics-card-worker"    # not in the help: the program calls itself with it
SONG_S = 240.0                              # the times are given for a song of this length
MIN_AGREEMENT_DB = 40.0                     # differences of 1 %; a right result has 90 dB or more (measured with one card)
MUCH_FASTER = 1.5                           # so much less time makes the graphics card worth its disadvantages
START_LIMIT_S = 60.0                        # time limits of the parts of the test
CPU_LIMIT_S = 900.0
CARD_LIMIT_S = 120.0                        # at least; longer if the CPU needs more than a tenth of it
END_LIMIT_S = 10.0                          # for a process that is ended: one that is stuck inside the driver can't be
POLL_S = 0.1


class Network(NamedTuple):
    """ a network of the test: its name for the user, the piece of sound it computes, how many of them a song of SONG_S has,
        and about how long the CPU needs for one (for the progress) """
    text: str
    seconds: float
    calls: int
    cost: float


# the pieces are the longest ones of the program: a whole chunk of the separation (which overlap a little), RMVPE with its
# margins (on the mix and on the vocals), the lyrics model with its margins
NETWORKS: Dict[str, Network] = {
    "vocals": Network("vocal separation", 7.6, 31, 5.0),
    "rmvpe": Network("sung pitch", 20.0, 30, 2.0),
    "lyrics": Network("lyrics alignment", 34.0, 8, 3.0),
}
START = "start"                             # the first part of the test: plugin, driver and a small network
DOWNLOAD = Step("downloading the plugin for the graphics card", 5.0, 5.0)

FASTER, SIMILAR, SLOWER = "faster", "similar", "slower"                         # computes right
WRONG, NO_CARD, FAILED, CRASHED, TOO_SLOW = "wrong", "no card", "failed", "crashed", "too slow"


class Result(NamedTuple):
    """ what the test has found """
    verdict: str
    name: str = ""                          # of the graphics card
    card: str = ""                          # its number, for webgpu.switch_on
    networks: Sequence[str] = ()            # that were compared
    cpu_s: float = 0.0                      # their time for a song of SONG_S, estimated
    card_s: float = 0.0
    detail: str = ""                        # what the driver or ONNX Runtime said, or what was wrong


class Message(NamedTuple):
    """ a result for the user; with a question if there is something to decide """
    heading: str
    text: str
    warning: bool = False
    question: Optional[str] = None
    recommended: bool = False


def installed_models(vocal_model: Optional[str], rmvpe_model: Optional[str], ctc_model: Optional[str] = None) -> Dict[str, str]:
    """ the model files the graphics card is tested with: those of the settings, as far as they exist """
    paths = {"vocals": vocal_model, "rmvpe": rmvpe_model,
             "lyrics": ctc_model or find_model(CTC_MODEL_FILE_NAME, CTC_MODEL_ENV_VAR)}
    return {name: path for name, path in paths.items() if path and os.path.isfile(path)}


# --------------------------------------------------------------------------- #
# the process of the test
# --------------------------------------------------------------------------- #
def artificial_sound(rate: int, seconds: float) -> np.ndarray:
    """ tones with vibrato and overtones like a voice, noise and clicks: something to do for all parts of the networks """
    n = int(rate * seconds)
    x, random = np.zeros(n), np.random.RandomState(1)
    for start in range(0, n, rate // 2):
        t = np.arange(min(n - start, int(0.42 * rate))) / rate
        pitch = 110 * 2 ** (random.randint(0, 25) / 12)
        phase = 2 * np.pi * (pitch * t + 0.15 * np.sin(2 * np.pi * 5.5 * t))
        tone = sum(np.sin(k * phase) / k for k in range(1, 13))
        x[start:start + len(t)] = 0.12 * tone * np.clip(np.minimum(t, t[::-1]) / 0.02, 0, 1)
    x += 0.02 * random.normal(0, 1, n)
    x[::rate // 4] += 0.4
    return np.clip(x, -0.9, 0.9).astype(np.float32)


def _load(name: str, path: str) -> Callable[[], np.ndarray]:
    """ the network as the program loads it; the function computes the test sound with it """
    seconds = NETWORKS[name].seconds
    if name == "vocals":
        from .vocal_separator import VocalSeparator
        separator, sound = VocalSeparator(path), artificial_sound(VocalSeparator.SAMPLE_RATE, seconds)
        stereo = np.stack([sound, np.roll(sound, 300)])
        return lambda: separator.separate(stereo)
    sound = artificial_sound(16000, seconds)
    if name == "rmvpe":
        from .rmvpe import Rmvpe
        rmvpe = Rmvpe(path)
        return lambda: rmvpe.salience(sound)
    from .ctc_aligner import CtcModel
    from .onnx_providers import default_providers
    model = CtcModel(path, default_providers(path))
    model._load()                           # pylint: disable=protected-access      # else the first call does it
    return lambda: model._forward(sound)    # pylint: disable=protected-access      # emission() would cut it


def agreement_db(expected: np.ndarray, result: np.ndarray) -> float:
    """ how close the result of the graphics card is to that of the CPU: 20 dB are differences of 10 %, 40 dB of 1 % """
    if result.shape != expected.shape or not np.isfinite(result).all():
        return -math.inf
    error = np.mean(np.square(expected.astype(np.float64) - result))
    return 10 * math.log10(np.mean(np.square(expected.astype(np.float64))) / max(error, 1e-30))


def _timed(work: Callable[[], object]):
    start = time.perf_counter()
    result = work()
    return result, time.perf_counter() - start


def compare(name: str, path: str, tell: Callable[..., None]) -> None:
    """ one network on the CPU and on the graphics card """
    calls = NETWORKS[name].calls
    webgpu.testing = False
    tell(part=name, card=False, limit=CPU_LIMIT_S)
    network, load_s = _timed(lambda: _load(name, path))
    expected, once_s = _timed(network)
    del network
    webgpu.testing = True
    limit = max(CARD_LIMIT_S, 10 * (load_s + once_s))
    tell(part=name, card=True, limit=limit)
    network, card_load_s = _timed(lambda: _load(name, path))
    first, first_s = _timed(network)
    second, again_s = _timed(network)           # the first call also translates the programs for the graphics card
    tell(network=name, agreement=min(agreement_db(expected, first), agreement_db(expected, second)),
         cpu_s=load_s + calls * once_s, card_s=card_load_s + first_s + (calls - 1) * again_s)


def worker(arguments: List[str]) -> None:
    """ main function of the process: file for the reports, then name=path of the models """
    report, models = arguments[0], dict(argument.split("=", 1) for argument in arguments[1:])

    def tell(**event):
        with open(report, "a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")

    if sys.platform == "win32":             # no window of the system if the driver crashes
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    try:
        tell(part=START, limit=START_LIMIT_S)
        webgpu.testing = True
        import onnxruntime
        from .context_model import default_model_path as small_network
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        tell(name=webgpu.card_name(), card_id=webgpu.card_id())
        webgpu.session(small_network(), options)
        for name, path in models.items():
            compare(name, path, tell)
        tell(done=True)
    except Exception as err:  # the plugin does not load, no driver, out of memory, ...
        tell(error=webgpu.short_message(err))
    sys.stdout and sys.stdout.flush()
    os._exit(0)                             # without the cleanup of the driver, nothing depends on it


# --------------------------------------------------------------------------- #
# the program
# --------------------------------------------------------------------------- #
def _command(report: str, models: Dict[str, str]) -> List[str]:
    arguments = [WORKER_OPTION, report] + ["{0}={1}".format(name, path) for name, path in models.items()]
    if getattr(sys, "frozen", False):       # the binaries have no Python to call, they are the program
        return [sys.executable] + arguments
    return [sys.executable, "-c", "from ultrastar_pitch.ultrastar_pitch import main; main()"] + arguments


def _start_worker(report: str, models: Dict[str, str], output) -> subprocess.Popen:
    environment = dict(os.environ)
    if not getattr(sys, "frozen", False):   # also if the program runs from its source folder
        folders = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), environment.get("PYTHONPATH")]
        environment["PYTHONPATH"] = os.pathsep.join(folder for folder in folders if folder)
    return subprocess.Popen(_command(report, models), stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                            env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _steps(models: Dict[str, str]) -> Dict[tuple, Step]:
    """ the parts of the test as steps of the progress """
    steps = {(START, None): Step("starting the graphics card", 2.0, 2.0)}
    for name in models:
        network = NETWORKS[name]
        steps[name, False] = Step("testing the CPU: " + network.text, network.cost, network.cost)
        steps[name, True] = Step("testing the graphics card: " + network.text, 2.0, 2.0)
    return steps


def run_test(models: Dict[str, str], progress: Optional[Progress] = None) -> Result:
    """ download (if necessary) and test. models: name (NETWORKS) -> file. A ModelDownloadError if the plugin can't be
        downloaded; progress.cancel() ends the test """
    progress = progress or Progress()
    steps = _steps(models)
    progress.plan(([] if webgpu.is_downloaded() else [DOWNLOAD]) + list(steps.values()))
    if not webgpu.is_downloaded():
        progress.step(DOWNLOAD)
        webgpu.download(progress.part)
    events, end = [], ""  # type: List[dict], str
    with tempfile.TemporaryDirectory(prefix="ultrastar_pitch_", ignore_cleanup_errors=True) as folder:
        report, log = os.path.join(folder, "report.txt"), os.path.join(folder, "output.txt")
        with open(log, "wb") as output:
            process = _start_worker(report, models, output)
        try:
            limit, news = START_LIMIT_S, time.monotonic()
            while not end:
                running = process.poll() is None    # before the file is read: what it wrote last counts too
                fresh = _read(report)[len(events):]
                for event in fresh:
                    events.append(event)
                    if "part" in event:
                        limit = event["limit"]
                        progress.step(steps[event["part"], event.get("card")])
                if fresh:
                    news = time.monotonic()
                if events and ("done" in events[-1] or "error" in events[-1]):
                    end = "done"
                elif not running:
                    end = "exit code {0}".format(process.returncode)
                elif time.monotonic() - news > limit:
                    end = TOO_SLOW
                else:
                    progress.check()
                    time.sleep(POLL_S)
        finally:
            if process.poll() is None:
                process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(END_LIMIT_S)
        with open(log, "rb") as file:
            output = file.read().decode("utf-8", "replace")
    return judge(events, end, output)


def _read(report: str) -> List[dict]:
    """ the complete lines of the report """
    try:
        with open(report, encoding="utf-8") as file:
            return [json.loads(line) for line in file.read().split("\n")[:-1]]
    except OSError:                         # not there yet
        return []


def judge(events: List[dict], end: str, output: str = "") -> Result:
    """ the result of the reports of the process. end: "done", TOO_SLOW, or how the process ended; output: what it printed """
    facts = {key: value for event in events for key, value in event.items()}
    networks = [event for event in events if "network" in event]
    result = Result("", facts.get("name", ""), facts.get("card_id", ""), [event["network"] for event in networks],
                    sum(event["cpu_s"] for event in networks), sum(event["card_s"] for event in networks))
    part = "" if facts.get("part") not in NETWORKS else "{0} on the {1}".format(
        NETWORKS[facts["part"]].text, "graphics card" if facts["card"] else "CPU")
    wrong = ["{0} ({1:.0f} dB)".format(NETWORKS[event["network"]].text, event["agreement"])
             for event in networks if not event["agreement"] >= MIN_AGREEMENT_DB]
    if wrong:
        return result._replace(verdict=WRONG, detail=", ".join(wrong))
    if "error" in facts:
        return result._replace(verdict=FAILED if part else NO_CARD,
                               detail=(part + ": " if part else "") + facts["error"])
    if end == TOO_SLOW:
        return result._replace(verdict=TOO_SLOW, detail="{0}: no result after {1:.0f} s".format(
            part or "start", facts.get("limit", START_LIMIT_S)))
    if end != "done" or not networks:
        last = " ".join(output.split())[-300:]
        return result._replace(verdict=CRASHED, detail=(part + ", " if part else "") + end + (": " + last if last else ""))
    ratio = result.cpu_s / max(result.card_s, 1e-3)
    return result._replace(verdict=FASTER if ratio >= MUCH_FASTER else SIMILAR if ratio >= 1 else SLOWER)


def switch_on(result: Result, models: Dict[str, str]) -> None:
    """ use the graphics card from now on, as it was tested """
    webgpu.switch_on(result.card, result.name, [models[name] for name in result.networks])


# --------------------------------------------------------------------------- #
# what the user reads
# --------------------------------------------------------------------------- #
def explanation() -> str:
    """ what the test does, before it starts """
    download = "" if webgpu.is_downloaded() else (
        "\n\nThe first time, a plugin of ONNX Runtime by Microsoft is downloaded from pypi.org ({0:.0f} MB, into the folder "
        "of the models).".format(webgpu.PLUGINS[webgpu.system()].size / 1e6))
    return ("The CPU and the graphics card compute the same sound, and the results are compared. This takes about a minute, "
            "longer on slow computers, and can be cancelled. Programs that keep the computer busy distort the comparison."
            + download + "\n\nThe graphics card is used only if you agree after the test.")


def reason_to_repeat() -> str:
    """ why the graphics card is not used although the user has switched it on (webgpu.CHANGED) """
    if webgpu.failure():
        return "The graphics card has failed, the CPU computes until the program is started again."
    return ("A model, ONNX Runtime or the plugin has changed since the last test of the graphics card. Until it is repeated, "
            "the CPU computes the large models or some of them.")


NO_MODELS = ("The graphics card is for the large networks (vocal separation, sung pitch, lyrics alignment), and none of them "
             "is installed. Download the models first.")


def _duration(seconds: float) -> str:
    """ "about 40 s", "about 3 min" """
    if seconds < 90:
        return "about {0} s".format(max(1, round(seconds)) if seconds < 10 else 5 * round(seconds / 5))
    return "about {0} min".format(round(seconds / 60) if seconds >= 570 else "{0:.1f}".format(
        round(2 * seconds / 60) / 2).replace(".0", ""))


def _hints() -> str:
    """ what a graphics card needs on this system """
    return {
        "windows": "It needs a graphics card with Direct3D 12 and a current driver of its maker.",
        "linux": "It needs a Vulkan driver (package mesa-vulkan-drivers, or the driver of NVIDIA) and libvulkan.so.1 "
                 "(package libvulkan1 or vulkan-loader).",
    }.get(webgpu.system().split("-")[0], "It needs a computer with an Apple processor and macOS 14 or newer.")


def describe(result: Result) -> Message:
    """ what the result means for the user """
    name = result.name or "graphics card"
    tested = "Tested: {0} with {1}".format(name, ", ".join(NETWORKS[network].text for network in result.networks))
    times = "\n".join(["These networks need for a song of {0:.0f} minutes, estimated from the test:".format(SONG_S / 60),
                       "- CPU: " + _duration(result.cpu_s), "- graphics card: " + _duration(result.card_s)])
    unchanged = "The CPU goes on computing as before."
    again = "If there is a newer driver for the graphics card, install it and test again."
    if result.verdict in (FASTER, SIMILAR):
        faster = result.verdict == FASTER
        text = "\n".join([
            tested + ". The results are the same as those of the CPU.", "", times, "",
            "What it means if you use it:",
            "- The vocal separation and the automatic timing gain the most, the pitch detection without separated vocals "
            "gains less." if faster
            else "- The program is hardly faster, but the CPU is free for other programs.",
            "- Up to 4 GB of graphics memory are needed while a song is computed. If something fails, the CPU goes on with "
            "the song.",
            "- The screen can react slowly while a song is computed.",
            "- Now and then a note differs from the result of the CPU by the smallest step of the time grid.",
            "- The plugin is still a beta version. If the program crashes, hangs or writes strange notes, switch the graphics "
            "card off again: {0}.".format(_how_to_switch_off()),
            "- After an update of the program the test may be needed again."])
        heading = "The graphics card is about {0:.0f} times as fast as the CPU.".format(result.cpu_s / result.card_s) \
            if result.cpu_s >= 1.95 * result.card_s else "The graphics card is {0}faster than the CPU.".format(
                "" if faster else "hardly ")
        return Message(heading, text, question="Use the graphics card from now on?", recommended=faster)
    if result.verdict == SLOWER:
        return Message("The CPU is faster than the graphics card.", "\n\n".join([
            tested + ". The results are the same, but the graphics card would only make the program slower.", times,
            "This is common for graphics that are built into the processor. " + unchanged]))
    if result.verdict == WRONG:
        return Message("The graphics card computes wrong results.", "\n\n".join([
            "{0}: the results differ from those of the CPU: {1}, at least {2:.0f} dB are expected. The reason is usually the "
            "driver or the plugin.".format(name, result.detail, MIN_AGREEMENT_DB),
            "The graphics card is not used. " + unchanged, again]), warning=True)
    if result.verdict == NO_CARD:
        return Message("There is no graphics card the program can use.", "\n\n".join([
            unchanged, _hints(), "Message: " + result.detail]))
    if result.verdict == FAILED:
        return Message("The test could not be finished.", "\n\n".join([
            "The graphics card is not used. " + unchanged,
            "Often there is not enough free graphics memory: up to 4 GB are needed. Close other programs and test again. "
            + again, "Message: " + result.detail]), warning=True)
    if result.verdict == TOO_SLOW:
        return Message("The test did not end in time.", "\n\n".join([
            "The graphics card hangs, or it is much slower than the CPU ({0}).".format(result.detail),
            "The graphics card is not used. " + unchanged, again]), warning=True)
    return Message("The test of the graphics card has crashed.", "\n\n".join([
        "The driver or the plugin has ended the test. Used for a song, it would have ended the whole program.",
        "The graphics card is not used. " + unchanged, again, "Message: " + result.detail]), warning=True)


def _how_to_switch_off() -> str:
    command = "" if getattr(sys, "frozen", False) else ", or ultrastar-pitch --graphics-card off"
    return "with the same button" + command
