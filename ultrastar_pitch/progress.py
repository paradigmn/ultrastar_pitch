#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          progress.py
@brief         what a run is doing, the time it will still take, and the request to stop it
@author        paradigm

The pipelines tell a Progress object which steps are to come (plan), which one begins (step) and how much of it is done
(part, after every chunk of a network). The user interface is called at every change and shows text(); cancel() stops the
run at the next of these calls.
"""

import math
import threading
import time
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple


class Cancelled(BaseException):
    """ the user stopped the run. Not an Exception (like asyncio.CancelledError): nothing on the way that handles errors,
        e.g. the second attempt on the CPU after a failure of the graphics card, may take it for one """


class Step(NamedTuple):
    """ a step of a run and its cost: seconds per minute of audio on a CPU (8 cores) and on a graphics card, measured on
        one computer. Only the ratios matter, the time left follows from the time the steps before have taken """
    text: str
    cpu: float = 0.0
    gpu: float = 0.0


DECODING = Step("decoding the audio")
SEPARATION = Step("separating the vocals", 25.0, 2.8)
NOTE_STARTS = Step("note starts and kinds (cuenet)", 0.7, 0.6)      # each of the two networks
SUNG_PITCH = Step("sung pitch (RMVPE)", 2.4, 0.7)                   # mix and vocals, each
ALIGNMENT = Step("lyrics alignment", 5.0, 0.4)
KEPT_ANALYSIS = Step("using the analysis of the last run")
NOTES = Step("notes", 0.7, 0.6)
PITCHES = Step("pitches", 0.4, 0.2)                                 # mix and vocals, each

# the time left is shown after this share of a song and these seconds, both since the first part of the first step: what
# is before it (loading the library and the first model) says nothing about the rest
MIN_SHARE = 0.05
MIN_SECONDS = 1.5


def time_left(seconds: float) -> str:
    """ "about 20 s left", "about 3 min left", "about 2 h 10 min left" """
    if seconds <= 50:
        return "about {0} s left".format(max(10, 10 * math.ceil(seconds / 10)))
    if seconds < 90 * 60:
        return "about {0} min left".format(max(1, round(seconds / 60)))
    hours, minutes = divmod(10 * round(seconds / 600), 60)
    return "about {0} h{1} left".format(hours, " {0} min".format(minutes) if minutes else "")


class Progress:
    """ the state of a run. show(progress) is called at every change, in the thread of the run """

    def __init__(self, show: Optional[Callable[["Progress"], None]] = None, gpu: Optional[bool] = None,
                 clock: Callable[[], float] = time.monotonic):
        self._show = show
        self._gpu = gpu                     # which costs count, None: found out when they are needed
        self._clock = clock
        self._first_part = None  # type: Optional[Tuple[float, float]]     # its time and the songs done until then
        self._stop = threading.Event()
        self.songs = 0                      # songs of a folder, 0 for a single song
        self.song = 0                       # number of the current one, from 1
        self._computed = 0                  # songs of the folder that are done
        self._failed = 0                    # songs that could not be computed, they say nothing about the time
        self._reset()

    def _reset(self):
        self.current = ""                   # text of the current step
        self.part_done = 0.0                # share of the current step
        self._cost = 0.0                    # of the current step
        self._behind = 0.0                  # costs of the steps that are done
        self._ahead = []  # type: List[Step]

    # ----------------------------------------------------------------------- #
    # user interface
    # ----------------------------------------------------------------------- #
    def cancel(self) -> None:
        """ stop the run at its next call (any thread) """
        self._stop.set()

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def _step_cost(self, step: Step) -> float:
        if self._gpu is None:
            from .onnx_providers import on_gpu
            self._gpu = on_gpu()
        return step.gpu if self._gpu else step.cpu

    @property
    def share(self) -> Optional[float]:
        """ share of the current song (0 .. 1), None while its steps are not known """
        total = self._behind + self._cost + sum(map(self._step_cost, self._ahead))
        return (self._behind + self._cost * self.part_done) / total if total else None

    def seconds_left(self) -> Optional[float]:
        """ estimated from the time so far; None as long as there is too little to go by """
        if self._first_part is None:
            return None
        done = self._songs_done()
        seconds, songs = self._clock() - self._first_part[0], done - self._first_part[1]
        if songs < MIN_SHARE or seconds < MIN_SECONDS:
            return None
        return seconds / songs * (max(1, self.songs - self._failed) - done)

    def _songs_done(self) -> float:
        return self._computed + (self.share or 0.0)

    def state(self) -> str:
        """ "43 %, about 2 min left" (of all songs of a folder), empty while nothing is known """
        share, left = self.share, self.seconds_left()
        if self.songs:
            share = (self.song - 1 + (share or 0.0)) / self.songs
        parts = [] if share is None else ["{0:.0f} %".format(100 * share)]
        return ", ".join(parts + ([] if left is None else [time_left(left)]))

    def text(self) -> str:
        """ "song 3 of 18: separating the vocals (43 %, about 2 min left)" """
        state = self.state()
        return "{0}{1}{2}".format("song {0} of {1}: ".format(self.song, self.songs) if self.songs else "", self.current,
                                  " ({0})".format(state) if state else "")

    # ----------------------------------------------------------------------- #
    # the run
    # ----------------------------------------------------------------------- #
    def check(self) -> None:
        """ raises Cancelled if the user wants to stop """
        if self.cancelled:
            raise Cancelled()

    def _changed(self) -> None:
        self.check()
        if self._show is not None:
            self._show(self)

    def next_song(self, songs: int) -> None:
        """ the next song of a folder with this number of songs begins """
        self._reset()
        self.songs, self.song = songs, self.song + 1
        self.check()

    def song_done(self, failed: bool = False) -> None:
        """ the current song of a folder is done """
        self._computed += not failed
        self._failed += failed
        self._reset()

    def plan(self, steps: Sequence[Step]) -> None:
        """ the steps that are still to come, in place of those announced before """
        self._finish_step()
        self._ahead = list(steps)

    def _finish_step(self) -> None:
        self._behind += self._cost
        self._cost = 0.0

    def _take(self, step: Step) -> Optional[Step]:
        """ the next step of the plan with this text; those before it did not take place """
        texts = [s.text for s in self._ahead]
        if step.text not in texts:
            return None
        index = texts.index(step.text)
        found, self._ahead = self._ahead[index], self._ahead[index + 1:]
        return found

    def step(self, step: Step) -> None:
        """ a step begins, the one before is done """
        self._finish_step()
        planned = self._take(step)
        self._cost = self._step_cost(planned) if planned else 0.0
        self.current, self.part_done = step.text, 0.0
        self._changed()

    def part(self, done: int, total: int) -> None:
        """ parts of the current step that are done (callback of the networks after every chunk) """
        self.part_done = done / total
        if self._first_part is None and done:
            self._first_part = self._clock(), self._songs_done()
        self._changed()
