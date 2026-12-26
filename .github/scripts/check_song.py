#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          check_song.py
@brief         let the finished program compute two songs and test the graphics card before it is published
@author        paradigm

    python .github/scripts/check_song.py --ffmpeg ffmpeg/bin/ffmpeg.exe --work song-check dist/ultrastar_pitch.exe
    python .github/scripts/check_song.py --ffmpeg ffmpeg --work song-check python ultrastar_pitch_runner.py

The program is called as on a command line:
1. --download-models: the large models (407 MB) go into the work folder.
2. --lyrics: note files from a part of two songs and their lyrics. This needs every model and data file and the ffmpeg
   of the program. The lines have to begin where they begin in the published note files, and the pitches have to be
   those of the published file (one of the two files has no pitches).
3. --graphics-card: the test of the graphics card, with the plugin from pypi.org. The computers of GitHub have none, so the
   program has to say that, or that it is slower than the CPU: it must neither crash nor use it without a question.

The songs are downloads from https://github.com/UltraStar-Deluxe/songs (one version, checked by sha256). They are not
part of this repository or of a release:
- "On the run" by Joshua Morin, CC BY-SA 2.5,
- "Verdächtig" by Systemabsturz, CC0: German, and an umlaut in the file names.

A download that fails is tried again after a pause: GitHub sometimes does not deliver a file for a while.

Exit code 1 on any failure. Needs curl. The check took 1.5 to 3 minutes with 2 cores.
"""

import argparse
import hashlib
import os
import re
import signal
import subprocess
import sys
import time
import urllib.parse
import wave
from typing import Callable, Dict, List, NamedTuple

WINDOWS = sys.platform == "win32"
SONGS_URL = ("https://raw.githubusercontent.com/UltraStar-Deluxe/songs/c9246c799050acec96a03183df4b85493d283d51/"
             "Creative Commons/")
RATE = 44100
MAX_SHIFT_S = 0.3           # a line begins at the right time
MIN_LINES = 0.9             # share of the lines that have to (measured: all 12 and all 19)
MIN_PITCHES = 0.8           # share of the singing time with the right pitch, in any octave (measured: 0.94)
DOWNLOAD_TIMEOUT_S = 900
DOWNLOAD_PAUSES_S = (30, 120)   # before the second and the third attempt of a download
SONG_TIMEOUT_S = 900
CARD_TIMEOUT_S = 900


class Song(NamedTuple):
    name: str               # "artist - title", its folder in the repository of the songs
    language: str
    start_s: int            # the part of the song that is computed, between two lines
    end_s: int
    pitches: bool           # the note file has pitches
    sha256: Dict[str, str]


SONGS = (
    Song("Joshua Morin - On the run", "en", 10, 57, True, {
        "audio.ogg": "5ba89ddf982ee0144b6977c813b86e0f69d773e6593bf0e444ed2349f517a2a8",
        "song.txt": "4d05f5070b8755e2bbae267db1eda9cc94bddc429f0a7ee4ab479e3d55a316fb"}),
    Song("Systemabsturz - Verdächtig", "de", 20, 55, False, {
        "audio.ogg": "7c53e784824ae6cda28d39110da4900c0ad35beb6727b24859b7b7f2b9ed9ad1",
        "song.txt": "b0e43c44af3c481abe7a41b75e7b7cd9918389636129244e22b93506ec9d87ca"}),
)


class Note(NamedTuple):
    start: float            # seconds
    end: float
    pitch: int
    text: str


def read_note_file(path: str) -> List[List[Note]]:
    """ the lines of a note file with their notes """
    bpm = gap = 0.0
    lines = [[]]  # type: List[List[Note]]
    with open(path, encoding="utf-8-sig") as handle:
        for row in handle:
            header = re.match(r"#(BPM|GAP):([\d.,]+)", row)
            note = re.match(r"[:*FRG] +(-?\d+) +(\d+) +(-?\d+) (.*)", row)
            if header:
                value = float(header.group(2).replace(",", "."))
                bpm, gap = (value, gap) if header.group(1) == "BPM" else (bpm, value / 1000)
            elif note:
                beat, length, pitch = (int(value) for value in note.groups()[:3])
                lines[-1].append(Note(gap + beat * 15 / bpm, gap + (beat + length) * 15 / bpm, pitch, note.group(4)))
            elif row.startswith("-"):
                lines.append([])
    return [line for line in lines if line]


def patiently(download: Callable[..., bool], *args) -> bool:
    """ call download(*args) again after a pause if it fails; True if one of the attempts worked """
    for pause_s in DOWNLOAD_PAUSES_S:
        if download(*args):
            return True
        print("the download failed, next attempt in {0} s".format(pause_s), flush=True)
        time.sleep(pause_s)
    return download(*args)


def curl(url: str, target: str) -> bool:
    """ download one file; curl itself tries again for about 7 s """
    return subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", target, url], check=False).returncode == 0


def fetch(song: Song, folder: str) -> None:
    """ the audio file and the note file of a song, unless they are there from an earlier check """
    os.makedirs(folder, exist_ok=True)
    for name, sha256 in song.sha256.items():
        target = os.path.join(folder, name)
        if not os.path.isfile(target):
            url = urllib.parse.quote(SONGS_URL + song.name + "/" + name, safe=":/")
            if not patiently(curl, url, target):
                sys.exit("FAILED: can't download {0} of {1}".format(name, song.name))
        with open(target, "rb") as handle:
            if hashlib.sha256(handle.read()).hexdigest() != sha256:
                sys.exit("FAILED: {0} of {1} does not have the expected sha256".format(name, song.name))


def cut(ffmpeg: str, source: str, target: str, start_s: int, end_s: int) -> None:
    """ a part of an audio file as wav (the audio-only ffmpeg of the program has no filter that cuts) """
    whole = target + ".whole"
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-i", source, "-vn", "-ac", "2", "-ar", str(RATE),
                    "-acodec", "pcm_s16le", "-f", "wav", whole], check=True)
    with wave.open(whole, "rb") as reader, wave.open(target, "wb") as writer:
        writer.setparams(reader.getparams())
        reader.setpos(start_s * RATE)
        writer.writeframes(reader.readframes((end_s - start_s) * RATE))
    os.remove(whole)


def run(program: List[str], arguments: List[str], work: str, timeout_s: int) -> bool:
    """ run the program in the work folder, which also gets its models and stored analyses, and show the end of what it
        prints; True if it worked without a warning (it only warns if one of its networks is missing) """
    env = {key: value for key, value in os.environ.items() if not key.startswith("ULTRASTAR_PITCH_")}
    env.update(dict.fromkeys(("LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CACHE_HOME"), os.path.join(work, "home")))
    print("\n$ " + subprocess.list2cmdline([os.path.basename(program[0])] + arguments), flush=True)
    start, log = time.time(), os.path.join(work, "output.log")
    with open(log, "wb") as handle:     # no pipe: after a timeout it would be kept open by processes of the program
        process = subprocess.Popen(program + arguments, stdin=subprocess.DEVNULL, stdout=handle,
                                   stderr=subprocess.STDOUT, cwd=work, env=env, start_new_session=not WINDOWS)
        try:
            result = "exit code {0}".format(process.wait(timeout_s))
        except subprocess.TimeoutExpired:       # an unhandled error of the windows program opens a message and waits
            if WINDOWS:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            result = "stopped, because it was not finished"
    with open(log, "rb") as handle:
        text = handle.read().decode("mbcs" if WINDOWS else "utf-8", "replace")
    output = [row.rstrip() for row in re.split(r"[\r\n]+", text) if row.strip()]
    print("\n".join("  | " + row for row in output[-20:]))
    print("{0} after {1:.0f} s".format(result, time.time() - start), flush=True)
    return result == "exit code 0" and not any(re.search(r"(WARNING|ERROR) +\[\w+\.py:\d+\]", row) for row in output)


def check_graphics_card(program: List[str], work: str) -> List[str]:
    """ the test of the graphics card; returns what is wrong """
    if not patiently(run, program, ["--graphics-card"], work, CARD_TIMEOUT_S):
        return ["the program failed"]
    with open(os.path.join(work, "output.log"), encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    failures = []
    if "crashed" in text:
        failures.append("the test has crashed")
    if "the CPU computes" not in text or "switched on" in text:
        failures.append("nobody has agreed, but the CPU does not go on computing")
    return failures


def letters(line: List[Note]) -> str:
    return re.sub(r"[\W_]", "", "".join(note.text for note in line)).lower()


def compare(expected: List[List[Note]], result: List[List[Note]], pitches: bool) -> List[str]:
    """ what is wrong with the note file of the program """
    failures = []
    shifts = [min((abs(line[0].start - other[0].start) for other in result if letters(other) == letters(line)),
                  default=float("inf")) for line in expected]
    good = sum(shift <= MAX_SHIFT_S for shift in shifts)
    print("{0} of {1} lines begin within {2} s of the right time, largest difference {3:.2f} s".format(
        good, len(shifts), MAX_SHIFT_S, max(shifts)))
    if good < MIN_LINES * len(shifts):
        failures.append("only {0} of {1} lines begin at the right time".format(good, len(shifts)))
    both = right = 0.0
    for note in (note for line in expected for note in line):
        for other in (other for line in result for other in line):
            overlap = max(0.0, min(note.end, other.end) - max(note.start, other.start))
            both += overlap
            right += overlap * ((note.pitch - other.pitch) % 12 == 0)
    if pitches:
        print("{0:.0f} % of the singing time has the right pitch".format(100 * right / (both or 1.0)))
        if right < MIN_PITCHES * both or not both:
            failures.append("only {0:.0f} % right pitches".format(100 * right / (both or 1.0)))
    return failures


def check(song: Song, program: List[str], ffmpeg: str, work: str) -> List[str]:
    """ the automatic timing of a part of the song; returns what is wrong """
    folder = os.path.join(work, song.name)
    fetch(song, folder)
    audio, lyrics, notes = (os.path.join(folder, song.name + ending) for ending in (".wav", " lyrics.txt", ".txt"))
    cut(ffmpeg, os.path.join(folder, "audio.ogg"), audio, song.start_s, song.end_s)
    expected = [[note._replace(start=note.start - song.start_s, end=note.end - song.start_s) for note in line]
                for line in read_note_file(os.path.join(folder, "song.txt"))
                if line[0].start >= song.start_s and line[-1].end <= song.end_s]
    with open(lyrics, "w", encoding="utf-8") as handle:
        handle.write("".join("".join(note.text for note in line).strip() + "\n" for line in expected))
    if os.path.exists(notes):               # of an earlier check
        os.remove(notes)
    arguments = [os.path.relpath(audio, work), "--lyrics", os.path.relpath(lyrics, work), "--language", song.language]
    if not run(program, arguments, work, SONG_TIMEOUT_S):
        return ["the program failed or gave a warning"]
    if not os.path.isfile(notes):
        return ["there is no note file"]
    return compare(expected, read_note_file(notes), song.pitches)


def main() -> int:
    """ check_song.py entry point """
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="let the finished program compute two songs and test the graphics card")
    parser.add_argument("--ffmpeg", required=True, help="prepares the songs")
    parser.add_argument("--work", required=True, help="folder for songs, models and results")
    parser.add_argument("program", nargs=argparse.REMAINDER, help="the program and arguments it always gets")
    args = parser.parse_args()
    if not args.program:
        parser.error("which program?")
    program = [os.path.abspath(part) if os.path.isfile(part) else part for part in args.program]
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    if not patiently(run, program, ["--download-models"], work, DOWNLOAD_TIMEOUT_S):
        print("\nFAILED: the program can't download its models")
        return 1
    failures = ["{0}: {1}".format(song.name, failure)
                for song in SONGS for failure in check(song, program, args.ffmpeg, work)]
    failures += ["graphics card: " + failure for failure in check_graphics_card(program, work)]
    if failures:
        print("\nFAILED:\n  " + "\n  ".join(failures))
        return 1
    print("\nsong check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
