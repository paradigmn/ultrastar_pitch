#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          ultrastar_pitch.py
@brief         main module to start pitch detection from command line
@author        paradigm
"""

import os
import sys
import time
import logging
import argparse
import collections
import shutil
import numpy as np

from .version import __version__
from .accept_new import accept, find_new_files
from .progress import Progress
from .project_parser import ProjectParser, ProjectParserError
from .audio_preprocessor import AudioPreprocessor
from .pitch_classifier import PitchClassifier
from .stochastic_postprocessor import StochasticPostprocessor
from .detection_pipeline import NEW_FILE_NAME, DetectionPipeline, check_note_file, find_note_files
from .pitch_utils import prediction_score
from .vocal_separator import MODEL_ENV_VAR, default_model_path
from .rmvpe import RMVPE_MODEL_ENV_VAR, default_model_path as default_rmvpe_path
from .model_download import (
    MODELS,
    ModelDownloadError,
    describe_obsolete,
    download_models,
    newer_model,
    obsolete_files,
    remove_files,
)
from .analysis_cache import KEEP_SONGS, cache_dir
from .lyrics import LANGUAGE_NAMES
from .model_files import CTC_MODEL_ENV_VAR, user_model_dir
from .onnx_providers import package_conflict
from .song_folder import detect_song, find_songs, summary
from . import note_hygiene, webgpu, webgpu_check


class Console:
    """ the progress of a run on the command line: one line that changes (only on a terminal, not in a log file), with
        steps also a line for every step that begins """

    def __init__(self):
        self.steps = False
        self._start, self._step = time.time(), None
        self._live = sys.stdout is not None and sys.stdout.isatty()      # None: a windows program without console

    def line(self, text: str = "") -> None:
        """ the text of the changing line; without a text it is removed """
        if self._live:
            width = shutil.get_terminal_size().columns - 1
            print(text[:width].ljust(width), end="\r", flush=True)

    def show(self, progress: Progress) -> None:
        """ callback of Progress """
        if self.steps and progress.current != self._step:
            self._step = progress.current
            self.line()
            print("{0:6.0f} s  {1}".format(time.time() - self._start, progress.current), flush=True)
        if progress.part_done == 1:         # a warning may follow
            self.line()
        else:
            self.line("         " + progress.state() if self.steps else progress.text())


def fix_list(text: str) -> tuple:
    """ argparse type of --fix """
    try:
        return note_hygiene.parse_fixes(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err))


def confirmed(question: str) -> bool:
    """ ask on the command line; no answer (end of input, no console) is a no """
    try:
        reply = input(question + " [y/N] ")
    except (EOFError, OSError, RuntimeError):
        print()
        reply = ""
    return reply.strip().lower() in ("y", "yes")


def remove_old_models() -> int:
    """ --remove-old-models: list the model files no model of this version needs and delete them after a
        question """
    folder = user_model_dir()
    files = obsolete_files()
    if not files:
        print("no old model files in " + folder)
        return 0
    lines, note = describe_obsolete(files)
    print("old model files in {0}, no longer needed by this version:".format(folder))
    for line in lines:
        print("  " + line)
    if note:
        print("note: " + note)
    if not confirmed("delete these files?"):
        print("nothing deleted")
        return 0
    failures = remove_files([path for path, _ in files])
    failed = {path for path, _ in failures}
    freed = sum(size for path, size in files if path not in failed)
    print("deleted {0} file(s), {1:.0f} MB freed".format(len(files) - len(failures), freed / 1e6))
    for path, error in failures:
        print("error: {0} could not be deleted: {1}".format(path, error))
    return 1 if failures else 0


def graphics_card(args, console: Console) -> int:
    """ --graphics-card: the test of the graphics card and the question whether to use it, or back to the CPU; returns
        the exit code """
    if args.graphics_card == "off":
        webgpu.switch_off()
        print("the graphics card is switched off, the CPU computes")
        return 0
    models = webgpu_check.installed_models(args.vocal_model or default_model_path(), args.rmvpe_model or default_rmvpe_path(),
                                           args.ctc_model)
    problem = webgpu.unsupported() or (None if models else webgpu_check.NO_MODELS + " (--download-models)")
    if problem:
        print(problem)
        return 1
    print("Test of the graphics card\n\n" + webgpu_check.explanation() + "\n", flush=True)
    console.steps = True
    try:
        result = webgpu_check.run_test(models, Progress(console.show, gpu=False))
    except ModelDownloadError as err:
        console.line()
        print("error: {0}".format(err))
        return 1
    console.line()
    message = webgpu_check.describe(result)
    print("\n{0}\n\n{1}\n".format(message.heading, message.text))
    if message.question and confirmed(message.question):
        webgpu_check.switch_on(result, models)
        print("the graphics card is switched on")
    else:
        webgpu.switch_off()
        print("the CPU computes")
    return 0


def check_only(args, parser: argparse.ArgumentParser) -> int:
    """ --check-only: check one note file or all note files of a folder, without the pitch
        detection; returns the exit code (0, also if problems are found) """
    if os.path.isdir(args.input):
        if args.output:
            parser.error("-o needs a single note file, in a folder the fixed copies are named <name>_fixed.txt")
        files, skipped = find_note_files(args.input)
        root = args.input
    elif os.path.isfile(args.input):
        files, skipped, root = [args.input], 0, None
    else:
        parser.error("no such file or folder: {0}".format(args.input))
    counts = collections.Counter()
    for path in files:
        result = check_note_file(path, style=args.lint, fixes=args.fix, output=args.output)
        lines = result.report()
        if root is None or lines:
            print(os.path.relpath(path, root) if root else path)
            print("  " + ("\n  ".join(lines) if lines else "ok"))
        counts["unreadable"] += bool(result.error)
        counts["errors"] += any(i.severity == note_hygiene.ERROR for i in result.issues)
        counts["parser"] += bool(result.parser_warnings)
        counts["style"] += any(i.severity == note_hygiene.STYLE for i in result.issues)
        counts["written"] += bool(result.written)
        counts["write_failed"] += bool(result.write_error)
    if root is not None:
        summary = "{0} note files checked ({1} other .txt files skipped): {2} with structure errors, " \
                  "{3} not readable by the tool, {4} with parser warnings".format(
                      len(files), skipped, counts["errors"], counts["unreadable"], counts["parser"])
        if args.lint:
            summary += ", {0} with style hints".format(counts["style"])
        if args.fix:
            summary += ", {0} fixed copies written".format(counts["written"])
            if counts["write_failed"]:
                summary += " ({0} could not be written)".format(counts["write_failed"])
        print(summary)
    return 0


def accept_new_files(args, parser: argparse.ArgumentParser) -> int:
    """ --accept-new: the new note file of a song, or those of a folder after a question, take the place of the old
        ones; returns the exit code """
    if not os.path.exists(args.input):
        parser.error("no such file or folder: {0}".format(args.input))
    found = find_new_files(args.input, args.force)
    ready = [new for new in found if not new.problem]
    left = [(new.path, new.problem + (" (--force accepts it all the same)" if new.late and not args.force else ""))
            for new in found if new.problem]
    if not os.path.isdir(args.input):
        if ready:
            backup = accept(ready[0])
            print("{0} is the new version now, the old one is {1}".format(
                os.path.basename(ready[0].old), os.path.basename(backup)))
            return 0
        sys.exit("\n".join("error: {0} is left alone: {1}".format(os.path.basename(path), why) for path, why in left)
                 or "error: there is no new file (<name>_new.txt or notes_new.txt) next to {0}".format(args.input))
    print("new note files to accept in {0}: {1}".format(args.input, len(ready)))
    for new in ready:
        print("  " + os.path.relpath(new.path, args.input))
    if left:
        print("left alone:")
    for path, problem in left:
        print("  {0}: {1}".format(os.path.relpath(path, args.input), problem))
    if not ready:
        return 1 if left else 0
    if not confirmed("let the {0} new files take the place of the old ones, which stay as <name>_old.txt.bak?".format(
            len(ready))):
        print("nothing changed")
        return 0
    failed = 0
    for new in ready:
        try:
            accept(new)
        except ProjectParserError as err:
            print("error: {0}: {1}".format(os.path.relpath(new.path, args.input), err))
            failed += 1
    print("{0} of {1} new note files accepted".format(len(ready) - failed, len(ready)))
    return 1 if failed or left else 0


def artist_title(args, parser: argparse.ArgumentParser) -> tuple:
    """ --artist / --title, else from the audio file name "Artist - Title.ext" """
    stem = os.path.splitext(os.path.basename(args.input))[0]
    parts = stem.split(" - ", 1)
    artist = args.artist if args.artist is not None else (parts[0].strip() if len(parts) == 2 else None)
    title = args.title if args.title is not None else (parts[1].strip() if len(parts) == 2 else None)
    if not artist or not title:
        parser.error("--lyrics: the audio file name is not \"Artist - Title\", give --artist and --title")
    return artist, title


def create_notes(args, parser: argparse.ArgumentParser, detection_pipeline: DetectionPipeline, console: Console) -> int:
    """ --lyrics: the automatic timing, a complete note file from the audio file and its lyrics; returns the
        exit code """
    from .language_check import other_language
    from .lyrics import LyricsError, clean_lyrics, read_lyrics_file
    from .timing_pipeline import TimingModelError, TimingPipeline, lyrics_report, output_problem

    audio = args.input
    if not os.path.isfile(audio):
        parser.error("--lyrics: no such audio file: {0}".format(audio))
    if os.path.splitext(audio)[1].lower() == ".txt":
        parser.error("--lyrics: the first argument is the audio file, not a note file")
    if not os.path.isfile(args.lyrics):
        parser.error("--lyrics: no such file: {0}".format(args.lyrics))
    if not args.language:
        parser.error("--lyrics needs --language ({0})".format(", ".join(LANGUAGE_NAMES)))
    artist, title = artist_title(args, parser)
    output = args.output or os.path.splitext(audio)[0] + ".txt"
    problem = output_problem(output, audio, args.lyrics)
    if problem:                                                         # also with --force
        sys.exit("error: {0} (-o)".format(problem))
    if os.path.exists(output) and not args.force:
        sys.exit("error: {0} exists, nothing written (--force overwrites it)".format(output))
    pipeline = TimingPipeline(ctc_model=args.ctc_model, vocal_model=args.vocal_model, rmvpe_model=args.rmvpe_model,
                              exact_lyrics=args.exact_lyrics, wildcard=args.wildcard, cache=args.cache)
    missing = pipeline.missing_models()
    if missing:
        sys.exit("error: the automatic timing needs these models: {0}; download them with: ultrastar-pitch "
                 "--download-models (or set ${1} for the lyrics model)".format(", ".join(missing), CTC_MODEL_ENV_VAR))
    try:
        text = read_lyrics_file(args.lyrics)
    except LyricsError as err:
        sys.exit("error: {0}".format(err))
    check_text = text if args.exact_lyrics else clean_lyrics(text, args.language).text
    other = other_language(check_text, args.language)
    if other:
        print("warning: the lyrics look like {0} ({1}), but --language is {2}. Words may get the wrong syllables."
              .format(LANGUAGE_NAMES[other], other, args.language))
    start = time.time()
    console.steps = True
    try:
        result = pipeline.create(audio, text, args.language, artist, title, output,
                                 detection_pipeline=detection_pipeline, postproc=args.no_postproc,
                                 progress=Progress(console.show))
    except (TimingModelError, LyricsError) as err:
        console.line()
        sys.exit("error: {0}".format(err))
    console.line()
    for line in lyrics_report(result):
        print(line)
    if result.left_out or result.added or result.uncertain:
        print("check these passages. To correct a line, write its start in front of it in the lyrics (\"@1:15 the text of "
              "the line\")\nand run again with --force" + (", which is much faster than the first time" if args.cache else ""))
    if result.left_out or result.added:
        print("(--exact-lyrics takes every line exactly as it is written)")
    notes = result.notes
    kinds = collections.Counter(n["kind"] for n in notes)
    print("wrote {0}: {1} lines, {2} notes ({3} golden, {4} freestyle, {5} rap), #BPM {6:.2f}, #GAP {7:.0f} ms "
          "({8:.0f} s)".format(output, len({n["line"] for n in notes}), len(notes), kinds["*"] + kinds["G"], kinds["F"],
                               kinds["R"] + kinds["G"], 15000.0 / result.beat_ms, result.gap_ms, time.time() - start))
    if os.path.dirname(os.path.abspath(output)) != os.path.dirname(os.path.abspath(audio)):
        print("note: #MP3 names {0}, keep the note file next to it".format(os.path.basename(audio)))
    return 0


def report_song(args, detection_pipeline: DetectionPipeline) -> None:
    """ note file hygiene of the last song: the structure errors were logged as warnings, the style hints on request """
    if args.lint:
        hints = note_hygiene.summarize(detection_pipeline.last_hygiene, note_hygiene.STYLE, args.fix)
        print("style: " + ("no hints" if not hints else "\n  " + "\n  ".join(hints)))
    if detection_pipeline.last_fixes:
        print("fixed: " + ", ".join(
            "{0} {1}".format(count, what) for what, count in detection_pipeline.last_fixes.items()))


def detect_folder(args, detection_pipeline: DetectionPipeline, console: Console) -> int:
    """ the pitch detection for all note files of a folder; returns the exit code """
    songs = find_songs(args.input)
    print("{0} note files in {1} ({2} other .txt files skipped)".format(len(songs.files), args.input, songs.skipped))
    todo = songs.files if args.force else songs.missing
    if len(todo) < len(songs.files):
        print("songs that have a new file already (<name>_new.txt), or one that was accepted: {0}, --force computes them "
              "again".format(len(songs.files) - len(todo)))
    results, code = [], 0
    progress = Progress(console.show)
    try:
        for path in todo:
            progress.next_song(len(todo))
            print("[{0}/{1}] {2}".format(progress.song, len(todo), os.path.relpath(path, args.input)), flush=True)
            results.append(detect_song(detection_pipeline, path, args.no_postproc, args.separate, progress))
            console.line()
            if results[-1].error:
                print("error: " + results[-1].error)
                code = 1
            else:
                report_song(args, detection_pipeline)
    except KeyboardInterrupt:
        print("\ncancelled" + ("" if args.force else ", the same command goes on with the missing songs"))
        code = 130
    if todo:
        print(summary(results, len(todo)))
    for result in results:
        if result.error:
            print("  failed: {0} ({1})".format(os.path.relpath(result.path, args.input), result.error))
    return code


def main():
    """ ultrastar-pitch entry point """
    if sys.argv[1:2] == [webgpu_check.WORKER_OPTION]:           # this is the process that tests the graphics card
        webgpu_check.worker(sys.argv[2:])
    if hasattr(sys.stdout, "reconfigure"):      # song names with letters that a log file does not know (windows: cp1252)
        sys.stdout.reconfigure(errors="backslashreplace")
    console = Console()
    try:
        run(console)
    except KeyboardInterrupt:               # Ctrl+C: temporary files are deleted on the way up to here
        print("\ncancelled")
        sys.exit(130)
    except ProjectParserError as err:
        console.line()
        sys.exit("error: {0}".format(err))


def run(console: Console):
    """ the command line """
    print("executing ultrastar-pitch " + __version__ + "\n")

    # define and parse flags
    parser = argparse.ArgumentParser(usage="%(prog)s [options] [args]")
    parser.add_argument(
        "input",
        nargs="?",
        default="notes.txt",
        help="name of project input file (default=notes.txt) or a folder: all note files in it and its subfolders "
        "get a new file <name>_new.txt next to them, with \"(new)\" behind the title; with --lyrics the audio file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="name of project output file, the title stays as it is (default=notes_new.txt next to the note file, with "
        "\"(new)\" behind the title; with --check-only <name>_fixed.txt next to the note file)",
    )
    parser.add_argument(
        "--check-only",
        default=False,
        action="store_true",
        help="only check the note file, without the pitch detection (no audio, no models); the input can "
        "also be a folder, all note files in it and its subfolders are checked. With --fix a fixed copy "
        "<name>_fixed.txt is written next to every file a fix changes, the originals stay as they are",
    )
    parser.add_argument(
        "--accept-new",
        default=False,
        action="store_true",
        help="let the new file of a song take the place of the old one: <name>_new.txt or notes_new.txt gets the name and "
        "the title of the old file, which stays as <name>_old.txt.bak. The input can also be a folder: all new files in it and "
        "its subfolders are listed and accepted after a question. A new file is left alone if its artist or title is not "
        "that of the old file, or if the old file was changed later (--force accepts the latter)",
    )
    parser.add_argument(
        "-a",
        "--accuracy",
        default=False,
        action="store_true",
        help="output the prediction accuracy (for debugging)",
    )
    parser.add_argument(
        "-m",
        "--no-postproc",
        default=True,
        action="store_false",
        help="disable statistical postprocessing",
    )
    parser.add_argument(
        "-s",
        "--separate",
        default=False,
        action="store_true",
        help="isolate the vocals before the detection (slow, needs the separation model); "
        "the vocals are saved as vocals.wav next to the note file and reused next time",
    )
    parser.add_argument(
        "--vocal-model",
        default=None,
        help="path of the vocal separation model (default: $" + MODEL_ENV_VAR
        + " or the user data folder)",
    )
    parser.add_argument(
        "--rmvpe-model",
        default=None,
        help="path of the RMVPE pitch model, combined with the built-in classifier (default: $"
        + RMVPE_MODEL_ENV_VAR + " or the user data folder; without the model only the built-in "
        "classifier is used)",
    )
    parser.add_argument(
        "--pitchnet-model",
        default=None,
        help="path of another pitch classifier onnx (default: the built-in pitchnet_2026_12_29; the model of "
        "the 1.x versions is ultrastar_pitch/binaries/pitchnet_2020_12_14.onnx)",
    )
    parser.add_argument(
        "--no-rmvpe",
        default=True,
        dest="use_rmvpe",
        action="store_false",
        help="use the built-in classifier only, even if the RMVPE model is installed",
    )
    parser.add_argument(
        "--no-timing-correction",
        default=True,
        dest="correct_timing",
        action="store_false",
        help="analyse the notes exactly at the timing of the file; by default a clear offset between notes "
        "and singing (wrong #GAP) is measured with RMVPE and used for the analysis (the file keeps its timing)",
    )
    parser.add_argument(
        "--no-context-model",
        default=True,
        dest="use_context_model",
        action="store_false",
        help="postprocess without the note context network (only repetition pooling and the soft key prior); "
        "by default the network corrects uncertain notes from their neighbours (with a frame model such as the "
        "built-in classifier)",
    )
    parser.add_argument(
        "--fix",
        default=(),
        metavar="LIST",
        type=fix_list,
        help="fix the note file in the output, comma separated: structure (overlapping notes, line breaks "
        "outside the pause, double line breaks, lines after E), linebreaks (line breaks where "
        "barbeque-squared's ultrastar-scripts put them), whitespace (spaces at the start of the next "
        "syllable instead of the end, ultrastar-scripts) or all; by default only the pitches are changed",
    )
    parser.add_argument(
        "--lint",
        default=False,
        action="store_true",
        help="also report style hints: the conventions of barbeque-squared's ultrastar-scripts (line break "
        "positions, spaces, golden notes, #YEAR/#LANGUAGE/#GENRE), #VERSION, encoding and missing "
        "cover/background/video files",
    )
    parser.add_argument(
        "--lyrics",
        default=None,
        metavar="FILE",
        help="automatic timing: write a complete note file for the audio file (the first argument) and these "
        "lyrics (plain text, one line per sung phrase; lyrics from the web work as they are: labels like [Chorus] and "
        "counts like x2 are resolved, lines that are not sung are left out, repeats that are not written out are "
        "added, and the program lists them, also lines that may be in the wrong place; \"@1:15\" in front of a line or "
        "word says when it starts); needs --language and the models lyrics, vocals and rmvpe "
        "(--download-models). The note file is written next to the audio file as <audio name>.txt (or -o), an "
        "existing file only with --force",
    )
    parser.add_argument(
        "--exact-lyrics",
        default=False,
        action="store_true",
        help="with --lyrics: take the lyrics exactly as they are written: every line once and in this order, a hyphen "
        "in a word separates its syllables",
    )
    parser.add_argument(
        "--no-wildcard",
        dest="wildcard",
        default=True,
        action="store_false",
        help="with --lyrics: like --exact-lyrics, and all singing belongs to the lyrics (without room for ad-libs "
        "before, between and after the lines), the alignment of version 2.1.0",
    )
    parser.add_argument(
        "--language",
        default=None,
        choices=list(LANGUAGE_NAMES),
        help="with --lyrics: language of the lyrics: " + ", ".join(
            "{0} ({1})".format(code, name.replace(" (", ", ").rstrip(")")) for code, name in LANGUAGE_NAMES.items()),
    )
    parser.add_argument(
        "--artist",
        default=None,
        help="with --lyrics: #ARTIST of the note file (default: from the audio file name \"Artist - Title\")",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="with --lyrics: #TITLE of the note file (default: from the audio file name \"Artist - Title\")",
    )
    parser.add_argument(
        "--ctc-model",
        default=None,
        help="with --lyrics: path of the lyrics alignment model (default: $" + CTC_MODEL_ENV_VAR
        + " or the user data folder)",
    )
    parser.add_argument(
        "--force",
        default=False,
        action="store_true",
        help="with --lyrics: overwrite an existing note file; with a folder: compute the songs again that have a new "
        "file already, or one that was accepted; with --accept-new: also if the old file was changed later",
    )
    parser.add_argument(
        "--no-cache",
        dest="cache",
        default=True,
        action="store_false",
        help="with --lyrics: do not keep the analysis of the song (the last {0} songs stay in {1}, so another run with "
        "corrected lyrics is fast) and do not use a kept one".format(KEEP_SONGS, cache_dir().replace("%", "%%")),
    )
    parser.add_argument(
        "--download-models",
        nargs="?",
        const="all",
        choices=["all"] + sorted(MODELS),
        default=None,
        help="download the optional models (rmvpe, vocals, lyrics or all) into the user data folder and exit",
    )
    parser.add_argument(
        "--remove-old-models",
        default=False,
        action="store_true",
        help="list the model files in the user data folder that this version no longer needs (files of earlier "
        "versions, interrupted downloads), delete them after a question and exit",
    )
    parser.add_argument(
        "--graphics-card",
        nargs="?",
        const="test",
        choices=["test", "off"],
        default=None,
        help="test whether the large models compute right and faster on the graphics card of this computer (NVIDIA, AMD, "
        "Intel or Apple, without CUDA; needs a download of up to 19 MB), show what that means and use it from then on if "
        "you agree; \"off\": back to the CPU",
    )
    parser.add_argument(
        "-g",
        "--gui",
        default=False,
        action="store_true",
        help="enable graphical interface",
    )
    parser.add_argument(
        "-l",
        "--log",
        default="warning",
        help="set logging level, e.g.  --log debug, --log warning",
    )
    args = parser.parse_args()
    # define and set logging level
    log_levels = {
        "critical": logging.CRITICAL,
        "error": logging.ERROR,
        "warn": logging.WARNING,
        "warning": logging.WARNING,
        "info": logging.INFO,
        "debug": logging.DEBUG,
    }
    logging.basicConfig(
        format="%(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
        level=log_levels.get(args.log.lower()),
    )
    # configure and init pipeline pitch detection
    if args.download_models:
        names = sorted(MODELS) if args.download_models == "all" else [args.download_models]
        print("downloading into " + user_model_dir())

        def show(file_name: str, done: int, total: int):
            print("  {0}: {1:.0f} / {2:.0f} MB".format(file_name, done / 1e6, total / 1e6), end="\r", flush=True)

        try:
            for path in download_models(names, progress=show):
                print("\n  ok: " + path)
        except ModelDownloadError as err:
            print()
            sys.exit("error: {0}".format(err))
        if args.remove_old_models:
            sys.exit(remove_old_models())
        old = obsolete_files()
        if old:
            print("note: {0} old model file(s) ({1:.0f} MB) are no longer needed, see --remove-old-models".format(
                len(old), sum(size for _, size in old) / 1e6))
        return
    if args.remove_old_models:
        sys.exit(remove_old_models())
    if args.graphics_card:
        sys.exit(graphics_card(args, console))
    if args.gui and args.lyrics:
        parser.error("--gui and --lyrics can't be combined")
    if args.accept_new and (args.check_only or args.lyrics or args.output):
        parser.error("--accept-new can't be combined with --check-only, --lyrics or -o")
    if args.check_only:
        if args.lyrics:
            parser.error("--check-only and --lyrics can't be combined")
        sys.exit(check_only(args, parser))
    if args.accept_new:
        sys.exit(accept_new_files(args, parser))
    folder = os.path.isdir(args.input) and not args.lyrics
    if folder and args.output:
        parser.error("-o needs a single note file, in a folder the new files are named <name>_new.txt")
    if folder and args.accuracy:
        parser.error("--accuracy needs a single note file")
    for option in ("vocal_model", "rmvpe_model", "pitchnet_model", "ctc_model"):
        path = getattr(args, option)
        if path and not os.path.isfile(path):
            parser.error("--{0}: no such file: {1}".format(option.replace("_", "-"), path))
    vocal_model = args.vocal_model or default_model_path()
    if args.separate and not vocal_model:
        parser.error(
            "--separate needs the vocal separation model: run --download-models vocals, pass "
            "--vocal-model or set $" + MODEL_ENV_VAR
        )
    newer = newer_model(vocal_model) if (args.separate or args.lyrics) and not args.vocal_model else None
    if newer:
        print("note: the vocal separation still uses the model of an earlier version (download the new one, {0:.0f} MB, "
              "with: ultrastar-pitch --download-models vocals)".format(newer.size / 1e6))
    models = webgpu_check.installed_models(vocal_model, args.rmvpe_model or default_rmvpe_path(), args.ctc_model)
    if not args.gui and webgpu.status(list(models.values())) == webgpu.CHANGED:
        reason = webgpu_check.reason_to_repeat()
        print("note: " + reason[0].lower() + reason[1:] + " Repeat it with: ultrastar-pitch --graphics-card")
    conflict = package_conflict()
    if conflict:
        logging.warning(conflict)
    detection_pipeline = DetectionPipeline(
        ProjectParser(),
        AudioPreprocessor(stride=128),
        PitchClassifier(args.pitchnet_model),
        StochasticPostprocessor(),
        vocal_model=vocal_model,
        rmvpe_model=args.rmvpe_model,
        use_rmvpe=args.use_rmvpe,
        correct_timing=args.correct_timing,
        use_context_model=args.use_context_model,
        fixes=args.fix,
        style_check=args.lint,
    )
    if args.lyrics and not args.gui:
        sys.exit(create_notes(args, parser, detection_pipeline, console))
    if args.use_rmvpe and not (args.rmvpe_model or default_rmvpe_path()):
        print(
            "note: rmvpe.onnx not found, using the built-in classifier only "
            "(download it with: ultrastar-pitch --download-models)"
        )
    # run graphical user interface for pitch detection
    if args.gui or getattr(sys, "frozen", False):
        from .editor import GuiDependencyError, launch_editor

        initial_file = args.input if args.input and os.path.isfile(args.input) else None
        try:
            code = launch_editor(detection_pipeline=detection_pipeline, initial_file=initial_file)
        except GuiDependencyError as err:
            sys.exit("error: {0}".format(err))
        if code:
            sys.exit(code)
        return
    # run command line interface for pitch detection
    if folder:
        sys.exit(detect_folder(args, detection_pipeline, console))
    pitches_old, pitches_new = detection_pipeline.transform(
        args.input, args.output or os.path.join(os.path.dirname(args.input), NEW_FILE_NAME), args.no_postproc,
        separate_vocals=args.separate, progress=Progress(console.show), mark_title=not args.output
    )
    console.line()
    print("models: {0}, audio: {1}".format(detection_pipeline.last_models, detection_pipeline.last_sources))
    timing = detection_pipeline.last_timing
    if timing is not None:
        print("timing: offset {0:+.0f} ms (correlation {1:.2f}), {2}".format(
            1000 * timing.offset_s, timing.height,
            "used for the analysis" if timing.applied_s else "analysed at the timing of the file"))
    report_song(args, detection_pipeline)
    # output confusion matrix with prediction score
    if args.accuracy and len(pitches_old):
        prediction_score(np.array(pitches_old), np.array(pitches_new))
    elif args.accuracy:
        print("accuracy: the file has no notes with pitch (':' or '*')")
