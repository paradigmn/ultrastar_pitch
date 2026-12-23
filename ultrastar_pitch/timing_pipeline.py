#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          timing_pipeline.py
@brief         automatic timing: lyrics + audio -> a complete UltraStar note file
@author        paradigm

Steps (the defaults of the development pipeline dev/timing_baseline_ctc.py as evaluated on the validation songs):
  1. decode the mix (16 kHz mono) and separate the vocals (HTDemucs, vocal_separator.py);
  2. cuenet (cuenet.py) on vocals and mix: per 10 ms the probabilities of note activity, start and end, and of the
     note kinds; RMVPE on the vocals: the sung pitch per 10 ms;
  3. the CTC model (ctc_aligner.py) on the vocals, the lyrics split into syllables (lyrics.py) and aligned to it;
  4. the notes (note_timing.py): starts chosen among the cuenet onsets (onset_reranker.py), melisma notes, pauses,
     #BPM / #GAP from the tempo, golden and freestyle notes, line breaks;
  5. the pitches with the pitch detection of the tool (DetectionPipeline) on the mix and the vocals.
The models: the CTC model, the separation model and RMVPE are downloads (--download-models), cuenet, the onset
reranker and the syllable dictionary are part of the package.
"""

import logging
import os
import tempfile
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import lyrics as lyrics_mod
from . import rmvpe as rmvpe_mod
from .ctc_aligner import CtcModel, close_line_gaps
from .cuenet import COMBO_MODEL_NAME, KINDS_MODEL_NAME, CueNet, binary_path
from .lyrics_match import match_lyrics
from .model_files import CTC_MODEL_ENV_VAR, CTC_MODEL_FILE_NAME, find_model
from .note_timing import (estimate_grid, make_notes, note_kinds, pause_convention, rap_song, refine_segments,
                          render_note_file)
from .onset_reranker import Reranker
from .project_parser import ProjectParser, set_output_mode
from .vocal_separator import VocalSeparator, default_model_path as default_vocal_path

logger = logging.getLogger(__name__)

SR = 16000
VOICED_CONF = 0.15              # RMVPE voicing threshold
# share of the lines left out from which lyrics_report asks whether the lyrics belong to the song: none of 226
# validation songs with its own complete lyrics, 5 of 188 with lyrics from the web, 73 % with those of another song
MANY_LEFT_OUT = 0.15
SHORT_LINE = 36                 # characters of a line in a report with a limit


class TimingModelError(Exception):
    """ a model of the automatic timing is missing """


class TimingResult(NamedTuple):
    sylls: List[dict]
    beat_ms: float
    gap_ms: float
    notes: List[dict]
    left_out: Sequence[Tuple[float, str]] = ()      # (time in s, text) of the lines that are not sung ...
    added: Sequence[Tuple[float, str]] = ()         # ... and of the repeats that the lyrics do not write out
    labels: int = 0                                 # what lyrics.clean_lyrics took out of the text ...
    written_out: int = 0                            # ... and the lines it added for "x2" and "[Chorus]"


def lyrics_report(result: TimingResult, limit: int = 0) -> List[str]:
    """ what differs between the lyrics and the note file, as text lines for the user: labels and counts that were
        resolved, lines that were left out or added. limit: at most so many of each, shortened (for a small window) """
    def clock(seconds: float) -> str:
        return "{0}:{1:02d}".format(int(seconds) // 60, int(seconds) % 60)

    def count(n: int) -> str:
        return "1 line" if n == 1 else "{0} lines".format(n)

    out = []
    if result.labels:
        out.append("lyrics: {0} without singing taken out (labels, tags)".format(count(result.labels)))
    if result.written_out:
        out.append("lyrics: {0} written out for repeats (\"x2\", \"[Chorus]\")".format(count(result.written_out)))
    n_lines = max(1, len({s["line"] for s in result.sylls}) - len(result.added) + len(result.left_out))
    for head, word, lines in (
            ("left out, not found in the singing ({0} of {1} lines):".format(len(result.left_out), n_lines), "after",
             result.left_out),
            ("added, sung once more ({0}):".format(count(len(result.added))), "at", result.added)):
        shown = lines
        if limit:
            shown = [(t, text if len(text) <= SHORT_LINE else text[:SHORT_LINE - 4] + " ...") for t, text in lines[:limit]]
        if lines:
            out += [head] + ["  {0} {1}  {2}".format(word, clock(t), text) for t, text in shown]
        if len(shown) < len(lines):
            out.append("  ... and {0} more".format(len(lines) - len(shown)))
    if len(result.left_out) >= MANY_LEFT_OUT * n_lines:
        out.append("warning: {0:.0f} % of the lines were not found in the singing, are these the lyrics of this song and "
                   "this version of it?".format(100 * len(result.left_out) / n_lines))
    return out


def default_ctc_path() -> Optional[str]:
    """ path of the CTC model ($ULTRASTAR_PITCH_CTC_MODEL, executable folder, user data folder, models/ next to
        the sources) or None """
    return find_model(CTC_MODEL_FILE_NAME, CTC_MODEL_ENV_VAR)


def gpu_available() -> bool:
    import onnxruntime as ort
    return "CUDAExecutionProvider" in ort.get_available_providers()


def rmvpe_midi(rmvpe: rmvpe_mod.Rmvpe, vocals: np.ndarray) -> np.ndarray:
    """ the sung pitch per 10 ms as MIDI number (float32, 0 = unvoiced) from 16 bit vocals """
    sal = rmvpe.salience(np.asarray(vocals).astype(np.float32) / 32768.0)
    f0, _conf = rmvpe_mod.decode_salience(sal, threshold=VOICED_CONF)
    midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
    return midi.astype(np.float32)


def notes_from_features(sylls: List[dict], emission: np.ndarray, ctc: CtcModel, probs: np.ndarray,
                        kind_probs: Optional[np.ndarray], midi: np.ndarray, reranker: Optional[Reranker],
                        exact_lyrics: bool = False, wildcard: bool = True) -> TimingResult:
    """ steps 3 (alignment) and 4 from the computed features: the CTC emission of the vocals, the cuenet
        probabilities (probs: activity, onset, offset; kind_probs: the note kind model) and the RMVPE track.
        exact_lyrics, wildcard: see TimingPipeline """
    match = match_lyrics(emission, sylls, ctc, probs[0], probs[1], wildcard=wildcard, exact=exact_lyrics)
    sylls = match.sylls
    times = close_line_gaps(sylls, match.times)
    segments = refine_segments(sylls, times, midi, probs, reranker)
    segments = pause_convention(sylls, segments, voiced=midi > 0)
    beat_ms, gap_ms, _period_ms = estimate_grid(probs[1])
    kinds = None
    if kind_probs is not None and kind_probs.shape[0] >= 6:
        kinds = rap_song(segments, note_kinds(segments, kind_probs))
    gap_ms, notes = make_notes(sylls, segments, beat_ms, gap_ms, kinds)
    return TimingResult(sylls, beat_ms, gap_ms, notes, match.left_out, match.added)


def header_lines(artist: str, title: str, language: str, audio_name: str) -> List[str]:
    """ the header of a new note file (format version 1) """
    return ["#TITLE:" + title, "#ARTIST:" + artist,
            "#LANGUAGE:" + lyrics_mod.LANGUAGE_NAMES.get(language, language), "#MP3:" + audio_name]


class TimingPipeline:
    """ lyrics + audio -> note file. Only one model is in memory at a time: it is loaded for its step and dropped when
        the next one is loaded (all of them together need more than 8 GB of graphics memory).

        The lyrics may differ from the singing: labels like "[Chorus]" and counts like "x2" are resolved
        (lyrics.clean_lyrics), a line that is not sung is left out, a repeat that is not written out is added
        (lyrics_match.py). exact_lyrics: none of this, every line is sung once and in this order, a hyphen in a word
        separates its syllables. wildcard=False: in addition all singing belongs to the lyrics, the alignment of
        version 2.1.0 """

    def __init__(self, ctc_model: Optional[str] = None, vocal_model: Optional[str] = None,
                 rmvpe_model: Optional[str] = None, gpu: Optional[bool] = None, use_reranker: bool = True,
                 num_threads: int = 0, exact_lyrics: bool = False, wildcard: bool = True):
        self.ctc_model = ctc_model or default_ctc_path()
        self.vocal_model = vocal_model or default_vocal_path()
        self.rmvpe_model = rmvpe_model or rmvpe_mod.default_model_path()
        self.gpu = gpu_available() if gpu is None else gpu
        self.use_reranker = use_reranker
        self.num_threads = num_threads
        self.exact_lyrics = exact_lyrics or not wildcard
        self.wildcard = wildcard
        self._models = {}
        self.cpu_fallbacks: List[str] = []      # models that failed on the GPU and run on the CPU since

    def missing_models(self) -> List[str]:
        """ names of the downloads (--download-models NAME) that are not installed """
        missing = []
        for name, path in (("lyrics", self.ctc_model), ("vocals", self.vocal_model), ("rmvpe", self.rmvpe_model)):
            if not path or not os.path.isfile(path) or (name == "lyrics" and not os.path.isfile(path + ".json")):
                missing.append(name)
        return missing

    def _providers(self, gpu: bool) -> Sequence:
        """ CTC model and cuenet: CUDA with the default cuDNN algorithm search (it respects the free memory; the
            HEURISTIC search of rmvpe.providers_for asked for a 10 GB workspace in the CTC model while the other
            sessions held their memory), as the development pipeline ran them """
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]

    def _model(self, name: str, gpu: Optional[bool] = None):
        """ the model of a step, loaded on demand; the model of the step before is dropped first. A model that failed on
            the GPU (_run) is loaded on the CPU from then on """
        if gpu is None:
            gpu = self.gpu and name not in self.cpu_fallbacks
        if name not in self._models:
            self._models.clear()
            if name == "separator":
                self._models[name] = VocalSeparator(self.vocal_model, num_threads=self.num_threads,
                                                    providers=None if gpu else ["CPUExecutionProvider"])
            elif name == "rmvpe":
                self._models[name] = rmvpe_mod.Rmvpe(self.rmvpe_model, threads=self.num_threads, gpu=gpu)
            elif name == "ctc":
                self._models[name] = CtcModel(self.ctc_model, self._providers(gpu), self.num_threads)
            elif name in ("combo", "kinds"):
                file_name = COMBO_MODEL_NAME if name == "combo" else KINDS_MODEL_NAME
                self._models[name] = CueNet(binary_path(file_name), self._providers(gpu), self.num_threads)
            elif name == "reranker":
                self._models[name] = Reranker()
        return self._models[name]

    def _run(self, name: str, fn):
        """ fn(model); if the model fails on the GPU (e.g. out of memory, also while loading), once more on the CPU;
            a model that already runs on the CPU after such a fallback raises its error """
        try:
            return fn(self._model(name))
        except Exception as err:  # onnxruntime raises a variety of exception types
            if not self.gpu or name not in ("ctc", "combo", "kinds") or name in self.cpu_fallbacks:
                raise
            logger.warning("%s failed on the GPU (%s), computing it on the CPU", name, str(err)[-200:])
            self._models.pop(name, None)    # absent if the model failed while loading (cuenet loads in __init__)
            self.cpu_fallbacks.append(name)
            return fn(self._model(name, gpu=False))

    def analyse(self, audio_path: str, lyrics_text: str, language: str, mode: str = "dict",
                progress: Optional[Callable[[int, int], None]] = None,
                status: Optional[Callable[[str], None]] = None):
        """ steps 1 - 4 for one song: (TimingResult, mix, vocals), mix and vocals as 16 kHz 16 bit samples. mode: see
            lyrics.syllables; progress(done, total) reports the separation, status(text) the steps """
        missing = self.missing_models()
        if missing:
            raise TimingModelError("the automatic timing needs these downloads: {0} (ultrastar-pitch "
                                   "--download-models)".format(", ".join(missing)))
        say = status or (lambda text: None)
        cleaned = lyrics_mod.CleanLyrics(lyrics_text, 0, 0)
        if not self.exact_lyrics and mode == "dict":
            cleaned = lyrics_mod.clean_lyrics(lyrics_text, language)
        sylls = lyrics_mod.syllables(cleaned.text, language, mode, split_compounds=not self.exact_lyrics)
        if not sylls:
            raise lyrics_mod.LyricsError("the lyrics contain no words")
        parser = ProjectParser()
        say("decoding the audio")
        mix = np.asarray(parser.decode_audio_file(audio_path, SR), dtype=np.int16)
        say("separating the vocals")
        vocals = np.asarray(parser.separate_audio_file(audio_path, SR, self._model("separator"), progress),
                            dtype=np.int16)
        say("note starts and kinds (cuenet)")
        probs = self._run("combo", lambda net: net.probs(vocals, mix))
        kind_probs = self._run("kinds", lambda net: net.probs(vocals, mix))
        say("sung pitch (RMVPE)")
        midi = rmvpe_midi(self._model("rmvpe"), vocals)
        say("lyrics alignment")
        emission = self._run("ctc", lambda model: model.emission(vocals.astype(np.float32) / 32768.0))
        ctc = self._model("ctc")
        say("notes")
        reranker = self._model("reranker") if self.use_reranker else None
        result = notes_from_features(sylls, emission, ctc, probs, kind_probs, midi, reranker, self.exact_lyrics,
                                     self.wildcard)
        return result._replace(labels=cleaned.labels, written_out=cleaned.written_out), mix, vocals

    def create(self, audio_path: str, lyrics_text: str, language: str, artist: str, title: str, output: str,
               detection_pipeline=None, postproc: bool = True,
               progress: Optional[Callable[[int, int], None]] = None,
               status: Optional[Callable[[str], None]] = None) -> TimingResult:
        """ the note file for an audio file and its lyrics, written to output (it should be next to the audio
            file, #MP3 names the audio file). With detection_pipeline the pitches come from the pitch detection
            on the mix and the vocals (step 5), else they are the RMVPE medians of the notes """
        say = status or (lambda text: None)
        if detection_pipeline is not None:
            detection_pipeline.release_models()     # an earlier song may have loaded them (window)
        result, mix, vocals = self.analyse(audio_path, lyrics_text, language, progress=progress, status=status)
        text = render_note_file(header_lines(artist, title, language, os.path.basename(audio_path)),
                                result.beat_ms, result.gap_ms, result.notes)
        output = os.path.abspath(output)
        with tempfile.TemporaryDirectory(prefix="ultrastar_pitch_") as tmp:
            timed = os.path.join(tmp, "timed.txt")
            with open(timed, "w", encoding="utf-8", newline="\n") as file:
                file.write(text)
            if detection_pipeline is None:
                _copy_atomic(timed, output)
            else:
                say("pitches")
                self._models.clear()                # the pitch detection loads its own models
                detection_pipeline.transform(timed, output, postproc, use_vocals=True, audio=(mix, vocals))
        return result


def _copy_atomic(src: str, dst: str) -> None:
    """ copy src to dst through a temporary file in the folder of dst """
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            out.write(inp.read())
        set_output_mode(tmp, dst)
        os.replace(tmp, dst)
        tmp = None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)
