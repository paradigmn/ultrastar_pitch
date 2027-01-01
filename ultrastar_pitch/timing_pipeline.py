#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          timing_pipeline.py
@brief         automatic timing: lyrics + audio -> a complete UltraStar note file
@author        paradigm

Steps (the defaults of the development pipeline dev/timing_baseline_ctc.py as evaluated on the validation songs):
  1. decode the mix (16 kHz mono) and separate the vocals (SC-Former, vocal_separator.py);
  2. cuenet (cuenet.py) on vocals and mix: per 10 ms the probabilities of note activity, start and end, and of the
     note kinds; RMVPE on the vocals: the sung pitch per 10 ms;
  3. the CTC model (ctc_aligner.py) on the vocals, the lyrics split into syllables (lyrics.py) and aligned to it;
  4. the notes (note_timing.py): starts chosen among the cuenet onsets (onset_reranker.py), melisma notes, pauses,
     #BPM / #GAP from the tempo, golden and freestyle notes, line breaks; which lines may be in the wrong place
     (line_confidence.py);
  5. the pitches with the pitch detection of the tool (DetectionPipeline) on the mix and the vocals.
What the networks compute for a song (steps 1 to 3) is kept, so a second run with corrected lyrics is fast
(analysis_cache.py).
The models: the CTC model, the separation model and RMVPE are downloads (--download-models), cuenet, the onset
reranker and the syllable dictionary are part of the package.
"""

import inspect
import logging
import os
import tempfile
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import analysis_cache
from . import lyrics as lyrics_mod
from . import rmvpe as rmvpe_mod
from .ctc_aligner import CtcModel, close_line_gaps
from .cuenet import COMBO_MODEL_NAME, KINDS_MODEL_NAME, CueNet, binary_path
from .line_confidence import RISK_LIMIT, line_risks
from .lyrics_match import line_text, match_lyrics
from .model_files import CTC_MODEL_ENV_VAR, CTC_MODEL_FILE_NAME, find_model
from .note_timing import (estimate_grid, make_notes, note_kinds, pause_convention, rap_song, refine_segments,
                          render_note_file)
from .onnx_providers import CPU, CUDA, default_providers, gpu_available, gpu_in_use, low_memory_machine, release_memory
from .onset_reranker import Reranker
from .progress import (ALIGNMENT, DECODING, KEPT_ANALYSIS, NOTE_STARTS, NOTES, PITCHES, SEPARATION, SUNG_PITCH,
                       Progress)
from .project_parser import ProjectParser, set_output_mode
from .version import __version__
from .vocal_separator import VocalSeparator, default_model_path as default_vocal_path

logger = logging.getLogger(__name__)

SR = 16000
VOICED_CONF = 0.15              # RMVPE voicing threshold
# share of the lines left out from which lyrics_report asks whether the lyrics belong to the song: none of 226
# validation songs with its own complete lyrics, 5 of 188 with lyrics from the web, 73 % with those of another song
MANY_LEFT_OUT = 0.15
SHORT_LINE = 36                 # characters of a line in a report with a limit
MAX_WORDS = 5                   # examples of words without Latin letters in the report
# share of letters of another script from which the lyrics are refused: at most 0.5 % in 249 validation songs, at least
# 52 % in songs whose lyrics are written in Cyrillic or Chinese letters
MAX_OTHER_SCRIPT = 0.1


class TimingModelError(Exception):
    """ a model of the automatic timing is missing """


class TimingResult(NamedTuple):
    sylls: List[dict]
    beat_ms: float
    gap_ms: float
    notes: List[dict]
    left_out: Sequence[Tuple[float, str]] = ()      # (time in s, text) of the lines that are not sung ...
    added: Sequence[Tuple[float, str]] = ()         # ... and of the repeats that the lyrics do not write out
    uncertain: Sequence[Tuple[float, str, float]] = ()  # (start in s, text, risk) of the lines with a doubtful place
    labels: int = 0                                 # what lyrics.clean_lyrics took out of the text ...
    written_out: int = 0                            # ... and the lines it added for "x2" and "[Chorus]"


class Analysis(NamedTuple):
    """ what the networks compute for a song; it does not depend on the lyrics """
    vocals: np.ndarray          # 16 kHz, 16 bit
    probs: np.ndarray           # cuenet: note activity, onset, offset
    kind_probs: np.ndarray      # cuenet: the note kinds
    midi: np.ndarray            # the sung pitch (rmvpe_midi)
    emission: np.ndarray        # CTC model, float16
    salience_mix: np.ndarray    # RMVPE, float16, for the pitch detection
    salience_vocals: np.ndarray


def lyrics_report(result: TimingResult, limit: int = 0) -> List[str]:
    """ what the user should know about the lines of the note file, as text lines: labels and counts that were resolved,
        lines that were left out or added, lines whose place is uncertain. limit: at most so many of each (of the
        uncertain ones those with the highest risk), shortened (for a small window) """
    def clock(seconds: float) -> str:
        return "{0}:{1:02d}".format(int(seconds) // 60, int(seconds) % 60)

    def count(n: int) -> str:
        return "1 line" if n == 1 else "{0} lines".format(n)

    out = []
    if result.labels:
        out.append("lyrics: {0} without singing taken out (labels, tags)".format(count(result.labels)))
    if result.written_out:
        out.append("lyrics: {0} written out for repeats (\"x2\", \"[Chorus]\")".format(count(result.written_out)))
    words: List[str] = []
    for s in result.sylls:
        words = words + [s["text"]] if s["word_start"] or not words else words[:-1] + [words[-1] + s["text"]]
    unread = [w.strip(",.;:!?\"()") for w in words if not any(map(lyrics_mod.latin, w))]
    if unread:
        out.append("lyrics: {0} without Latin letters, the place in the note file is a guess (write numbers as words): "
                   "{1}".format("1 word" if len(unread) == 1 else "{0} words".format(len(unread)),
                                ", ".join(unread[:MAX_WORDS]) + (", ..." if len(unread) > MAX_WORDS else "")))
    written = len({s["line"] for s in result.sylls})
    n_lines = max(1, written - len(result.added) + len(result.left_out))
    uncertain = sorted(result.uncertain, key=lambda x: -x[2])
    uncertain = sorted(uncertain[:limit or None]) + sorted(uncertain[limit:] if limit else [])
    for head, word, lines in (
            ("left out, not found in the singing ({0} of {1} lines):".format(len(result.left_out), n_lines), "after",
             result.left_out),
            ("added, sung once more ({0}):".format(count(len(result.added))), "at", result.added),
            ("uncertain, perhaps in the wrong place ({0} of {1} lines):".format(len(uncertain), written), "at",
             [(t, text) for t, text, _ in uncertain])):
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


def output_problem(output: str, audio_path: str, lyrics_path: str) -> Optional[str]:
    """ why the note file must not be written there: it would replace the lyrics (often named like the song, and so is the
        note file) or the audio file """
    for kind, path in (("lyrics", lyrics_path), ("audio", audio_path)):
        if os.path.exists(output) and os.path.samefile(output, path):
            return "the note file would replace the {0} file {1}: rename that file or choose another output".format(
                kind, path)
    return None


def default_ctc_path() -> Optional[str]:
    """ path of the CTC model ($ULTRASTAR_PITCH_CTC_MODEL, executable folder, user data folder, models/ next to
        the sources) or None """
    return find_model(CTC_MODEL_FILE_NAME, CTC_MODEL_ENV_VAR)


def rmvpe_midi(salience: np.ndarray) -> np.ndarray:
    """ the sung pitch per 10 ms as MIDI number (float32, 0 = unvoiced) from the RMVPE salience of the vocals """
    f0, _conf = rmvpe_mod.decode_salience(salience, threshold=VOICED_CONF)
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
    segments = refine_segments(sylls, times, midi, probs, reranker, emission=emission, ctc_labels=ctc.labels)
    segments = pause_convention(sylls, segments, voiced=midi > 0)
    beat_ms, gap_ms, _period_ms = estimate_grid(probs[1])
    kinds = None
    if kind_probs is not None and kind_probs.shape[0] >= 6:
        kinds = note_kinds(segments, kind_probs)
    gap_ms, notes = make_notes(sylls, segments, beat_ms, gap_ms, kinds)
    # the repeats that were added are reported anyway, and the user has seen to the lines with a given start
    known = set(match.added_lines) | {s["line"] for s in sylls if "start" in s}
    risks = line_risks(emission, sylls, times, ctc, probs[0], probs[1], wildcard)
    uncertain = []
    for line in sorted(k for k, risk in risks.items() if risk >= RISK_LIMIT and k not in known):
        start = next(n["beat"] for n in notes if n["line"] == line) * beat_ms + gap_ms
        uncertain.append((start / 1000.0, line_text([s for s in sylls if s["line"] == line]), risks[line]))
    return TimingResult(sylls, beat_ms, gap_ms, notes, match.left_out, match.added, uncertain)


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
        version 2.1.0. cache: keep the analysis of the song for another run, or use the one kept by an earlier run """

    def __init__(self, ctc_model: Optional[str] = None, vocal_model: Optional[str] = None,
                 rmvpe_model: Optional[str] = None, gpu: Optional[bool] = None, use_reranker: bool = True,
                 num_threads: int = 0, exact_lyrics: bool = False, wildcard: bool = True, cache: bool = False):
        self.ctc_model = ctc_model or default_ctc_path()
        self.vocal_model = vocal_model or default_vocal_path()
        self.rmvpe_model = rmvpe_model or rmvpe_mod.default_model_path()
        self.gpu = gpu_in_use() if gpu is None else gpu
        self.use_reranker = use_reranker
        self.num_threads = num_threads
        self.exact_lyrics = exact_lyrics or not wildcard
        self.wildcard = wildcard
        self.cache = cache
        self._models = {}
        self.cpu_fallbacks: List[str] = []      # models that failed on the GPU and run on the CPU since

    def missing_models(self) -> List[str]:
        """ names of the downloads (--download-models NAME) that are not installed """
        missing = []
        for name, path in (("lyrics", self.ctc_model), ("vocals", self.vocal_model), ("rmvpe", self.rmvpe_model)):
            if not path or not os.path.isfile(path) or (name == "lyrics" and not os.path.isfile(path + ".json")):
                missing.append(name)
        return missing

    def _providers(self, gpu: bool, model_path: str) -> Sequence:
        """ CTC model and cuenet: CUDA with the default cuDNN algorithm search (it respects the free memory; the
            HEURISTIC search of rmvpe.providers_for asked for a 10 GB workspace in the CTC model while the other
            sessions held their memory), as the development pipeline ran them. Without CUDA, only the models that were
            tested with the graphics card run on it (webgpu.py) """
        if gpu and gpu_in_use() and not gpu_available():
            return default_providers(model_path)
        return [CUDA, CPU] if gpu else [CPU]

    def _model(self, name: str, gpu: Optional[bool] = None):
        """ the model of a step, loaded on demand; the model of the step before is dropped first. A model that failed on
            the GPU (_run) is loaded on the CPU from then on """
        if gpu is None:
            gpu = self.gpu and name not in self.cpu_fallbacks
        if name not in self._models:
            if self._models:
                self._models.clear()
                release_memory()
            if name == "separator":
                self._models[name] = VocalSeparator(self.vocal_model, num_threads=self.num_threads,
                                                    providers=None if gpu else [CPU])
            elif name == "rmvpe":
                self._models[name] = rmvpe_mod.Rmvpe(self.rmvpe_model, threads=self.num_threads, gpu=gpu)
            elif name == "ctc":
                self._models[name] = CtcModel(self.ctc_model, self._providers(gpu, self.ctc_model),
                                              self.num_threads)
            elif name in ("combo", "kinds"):
                path = binary_path(COMBO_MODEL_NAME if name == "combo" else KINDS_MODEL_NAME)
                self._models[name] = CueNet(path, self._providers(gpu, path), self.num_threads)
            elif name == "reranker":
                self._models[name] = Reranker()
        return self._models[name]

    def _run(self, name: str, fn):
        """ fn(model); if the model fails on the GPU (e.g. out of memory, also while loading), once more on the CPU;
            a model that already runs on the CPU after such a fallback raises its error """
        try:
            return fn(self._model(name))
        except Exception as err:  # onnxruntime raises a variety of exception types
            if not self.gpu or name not in ("separator", "rmvpe", "ctc", "combo", "kinds") or name in self.cpu_fallbacks:
                raise
            logger.warning("%s failed on the GPU (%s), computing it on the CPU", name, str(err)[-200:])
            self._models.pop(name, None)    # absent if the model failed while loading (cuenet loads in __init__)
            self.cpu_fallbacks.append(name)
            return fn(self._model(name, gpu=False))

    def _use_low_memory_chunks(self) -> bool:
        """Use smaller CPU chunk sizes on <= 8.5 GiB machines only when NOT running on a GPU (M2)."""
        return low_memory_machine() and not self.gpu

    def _run_networks(self, audio_path: str, mix: np.ndarray, progress: Progress) -> Analysis:
        """ all networks on one song """
        low_mem = self._use_low_memory_chunks()

        def _cuenet_probs(net, voc_arr, mix_arr):
            params = inspect.signature(net.probs).parameters
            kwargs = {}
            if low_mem and "chunk_s" in params:
                kwargs["chunk_s"] = 30.0
            if "progress" in params:
                kwargs["progress"] = progress
            return net.probs(voc_arr, mix_arr, **kwargs)

        def _rmvpe_sal(model, samples):
            audio = samples.astype(np.float32) / 32768.0
            if low_mem and "chunk_s" in inspect.signature(model.salience).parameters:
                return model.salience(audio, chunk_s=10, progress=progress.part)
            return model.salience(audio, progress=progress.part)

        def _ctc_em(model, samples):
            audio = samples.astype(np.float32) / 32768.0
            if low_mem and "chunk_s" in inspect.signature(model.emission).parameters:
                return model.emission(audio, progress=progress.part, chunk_s=15.0)
            return model.emission(audio, progress=progress.part)

        progress.step(SEPARATION)
        vocals = np.asarray(
            self._run("separator", lambda sep: ProjectParser().separate_audio_file(audio_path, SR, sep, progress.part)),
            dtype=np.int16,
        )
        progress.step(NOTE_STARTS)
        probs = self._run("combo", lambda net: _cuenet_probs(net, vocals, mix))
        progress.step(NOTE_STARTS)
        kind_probs = self._run("kinds", lambda net: _cuenet_probs(net, vocals, mix))

        # Cast RMVPE saliences to float16 immediately and release RMVPE before loading the 189 MB CTC model
        progress.step(SUNG_PITCH)
        salience_mix_f16 = self._run("rmvpe", lambda model: _rmvpe_sal(model, mix)).astype(np.float16)
        progress.step(SUNG_PITCH)
        salience_voc = self._run("rmvpe", lambda model: _rmvpe_sal(model, vocals))
        midi = rmvpe_midi(salience_voc)
        salience_voc_f16 = salience_voc.astype(np.float16)
        del salience_voc

        progress.step(ALIGNMENT)
        emission_f16 = self._run("ctc", lambda model: _ctc_em(model, vocals)).astype(np.float16)
        # Drop the 189 MB ONNX session immediately while keeping the lightweight JSON alphabet in self._models["ctc"]
        ctc_obj = self._models.get("ctc")
        if hasattr(ctc_obj, "release"):
            ctc_obj.release()
        else:
            release_memory()
        return Analysis(vocals, probs, kind_probs, midi, emission_f16, salience_mix_f16, salience_voc_f16)

    def _analysis(self, audio_path: str, mix: np.ndarray, progress: Progress) -> Analysis:
        """ the analysis kept by an earlier run, else that of the networks """
        if not self.cache:
            return self._run_networks(audio_path, mix, progress)
        extra_key = ("lowmem",) if self._use_low_memory_chunks() else ()
        key = analysis_cache.song_key(audio_path, (self.vocal_model, self.rmvpe_model, self.ctc_model), COMBO_MODEL_NAME,
                                      KINDS_MODEL_NAME, __version__, *extra_key)
        kept = analysis_cache.load(key)
        if kept is not None and set(kept) == set(Analysis._fields):
            progress.step(KEPT_ANALYSIS)
            return Analysis(**kept)
        analysis = self._run_networks(audio_path, mix, progress)
        analysis_cache.save(key, analysis._asdict())
        return analysis

    def analyse(self, audio_path: str, lyrics_text: str, language: str, mode: str = "dict",
                progress: Optional[Progress] = None) -> Tuple[TimingResult, np.ndarray, Analysis]:
        """ steps 1 - 4 for one song: the result, the mix as 16 kHz 16 bit samples and what the networks computed. mode:
            see lyrics.syllables """
        missing = self.missing_models()
        if missing:
            raise TimingModelError("the automatic timing needs these downloads: {0} (ultrastar-pitch "
                                   "--download-models)".format(", ".join(missing)))
        progress = progress or Progress()
        cleaned = lyrics_mod.CleanLyrics(lyrics_text, 0, 0)
        if not self.exact_lyrics and mode == "dict":
            cleaned = lyrics_mod.clean_lyrics(lyrics_text, language)
        sylls = lyrics_mod.syllables(cleaned.text, language, mode, split_compounds=not self.exact_lyrics)
        if not sylls:
            raise lyrics_mod.LyricsError("the lyrics contain no words")
        other = lyrics_mod.other_script(cleaned.text)
        if other >= MAX_OTHER_SCRIPT:
            raise lyrics_mod.LyricsError("{0:.0f} % of the letters in the lyrics are not Latin ones, and the program can "
                                         "only read those: write the lyrics as they sound (romanized)".format(100 * other))
        progress.plan([SEPARATION, NOTE_STARTS, NOTE_STARTS, SUNG_PITCH, SUNG_PITCH, ALIGNMENT, NOTES, PITCHES, PITCHES])
        progress.step(DECODING)
        mix = np.asarray(ProjectParser().decode_audio_file(audio_path, SR), dtype=np.int16)
        analysis = self._analysis(audio_path, mix, progress)
        ctc = self._model("ctc")                        # its alphabet; the network itself is not loaded for this
        progress.step(NOTES)
        reranker = self._model("reranker") if self.use_reranker else None
        result = notes_from_features(sylls, analysis.emission.astype(np.float32), ctc, analysis.probs,
                                     analysis.kind_probs, analysis.midi, reranker, self.exact_lyrics, self.wildcard)
        return result._replace(labels=cleaned.labels, written_out=cleaned.written_out), mix, analysis

    def create(self, audio_path: str, lyrics_text: str, language: str, artist: str, title: str, output: str,
               detection_pipeline=None, postproc: bool = True, progress: Optional[Progress] = None) -> TimingResult:
        """ the note file for an audio file and its lyrics, written to output (it should be next to the audio
            file, #MP3 names the audio file). With detection_pipeline the pitches come from the pitch detection
            on the mix and the vocals (step 5), else they are the RMVPE medians of the notes. A run stopped with
            progress.cancel() writes nothing """
        progress = progress or Progress()
        if detection_pipeline is not None:
            detection_pipeline.release_models()     # an earlier song may have loaded them (window)
        result, mix, analysis = self.analyse(audio_path, lyrics_text, language, progress=progress)
        text = render_note_file(header_lines(artist, title, language, os.path.basename(audio_path)),
                                result.beat_ms, result.gap_ms, result.notes)
        output = os.path.abspath(output)
        with tempfile.TemporaryDirectory(prefix="ultrastar_pitch_") as tmp:
            timed = os.path.join(tmp, "timed.txt")
            with open(timed, "w", encoding="utf-8", newline="\n") as file:
                file.write(text)
            if detection_pipeline is None:
                progress.check()                    # the last moment for a cancel
                _copy_atomic(timed, output)
            else:
                self._models.clear()                # the pitch detection loads its own models
                release_memory()
                detection_pipeline.transform(
                    timed, output, postproc, use_vocals=True, audio=(mix, analysis.vocals), progress=progress,
                    saliences=(analysis.salience_mix.astype(np.float32), analysis.salience_vocals.astype(np.float32)))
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
