#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          detection_pipeline.py
@brief         apply pitch detection with one pipeline
@author        paradigm

How the pitches are determined (end-to-end numbers: 197 evaluation songs, exact pitch class per note, dev/README.md):

  0. Note file hygiene (note_hygiene.py): the structure of the note file is checked (overlapping
     notes, misplaced line breaks, ...) and reported, on request also the style rules of
     barbeque-squared's ultrastar-scripts.
  1. Pitch model (packaged pitchnet_2026_12_29, a 3-window multiscale frame model): log probabilities
     of the 12 pitch classes, voicing and octave-register statistics per 10 ms frame of the whole song,
     summed per note. With RMVPE the spectra are shifted by the tuning offset of the voice (with vocals
     falling back to mix tuning when unreliable). Legacy models (pitchnet_2026_12_12, pitchnet_2020_12_14)
     can still be chosen.
  2. RMVPE (optional, rmvpe.onnx): the salience map summed per note and folded to the 12 pitch
     classes (tuning corrected), combined log-linearly with the pitch model (RMVPE weight 0.25 with
     the frame model, 0.6 with the old model: ensemble_weights); without it the pitch model is used alone.
  3. Vocals (optional): with vocals (#VOCALS, a saved vocals.wav or the separation) both models run on
     the mix AND on the vocals and both votes are combined (vocals share 0.5 with the frame model).
  4. Timing check (timing_check.py, needs RMVPE): the RMVPE voicing is cross-correlated with the
     note on/off signal. A clear offset between notes and audio (wrong #GAP) is used for the analysis
     (the file keeps its timing). Notes and audio that hardly fit together and a drifting timing
     (wrong #BPM) are reported as warnings. Measured with the old model: +3.2 points [+2.0 .. +4.4].
  5. Postprocessing:
     a) repetition pooling (repetition_pooling.py): notes of phrases that repeat (same lyrics or
        same rhythm) share their scores, each repetition shifted by its best fitting transposition;
     b) the pseudo key of the song is detected and its pitch class probabilities are added as a
        soft prior to the log scores (StochasticPostprocessor.correct_scores);
     c) with a frame model, the note context network (context_model.py, the average of four small GRUs)
        corrects the result of a) and b) from the neighbouring notes (+2.1 points on the mix, +1.7 with vocals).
     The default pipeline (1. to 5., mix) gets 83.8 % of the notes exact, with vocals 84.6 %; the first
     model of 2.0 (pitchnet_2026_11_11, no tuning correction, no c) 81.3 % / 82.5 %, the 1.x model 78.8 % /
     80.3 %. The old hard correction (correct_pitches) is kept for reference only.
  6. Output: every new pitch class is written in the octave closest to the note in the file (an
     unchanged pitch class leaves the note untouched, the melody keeps its contour; before, every
     note was written as 0 .. 11). The fixes of note_hygiene.py chosen in `fixes` are applied.

check_note_file runs step 0 alone (no audio, no models): it checks a note file in a fraction of a
second and writes the fixed copy <name>_fixed.txt; find_note_files collects the note files of a
folder for it (CLI --check-only, GUI "Check").
"""

import contextlib
import inspect
import logging
import os
import re
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .project_parser import AudioSeparationError, ProjectParser, ProjectParserError
from .vocal_separator import SeparatorModelError, VocalSeparator
from .audio_preprocessor import AudioPreprocessor
from .onnx_providers import low_memory_machine, release_memory
from .pitch_classifier import PitchClassifier
from .progress import PITCHES, SEPARATION, SUNG_PITCH, Progress
from .stochastic_postprocessor import StochasticPostprocessor
from . import context_model as context_model_mod
from . import note_hygiene
from . import pitch_classifier as pitch_classifier_mod
from . import repetition_pooling
from . import rmvpe as rmvpe_mod
from . import timing_check

logger = logging.getLogger(__name__)

EPS = 1e-6


def _scores_to_probs(scores: np.ndarray) -> np.ndarray:
    """Convert [N, 12] log-scores / log-probabilities into row-wise normalized float32 probabilities."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 12), dtype=np.float32)
    shifted = arr - arr.max(axis=1, keepdims=True)
    ex = np.exp(shifted)
    denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    return (ex / denom).astype(np.float32)

# --------------------------------------------------------------------------- #
# note file hygiene without the pitch detection
# --------------------------------------------------------------------------- #
FIXED_SUFFIX = "_fixed.txt"
NEW_SUFFIX = "_new.txt"             # new note files of a folder (song_folder.py)
NEW_FILE_NAME = "notes_new.txt"     # new note file of a single song, whatever the name of the old one is
NEW_TITLE_MARK = " (new)"           # behind the title of these files: a game lists both and shows no file names
# a .txt file is taken for a note file if its header has #TITLE or #ARTIST (license.txt and the
# like are skipped), utf-16 files as well (the parser rejects them, which is worth reporting)
_NOTE_FILE_TAG_RE = re.compile(rb"^[ \t\xef\xbb\xbf]*#[ \t]*(?:TITLE|ARTIST)[ \t]*:", re.IGNORECASE | re.MULTILINE)


class NoteFileCheck(NamedTuple):
    path: str
    error: Optional[str]                # the tool can't read the file (then there is nothing else)
    parser_warnings: List[str]          # duplicate headers, ignored lines, ...
    issues: List[note_hygiene.Issue]
    fixes: Tuple[str, ...]              # the fixes asked for
    fixed: Dict[str, int]               # what they changed -> count
    written: Optional[str]              # path of the fixed copy (only written if a fix changed something)
    write_error: Optional[str] = None   # the fixed copy couldn't be written

    @property
    def has_errors(self) -> bool:
        return bool(self.error) or any(i.severity == note_hygiene.ERROR for i in self.issues)

    def report(self) -> List[str]:
        """ one line per finding, empty if there is nothing to say """
        lines = []
        if self.error:
            lines.append("error: " + self.error)
        lines += ["parser: " + warning for warning in self.parser_warnings]
        lines += ["note file: " + m for m in note_hygiene.summarize(self.issues, note_hygiene.ERROR, self.fixes)]
        lines += ["style: " + m for m in note_hygiene.summarize(self.issues, note_hygiene.STYLE, self.fixes)]
        if self.fixed:
            lines.append("fixed: {0} -> {1}".format(
                ", ".join("{0} {1}".format(count, what) for what, count in self.fixed.items()),
                self.written or "not written: " + str(self.write_error)))
        return lines


def fixed_file_name(note_file: str) -> str:
    """ <name>_fixed.txt next to the note file """
    return os.path.splitext(note_file)[0] + FIXED_SUFFIX


def new_file_name(note_file: str) -> str:
    """ <name>_new.txt next to the note file """
    return os.path.splitext(note_file)[0] + NEW_SUFFIX


def backup_file_name(note_file: str, number: int = 1) -> str:
    """ <name>_old.txt.bak next to the note file, then <name>_old2.txt.bak and so on: old note files whose place a new
        one has taken (accept_new.py). The game lists only .txt files """
    return "{0}_old{1}.txt.bak".format(os.path.splitext(note_file)[0], number if number > 1 else "")


def find_note_files(folder: str, progress: Optional[Progress] = None, subfolders: bool = True) -> Tuple[List[str], int]:
    """ (note files in the folder and its subfolders, number of other .txt files skipped); the files
        this tool writes are left out: <name>_fixed.txt, <name>_new.txt next to <name>.txt and
        notes_new.txt next to a note file of any name """
    files, skipped = [], 0
    for root, dirs, names in os.walk(folder):
        if progress is not None:
            progress.check()
        dirs[:] = sorted(dirs) if subfolders else []
        lower_names = {name.lower() for name in names}
        found = []
        for name in sorted(names):
            lower = name.lower()
            if not lower.endswith(".txt") or lower.endswith(FIXED_SUFFIX):
                continue
            if lower.endswith(NEW_SUFFIX) and lower[:-len(NEW_SUFFIX)] + ".txt" in lower_names:
                continue
            path = os.path.join(root, name)
            try:
                with open(path, "rb") as file:
                    head = file.read(16384)
            except OSError:
                skipped += 1
                continue
            if head.startswith((b"\xff\xfe", b"\xfe\xff")) or _NOTE_FILE_TAG_RE.search(head):
                found.append(path)
            else:
                skipped += 1
        if len(found) > 1:
            found = [path for path in found if os.path.basename(path).lower() != NEW_FILE_NAME]
        files += found
    return files, skipped


@contextlib.contextmanager
def collect_warnings(logger_name: str):
    """ the warnings of a logger as a list instead of the console """
    records = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log = logging.getLogger(logger_name)
    handler = _Collect(logging.WARNING)
    propagate = log.propagate
    log.addHandler(handler)
    log.propagate = False
    try:
        yield records
    finally:
        log.removeHandler(handler)
        log.propagate = propagate


def check_note_file(note_file: str, style: bool = False, fixes: Sequence[str] = (),
                    output: Optional[str] = None, parser: Optional[ProjectParser] = None) -> NoteFileCheck:
    """ the note file hygiene alone: structure errors (style rules with style), and with fixes a
        fixed copy at output (default <name>_fixed.txt next to the file), written only if a fix
        changed something; the pitches stay as they are """
    parser = parser or ProjectParser()
    fixes = tuple(fixes)
    with collect_warnings(ProjectParser.__module__) as warnings:
        try:
            parser.load_note_file(note_file)
        except ProjectParserError as err:
            return NoteFileCheck(note_file, str(err), list(warnings), [], fixes, {}, None)
    issues = note_hygiene.check_song(parser, style=style)
    fixed, written, write_error = {}, None, None
    if fixes:
        lines, fixed = note_hygiene.fix_lines(parser.render_lines(), parser.body_start, parser.ms_per_beat, fixes)
        if fixed:
            try:
                parser.save_note_file(output or fixed_file_name(note_file), lines)
                written = output or fixed_file_name(note_file)
            except ProjectParserError as err:
                write_error = str(err)
    return NoteFileCheck(note_file, None, list(warnings), issues, fixes, fixed, written, write_error)


class DetectionPipeline:
    """ pitch detection pipeline with file handling """

    # weights of the ensemble, per pitch model (ensemble_weights): RMVPE against pitchnet in the
    # log-linear ensemble, the separated vocals against the mix when both are available, the soft key
    # prior of the postprocessing. These three are the ones of the old pitchnet (pitchnet_2020_12_14)
    RMVPE_WEIGHT = 0.6
    VOCALS_WEIGHT = 0.35
    PRIOR_WEIGHT = StochasticPostprocessor.PRIOR_WEIGHT
    # the frame model (pitchnet_2026) is much better on its own and wants less RMVPE, more vocals and a
    # weaker key prior; measured on the 249 validation songs of its training (dev/pipeline_weights_val.py:
    # +1.6 points exact on the mix, +1.5 with the vocals over the weights of the old model)
    FRAME_MODEL_WEIGHTS = {"rmvpe": 0.18, "vocals": 0.5, "prior": 0.20}
    SHARPNESS_GRID = np.arange(-10, 11)
    SHARPNESS_DEBIAS_S = -0.02
    # RMVPE voicing threshold for the tuning estimate
    RMVPE_THRESHOLD = 0.15
    # the frame model is run on the spectrum shifted by the RMVPE tuning estimate of the source when the estimate
    # is reliable and at least this far off (cents); None disables the correction. Measured on the validation
    # songs, thresholds 0 .. 20 cents are equal (dev/results/pipeline_tuning_policy_val_ch64.txt): always
    FRAME_TUNING_CENTS = 0.0  # type: Optional[float]
    # weight of the repeated phrases in the postprocessing, 0 disables the repetition pooling
    REPETITION_WEIGHT = 1.0

    def __init__(
        self,
        project_parser: ProjectParser,
        audio_preprocessor: AudioPreprocessor,
        pitch_classifier: PitchClassifier,
        stochastic_postprocessor: StochasticPostprocessor,
        vocal_model: Optional[str] = None,
        rmvpe_model: Optional[str] = None,
        use_rmvpe: bool = True,
        correct_timing: bool = True,
        fixes: Sequence[str] = (),
        style_check: bool = False,
        keep_octave: bool = True,
        use_context_model: bool = True,
        context_model: Optional[str] = None,
    ):
        self.project_parser = project_parser
        self.audio_preprocessor = audio_preprocessor
        self.pitch_classifier = pitch_classifier
        self.stochastic_postprocessor = stochastic_postprocessor
        # path of the onnx model for vocal separation, loaded on first use
        self.vocal_model = vocal_model
        self._separator = None
        self._separator_path = None
        # RMVPE model: None = look it up (environment variable, user data folder); loaded on first use
        self.rmvpe_model = rmvpe_model
        self.use_rmvpe = use_rmvpe
        self._rmvpe = None
        self._rmvpe_path = None
        self._rmvpe_missing_logged = False
        # shift the notes by the measured offset for the analysis (timing_check), needs RMVPE
        self.correct_timing = correct_timing
        # note context network (context_model.py) as the last step of the postprocessing, only with a frame
        # model (it was trained on its scores); context_model: path of another network (default: packaged)
        self.use_context_model = use_context_model
        self.context_model = context_model
        self._context = None
        self._context_path = None
        self._last_rich = None
        self._last_tuning = None
        self._next_tuning_fallback = None
        # what the last transform() used, for the user interface: "pitchnet", "pitchnet+rmvpe" and
        # the audio sources ("mix", "vocals", "mix+vocals")
        self.last_models = ""
        self.last_sources = ""
        # result of the timing check of the last transform() (None without RMVPE)
        self.last_timing = None  # type: Optional[timing_check.TimingCheck]
        # note file hygiene (note_hygiene.py): fixes applied to the written file (names of
        # note_hygiene.FIXES), style rules reported in addition to the structure errors
        self.fixes = tuple(fixes)
        self.style_check = style_check
        # write a new pitch class in the octave closest to the note in the file (False: 0 .. 11)
        self.keep_octave = keep_octave
        # issues found in the last transform() and the fixes done (description -> count)
        self.last_hygiene = []  # type: List[note_hygiene.Issue]
        self.last_fixes = {}  # type: Dict[str, int]
        # voicing per 10 ms frame of the last audio source the frame model (pitchnet_2026) saw, None otherwise
        self.last_frame_voicing = None  # type: Optional[np.ndarray]
        # per-note 12-class probability distributions [N, 12] (float32) from the last transform(), for UI Top-3 candidates
        self.last_note_probs = None  # type: Optional[np.ndarray]
        self.last_free_probs = None  # type: Optional[np.ndarray]
        # continuous 10 ms RMVPE MIDI curve (float32, 0 = unvoiced) and applied timing offset (s)
        self.last_rmvpe_midi = None  # type: Optional[np.ndarray]
        self.last_timing_offset_s = 0.0

    # ----------------------------------------------------------------------- #
    # models
    # ----------------------------------------------------------------------- #
    def ensemble_weights(self) -> Tuple[float, float, float]:
        """ (RMVPE, vocals, key prior) weights for the current pitch classifier """
        if self.pitch_classifier.frame_based:
            w = self.FRAME_MODEL_WEIGHTS
            return w["rmvpe"], w["vocals"], w["prior"]
        return self.RMVPE_WEIGHT, self.VOCALS_WEIGHT, self.PRIOR_WEIGHT

    def _get_separator(self) -> VocalSeparator:
        """ load the vocal separation model on demand (it needs a couple of seconds) """
        if not self.vocal_model:
            raise AudioSeparationError("no vocal separation model selected")
        if self._separator is None or self._separator_path != self.vocal_model:
            try:
                self._separator = VocalSeparator(self.vocal_model)
            except SeparatorModelError as err:
                raise AudioSeparationError(str(err)) from err
            self._separator_path = self.vocal_model
        return self._separator

    def _rmvpe_file(self) -> Optional[str]:
        """ path of the RMVPE model or None, if it is disabled or not installed """
        return (self.rmvpe_model or rmvpe_mod.default_model_path()) if self.use_rmvpe else None

    def _get_rmvpe(self) -> Optional[rmvpe_mod.Rmvpe]:
        """ the RMVPE session or None, if disabled or the model is not installed """
        if not self.use_rmvpe:
            return None
        path = self._rmvpe_file()
        if not path:
            if not self._rmvpe_missing_logged:
                logger.warning(
                    "rmvpe.onnx not found, using pitchnet only (set $%s or copy the model into %s "
                    "for better results)", rmvpe_mod.RMVPE_MODEL_ENV_VAR, rmvpe_mod.user_model_dir()
                )
                self._rmvpe_missing_logged = True
            return None
        if self._rmvpe is None or self._rmvpe_path != path:
            self._rmvpe = rmvpe_mod.Rmvpe(path)
            self._rmvpe_path = path
        return self._rmvpe

    def release_models(self) -> None:
        """ drop optional models and return freed heap pages to the OS; they are loaded again on demand """
        self._separator = self._separator_path = None
        self._rmvpe = self._rmvpe_path = None
        self._context = self._context_path = None
        release_memory()

    def _get_context_model(self) -> Optional[context_model_mod.ContextModel]:
        """ the note context network or None (disabled, not a frame model, or the file is missing) """
        if not self.use_context_model or not self.pitch_classifier.frame_based:
            return None
        path = self.context_model or context_model_mod.default_model_path()
        if self._context is None or self._context_path != path:
            if not os.path.exists(path):
                logger.warning("note context network %s not found, postprocessing without it", path)
                return None
            self._context = context_model_mod.ContextModel(path)
            self._context_path = path
        return self._context

    # ----------------------------------------------------------------------- #
    # features per note
    # ----------------------------------------------------------------------- #
    def pitchnet_scores(self, samples: np.ndarray, bounds: List[Tuple[int, int]]) -> np.ndarray:
        """ log probabilities of the 12 pitch classes per note [n, 12]: the frame probabilities
            of a note are summed (as before) and normalised """
        features, lengths = [], []
        for start, end in bounds:
            frames = self.audio_preprocessor.transform(samples[start:end])
            features.append(frames)
            lengths.append(len(frames))
        # predict all block features at once (increases performance a lot!)
        prob = self.pitch_classifier.predict(np.vstack(features))
        scores = np.zeros((len(bounds), 12))
        idx = 0
        for i, length in enumerate(lengths):
            p = prob[idx:idx + length].sum(axis=0)
            scores[i] = np.log(p / max(p.sum(), EPS) + EPS)
            idx += length
        return scores

    @staticmethod
    def salience(rmvpe: rmvpe_mod.Rmvpe, samples: np.ndarray, progress: Optional[Progress] = None) -> np.ndarray:
        """ RMVPE salience [frames, 360] of 16 bit samples """
        audio = samples.astype(np.float32) / 32768.0
        cb = progress.part if progress else None
        if (
            low_memory_machine()
            and not getattr(rmvpe, "gpu", False)
            and "chunk_s" in inspect.signature(rmvpe.salience).parameters
        ):
            return rmvpe.salience(audio, chunk_s=10, progress=cb)
        return rmvpe.salience(audio, progress=cb)

    def rmvpe_scores(self, rmvpe: rmvpe_mod.Rmvpe, samples: np.ndarray, segments,
                     salience: Optional[np.ndarray] = None, tuning=None) -> np.ndarray:
        """ log of the RMVPE chroma per note [n, 12] (salience folded to pitch classes); tuning: the
            estimate of rmvpe.estimate_tuning if already known """
        if salience is None:
            salience = self.salience(rmvpe, samples)
        if tuning is None:
            tuning = self.estimate_tuning(salience, segments)
        return np.log(rmvpe_mod.chroma_per_note(salience, segments, tuning.offset_cents) + EPS)

    def estimate_tuning(self, salience: np.ndarray, segments):
        """ RMVPE tuning estimate of the voice (cents) """
        tuning = rmvpe_mod.estimate_tuning(salience, segments, self.RMVPE_THRESHOLD)
        logger.info("RMVPE: tuning offset %+.0f cents (reliable: %s)", tuning.offset_cents, tuning.reliable)
        return tuning

    def frame_tuning(self, tuning) -> float:
        """ the tuning offset (cents) the frame model corrects, 0 for none (FRAME_TUNING_CENTS) """
        if tuning is None or self.FRAME_TUNING_CENTS is None or not tuning.reliable:
            return 0.0
        cents = float(tuning.offset_cents) if abs(tuning.offset_cents) >= self.FRAME_TUNING_CENTS else 0.0
        if self.pitch_classifier.multiscale:
            cents = float(np.clip(cents, -50.0, 50.0))
        return cents

    def frame_model_scores(self, samples: np.ndarray, segments, tuning_cents: float = 0.0) -> np.ndarray:
        """ log probabilities of the 12 pitch classes per note [n, 12] from the frame model:
            the model runs once over the whole audio and caches its rich frame outputs for pooling
            both singable and unpitched notes as well as sharpness refinement """
        logprob, voicing, rmean, rvar = self.pitch_classifier.predict_frames_rich(samples, tuning_cents)
        self.last_frame_voicing = voicing
        self._last_rich = (logprob, voicing, rmean, rvar, tuning_cents)
        return self.pitch_classifier.frame_scores_per_note(logprob, segments)

    def note_scores(self, samples: np.ndarray, bounds, segments, salience: Optional[np.ndarray] = None) -> np.ndarray:
        """ combined log scores of one audio source: pitchnet, plus RMVPE if available (salience:
            precomputed RMVPE salience of these samples) """
        rmvpe = tuning = None
        self._last_rich = None
        self._last_tuning = None
        if salience is None:
            rmvpe = self._get_rmvpe()
            salience = self.salience(rmvpe, samples) if rmvpe is not None else None
        if salience is not None:
            tuning = self.estimate_tuning(salience, segments)
            if not tuning.reliable and self._next_tuning_fallback is not None and self._next_tuning_fallback.reliable:
                tuning = self._next_tuning_fallback
                logger.info("RMVPE: vocals tuning unreliable, falling back to mix tuning (%+.0f cents)",
                            tuning.offset_cents)
        self._last_tuning = tuning
        if self.pitch_classifier.frame_based:
            cents = self.frame_tuning(tuning)
            if cents:
                logger.info("frame model: tuning corrected by %+.0f cents", cents)
            scores = self.frame_model_scores(samples, segments, cents)
        else:
            scores = self.pitchnet_scores(samples, bounds)
        name = "pitchnet" if self.pitch_classifier.model_name == pitch_classifier_mod.MODEL_NAME else \
            os.path.splitext(self.pitch_classifier.model_name)[0]
        if salience is None:
            self.last_models = name
            return scores
        self.last_models = name + "+rmvpe"
        w = self.ensemble_weights()[0]
        return w * self.rmvpe_scores(rmvpe, samples, segments, salience, tuning) + (1 - w) * scores

    def _refine_sharpness_offset(self, seg0: np.ndarray, anchor: float, mix_rich, voc_rich,
                                 salience: Optional[np.ndarray], vocal_salience: Optional[np.ndarray],
                                 cm_val: float, cv_val: float) -> float:
        """ refine timing offset by +-100 ms using duration-weighted pitch sharpness minus 20 ms de-biasing """
        if len(seg0) == 0:
            return anchor
        w_dur = np.minimum(np.maximum(seg0[:, 1] - seg0[:, 0], 1e-4), 0.5)
        frame_s = pitch_classifier_mod.FRAME_HOP / pitch_classifier_mod.FRAME_SR
        sources = []
        for rich, sal, cents in ((mix_rich, salience, cm_val), (voc_rich, vocal_salience, cv_val)):
            if rich is None:
                continue
            prob = np.exp(rich[0].astype(np.float64))
            c_pn = np.vstack([np.zeros((1, 12)), np.cumsum(prob, axis=0)])
            c_rm = None
            if sal is not None:
                fold = rmvpe_mod.soft_fold_matrix(cents)
                c_rm = np.vstack([np.zeros((1, 12)), np.cumsum(np.asarray(sal, dtype=np.float64) @ fold, axis=0)])
            sources.append((c_pn, c_rm))
        if not sources:
            return anchor
        vals = []
        for g in self.SHARPNESS_GRID:
            o = anchor + 0.01 * int(g)
            val = 0.0
            arr = seg0 + o
            for c_pn, c_rm in sources:
                t_pn = len(c_pn) - 1
                lo = np.clip(np.rint(arr[:, 0] / frame_s).astype(int), 0, t_pn)
                hi = np.clip(np.rint(arr[:, 1] / frame_s).astype(int), 0, t_pn)
                hi = np.maximum(hi, np.minimum(lo + 1, t_pn))
                lo = np.minimum(lo, hi - 1)
                u = c_pn[hi] - c_pn[lo]
                p = u / np.maximum(u.sum(axis=1, keepdims=True), 1e-9)
                if c_rm is not None:
                    t_rm = len(c_rm) - 1
                    times_rm = np.arange(t_rm) * rmvpe_mod.FRAME_S
                    rlo = np.clip(np.searchsorted(times_rm, arr[:, 0]), 0, t_rm)
                    rhi = np.maximum(np.clip(np.searchsorted(times_rm, arr[:, 1]), 0, t_rm), rlo)
                    ch = c_rm[rhi] - c_rm[rlo]
                    rmp = ch / np.maximum(ch.sum(axis=1, keepdims=True), rmvpe_mod.EPS)
                    sharp = (0.75 * p + 0.25 * rmp).max(axis=1)
                else:
                    sharp = p.max(axis=1)
                val += float(np.average(sharp, weights=w_dur))
            vals.append(val)
        return anchor + 0.01 * int(self.SHARPNESS_GRID[int(np.argmax(vals))]) + self.SHARPNESS_DEBIAS_S

    # ----------------------------------------------------------------------- #
    # pipeline
    # ----------------------------------------------------------------------- #
    def transform(
        self,
        notes_org: str,
        notes_new: Optional[str],
        postproc: bool = True,
        separate_vocals: bool = False,
        progress: Optional[Progress] = None,
        use_vocals: Optional[bool] = None,
        audio: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
        saliences: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
        mark_title: bool = False,
    ) -> (np.ndarray, np.ndarray):
        """ load note file, extract audio, detect pitches, and write to new notes.txt (or skip writing if
            notes_new is None, e.g. when the interactive editor applies results in memory).
            separate_vocals isolates the vocals first (slow) and saves them as vocals.wav next to the
            notes. use_vocals: None = a #VOCALS header or an existing vocals.wav is used when present
            (free), True = like None but separate if there is none (same as separate_vocals), False =
            never. With vocals the models run on the mix and on the vocals and both votes are
            combined. A run stopped with progress.cancel() writes nothing. Freestyle / rap notes (F, R, G) get a
            pitch too, in a second pass with the same note scores and the key of the song, but without the
            repetition pooling and the context network (both work on the sequence of the singable notes, which
            stays exactly as without them); a file may consist of freestyle / rap notes only. audio: the
            mix and the vocals (or None) already decoded (16 kHz mono, 16 bit samples, as ProjectParser
            decodes them), used instead of the audio files of the song (the automatic timing); saliences:
            what RMVPE returns for the two, then it does not run again. mark_title: "(new)" behind the title
            of the new file, unless it replaces the old one. Returns the old and new pitches of the singable
            notes """
        progress = progress or Progress()
        self.last_note_probs = None
        self.last_free_probs = None
        self.last_rmvpe_midi = None
        self.last_timing_offset_s = 0.0
        parser = self.project_parser
        parser.load_note_file(notes_org)
        # structure of the note file (and style rules on request), reported before the analysis
        self.last_fixes = {}
        self.last_hygiene = note_hygiene.check_song(parser, style=self.style_check)
        for message in note_hygiene.summarize(self.last_hygiene, note_hygiene.ERROR, self.fixes):
            logger.warning("note file: %s", message)
        for message in note_hygiene.summarize(self.last_hygiene, note_hygiene.STYLE, self.fixes):
            logger.info("style: %s", message)
        if self.fixes:
            fixed_lines, self.last_fixes = note_hygiene.fix_lines(
                parser.render_lines(), parser.body_start, parser.ms_per_beat, self.fixes
            )
            if self.last_fixes:
                parser.apply_fixed_lines(fixed_lines)
                for what, count in self.last_fixes.items():
                    logger.info("fixed: %d %s", count, what)
        pitches_org = parser.dump_pitches()
        orig_segments = parser.note_segments()
        orig_free_segments = parser.note_segments(unpitched=True)
        segments = list(orig_segments)
        free_segments = list(orig_free_segments)
        sample_rate = rmvpe_mod.SR
        bounds = parser.note_bounds(sample_rate)
        free_bounds = parser.note_bounds(sample_rate, unpitched=True)
        n_empty = sum(1 for start, end in bounds + free_bounds if end <= start)
        if n_empty:
            logger.warning("%d of %d notes have zero length, check #BPM and #VERSION!", n_empty,
                           len(bounds) + len(free_bounds))
        # vocals: a #VOCALS header or a saved vocals.wav are used whenever present (free), the
        # separation only on request
        expected_sep = os.path.basename(self.vocal_model) if self.vocal_model else None
        given_vocals = audio is not None and audio[1] is not None
        saved_vocals = not given_vocals and parser.has_vocal_audio(expected_separator=expected_sep)
        if use_vocals is None:
            use_vocals = separate_vocals or given_vocals or saved_vocals
        salience, vocal_salience = saliences if saliences is not None and self.use_rmvpe else (None, None)
        # what is to come: the networks on the mix, then the same on the vocals
        steps = [SUNG_PITCH, PITCHES] if salience is None and self._rmvpe_file() else [PITCHES]
        separation = [] if given_vocals or saved_vocals else [SEPARATION]
        progress.plan(steps + separation + steps if use_vocals else steps)
        # the mix (never the saved vocals)
        mix = parser.load_main_audio(sample_rate) if audio is None else np.asarray(audio[0])
        if any(start >= len(mix) for start, end in bounds + free_bounds):
            logger.warning("some notes lie beyond the end of the audio file, check #GAP and the audio file!")
        # timing check on the RMVPE voicing of the mix; upgraded to vocals xcorr if vocals are reliable
        self.last_timing = None
        rmvpe = None
        if salience is None:
            if SUNG_PITCH in steps:
                progress.step(SUNG_PITCH)
            rmvpe = self._get_rmvpe()
            salience = self.salience(rmvpe, mix, progress) if rmvpe is not None else None
        target_orig = orig_segments or orig_free_segments
        anchor = 0.0
        if salience is not None:
            check = timing_check.check_timing(salience.max(axis=1), target_orig, correct=self.correct_timing, bias_s=0.0)
            self.last_timing = check
            anchor = check.applied_s
            if anchor:
                segments = [(start + anchor, end + anchor) for start, end in orig_segments]
                bounds = parser.note_bounds(sample_rate, anchor)
                free_segments = [(start + anchor, end + anchor) for start, end in orig_free_segments]
                free_bounds = parser.note_bounds(sample_rate, anchor, unpitched=True)
        progress.step(PITCHES)
        self._next_tuning_fallback = None
        if segments:
            scores = self.note_scores(mix, bounds, segments, salience)
            mix_rich, tuning_mix = self._last_rich, self._last_tuning
            if free_segments:
                if self.pitch_classifier.frame_based and mix_rich is not None:
                    free_pn = self.pitch_classifier.frame_scores_per_note(mix_rich[0], free_segments)
                    if salience is not None:
                        w = self.ensemble_weights()[0]
                        c_m = mix_rich[4]
                        free_rm = np.log(rmvpe_mod.chroma_per_note(salience, free_segments, c_m) + EPS)
                        free_scores = w * free_rm + (1.0 - w) * free_pn
                    else:
                        free_scores = free_pn
                else:
                    free_scores = self.note_scores(mix, free_bounds, free_segments, salience)
            else:
                free_scores = None
        else:
            scores = np.zeros((0, 12))
            free_scores = self.note_scores(mix, free_bounds, free_segments, salience) if free_segments else None
            mix_rich, tuning_mix = self._last_rich, self._last_tuning
        # fallback timing check for --no-rmvpe using PitchNet's own voicing stream
        if salience is None and self.pitch_classifier.frame_based and self.last_frame_voicing is not None:
            check = timing_check.check_timing(self.last_frame_voicing, target_orig, correct=self.correct_timing)
            self.last_timing = check
            anchor = check.applied_s
            if anchor:
                segments = [(start + anchor, end + anchor) for start, end in orig_segments]
                free_segments = [(start + anchor, end + anchor) for start, end in orig_free_segments]
                if segments and mix_rich is not None:
                    scores = self.pitch_classifier.frame_scores_per_note(mix_rich[0], segments)
                if free_segments and mix_rich is not None:
                    free_scores = self.pitch_classifier.frame_scores_per_note(mix_rich[0], free_segments)
        self.last_sources = "mix"
        voc_rich, tuning_voc = None, None
        if use_vocals:
            if given_vocals:
                vocals, source = np.asarray(audio[1]), "separated"
            elif saved_vocals:
                vocals = parser.load_audio(sample_rate, use_vocals_file=True, expected_separator=expected_sep)
                source = parser.audio_source
            else:
                progress.step(SEPARATION)
                # RMVPE and the separation model one after the other: together they need about 4 GB of graphics memory
                rmvpe = None
                self.release_models()
                try:
                    vocals = parser.load_audio(sample_rate, separator=self._get_separator(), progress=progress.part,
                                               use_vocals_file=True, expected_separator=expected_sep)
                finally:                        # also after an error or a cancel: the next song begins with RMVPE
                    self.release_models()
                source = parser.audio_source
            if source in ("#VOCALS", "vocals.wav", "separated"):
                logger.info("vocals from %s", source)
                v = self.ensemble_weights()[1]
                if vocal_salience is None:
                    if SUNG_PITCH in steps:
                        progress.step(SUNG_PITCH)
                    rmvpe = self._get_rmvpe()
                    vocal_salience = self.salience(rmvpe, vocals, progress) if rmvpe is not None else None
                # upgrade timing_check to vocals cross-correlation (+10 ms bias) when vocals peak is reliable
                if vocal_salience is not None:
                    v_check = timing_check.check_timing(
                        vocal_salience.max(axis=1), target_orig, correct=self.correct_timing, bias_s=0.01
                    )
                    if v_check.height >= timing_check.MIN_HEIGHT and v_check.ratio >= timing_check.MIN_RATIO:
                        self.last_timing = v_check
                        anchor = v_check.applied_s
                        segments = [(start + anchor, end + anchor) for start, end in orig_segments]
                        bounds = parser.note_bounds(sample_rate, anchor)
                        free_segments = [(start + anchor, end + anchor) for start, end in orig_free_segments]
                        free_bounds = parser.note_bounds(sample_rate, anchor, unpitched=True)
                progress.step(PITCHES)
                self._next_tuning_fallback = tuning_mix
                try:
                    if segments:
                        voc_scores = self.note_scores(vocals, bounds, segments, vocal_salience)
                        voc_rich, tuning_voc = self._last_rich, self._last_tuning
                        scores = (1 - v) * scores + v * voc_scores
                        if free_segments:
                            if self.pitch_classifier.frame_based and voc_rich is not None:
                                v_fpn = self.pitch_classifier.frame_scores_per_note(voc_rich[0], free_segments)
                                if vocal_salience is not None:
                                    w = self.ensemble_weights()[0]
                                    c_v = voc_rich[4]
                                    v_frm = np.log(rmvpe_mod.chroma_per_note(vocal_salience, free_segments, c_v) + EPS)
                                    v_free = w * v_frm + (1.0 - w) * v_fpn
                                else:
                                    v_free = v_fpn
                            else:
                                v_free = self.note_scores(vocals, free_bounds, free_segments, vocal_salience)
                            free_scores = (1 - v) * free_scores + v * v_free
                    elif free_segments:
                        v_free = self.note_scores(vocals, free_bounds, free_segments, vocal_salience)
                        voc_rich, tuning_voc = self._last_rich, self._last_tuning
                        free_scores = (1 - v) * free_scores + v * v_free
                finally:
                    self._next_tuning_fallback = None
                self.last_sources = "mix+vocals"
        if self.last_timing is not None:
            check = self.last_timing
            logger.info("timing: offset %+.0f ms (peak %.2f, ratio %.2f), applied %+.0f ms, tempo %+.2f %%",
                        1000 * check.offset_s, check.height, check.ratio, 1000 * check.applied_s, 100 * check.tempo)
            for warning in check.warnings:
                logger.warning(warning)

        # De-biased pitch-sharpness refinement (both_d20) + ContextNetV2 when multiscale frame model is active
        use_o = anchor
        cm_val = mix_rich[4] if mix_rich is not None else 0.0
        cv_val = voc_rich[4] if voc_rich is not None else cm_val
        if self.pitch_classifier.frame_based and mix_rich is not None and orig_segments:
            seg0_arr = np.asarray(orig_segments, dtype=np.float64).reshape(-1, 2)
            if self.correct_timing:
                use_o = self._refine_sharpness_offset(
                    seg0_arr, anchor, mix_rich, voc_rich, salience, vocal_salience, cm_val, cv_val
                )
            final_seg = seg0_arr + use_o
            if orig_free_segments:
                fseg_arr = np.asarray(orig_free_segments, dtype=np.float64).reshape(-1, 2) + use_o
                w_m = context_model_mod.V2_W_MIX if self.pitch_classifier.multiscale else self.ensemble_weights()[0]
                fpn_m = self.pitch_classifier.frame_scores_per_note(mix_rich[0], fseg_arr)
                frm_m = np.log(rmvpe_mod.chroma_per_note(salience, fseg_arr, cm_val) + EPS) if salience is not None else fpn_m
                free_scores = w_m * frm_m + (1.0 - w_m) * fpn_m
                if voc_rich is not None:
                    w_v = context_model_mod.V2_W_VOC if self.pitch_classifier.multiscale else self.ensemble_weights()[0]
                    fpn_v = self.pitch_classifier.frame_scores_per_note(voc_rich[0], fseg_arr)
                    frm_v = np.log(rmvpe_mod.chroma_per_note(vocal_salience, fseg_arr, cv_val) + EPS) if vocal_salience is not None else fpn_v
                    free_scores = 0.5 * free_scores + 0.5 * (w_v * frm_v + (1.0 - w_v) * fpn_v)
        else:
            final_seg = np.asarray(segments, dtype=np.float64).reshape(-1, 2) if segments else np.zeros((0, 2))

        key = None
        network = self._get_context_model() if (postproc and segments) else None
        if segments and self.pitch_classifier.multiscale and mix_rich is not None and mix_rich[2] is not None:
            lpm, vm, em, sm, rmm, rsm = self.pitch_classifier.pool_rich_notes(
                mix_rich[0], mix_rich[1], mix_rich[2], mix_rich[3], final_seg
            )
            rm_m = (
                np.log(rmvpe_mod.chroma_per_note(salience, final_seg, cm_val) + EPS).astype(np.float32)
                if salience is not None else lpm
            )
            has_voc = voc_rich is not None and voc_rich[2] is not None
            if has_voc:
                lpv, vv, ev, sv, rmv, rsv = self.pitch_classifier.pool_rich_notes(
                    voc_rich[0], voc_rich[1], voc_rich[2], voc_rich[3], final_seg
                )
                rm_v = (
                    np.log(rmvpe_mod.chroma_per_note(vocal_salience, final_seg, cv_val) + EPS).astype(np.float32)
                    if vocal_salience is not None else lpv
                )
            else:
                lpv, vv, ev, sv, rmv, rsv, rm_v = lpm, vm, em, sm, rmm, rsm, rm_m
            if postproc and network is not None and network.is_v2:
                context = parser.note_context()
                durs = (final_seg[:, 1] - final_seg[:, 0]).astype(np.float32)
                if self.REPETITION_WEIGHT > 0:
                    logger.info("repeated phrases: %.0f %% of the notes", 100 * repetition_pooling.pooled_fraction(**context))

                def _rep_fn(E_in, **kw):
                    return repetition_pooling.pool_repetitions_with_counts(
                        E_in, weight=self.REPETITION_WEIGHT, **kw
                    )

                def _key_fn(Erep_in):
                    k_det = int(self.stochastic_postprocessor.detect_key(Erep_in.argmax(axis=1).tolist()))
                    return k_det, np.log(self.stochastic_postprocessor.key_prior(k_det))

                circ, other, base, _, key = context_model_mod.note_features_v2(
                    lpm, lpv, rm_m, rm_v, vm, vv, em, ev, sm, sv, rmm, rsm, rmv, rsv,
                    durs, context["beats"], context["lengths"], context["phrases"], context["texts"],
                    has_voc, _rep_fn, _key_fn,
                )
                logger.info("Song was written in key: %d", key)
                corrected = network.correct_v2(circ, other, base)
                final_scores = corrected
                pitches_new = corrected.argmax(axis=1)
                logger.info("note context network: %d of %d notes changed",
                            int(np.sum(pitches_new != base.argmax(axis=1))), len(pitches_new))
                self.last_models += "+context"
            else:
                em_s = context_model_mod.V2_W_MIX * rm_m + (1.0 - context_model_mod.V2_W_MIX) * lpm
                if has_voc:
                    ev_s = context_model_mod.V2_W_VOC * rm_v + (1.0 - context_model_mod.V2_W_VOC) * lpv
                    scores = (1.0 - context_model_mod.V2_V_MIX) * em_s + context_model_mod.V2_V_MIX * ev_s
                else:
                    scores = em_s
                if postproc:
                    context = parser.note_context()
                    pooled = scores
                    if self.REPETITION_WEIGHT > 0:
                        logger.info("repeated phrases: %.0f %% of the notes",
                                    100 * repetition_pooling.pooled_fraction(**context))
                        pooled = repetition_pooling.pool_repetitions(scores, weight=self.REPETITION_WEIGHT, **context)
                    key = int(self.stochastic_postprocessor.detect_key(pooled.argmax(axis=1).tolist()))
                    logger.info("Song was written in key: %d", key)
                    final_scores = np.asarray(pooled, dtype=np.float64) + context_model_mod.V2_K_PRIOR * np.log(
                        self.stochastic_postprocessor.key_prior(key)
                    )
                    pitches_new = self.stochastic_postprocessor.correct_scores(
                        pooled, weight=context_model_mod.V2_K_PRIOR
                    )
                else:
                    final_scores = scores
                    pitches_new = scores.argmax(axis=1)
        elif postproc and segments:
            if self.pitch_classifier.frame_based and mix_rich is not None and abs(use_o - anchor) > 1e-6:
                w = self.ensemble_weights()[0]
                pm_s = self.pitch_classifier.frame_scores_per_note(mix_rich[0], final_seg)
                rm_s = np.log(rmvpe_mod.chroma_per_note(salience, final_seg, cm_val) + EPS) if salience is not None else pm_s
                scores = w * rm_s + (1.0 - w) * pm_s if salience is not None else pm_s
                if voc_rich is not None:
                    v = self.ensemble_weights()[1]
                    pv_s = self.pitch_classifier.frame_scores_per_note(voc_rich[0], final_seg)
                    rv_s = np.log(rmvpe_mod.chroma_per_note(vocal_salience, final_seg, cv_val) + EPS) if vocal_salience is not None else pv_s
                    vs = w * rv_s + (1.0 - w) * pv_s if vocal_salience is not None else pv_s
                    scores = (1.0 - v) * scores + v * vs
            context = parser.note_context()
            pooled = scores
            if self.REPETITION_WEIGHT > 0:
                logger.info("repeated phrases: %.0f %% of the notes", 100 * repetition_pooling.pooled_fraction(**context))
                pooled = repetition_pooling.pool_repetitions(scores, weight=self.REPETITION_WEIGHT, **context)
            key = int(self.stochastic_postprocessor.detect_key(pooled.argmax(axis=1).tolist()))
            logger.info("Song was written in key: %d", key)
            weight = self.ensemble_weights()[2]
            if network is None or network.is_v2:
                final_scores = np.asarray(pooled, dtype=np.float64) + weight * np.log(
                    self.stochastic_postprocessor.key_prior(key)
                )
                pitches_new = self.stochastic_postprocessor.correct_scores(pooled, weight=weight)
            else:
                key_logprior = np.log(self.stochastic_postprocessor.key_prior(key))[None].repeat(len(pooled), axis=0)
                decided = pooled + weight * key_logprior
                corrected = network.correct(scores, pooled, key_logprior, decided,
                                            [end - start for start, end in final_seg],
                                            context["beats"], context["lengths"], context["phrases"])
                final_scores = corrected
                pitches_new = corrected.argmax(axis=1)
                logger.info("note context network: %d of %d notes changed",
                            int(np.sum(pitches_new != decided.argmax(axis=1))), len(pitches_new))
                self.last_models += "+context"
        else:
            final_scores = scores
            pitches_new = scores.argmax(axis=1)
        self.last_note_probs = _scores_to_probs(final_scores)
        self.last_timing_offset_s = float(use_o)
        best_sal = vocal_salience if vocal_salience is not None else salience
        if best_sal is not None:
            f0, _conf = rmvpe_mod.decode_salience(best_sal, threshold=self.RMVPE_THRESHOLD)
            midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
            self.last_rmvpe_midi = midi.astype(np.float32)
        pitches_new = [int(p) for p in pitches_new]
        parser.update_pitches(pitches_new, keep_octave=self.keep_octave)
        if free_scores is not None:
            # freestyle / rap notes: the same scores with the key prior of the song, each note on its own
            if postproc:
                if key is None:                             # no singable notes: the key of these notes
                    key = int(self.stochastic_postprocessor.detect_key(free_scores.argmax(axis=1).tolist()))
                    logger.info("Song was written in key: %d", key)
                prior = self.ensemble_weights()[2] * np.log(self.stochastic_postprocessor.key_prior(key))
                final_free_scores = free_scores + prior[None]
                free_new = final_free_scores.argmax(axis=1)
            else:
                final_free_scores = free_scores
                free_new = free_scores.argmax(axis=1)
            self.last_free_probs = _scores_to_probs(final_free_scores)
            parser.update_pitches([int(p) for p in free_new], keep_octave=self.keep_octave, unpitched=True)
            logger.info("freestyle / rap notes: %d estimated", len(free_new))
        progress.check()                            # the last moment for a cancel
        if notes_new is not None:
            old, new = (os.path.normcase(os.path.realpath(path)) for path in (notes_org, notes_new))
            lines = parser.render_lines((lambda title: title + NEW_TITLE_MARK) if mark_title and old != new else None)
            parser.save_note_file(notes_new, lines)
        return np.array(pitches_org), np.array(pitches_new)
