"""the two pipelines from file to file: pitches of a note file, a note file from audio and lyrics. The large models are
replaced by simple functions, the small ones of the package are real"""

import contextlib
import gc
import logging
import os
import weakref

import numpy as np
import pytest
import synth
from conftest import needs_ffmpeg, read, write, write_wav

from ultrastar_pitch import detection_pipeline, progress, rmvpe, timing_pipeline
from ultrastar_pitch.audio_preprocessor import AudioPreprocessor
from ultrastar_pitch.detection_pipeline import DetectionPipeline
from ultrastar_pitch.line_confidence import RISK_LIMIT
from ultrastar_pitch.lyrics import LyricsError, syllables
from ultrastar_pitch.note_timing import render_note_file
from ultrastar_pitch.pitch_classifier import PitchClassifier
from ultrastar_pitch.progress import Cancelled, Progress
from ultrastar_pitch.project_parser import ProjectParser
from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor
from ultrastar_pitch.timing_pipeline import TimingModelError, TimingPipeline, lyrics_report

BEAT_MS = 31.25


def detection(**options):
    model = options.pop("model", None)
    return DetectionPipeline(ProjectParser(), AudioPreprocessor(stride=128), PitchClassifier(model),
                             StochasticPostprocessor(), **options)


def song_folder(tmp_path, notes, wrong_pitches=True, kind=":"):
    """a folder with song.wav and notes.txt, all pitches of the file wrong"""
    write_wav(tmp_path / "song.wav", synth.tones(notes, notes[-1].end + 1.0))
    events = [dict(kind=kind, beat=round(n.start * 1000 / BEAT_MS), length=round((n.end - n.start) * 1000 / BEAT_MS),
                   pitch=0 if wrong_pitches else n.pitch, text=n.text, line=n.line) for n in notes]
    text = render_note_file(["#TITLE:Test Song", "#ARTIST:Test Artist", "#MP3:song.wav"], BEAT_MS, 0.0, events)
    write(tmp_path / "notes.txt", text)
    return str(tmp_path / "notes.txt"), str(tmp_path / "new.txt")


def pitches(path):
    parser = ProjectParser()
    parser.load_note_file(path)
    return [n["pitch"] for n in parser.singable + parser.unpitched]


# ------------------------------------------------------------------------------------------------ pitch detection
@needs_ffmpeg
@pytest.mark.parametrize("postproc", [True, False])
def test_pitches_of_a_note_file(tmp_path, postproc):
    notes = synth.sing(synth.ENGLISH)
    old, new = song_folder(tmp_path, notes)
    pipe = detection()
    before, after = pipe.transform(old, new, postproc)
    truth = [n.pitch % 12 for n in notes]
    assert before.tolist() == [0] * len(notes) and after.tolist() == truth and pitches(new) == truth
    assert pipe.last_models == ("pitchnet+context" if postproc else "pitchnet") and pipe.last_sources == "mix"
    # everything but the pitch column stays as it is
    strip = [[w for k, w in enumerate(x.split(" ")) if k != 3 or x[0] != ":"] for x in read(old).splitlines()]
    assert strip == [[w for k, w in enumerate(x.split(" ")) if k != 3 or x[0] != ":"] for x in read(new).splitlines()]


@needs_ffmpeg
def test_model_of_the_1x_versions(tmp_path):
    notes = synth.sing(synth.ENGLISH[:3])
    old, new = song_folder(tmp_path, notes)
    folder = detection_pipeline.pitch_classifier_mod.os.path.dirname(detection_pipeline.pitch_classifier_mod.__file__)
    pipe = detection(model=folder + "/binaries/pitchnet_2020_12_14.onnx")
    pipe.transform(old, new)
    hits = [a == n.pitch % 12 for a, n in zip(pitches(new), notes)]
    assert np.mean(hits) > 0.8 and pipe.last_models == "pitchnet_2020_12_14"


@needs_ffmpeg
def test_a_song_of_rap_notes_gets_pitches(tmp_path):
    notes = synth.sing(synth.ENGLISH[:2])
    old, new = song_folder(tmp_path, notes, kind="R")
    before, after = detection().transform(old, new)
    assert len(before) == len(after) == 0 and pitches(new) == [n.pitch % 12 for n in notes]


@needs_ffmpeg
def test_fixes_are_written_only_on_request(tmp_path):
    notes = synth.sing(synth.ENGLISH[:2])
    old, new = song_folder(tmp_path, notes)
    text = read(old).replace("\nE\n", "\nE\nnot part of the song\n")
    write(tmp_path / "notes.txt", text)
    pipe = detection()
    pipe.transform(old, new)
    assert read(new).endswith("not part of the song\n") and pipe.last_fixes == {} and pipe.last_hygiene
    pipe = detection(fixes=("structure",))
    pipe.transform(old, new)
    assert read(new).endswith("\nE\n") and pipe.last_fixes


@needs_ffmpeg
def test_mark_of_the_title(tmp_path):
    """only on request, and not in a file that replaces itself"""
    old, new = song_folder(tmp_path, synth.sing(synth.ENGLISH[:2]))
    pipe = detection(fixes=("structure",))
    before = read(old)
    pipe.transform(old, new)
    plain = read(new)
    assert plain.startswith("#TITLE:Test Song\n")
    for _ in range(2):                                                      # the second time over the first file
        pipe.transform(old, new, mark_title=True)
        assert read(new) == plain.replace("#TITLE:Test Song\n", "#TITLE:Test Song (new)\n") and read(old) == before
    marked = read(new)
    pipe.transform(new, os.path.join(str(tmp_path), ".", "new.txt"), mark_title=True)
    assert read(new) == marked


class FakeRmvpe:
    """RMVPE that hears the timeline"""

    def __init__(self, notes, seconds, shift=0.0):
        midi = np.zeros(int(seconds * 100) + 1)
        for n in notes:
            midi[int(round((n.start + shift) * 100)):int(round((n.end + shift) * 100))] = 60 + n.pitch
        self.sal = np.where((midi > 0)[:, None], 0.8 * np.exp(-0.5 * ((rmvpe.BIN_MIDI[None] - midi[:, None]) / 0.2) ** 2), 0)

    def salience(self, _audio, progress=None):
        for part in range(1, 4):
            if progress:
                progress(part, 3)
        return self.sal


@needs_ffmpeg
def test_wrong_gap_is_corrected_for_the_analysis_only(tmp_path, monkeypatch):
    """the notes of the file are 300 ms early: the pitches come from the right place, the file keeps its timing"""
    notes = synth.sing(synth.ENGLISH)
    old, new = song_folder(tmp_path, notes)
    shifted = [n._replace(start=n.start + 0.3, end=n.end + 0.3) for n in notes]
    write_wav(tmp_path / "song.wav", synth.tones(shifted, shifted[-1].end + 1.0))
    pipe = detection()
    monkeypatch.setattr(pipe, "_get_rmvpe", lambda: FakeRmvpe(shifted, shifted[-1].end + 1.0))
    pipe.transform(old, new)
    assert pipe.last_timing.applied_s == pytest.approx(0.3, abs=0.02) and "#GAP" in pipe.last_timing.warnings[0]
    assert pitches(new) == [n.pitch % 12 for n in notes] and "#GAP:0" in read(new)
    assert pipe.last_models == "pitchnet+rmvpe+context"


@needs_ffmpeg
def test_separation_and_rmvpe_are_never_loaded_together(tmp_path, monkeypatch):
    """both together need about 4 GB of graphics memory (2.1.0 stopped on small cards)"""
    notes = synth.sing(synth.ENGLISH[:2])
    old, new = song_folder(tmp_path, notes)
    alive = weakref.WeakSet()
    counts = []

    class Model:
        SAMPLE_RATE, model_name = 44100, "fake"

        def __init__(self, *_args, **_kwargs):
            gc.collect()
            counts.append(len(alive))
            alive.add(self)

        def salience(self, _audio, progress=None):
            return FakeRmvpe(notes, notes[-1].end + 1.0).salience(None, progress)

        def separate(self, wav, _progress=None):
            return wav
    monkeypatch.setattr(detection_pipeline, "VocalSeparator", Model)
    monkeypatch.setattr(detection_pipeline.rmvpe_mod, "Rmvpe", Model)
    pipe = detection(vocal_model="separator.onnx", rmvpe_model="rmvpe.onnx")
    pipe.transform(old, new, separate_vocals=True)
    assert counts == [0, 0, 0] and pipe.last_sources == "mix+vocals"       # RMVPE, separation, RMVPE again
    assert pitches(new) == [n.pitch % 12 for n in notes]
    assert (tmp_path / "vocals.wav").is_file() and (tmp_path / "vocals.wav.json").is_file()
    counts.clear()
    pipe.transform(old, new, separate_vocals=True)                          # the saved vocals are used
    assert len(counts) == 0


class CancelAt:
    """a Progress that is cancelled at its n-th change; counts them"""

    def __init__(self, n):
        self.calls, self.progress = 0, Progress(self.show, gpu=False)
        self.n = n

    def show(self, progress):
        self.calls += 1
        if self.calls == self.n:
            progress.cancel()


@needs_ffmpeg
def test_cancel_of_the_pitch_detection(tmp_path, monkeypatch):
    """wherever it is stopped: nothing written, no model that would lie in memory next to the first one of the next run"""
    notes = synth.sing(synth.ENGLISH[:2])
    old, new = song_folder(tmp_path, notes)
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(detection_pipeline.ProjectParser.load_audio.__globals__["tempfile"], "tempdir", str(temporary))

    class Model:
        SAMPLE_RATE, model_name = 44100, "fake"

        def __init__(self, *_args, **_kwargs):
            pass

        def salience(self, _audio, progress=None):
            return FakeRmvpe(notes, notes[-1].end + 1.0).salience(None, progress)

        def separate(self, wav, progress=None):
            progress(1, 2)
            progress(2, 2)
            return wav
    monkeypatch.setattr(detection_pipeline, "VocalSeparator", Model)
    monkeypatch.setattr(detection_pipeline.rmvpe_mod, "Rmvpe", Model)
    pipe = detection(vocal_model="separator.onnx", rmvpe_model="rmvpe.onnx")
    files = sorted(p.name for p in tmp_path.iterdir())
    whole = CancelAt(0)
    pipe.transform(old, new, separate_vocals=True, progress=whole.progress)
    text = read(new)
    for name in ("new.txt", "vocals.wav", "vocals.wav.json"):
        (tmp_path / name).unlink()
    separated = 1 + 3 + 1 + 1 + 2           # RMVPE and its parts, pitch model, separation and its parts
    assert whole.calls == separated + 1 + 3 + 1
    for n in range(1, whole.calls + 1):
        run = CancelAt(n)
        with pytest.raises(Cancelled):
            pipe.transform(old, new, separate_vocals=True, progress=run.progress)
        saved = ["vocals.wav", "vocals.wav.json"] if n >= separated else []       # complete, the next run uses them
        assert (run.calls, sorted(p.name for p in tmp_path.iterdir())) == (n, sorted(files + saved)), n
        assert pipe._separator is None and not list(temporary.iterdir()), n
        for name in saved:
            (tmp_path / name).unlink()
    pipe.transform(old, new, separate_vocals=True)
    assert read(new) == text


@needs_ffmpeg
@pytest.mark.parametrize("given", [False, True])
def test_mix_and_vocals_get_their_own_salience(tmp_path, monkeypatch, given):
    """from RMVPE, or from the automatic timing, which has it already"""
    notes = synth.sing(synth.ENGLISH[:2])
    seconds = notes[-1].end + 1.0
    old, new = song_folder(tmp_path, notes)
    mix = np.round(synth.tones(notes, seconds) * 20000).astype(np.int16)
    saliences = [FakeRmvpe([n._replace(pitch=n.pitch + k) for n in notes], seconds).sal for k in (0, 1)]
    pipe, seen = detection(), []
    original = pipe.note_scores

    class Model:
        def salience(self, audio, progress=None):
            assert not given, "RMVPE runs although its output is known"
            return saliences[int(np.abs(audio).max() < np.abs(mix).max() / 65536)]          # the vocals are quieter
    monkeypatch.setattr(pipe, "_get_rmvpe", Model)
    monkeypatch.setattr(pipe, "note_scores", lambda *args: seen.append(args[-1]) or original(*args))
    pipe.transform(old, new, use_vocals=True, audio=(mix, mix // 4), saliences=tuple(saliences) if given else None)
    assert len(seen) == 2 and all(np.allclose(a, b) for a, b in zip(seen, saliences))
    assert pipe.last_models == "pitchnet+rmvpe+context" and pipe.last_sources == "mix+vocals"


# ------------------------------------------------------------------------------------------------ automatic timing
class FakeModels:
    """the models of the automatic timing for one timeline; keeps a list of what was loaded"""

    def __init__(self, notes, tail=4.0):
        self.notes, self.duration = notes, notes[-1].end + tail
        self.alive, self.loaded, self.fail_on_gpu, self.level = weakref.WeakSet(), [], set(), 8.0
        self.gain = 1                       # the vocals are the mix times this

    def salience(self, _audio, progress=None):
        return FakeRmvpe(self.notes, self.duration).salience(None, progress)

    def install(self, monkeypatch, tmp_path, meta):
        fake = self

        class Model:
            SAMPLE_RATE = 44100

            def __init__(self, name, gpu):
                gc.collect()
                fake.loaded.append((name, gpu, len(fake.alive)))
                fake.alive.add(self)
                self.name = name
                self.__dict__.update({k: v for k, v in meta.__dict__.items() if not k.startswith("_")})
                self.normalise = meta.normalise
                if gpu and name in fake.fail_on_gpu:
                    raise RuntimeError("out of memory")

            def separate(self, wav, progress=None):
                if progress:
                    progress(1, 1)
                return wav if fake.gain == 1 else (wav * fake.gain).astype(wav.dtype)

            def probs(self, _vocals, _mix):
                return synth.cuenet(fake.notes, fake.duration)[:3 if self.name == "combo" else 6]

            def salience(self, audio, progress=None):
                return fake.salience(audio, progress)

            def emission(self, _audio, progress=None):
                if progress:
                    progress(1, 1)
                return synth.emission(fake.notes, fake.duration, level=fake.level)

        gpu_of = lambda providers: bool(providers) and "CUDAExecutionProvider" in providers  # noqa: E731
        monkeypatch.setattr(timing_pipeline, "VocalSeparator",
                            lambda path, num_threads=0, providers=None: Model("separator", providers is None))
        monkeypatch.setattr(timing_pipeline.rmvpe_mod, "Rmvpe", lambda path, threads=0, gpu=True: Model("rmvpe", gpu))
        monkeypatch.setattr(timing_pipeline, "CtcModel", lambda path, providers, threads: Model("ctc", gpu_of(providers)))
        monkeypatch.setattr(timing_pipeline, "CueNet", lambda path, providers, threads: Model(
            "combo" if "combo" in path else "kinds", gpu_of(providers)))
        paths = {}
        for name in ("ctc", "vocal", "rmvpe"):
            paths[name + "_model"] = str(tmp_path / (name + ".onnx"))
            (tmp_path / (name + ".onnx")).write_bytes(b"")
        (tmp_path / "ctc.onnx.json").write_text("{}", encoding="utf-8")
        return paths


@pytest.fixture
def timing(monkeypatch, tmp_path, ctc):
    """(fake models, options of the TimingPipeline, audio file, lyrics) for a song of six lines"""
    notes = synth.sing(synth.ENGLISH)
    fake = FakeModels(notes)
    paths = fake.install(monkeypatch, tmp_path, ctc)
    audio = write_wav(tmp_path / "Test Artist - Test Song.wav", synth.tones(notes, fake.duration))
    return fake, paths, audio, synth.lyrics_of(notes, hyphens=True)


@needs_ffmpeg
def test_note_file_from_audio_and_lyrics(timing, tmp_path):
    fake, paths, audio, text = timing
    seen = []
    output = tmp_path / "out.txt"
    pipe = TimingPipeline(gpu=False, **paths)
    result = pipe.create(audio, text, "en", "Test Artist", "Test Song", str(output), detection_pipeline=detection(),
                         progress=Progress(lambda p: seen.append((p.current, p.part_done, p.share)), gpu=False))
    assert len(result.notes) == len(fake.notes)
    steps = [step for step, part, _ in seen if part == 0]
    assert steps == [step.text for step in (progress.DECODING, progress.SEPARATION, progress.NOTE_STARTS, progress.NOTE_STARTS,
                                            progress.SUNG_PITCH, progress.SUNG_PITCH, progress.ALIGNMENT, progress.NOTES,
                                            progress.PITCHES, progress.PITCHES)]
    shares = [share for _, _, share in seen]
    assert min(np.diff(shares)) > -1e-9 and shares[0] == 0 and 0.95 < shares[-1] < 1    # every step was announced
    lines = read(output).splitlines()
    assert lines[:4] == ["#TITLE:Test Song", "#ARTIST:Test Artist", "#LANGUAGE:English", "#MP3:Test Artist - Test Song.wav"]
    assert pitches(str(output)) == [n.pitch % 12 for n in fake.notes]
    parser = ProjectParser()
    parser.load_note_file(str(output))
    starts = [t[0] for t in parser.note_segments()]
    assert max(abs(a - n.start) for a, n in zip(starts, fake.notes)) < 0.03
    assert not detection_pipeline.check_note_file(str(output)).has_errors
    assert not [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp" or p.name.startswith("vocals")]


WEB_LYRICS = "[Verse]\n{0}Win-ter comes and stays a while\n\n[Outro]\n"


@needs_ffmpeg
def test_lyrics_from_the_web(timing, tmp_path):
    """labels, a line that is not sung and a repeat (the last two lines) that is not written out"""
    fake, paths, audio, text = timing
    fake.notes = synth.sing(synth.ENGLISH + synth.ENGLISH[4:])
    fake.duration, fake.level = fake.notes[-1].end + 4.0, 15.0
    pipe = TimingPipeline(gpu=False, **paths)
    result = pipe.create(audio, WEB_LYRICS.format(text), "en", "a", "b", str(tmp_path / "out.txt"))
    assert [n["text"].strip() for n in result.notes] == [n.text for n in fake.notes]
    assert result.labels == 2 and [x for _, x in result.left_out] == ["Winter comes and stays a while"]
    assert [x for _, x in result.added] == [synth.ENGLISH[k][0].replace("-", "") for k in (4, 5)]


@needs_ffmpeg
@pytest.mark.parametrize("options, weight", [(dict(exact_lyrics=True), 1.0), (dict(wildcard=False), 2.0)])
def test_exact_lyrics(timing, tmp_path, monkeypatch, options, weight):
    """every word of the text is used once, also a label; wildcard=False is the alignment of 2.1.0"""
    from ultrastar_pitch import lyrics_match
    _, paths, audio, text = timing
    seen, original = [], lyrics_match.align

    def align(*args, act_weight=2.0, **more):
        seen.append((act_weight, "wildcard" in more, more.get("skip_cost")))
        return original(*args, act_weight=act_weight, **more)
    monkeypatch.setattr(lyrics_match, "align", align)
    pipe = TimingPipeline(gpu=False, **options, **paths)
    result = pipe.create(audio, WEB_LYRICS.format(text), "en", "a", "b", str(tmp_path / "out.txt"))
    words = "".join(s["text"] if not s["word_start"] else " " + s["text"] for s in result.sylls)
    assert words.split() == WEB_LYRICS.format(text).replace("-", "").split()
    assert (result.labels, result.written_out, result.left_out, result.added) == (0, 0, [], [])
    assert seen == [(weight, options != dict(wildcard=False), None)]


@needs_ffmpeg
def test_uncertain_lines(timing, tmp_path, monkeypatch):
    """a line that is not sung has to go somewhere with exact lyrics; the note file is the same as without the list"""
    fake, paths, audio, text = timing
    fake.level = 15.0
    lines = text.splitlines(True)
    text, pipe = "".join(lines[:3] + ["Win-ter comes and stays a while\n"] + lines[3:]), TimingPipeline(
        gpu=False, exact_lyrics=True, **paths)
    result = pipe.create(audio, text, "en", "a", "b", str(tmp_path / "out.txt"))
    [(start, line, risk)] = result.uncertain
    first = next(n for n in result.notes if n["line"] == 3)
    # a line whose start is given is not listed: the user has seen to it
    given = text.replace("Win-ter", "@0:{0:04.1f} Win-ter".format(start))
    assert pipe.create(audio, given, "en", "a", "b", str(tmp_path / "given.txt")).uncertain == []
    assert line == "Winter comes and stays a while" and RISK_LIMIT <= risk <= 1
    assert start == pytest.approx((first["beat"] * result.beat_ms + result.gap_ms) / 1000)
    monkeypatch.setattr(timing_pipeline, "line_risks", lambda *_args: {})
    assert pipe.create(audio, text, "en", "a", "b", str(tmp_path / "same.txt")).uncertain == []
    assert read(tmp_path / "same.txt") == read(tmp_path / "out.txt")


@needs_ffmpeg
def test_added_repeats_are_not_listed_as_uncertain(timing, tmp_path, monkeypatch):
    fake, paths, audio, text = timing
    fake.notes = synth.sing(synth.ENGLISH + synth.ENGLISH[4:])
    fake.duration, fake.level = fake.notes[-1].end + 4.0, 15.0
    monkeypatch.setattr(timing_pipeline, "line_risks", lambda _emission, sylls, *_args: {s["line"]: 0.9 for s in sylls})
    result = TimingPipeline(gpu=False, **paths).create(audio, text, "en", "a", "b", str(tmp_path / "out.txt"))
    assert [x for _, x, _ in result.uncertain] == [x.replace("-", "") for x, _ in synth.ENGLISH]
    assert len(result.added) == 2 and len({n["line"] for n in result.notes}) == 8


@needs_ffmpeg
def test_the_pitch_detection_gets_the_output_of_rmvpe(timing, tmp_path, monkeypatch):
    """it runs once per source; the sung pitch comes from the vocals, one semitone higher than the mix in this test"""
    fake, paths, audio, text = timing
    fake.gain, heard, seen = 0.25, [], {}

    def salience(samples, _progress=None):
        heard.append(float(np.abs(samples).max()))
        up = int(heard[-1] < 0.6 * heard[0])
        return FakeRmvpe([n._replace(pitch=n.pitch + up) for n in fake.notes], fake.duration).sal
    monkeypatch.setattr(fake, "salience", salience)

    class Pitches:
        def release_models(self):
            pass

        def transform(self, *_files, **options):
            seen.update(options)
    pipe = TimingPipeline(gpu=False, **paths)
    analysis = pipe.analyse(audio, text, "en")[2]
    assert len(heard) == 2 and 0 < heard[1] < 0.3 * heard[0]
    assert sorted({round(float(m)) - 61 for m in analysis.midi if m > 0}) == sorted({n.pitch for n in fake.notes})
    pipe.create(audio, text, "en", "a", "b", str(tmp_path / "out.txt"), detection_pipeline=Pitches())
    assert [np.abs(x).max() for x in seen["audio"]] == [np.abs(seen["audio"][0]).max(), np.abs(analysis.vocals).max()]
    assert np.array_equal(seen["saliences"][0], analysis.salience_mix) and np.array_equal(
        seen["saliences"][1], analysis.salience_vocals) and not np.array_equal(*seen["saliences"])


@needs_ffmpeg
def test_cancel_of_the_automatic_timing(timing, tmp_path):
    """wherever it is stopped: nothing written; a cancel is not taken for a failure of the graphics card"""
    fake, paths, audio, text = timing
    fake.notes, text = synth.sing(synth.ENGLISH[:2]), "".join(text.splitlines(True)[:2])        # short: many runs
    fake.duration = fake.notes[-1].end + 1.0
    output = tmp_path / "out.txt"
    files, whole = sorted(p.name for p in tmp_path.iterdir()), CancelAt(0)
    pipe = TimingPipeline(gpu=True, **paths)
    pipe.create(audio, text, "en", "a", "b", str(output), detection(), progress=whole.progress)
    result = read(output)
    output.unlink()
    assert whole.calls == 18
    for n in range(1, whole.calls + 1):
        run = CancelAt(n)
        with pytest.raises(Cancelled):
            pipe.create(audio, text, "en", "a", "b", str(output), detection(), progress=run.progress)
        assert run.calls == n and pipe.cpu_fallbacks == [] and sorted(p.name for p in tmp_path.iterdir()) == files
    with pytest.raises(Cancelled):                      # without the pitch detection: in the last step, "notes"
        pipe.create(audio, text, "en", "a", "b", str(output), progress=CancelAt(whole.calls - 2).progress)
    assert not output.exists()
    pipe.create(audio, text, "en", "a", "b", str(output), detection())
    assert read(output) == result


@needs_ffmpeg
def test_a_cancelled_analysis_is_not_kept(timing, tmp_path):
    fake, paths, audio, text = timing
    for n, loaded in ((3, ["separator"]), (15, ["separator", "combo", "kinds", "rmvpe", "ctc"]), (0, ["ctc"])):
        fake.loaded.clear()
        run = CancelAt(n)
        with pytest.raises(Cancelled) if n else contextlib.nullcontext():
            TimingPipeline(gpu=False, cache=True, **paths).create(audio, text, "en", "a", "b", str(tmp_path / "out.txt"),
                                                                  detection(), progress=run.progress)
        assert [x[0] for x in fake.loaded] == loaded


@needs_ffmpeg
def test_one_large_model_at_a_time(timing, tmp_path):
    """with all models in memory the last step failed on graphics cards with 8 GB (2.1.0)"""
    fake, paths, audio, text = timing
    pipe = TimingPipeline(gpu=True, **paths)
    pipe.create(audio, text, "en", "a", "b", str(tmp_path / "out.txt"), detection_pipeline=detection())
    assert [x[0] for x in fake.loaded] == ["separator", "combo", "kinds", "rmvpe", "ctc"]
    assert all(gpu for _, gpu, _ in fake.loaded) and all(others == 0 for _, _, others in fake.loaded)
    assert pipe._models == {} and pipe.cpu_fallbacks == []


@needs_ffmpeg
def test_second_run_with_other_lyrics(timing, tmp_path, monkeypatch):
    """the networks run once per song, the second run needs only their results"""
    fake, paths, audio, text = timing
    out = [str(tmp_path / name) for name in ("first.txt", "again.txt", "shorter.txt", "without.txt")]
    first = TimingPipeline(gpu=False, cache=True, **paths).create(audio, text, "en", "a", "b", out[0], detection())
    loaded, steps = len(fake.loaded), []
    assert [x[0] for x in fake.loaded] == ["separator", "combo", "kinds", "rmvpe", "ctc"]
    again = TimingPipeline(gpu=False, cache=True, **paths).create(audio, text, "en", "a", "b", out[1], detection(),
                                                                  progress=Progress(lambda p: steps.append(p.current)))
    assert [x[0] for x in fake.loaded[loaded:]] == ["ctc"]              # only its alphabet
    assert "separating the vocals" not in steps and "using the analysis of the last run" in steps
    assert again == first and read(out[1]) == read(out[0])
    lines = text.splitlines(True)[1:]
    shorter = TimingPipeline(gpu=False, cache=True, **paths).create(audio, "".join(lines), "en", "a", "b", out[2])
    assert len({n["line"] for n in shorter.notes}) == 5 and [x[0] for x in fake.loaded[loaded + 1:]] == ["ctc"]
    # not kept and not used without the option, the result is the same
    loaded = len(fake.loaded)
    TimingPipeline(gpu=False, **paths).create(audio, text, "en", "a", "b", out[3], detection())
    assert len(fake.loaded) == loaded + 5 and read(out[3]) == read(out[0])


@needs_ffmpeg
def test_a_model_that_fails_on_the_graphics_card_runs_on_the_cpu(timing, tmp_path, caplog):
    fake, paths, audio, text = timing
    fake.fail_on_gpu = {"ctc", "kinds"}
    pipe = TimingPipeline(gpu=True, **paths)
    with caplog.at_level(logging.WARNING):
        result = pipe.create(audio, text, "en", "a", "b", str(tmp_path / "out.txt"))
    assert pipe.cpu_fallbacks == ["kinds", "ctc"] and len(result.notes) == len(fake.notes)
    assert [n["pitch"] for n in result.notes] == [n.pitch for n in fake.notes]      # without the pitch detection: RMVPE
    assert "failed on the GPU (out of memory)" in caplog.text
    assert [(name, gpu) for name, gpu, _ in fake.loaded if name == "ctc"] == [("ctc", True), ("ctc", False)]


def test_missing_models_are_named(tmp_path):
    pipe = TimingPipeline(gpu=False)
    assert pipe.missing_models() == ["lyrics", "vocals", "rmvpe"]
    with pytest.raises(TimingModelError, match="lyrics, vocals, rmvpe"):
        pipe.create("song.wav", "la la", "en", "a", "b", str(tmp_path / "out.txt"))


@needs_ffmpeg
@pytest.mark.parametrize("text, language, message", [
    ("\n \n[Chorus]\n", "en", "no words"),
    ("любовь моя\nI love you\n", "en", "53 % of the letters in the lyrics are not Latin"),
    ("愛している\n", "ja", "as they sound"),
])
def test_lyrics_that_cannot_be_used(timing, tmp_path, text, language, message):
    fake, paths, audio, _ = timing
    with pytest.raises(LyricsError, match=message):
        TimingPipeline(gpu=False, **paths).create(audio, text, language, "a", "b", str(tmp_path / "out.txt"))
    assert not (tmp_path / "out.txt").exists() and not fake.loaded


def test_words_without_latin_letters_are_named():
    sylls = syllables("don't 99, Łódź\n\u611b a\u611b", "pl")
    assert lyrics_report(timing_pipeline.TimingResult(sylls, 25.0, 0.0, [])) == [
        "lyrics: 2 words without Latin letters, the place in the note file is a guess (write numbers as words): 99, \u611b"]


@needs_ffmpeg
def test_another_language(timing, tmp_path):
    """the name of the language in the note file, and words that the alignment cannot hear are named"""
    fake, paths, audio, text = timing
    lines = text.splitlines()
    text = "\n".join([lines[0] + " 1999"] + lines[1:3] + ["1, 2, 3 \u611b"] + lines[3:])
    result = TimingPipeline(gpu=False, exact_lyrics=True, **paths).create(audio, text, "ja", "a", "b", str(tmp_path / "out.txt"))
    assert "#LANGUAGE:Japanese (romanized)" in read(tmp_path / "out.txt").splitlines()
    [report] = [x for x in lyrics_report(result) if "Latin" in x]
    assert report.startswith("lyrics: 5 words without Latin letters") and report.endswith(": 1999, 1, 2, 3, \u611b")
    # the syllables that occur once in the song and once in the note file are where they are sung
    starts = {n["text"].strip(): (n["beat"] * result.beat_ms + result.gap_ms) / 1000 for n in result.notes}
    texts = [n["text"].strip() for n in result.notes] + [n.text for n in fake.notes]
    once = [n for n in fake.notes if n.text in starts and texts.count(n.text) == 2]
    assert len(once) > 20 and max(abs(starts[n.text] - n.start) for n in once) < 0.06
