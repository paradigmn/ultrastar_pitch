"""the code around the networks: chunks, shapes, old model files. The small models of the package run for real, the
large ones that have to be downloaded are replaced by simple functions (test_downloaded_models.py uses them)"""

import numpy as np
import onnxruntime
import pytest
import synth
from conftest import FakeSession

from ultrastar_pitch import cuenet, pitch_classifier, rmvpe, vocal_separator
from ultrastar_pitch.cuenet import COMBO_MODEL_NAME, KINDS_MODEL_NAME, CueNet, binary_path
from ultrastar_pitch.pitch_classifier import PitchClassifier
from ultrastar_pitch.vocal_separator import (STFT_HOP, SeparationFailedError, SeparatorModelError, VocalSeparator, istft,
                                             mask_istft, mask_stft, stft)

SEGMENT = 8 * STFT_HOP + 300            # a short segment instead of 8 s, no whole number of hops


# ------------------------------------------------------------------------------------------------ separation
def separator(monkeypatch, tmp_path, session, **options):
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *_args, **_kwargs: session)
    path = tmp_path / "separator.onnx"
    path.write_bytes(b"")
    return VocalSeparator(str(path), **options)


def whole_model(stems, vocals, segment=SEGMENT, meta=None):
    """a model file of the release models-v1 (one input): the vocals are the input, the other stems are silent"""
    def run(_names, feeds):
        x = feeds["input"]
        out = np.zeros((1, stems, 2, x.shape[-1]), dtype=np.float32)
        out[:, vocals] = x
        return [out]
    return FakeSession([("input", [1, 2, segment])], [("output", [1, stems, 2, segment])], run, meta)


def split_model(segment=SEGMENT):
    """a model file of the release models-v3 (without STFT): the vocals are the sum of a spectrum and a waveform"""
    frames = -(-segment // STFT_HOP)

    def run(names, feeds):
        assert names == ["spec_out", "time_out"]
        assert np.allclose(feeds["spec"], stft(feeds["input"]))
        rest = feeds["input"] - istft(feeds["spec"], segment)
        return [feeds["spec"][:, None], rest[:, None]]
    spec = [1, 2, 2048, frames, 2]
    return FakeSession([("input", [1, 2, segment]), ("spec", spec)],
                       [("spec_out", [1, 1] + spec[1:]), ("time_out", [1, 1, 2, segment])], run)


def mask_model(segment=SEGMENT, spec=(1, 4, 2048, 12), meta=None, mask=1.0, shape=None):
    """the model file of this version (only the STFT goes in): the vocals are the input times a complex number"""
    def run(names, feeds):
        assert names == ["mask"] and feeds["spec"].dtype == np.float32
        out = np.zeros_like(feeds["spec"])
        out[:, 0::2], out[:, 1::2] = np.real(mask), np.imag(mask)          # left and right channel
        return [out]
    return FakeSession([("spec", list(spec))], [("mask", list(shape or spec))], run,
                       {"segment": str(segment)} if meta is None else meta)


MODELS = {"four stems": lambda: whole_model(4, 3), "one stem": lambda: whole_model(1, 0),
          "index in the metadata": lambda: whole_model(4, 2, meta={"vocals_index": "2"}), "without stft": split_model,
          "mask": mask_model}


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("samples", [500, SEGMENT, SEGMENT + 1, 3 * SEGMENT + 777])
def test_separation_puts_the_chunks_together(monkeypatch, tmp_path, name, samples):
    noise = np.random.RandomState(3).normal(0.05, 0.2, (2, samples + 2)).astype(np.float32)
    wav = (noise[:, :-2] + 2 * noise[:, 1:-1] + noise[:, 2:]) / 4          # nothing at 22 kHz, that bin is not in "mask"
    calls = []
    vocals = separator(monkeypatch, tmp_path, MODELS[name]()).separate(wav, lambda done, total: calls.append((done, total)))
    assert vocals.shape == wav.shape and np.abs(vocals - wav).max() < 1e-4
    assert calls == [(done, len(calls) - 1) for done in range(len(calls))] and len(calls) > 1


def test_the_edges_of_a_chunk_hardly_count(monkeypatch, tmp_path):
    """a model is worst at the ends of its input: there the neighbouring chunk decides"""
    session, samples = whole_model(1, 0), 3 * SEGMENT
    right = session._run

    def wrong_edges(names, feeds):
        [out] = right(names, feeds)
        out[..., :20] += 1.0
        out[..., -20:] += 1.0
        return [out]
    session._run = wrong_edges
    wav = np.random.RandomState(4).normal(0, 1, (2, samples)).astype(np.float32)
    vocals = separator(monkeypatch, tmp_path, session, overlap=0.05).separate(wav)
    inner = slice(100, samples - 2 * int(0.05 * SEGMENT) - 100)            # the first and the last chunk have an open end
    assert 0 < np.abs(vocals - wav)[:, inner].max() < 0.15


def test_separation_errors(monkeypatch, tmp_path):
    sep = separator(monkeypatch, tmp_path, whole_model(4, 3))
    for bad in (np.zeros((2, 0)), np.full((2, 100), np.nan)):
        with pytest.raises(SeparationFailedError):
            sep.separate(bad)
    with pytest.raises(ValueError):
        sep.separate(np.zeros(100))
    with pytest.raises(SeparatorModelError):
        separator(monkeypatch, tmp_path, FakeSession([("audio", [1, None])], [("y", [1, None, 360])], None))
    with pytest.raises(SeparatorModelError):
        VocalSeparator(str(tmp_path / "missing.onnx"))


def test_digital_silence_stays_silent(monkeypatch, tmp_path):
    vocals = separator(monkeypatch, tmp_path, split_model()).separate(np.zeros((2, 2 * SEGMENT), dtype=np.float32))
    assert np.isfinite(vocals).all() and np.abs(vocals).max() < 1e-6


def test_the_mask_is_applied_to_the_spectrum(monkeypatch, tmp_path):
    """half as loud, and a quarter of a period later: both parts of the mask and both channels are in the right place"""
    t = np.arange(SEGMENT) / 44100
    wav = np.stack([np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 3000 * t)]).astype(np.float32)
    vocals = separator(monkeypatch, tmp_path, mask_model(mask=-0.5j)).separate(wav)
    later = np.stack([-0.5 * np.cos(2 * np.pi * 440 * t), -0.15 * np.cos(2 * np.pi * 3000 * t)])
    inner = slice(4 * STFT_HOP, SEGMENT - 4 * STFT_HOP)
    assert np.abs(vocals - later)[:, inner].max() < 1e-3


@pytest.mark.parametrize("wrong", [dict(meta={}), dict(meta={"segment": "eight"}), dict(segment=9 * STFT_HOP + 1),
                                   dict(spec=(1, 2, 2048, 12)), dict(spec=(1, 4, 2048, "T")), dict(shape=(1, 4, 2048, 11)),
                                   dict(meta={"segment": str(SEGMENT), "vocals_index": "3"})])
def test_mask_models_that_do_not_fit(monkeypatch, tmp_path, wrong):
    """no or a too long chunk length, other shapes: an error that names the file instead of wrong vocals"""
    with pytest.raises(SeparatorModelError, match="separator.onnx"):
        separator(monkeypatch, tmp_path, mask_model(**wrong))


@pytest.mark.parametrize("samples, frames", [(20000, 24), (21 * STFT_HOP, 24)])
def test_mask_stft_and_its_inverse(samples, frames):
    """the inverse gives the whole signal back, also at its ends (only 22 kHz, the highest of 2049 bins, is missing)"""
    t = np.arange(samples) / 44100
    x = np.stack([np.cos(2 * np.pi * 440 * t), np.sin(2 * np.pi * 3000 * t + 1)]).astype(np.float32)
    z = mask_stft(x, frames)
    assert z.shape == (2, 2048, frames) and np.abs(mask_istft(z, samples) - x).max() < 1e-3


def test_inverse_stft():
    """the inverse gives the signal back, except near its ends (HTDemucs drops two frames there)"""
    t = np.arange(20000) / 44100
    x = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 3000 * t + 1)]).astype(np.float32)
    inner = slice(3 * STFT_HOP, 20000 - 3 * STFT_HOP)
    assert np.abs(istft(stft(x), 20000) - x)[:, inner].max() < 1e-4


# ------------------------------------------------------------------------------------------------ RMVPE
def rmvpe_stub(run=None):
    """RMVPE without its network: every frame knows its own 10 ms only"""
    model = rmvpe.Rmvpe.__new__(rmvpe.Rmvpe)

    def frames(audio):
        padded = np.pad(audio, (0, rmvpe.HOP))[:(len(audio) // rmvpe.HOP + 1) * rmvpe.HOP].reshape(-1, rmvpe.HOP)
        return np.repeat(padded.mean(axis=1)[:, None], rmvpe.N_CLASS, axis=1)
    model._run = run or frames
    return model, frames


@pytest.mark.parametrize("seconds", [0.5, 20.0, 20.01, 36.0, 47.321])
def test_rmvpe_chunks_fit_together(seconds):
    audio = np.random.RandomState(1).normal(0, 0.1, int(seconds * rmvpe.SR)).astype(np.float32)
    model, frames = rmvpe_stub()
    salience = model.salience(audio)
    assert salience.shape == (len(audio) // rmvpe.HOP + 1, rmvpe.N_CLASS)
    assert np.allclose(salience, frames(audio), atol=1e-7)


def test_rmvpe_reports_its_progress():
    model, seen = rmvpe_stub()[0], []
    model.salience(np.zeros(47 * rmvpe.SR), progress=lambda done, total: seen.append(done / total))
    assert seen == pytest.approx([16 / 47, 32 / 47, 1.0])


def salience_of(midi, height=0.8):
    """a clear peak at every pitch (0 = unvoiced)"""
    sal = np.zeros((len(midi), rmvpe.N_CLASS))
    for t, m in enumerate(midi):
        if m > 0:
            sal[t] = height * np.exp(-0.5 * ((rmvpe.BIN_MIDI - m) / 0.2) ** 2)
    return sal


def test_salience_to_pitch():
    midi = np.array([60.0, 64.0, 0.0, 69.3])
    f0, confidence = rmvpe.decode_salience(salience_of(midi))
    assert f0[2] == 0 and confidence[2] == 0
    voiced = midi > 0
    assert np.allclose(69 + 12 * np.log2(f0[voiced] / 440), midi[voiced], atol=0.05)


def test_quiet_frames_are_unvoiced():
    sal = salience_of(np.full(5, 60.0), height=0.1)
    f0, confidence = rmvpe.decode_salience(sal, threshold=0.15)
    assert (f0 == 0).all() and np.allclose(confidence, 0.1, atol=0.01)
    assert (rmvpe.decode_salience(sal, threshold=0.05)[0] > 0).all()


def test_tuning_and_chroma():
    """a song 30 cents too high: the offset is found and removed before the pitch classes are counted"""
    midi = np.repeat([60.3, 62.3, 64.3, 65.3], 50)
    sal, segments = salience_of(midi), [(k * 0.5, k * 0.5 + 0.5) for k in range(4)]
    tuning = rmvpe.estimate_tuning(sal, segments)
    assert tuning.reliable and tuning.offset_cents == pytest.approx(30, abs=3)
    chroma = rmvpe.chroma_per_note(sal, segments, tuning.offset_cents)
    assert chroma.argmax(axis=1).tolist() == [0, 2, 4, 5] and np.allclose(chroma.sum(axis=1), 1)


# ------------------------------------------------------------------------------------------------ cuenet
@pytest.mark.parametrize("name, rows", [(COMBO_MODEL_NAME, 3), (KINDS_MODEL_NAME, 6)])
def test_cuenet_on_silence(name, rows):
    p = CueNet(binary_path(name)).probs(np.zeros(5 * 16000, dtype=np.int16), np.zeros(5 * 16000, dtype=np.int16))
    assert p.shape == (rows, 501) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    assert p[0].mean() < 0.2                                               # nobody sings


@pytest.mark.parametrize("seconds", [10.0, cuenet.CHUNK_S, cuenet.CHUNK_S + 0.3, 131.7])
def test_cuenet_chunks_fit_together(monkeypatch, seconds):
    """a network that returns the energy of its frame, so every frame can be checked"""
    def run(_names, feeds):
        return [np.stack([feeds[k][0].mean(axis=1) for k in ("vocals_short", "mix_short", "vocals_long")])[None]]
    ports = [(k, [1, None, None]) for k in ("vocals_long", "vocals_short", "mix_long", "mix_short")]
    monkeypatch.setattr(onnxruntime, "InferenceSession",
                        lambda *_args, **_kwargs: FakeSession(ports, [("probs", [1, 3, None])], run))
    rng = np.random.RandomState(2)
    n = int(seconds * 16000)
    vocals, mix = rng.normal(0, 0.05, n).astype(np.float32), rng.normal(0, 0.05, n + 500).astype(np.float32)
    p = CueNet("x").probs(vocals, mix, round_float16=False)
    whole = cuenet.stft_power(vocals, cuenet.SHORT_FFT, cuenet.SHORT_BINS).mean(axis=1)
    assert p.shape == (3, n // 160 + 1)
    assert np.allclose(p[0, 2:-3], whole[2:-3], rtol=1e-3)


# ------------------------------------------------------------------------------------------------ built-in pitch model
@pytest.fixture(scope="module")
def classifier():
    return PitchClassifier()


def test_pitch_classes_of_tones(classifier):
    """a chromatic scale over two octaves"""
    notes = [synth.Note("a", True, 0, 0.5 + 0.5 * k, 0.9 + 0.5 * k, k - 8) for k in range(24)]
    audio = synth.tones(notes, notes[-1].end + 0.5)
    logprob, voicing = classifier.predict_frames((audio * 32767).astype(np.int16))
    assert logprob.shape == (len(audio) // 160 + 1, 12) and voicing.shape == (len(logprob),)
    scores = classifier.frame_scores_per_note(logprob, [(n.start, n.end) for n in notes])
    assert scores.argmax(axis=1).tolist() == [n.pitch % 12 for n in notes]


def test_detuned_song(classifier):
    """45 cents too high: only the corrected spectrum gives the notes of the singer"""
    notes = [synth.Note("a", True, 0, 0.5 + 0.5 * k, 0.9 + 0.5 * k, p) for k, p in enumerate([0, 2, 4, 5, 7, 9, 11, 12])]
    audio = synth.tones([n._replace(pitch=n.pitch + 0.45) for n in notes], notes[-1].end + 0.5)
    logprob, _ = classifier.predict_frames(audio.astype(np.float32), tuning_cents=45)
    scores = classifier.frame_scores_per_note(logprob, [(n.start, n.end) for n in notes])
    assert scores.argmax(axis=1).tolist() == [n.pitch % 12 for n in notes]


def test_long_songs_give_the_same_as_in_one_piece(classifier, monkeypatch):
    notes = [synth.Note("a", True, 0, 0.5 * k, 0.5 * k + 0.4, (7 * k) % 12) for k in range(96)]
    audio = synth.tones(notes, 48.5).astype(np.float32)
    parts, _ = classifier.predict_frames(audio)
    monkeypatch.setattr(pitch_classifier, "FRAME_CHUNK", 10 ** 6)
    whole, _ = classifier.predict_frames(audio)
    assert np.abs(np.exp(parts) - np.exp(whole)).max() < 1e-3


def test_very_short_audio(classifier):
    logprob, _ = classifier.predict_frames(np.zeros(10, dtype=np.int16))
    scores = classifier.frame_scores_per_note(logprob, [(0.0, 0.001), (5.0, 6.0)])    # shorter than a frame, behind the end
    assert scores.shape == (2, 12) and np.isfinite(scores).all()


def test_separator_module_knows_the_files_of_earlier_versions():
    assert vocal_separator.MODEL_FILE_NAMES == ("scformer_vocals_2026_12_25.onnx", "htdemucs_vocals_nostft_2026_12_15.onnx",
                                                "htdemucs_vocals.onnx")
