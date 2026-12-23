"""the large models themselves. Only if they are installed (ultrastar-pitch --download-models); searched before the
other tests hide them, see conftest.py"""

import numpy as np
import pytest
import synth
from conftest import INSTALLED, needs_ffmpeg, read, write_wav

from ultrastar_pitch import rmvpe
from ultrastar_pitch.ctc_aligner import CtcModel
from ultrastar_pitch.timing_pipeline import TimingPipeline
from ultrastar_pitch.vocal_separator import VocalSeparator


def model(name):
    if not INSTALLED[name]:
        pytest.skip("the model {0} is not installed".format(name))
    return INSTALLED[name]


def test_rmvpe_hears_the_tones():
    notes = synth.sing(synth.ENGLISH[:2], start=0.5)
    duration = notes[-1].end + 0.5
    sal = rmvpe.Rmvpe(model("rmvpe"), gpu=False).salience(synth.tones(notes, duration).astype(np.float32))
    chroma = rmvpe.chroma_per_note(sal, [(n.start, n.end) for n in notes])
    assert np.mean(chroma.argmax(axis=1) == [n.pitch % 12 for n in notes]) > 0.9


def test_separation_of_silence():
    separator = VocalSeparator(model("vocals"), providers=["CPUExecutionProvider"])
    vocals = separator.separate(np.zeros((2, 44100), dtype=np.float32))
    assert vocals.shape == (2, 44100) and np.abs(vocals).max() < 1e-3


@pytest.mark.parametrize("seconds", [1.0, 31.0])
def test_lyrics_model_on_silence(seconds):
    ctc = CtcModel(model("lyrics"))
    emission = ctc.emission(np.zeros(int(seconds * 16000), dtype=np.float32))
    assert emission.shape == (int(seconds * 50), len(ctc.labels)) and np.isfinite(emission).all()
    assert np.mean(emission.argmax(axis=1) == ctc.blank) > 0.9


@needs_ffmpeg
def test_note_file_with_all_models(tmp_path):
    """tones instead of a voice: no sensible timing to expect, but a complete and valid file"""
    from ultrastar_pitch.detection_pipeline import check_note_file
    notes = synth.sing(synth.ENGLISH[:2])
    audio = write_wav(tmp_path / "song.wav", synth.tones(notes, notes[-1].end + 1))
    pipe = TimingPipeline(ctc_model=model("lyrics"), vocal_model=model("vocals"), rmvpe_model=model("rmvpe"), gpu=False,
                          exact_lyrics=True)            # tones do not sound like any line of the lyrics
    result = pipe.create(audio, synth.lyrics_of(notes, hyphens=True), "en", "a", "b", str(tmp_path / "out.txt"))
    assert [n["text"].strip() for n in result.notes if n["text"] != "~"] == [n.text for n in notes]
    assert not check_note_file(str(tmp_path / "out.txt")).has_errors and "#MP3:song.wav" in read(tmp_path / "out.txt")
