"""timing check, repeated phrases, key of the song, tuning"""

import numpy as np
import pytest
import synth

from ultrastar_pitch import tuning_correction
from ultrastar_pitch.repetition_pooling import pool_repetitions, pooled_fraction
from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor
from ultrastar_pitch.timing_check import check_timing

SEGMENTS = [(n.start, n.end) for n in synth.sing(synth.ENGLISH * 3)]
DURATION = SEGMENTS[-1][1] + 5


def voicing(segments, duration=DURATION, seed=0):
    """RMVPE confidence per 10 ms of a singer who sings the segments"""
    v = np.random.RandomState(seed).uniform(0, 0.05, int(duration * 100))
    for a, b in segments:
        v[int(round(a * 100)):int(round(b * 100))] = 0.9
    return v


@pytest.mark.parametrize("offset", [-0.42, 0.0, 0.01, 0.02, 0.03, 0.25, 3.0])
def test_offset(offset):
    check = check_timing(voicing([(a + offset, b + offset) for a, b in SEGMENTS]), SEGMENTS)
    assert check.offset_s == pytest.approx(offset, abs=0.011) and check.height > 0.8 and check.ratio >= 1.15
    assert check.applied_s == (check.offset_s if abs(offset) >= 0.02 - 1e-6 else 0.0)
    assert bool(check.warnings) == (abs(offset) >= 0.1)
    assert check_timing(voicing(SEGMENTS), SEGMENTS, correct=False).applied_s == 0.0


def test_wrong_tempo_is_reported():
    check = check_timing(voicing([(a * 1.01, b * 1.01) for a, b in SEGMENTS], DURATION * 1.01), SEGMENTS)
    assert check.tempo == pytest.approx(0.01, abs=0.0011) and any("#BPM" in w for w in check.warnings)


def test_notes_of_another_song():
    rng = np.random.RandomState(4)
    starts = np.sort(rng.uniform(0, DURATION - 1, 60))
    check = check_timing(voicing([(a, a + rng.uniform(0.05, 1.0)) for a in starts]), SEGMENTS[:40])
    assert check.height < 0.4
    assert check_timing(np.zeros(5), SEGMENTS).applied_s == 0.0 and check_timing(np.zeros(500), []).warnings == []


def test_repeated_phrases_share_their_evidence():
    """the second chorus is sung three semitones higher; its unclear third note is decided by the first chorus"""
    melody = np.array([0, 4, 7, 5])
    scores = np.full((8, 12), -4.0)
    scores[np.arange(4), melody] = 0.0
    scores[np.arange(4, 8), (melody + 3) % 12] = 0.0
    scores[6] = -2.4
    scores[6, 1] = -2.3                                                    # slightly wrong instead of 10
    context = dict(phrases=[0] * 4 + [1] * 4, texts=["Hel", "lo ", "my", "friend,"] + ["hel", "lo", " my", "friend"],
                   beats=[0, 4, 8, 12, 50, 55, 61, 70], lengths=[2] * 8)
    pooled = pool_repetitions(scores, **context)
    assert scores[6].argmax() == 1 and pooled[6].argmax() == 10
    assert pooled.argmax(axis=1).tolist() == [0, 4, 7, 5, 3, 7, 10, 8]
    assert pooled_fraction(**context) == 1.0
    context["texts"][5] = "other"                                          # no longer the same words
    assert np.array_equal(pool_repetitions(scores, **context), scores) and pooled_fraction(**context) == 0.0


def test_key_decides_only_unclear_notes():
    scale = [0, 2, 4, 5, 7, 9, 11] * 4
    scores = np.full((len(scale) + 2, 12), -6.0)
    scores[np.arange(len(scale)), scale] = 0.0
    scores[-2, [0, 1]] = [-0.7, -0.6]                                      # C or C sharp: C belongs to the key
    scores[-1, [0, 1]] = [-6.0, -0.1]                                      # clearly C sharp
    out = StochasticPostprocessor.correct_scores(scores)
    assert out[:-2].tolist() == scale and out[-2] == 0 and out[-1] == 1


def test_tuning_selftest(capsys):
    assert tuning_correction._selftest() == 0
    capsys.readouterr()
