"""lyrics alignment (ctc_aligner.py): the best path, the terms from cuenet, chunks, special cases"""

import itertools

import numpy as np
import pytest
import synth

from ultrastar_pitch import lyrics
from ultrastar_pitch.ctc_aligner import CHUNK_S, MIN_GPU_SAMPLES, SR, align, close_line_gaps, ctc_viterbi


def song(lines, tail=4.0, language="en"):
    notes = synth.sing(lines)
    duration = notes[-1].end + tail
    sylls = lyrics.syllables(synth.lyrics_of(notes, hyphens=True), language)
    return notes, sylls, synth.emission(notes, duration), synth.cuenet(notes, duration)


def path_score(emission, targets, mask, bonus, spans):
    """score of the path that spans describe: the targets inside their spans, blank elsewhere"""
    columns = np.zeros(len(emission), dtype=int)
    score = 0.0
    for (a, b), target, first in zip(spans, targets, mask):
        columns[a:b] = target
        score += bonus[a] if first else 0.0
    return score + emission[np.arange(len(emission)), columns].sum()


def all_spans(frames, targets):
    """every way to place the targets in order; two equal neighbours need a blank between them"""
    for cuts in itertools.combinations_with_replacement(range(frames + 1), 2 * len(targets)):
        spans = [(cuts[2 * k], cuts[2 * k + 1]) for k in range(len(targets))]
        if all(b > a for a, b in spans) and all(
                spans[k + 1][0] > spans[k][1] or (spans[k + 1][0] == spans[k][1] and targets[k + 1] != targets[k])
                for k in range(len(targets) - 1)):
            yield spans


@pytest.mark.parametrize("targets", [[1], [1, 2], [2, 2], [1, 2, 2], [3, 1, 3]])
def test_viterbi_finds_the_best_of_all_paths(targets):
    rng = np.random.RandomState(len(targets) * 10 + targets[0])
    mask = np.array([k % 2 == 0 for k in range(len(targets))])
    for _ in range(20):
        emission, bonus = np.log(rng.dirichlet(np.ones(4), 7)), rng.normal(0, 2, 7)
        spans = ctc_viterbi(emission, targets, mask, bonus)
        best = max(path_score(emission, targets, mask, bonus, s) for s in all_spans(7, targets))
        assert path_score(emission, targets, mask, bonus, spans) == pytest.approx(best)


@pytest.mark.parametrize("lines, language", [(synth.ENGLISH, "en"), (synth.GERMAN, "de")])
def test_syllables_land_on_the_timeline(ctc, lines, language):
    notes, sylls, emission, probs = song(lines, language=language)
    times = align(emission, sylls, ctc, probs[0], probs[1])
    assert [s["text"] for s in sylls] == [n.text for n in notes]
    assert max(abs(t[0] - n.start) for t, n in zip(times, notes)) <= 0.03
    assert all(a <= b for a, b in times) and all(p[1] <= q[0] + 1e-9 for p, q in zip(times, times[1:]))


def test_letters_avoid_passages_without_singing(ctc):
    """the same line twice in the emission (say an echo): cuenet hears singing only in one of them"""
    notes = synth.sing([synth.ENGLISH[0]] * 2)
    sylls = lyrics.syllables(synth.lyrics_of(notes[:7], hyphens=True), "en")
    emission, silence = synth.emission(notes, 12.0), np.zeros(1201, dtype=np.float32)
    for sung in (notes[:7], notes[7:]):
        for options in ({}, dict(act_weight=1.0, wildcard=1.0)):
            times = align(emission, sylls, ctc, synth.cuenet(sung, 12.0)[0], silence, **options)
            assert max(abs(t[0] - n.start) for t, n in zip(times, sung)) <= 0.05


def test_repeated_hyphenated_line(ctc):
    """a refrain of equal syllables: no syllable takes the place of its neighbour"""
    lines = [("Na-na-na na-na-na hey hey", [0, 2, 4, 0, 2, 4, 5, 5])] * 4
    notes, sylls, emission, probs = song(lines)
    times = align(emission, sylls, ctc, probs[0], probs[1])
    assert max(abs(t[0] - n.start) for t, n in zip(times, notes)) <= 0.03


def test_characters_of_the_model(ctc):
    assert ctc.normalise("Don’t`s") == "don't's"
    assert ctc.normalise("Übergrößen") == "übergrößen"
    assert ctc.normalise("Café, señor!") == "cafesenor"
    assert ctc.normalise("99 ♪ ?") == ""


def test_syllables_without_letters_follow_the_one_before(ctc):
    notes, sylls, emission, probs = song(synth.ENGLISH[:1])
    sylls.insert(3, {"text": "♪", "word_start": True, "line": 0})
    times = align(emission, sylls, ctc, probs[0], probs[1])
    assert times[3] == (times[2][1], times[2][1])


def test_silence_keeps_the_order(ctc):
    """digital silence: nothing to align, but no exception and no syllable before the one ahead of it"""
    sylls = lyrics.syllables(synth.lyrics_of(synth.sing(synth.ENGLISH)), "en")
    emission = np.full((1500, len(synth.LABELS)), -20.0, dtype=np.float32)
    emission[:, 0] = 0.0
    times = align(emission, sylls, ctc, np.zeros(3001, dtype=np.float32), np.zeros(3001, dtype=np.float32))
    assert all(0 <= a <= b <= 30 for a, b in times)
    assert all(p[1] <= q[0] + 1e-9 for p, q in zip(times, times[1:]))


def test_a_syllable_torn_off_its_line_moves_back():
    sylls = [{"line": 0}, {"line": 0}, {"line": 0}, {"line": 1}]
    times = [(1.0, 1.2), (5.0, 5.2), (5.3, 5.5), (9.0, 9.3)]
    closed = close_line_gaps(sylls, times)
    assert closed[0] == pytest.approx((4.75, 4.95)) and closed[1:] == times[1:]
    # not if the user gave a start on one of its sides: then the pause is real
    assert close_line_gaps([dict(sylls[0], start=1.0)] + sylls[1:], times) == times
    assert close_line_gaps([sylls[0], dict(sylls[1], start=5.0)] + sylls[2:], times) == times
    # two syllables on each side: a real pause inside the line stays
    sylls = [{"line": 0}] * 4
    times = [(1.0, 1.2), (1.3, 1.5), (5.0, 5.2), (5.3, 5.5)]
    assert close_line_gaps(sylls, times) == times


def test_a_given_start_says_nothing_about_later_pauses():
    """the last syllable is torn off: it stays there only if its own start is given"""
    sylls, times = [{"line": 0}] * 3, [(1.0, 1.2), (1.3, 1.5), (4.0, 4.2)]
    for given in range(3):
        closed = close_line_gaps([dict(s, start=times[i][0]) if i == given else s for i, s in enumerate(sylls)], times)
        assert closed[:2] == times[:2] and closed[2] == pytest.approx((4.0, 4.2) if given == 2 else (1.55, 1.75))


@pytest.mark.parametrize("before", [2.0, 9.5])
def test_a_given_start_in_front_of_a_word_without_letters(before):
    """"@0:10 20 a-ños": align puts "20" directly after the line before, but it belongs to the next syllable"""
    sylls = [{"line": 0}, {"line": 1, "start": 10.0}, {"line": 1}, {"line": 1}]
    times = [(before - 0.2, before), (before, before), (10.1, 10.3), (10.4, 10.6)]
    closed = close_line_gaps(sylls, times)
    assert closed[1] == pytest.approx((9.97, 10.05)) and [closed[0]] + closed[2:] == [times[0]] + times[2:]


def local_emission(audio):
    """a network that only knows its own frame: the mean of the 20 ms, so every frame can be checked"""
    frames = audio[:len(audio) // 320 * 320].reshape(-1, 320).mean(axis=1)
    return np.stack([frames, -frames], axis=1)


@pytest.mark.parametrize("seconds", [3.0, CHUNK_S, CHUNK_S + 0.5, 2 * CHUNK_S + 1.0, 71.23])
def test_chunks_of_a_song_fit_together(ctc, monkeypatch, seconds):
    audio = np.random.RandomState(5).normal(0, 0.1, int(seconds * SR)).astype(np.float32)
    ctc.labels = ["a", "b"]
    monkeypatch.setattr(ctc, "_forward", local_emission)
    seen = []
    emission = ctc.emission(audio, round_float16=False, progress=lambda done, total: seen.append(done / total))
    assert np.allclose(emission, local_emission(audio), atol=1e-6)
    assert len(seen) == np.ceil(seconds / CHUNK_S) and seen == sorted(seen) and seen[-1] == 1


def test_short_inputs_run_on_the_cpu(ctc, monkeypatch):
    """the last chunk of a song can be so short that the graphics card would ask for 14 GB (measured with CUDA)"""
    import onnxruntime
    from conftest import FakeSession
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path, options, providers:
                        FakeSession([("x", [1, None])], [("y", [1, None, 2])], None, providers=providers))
    ctc._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert ctc._session_for(MIN_GPU_SAMPLES).get_providers()[0] == "CUDAExecutionProvider"
    assert ctc._session_for(MIN_GPU_SAMPLES - 1).get_providers() == ["CPUExecutionProvider"]
