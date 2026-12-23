"""from aligned syllables to a note file (note_timing.py): complete files and the single steps"""

import numpy as np
import pytest
import synth

from ultrastar_pitch import lyrics, note_timing
from ultrastar_pitch.note_timing import estimate_grid, onset_times, pause_convention, render_note_file
from ultrastar_pitch.onset_reranker import Reranker
from ultrastar_pitch.timing_pipeline import header_lines, notes_from_features


def note_file(ctc, notes, language="en", kinds=None, tail=4.0, change=None, reranker=True, **options):
    """the note file for a timeline; change(emission, cuenet, midi) modifies the model outputs before"""
    duration = notes[-1].end + tail
    parts = [synth.emission(notes, duration), synth.cuenet(notes, duration, kinds), synth.pitch_track(notes, duration)]
    if change:
        change(*parts)
    emission, probs, midi = parts
    sylls = lyrics.syllables(synth.lyrics_of(notes, hyphens=True), language)
    result = notes_from_features(sylls, emission, ctc, probs[:3], probs, midi, Reranker() if reranker else None, **options)
    head = header_lines("Test Artist", "Test Song", language, "song.mp3")
    return result, render_note_file(head, result.beat_ms, result.gap_ms, result.notes)


def seconds(result):
    """(start, end) of the notes"""
    return [((result.gap_ms + n["beat"] * result.beat_ms) / 1000.0,
             (result.gap_ms + (n["beat"] + n["length"]) * result.beat_ms) / 1000.0) for n in result.notes]


def assert_follows(result, notes, tolerance=0.03):
    assert [n["text"].strip() for n in result.notes] == [n.text for n in notes]
    assert [n["pitch"] for n in result.notes] == [n.pitch for n in notes]
    assert max(abs(t[0] - n.start) for t, n in zip(seconds(result), notes)) <= tolerance


@pytest.mark.parametrize("options", [{}, dict(exact_lyrics=True), dict(wildcard=False)])
@pytest.mark.parametrize("name, lines, language", [
    ("english.txt", synth.ENGLISH + synth.ENGLISH[4:], "en"),
    ("german.txt", synth.GERMAN, "de"),
])
def test_complete_note_file(ctc, golden, name, lines, language, options):
    """complete lyrics: the same file with every kind of alignment"""
    notes = synth.sing(lines)
    golden_notes = {3: set(range(10, 14))}
    result, text = note_file(ctc, notes, language, golden_notes, **options)
    assert_follows(result, notes)
    golden(name, text)


def test_rap_song(ctc, golden):
    """nearly all notes without a pitch: rap notes; the sung line at the end keeps its notes"""
    notes = synth.sing(synth.ENGLISH)
    sung = [i for i, n in enumerate(notes) if n.line == 5]
    result, text = note_file(ctc, notes, kinds={4: set(range(len(notes))) - set(sung)})
    assert [n["kind"] for n in result.notes[:sung[0]]] == ["R"] * sung[0]
    assert set(n["kind"] for n in result.notes[sung[0]:]) <= {":", "*"}
    golden("rap.txt", text)


def test_freestyle_line_in_a_sung_song(ctc):
    notes = synth.sing(synth.ENGLISH)
    result, _ = note_file(ctc, notes, kinds={4: {i for i, n in enumerate(notes) if n.line == 2}})
    assert {n["line"] for n in result.notes if n["kind"] == "F"} == {2}
    assert not any(n["kind"] == "R" for n in result.notes)


def test_melisma(ctc, golden):
    """a pitch step inside a syllable becomes a note of its own"""
    notes = synth.sing(synth.ENGLISH[:3])
    k = next(i for i, n in enumerate(notes) if n.text == "me")
    long = notes[k]
    notes[k] = long._replace(end=long.start + 0.4)
    later = [n._replace(start=n.start + 1.0, end=n.end + 1.0) for n in notes[k + 1:]]
    notes = notes[:k + 1] + [synth.Note("~", False, long.line, long.start + 0.4, long.start + 0.9, long.pitch - 2)] + later
    result, text = note_file(ctc, notes)
    assert_follows(result, notes)
    golden("melisma.txt", text)


def test_last_syllable_does_not_run_into_the_outro(ctc):
    """a long instrumental end in which the letters are never quite impossible"""
    notes = synth.sing(synth.ENGLISH[:4])

    def noisy_outro(emission, probs, midi):
        a = int((notes[-1].end + 5) / synth.CTC_FRAME_S)
        emission[a:, 1:] += 6.0
        emission[a:, 0] -= 3.0
    result, _ = note_file(ctc, notes, tail=40.0, change=noisy_outro)
    assert_follows(result, notes)
    assert seconds(result)[-1][1] <= notes[-1].end + 0.1


@pytest.mark.parametrize("options", [dict(exact_lyrics=True), dict(wildcard=False)])
def test_silent_song(ctc, options):
    """no singing at all: a readable file with all syllables in order; without exact lyrics an error, see
    test_lyrics_match.py"""
    notes = synth.sing(synth.ENGLISH[:2])

    def silence(emission, probs, midi):
        emission[:] = -20.0
        emission[:, 0] = 0.0
        probs[:] = 0.0
        midi[:] = 0.0
    with pytest.raises(lyrics.LyricsError):
        note_file(ctc, notes, change=silence)
    result, text = note_file(ctc, notes, change=silence, **options)
    beats = [n["beat"] for n in result.notes]
    assert [n["text"].strip() for n in result.notes] == [n.text for n in notes]
    assert beats == sorted(beats) and all(n["length"] >= 1 for n in result.notes)
    assert np.isfinite(result.beat_ms) and result.beat_ms > 0 and text.endswith("E\n")


@pytest.mark.parametrize("bpm", [90, 120, 150])
def test_tempo_and_phase(bpm):
    on = np.full(12000, 0.01, dtype=np.float32)
    beat = 6000.0 / bpm
    on[np.round(np.arange(37, 11900, beat)).astype(int)] = 0.9
    beat_ms, phase_ms, period_ms = estimate_grid(on)
    ratio = np.log2(period_ms / (10 * beat))
    assert abs(ratio - round(ratio)) < 0.01                         # the beat, or half / twice of it
    assert 17 < beat_ms < 36
    offset = (phase_ms - 370) / (10 * beat) % 1
    assert min(offset, 1 - offset) < 0.03 or period_ms < 9 * beat


def test_end_of_a_note_is_the_end_of_its_sound():
    probs = np.zeros((3, 400), dtype=np.float32)
    probs[0, 100:150] = 0.9
    probs[1, 100] = 0.9
    [(start, end)] = onset_times([{"word_start": True, "line": 0}], [(1.02, 1.1)], probs, np.zeros(400))
    assert (start, end) == pytest.approx((1.0, 1.5))


def test_pauses_inside_a_line():
    """a note that touches the next one is shortened, a long hole is only closed as far as the voice sounds"""
    sylls = [{"line": 0}, {"line": 0}, {"line": 1}]
    segments = [[(1.0, 1.5, 0)], [(1.5, 1.8, 0)], [(1.8, 2.0, 0)]]
    out = pause_convention(sylls, segments)
    assert out[0][0][1] < 1.5 and out[1:] == segments[1:]           # the next line keeps its distance
    segments = [[(1.0, 1.1, 0)], [(1.6, 1.8, 0)], [(3.0, 3.2, 0)]]
    voiced = np.zeros(400, dtype=bool)
    voiced[100:125] = True
    assert pause_convention(sylls, segments, voiced)[0][0][1] == pytest.approx(1.25)


def test_line_breaks_lie_in_the_pause():
    notes = [dict(kind=":", beat=b, length=4, pitch=0, text="la", line=k) for k, b in enumerate((0, 10, 400))]
    lines = render_note_file([], 25.0, 100.0, notes).splitlines()
    breaks = [int(x[2:]) for x in lines if x.startswith("-")]
    assert len(breaks) == 2 and 4 <= breaks[0] <= 10 and 14 <= breaks[1] <= 400


def test_no_note_kinds_without_the_model():
    assert note_timing.note_kinds([[(0.0, 1.0, 0)]], None) == [[":"]]
