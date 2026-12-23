"""lines that may be in the wrong place (line_confidence.py): scores of the possible places, risk, report"""

import numpy as np
import pytest
import synth
from test_alignment import path_score

from ultrastar_pitch import lyrics
from ultrastar_pitch.ctc_aligner import Graph, build_graph, ctc_viterbi
from ultrastar_pitch.line_confidence import (FEATURES, NO_PATH, RISK_LIMIT, WEIGHTS, lead, line_features, line_risks,
                                             risk_of, start_scores)
from ultrastar_pitch.lyrics_match import match_lyrics
from ultrastar_pitch.timing_pipeline import TimingResult, lyrics_report

ONE, TWO, THREE, FOUR, FIVE, SIX = synth.ENGLISH


def paths(frames, states, frame=0, state=None):
    """all ways through the states 0, 1, 2, ... (blank, target, blank, ...): one state per frame"""
    if frame == frames:
        yield ()
        return
    steps = (0, 1) if state is None else (state, state + 1) + ((state + 2,) if state % 2 else ())
    for s in steps:
        if s < states:
            for rest in paths(frames, states, frame + 1, s):
                yield (s,) + rest


def best_start_scores(graph, begins, blank):
    """start_scores by trying out every path; begins: the targets that begin the words"""
    ext = [blank] * (2 * len(graph.targets) + 1)
    ext[1::2] = graph.targets
    states = [2 * j + 1 for j in begins]
    out = np.full((len(graph.emission), len(states)), NO_PATH)
    for path in paths(len(graph.emission), len(ext)):
        moves = [(None, path[0])] + list(zip(path[:-1], path[1:]))
        if path[-1] < len(ext) - 2 or any(b is not None and a - b == 2 and ext[a] == ext[b] for b, a in moves):
            continue
        entered = [t for t, (b, a) in enumerate(moves) if a != b and a % 2]
        score = sum(graph.emission[t][ext[s]] for t, s in enumerate(path))
        score += sum(graph.bonus[t] for t in entered if graph.first[path[t] // 2])
        for t in entered:
            if path[t] in states:
                k = states.index(path[t])
                out[t, k] = max(out[t, k], score)
    return out


# targets: 1, 2 = letters, 3 = between two words, 4 = wildcard; begins: the first letters of the words
@pytest.mark.parametrize("targets, begins", [
    ([4, 1, 4], [1]), ([4, 1, 2, 4], [1]), ([4, 2, 2, 4], [1]), ([4, 1, 4, 2, 4], [1, 3]), ([4, 1, 4, 1, 4], [1, 3]),
    ([4, 1, 3, 2, 4], [1, 3]), ([1, 2, 3, 1], [0, 3]), ([1], [0])])
def test_scores_of_all_places(targets, begins):
    """against all paths, and the best place is the one of the alignment"""
    rng = np.random.RandomState(len(targets) * 10 + targets[-2] if len(targets) > 1 else 0)
    owner = [-1 if t > 2 else j for j, t in enumerate(targets)]
    for _ in range(3):
        graph = Graph(np.log(rng.dirichlet(np.ones(5), 7)), targets, owner, [], [], np.array([o >= 0 for o in owner]),
                      rng.normal(0, 2, 7))
        words, scores = start_scores(graph, 0)
        assert words == begins and np.allclose(scores, best_start_scores(graph, begins, 0))
        spans = ctc_viterbi(graph.emission, targets, graph.first, graph.bonus)
        best = path_score(graph.emission, targets, graph.first, graph.bonus, spans)
        assert np.allclose(scores.max(axis=0), best)
        assert [int(np.argmax(c)) for c in scores.T] == [spans[j][0] for j in begins]


def test_lead_of_a_place():
    scores = np.array([-9.0, -5.0, -1.0, -2.0, -7.0, -4.0])
    assert lead(scores, 2, 2) == pytest.approx(np.log1p(3.0))                   # -1 against -4 (frame 5)
    assert lead(scores, 2, 1) == pytest.approx(np.log1p(1.0))                   # against -2 (frame 3)
    assert lead(scores, 5, 2) == pytest.approx(-np.log1p(3.0))                  # another place fits better
    assert lead(scores, 2, 9) == pytest.approx(np.log1p(1000.0))                # no other place


def aligned(ctc, sung, written, level=15.0, start="", **options):
    """lyrics of the lines "written" on a song of the lines "sung": arguments of line_features. start: written in front
    of the lyrics"""
    notes = synth.sing(sung)
    duration = notes[-1].end + 4.0
    emission, probs = synth.emission(notes, duration, level=level), synth.cuenet(notes, duration)
    sylls = lyrics.syllables(start + synth.lyrics_of(synth.sing(written), hyphens=True), "en")
    match = match_lyrics(emission, sylls, ctc, probs[0], probs[1], **options)
    return emission, match.sylls, match.times, ctc, probs[0], probs[1]


def test_clear_lines_have_a_low_risk(ctc):
    for lines in (synth.ENGLISH, [ONE, TWO, ONE, TWO, ONE]):
        risks = line_risks(*aligned(ctc, lines, lines))
        assert list(risks) == list(range(len(lines))) and max(risks.values()) < 0.05


def test_a_given_start_settles_the_place(ctc):
    """a line that is sung twice and written once has two equally good places"""
    lead_near = []
    for start in ("", "@0:02 "):
        _, X = line_features(*aligned(ctc, [ONE, TWO, ONE], [ONE], start=start, exact=True))
        lead_near.append(X[0, FEATURES.index("lead_near")])
    assert abs(lead_near[0]) < 1.5 and lead_near[1] > 3


def test_a_line_that_is_not_sung_has_a_high_risk(ctc):
    """exact lyrics: the line has to go somewhere"""
    risks = line_risks(*aligned(ctc, [ONE, TWO, FOUR, FIVE], [ONE, TWO, THREE, FOUR, FIVE], exact=True))
    assert [k for k, risk in risks.items() if risk >= RISK_LIMIT] == [2]


def test_features(ctc):
    emission, sylls, times, model, act, onset = aligned(ctc, [ONE, TWO, ONE], [ONE, TWO, ONE])
    # the second copy of the first line takes twice as long, one syllable of the line between them comes 3 s later
    late = [i for i, s in enumerate(sylls) if s["line"] == 1][-1]
    times = [(a + 3.0, b + 3.0) if i == late else (a, b) for i, (a, b) in enumerate(times)]
    begin = times[late + 1][0]
    times[late + 1:] = [(begin + 2 * (a - begin), begin + 2 * (b - begin)) for a, b in times[late + 1:]]
    lines, X = line_features(emission, sylls, times, model, act, onset)
    values = [dict(zip(FEATURES, row)) for row in X]
    assert lines == [0, 1, 2] and X.shape == (3, len(FEATURES)) and set(WEIGHTS) == set(FEATURES)
    assert [v["pause_inside"] > 3.0 for v in values] == [False, True, False]
    first = [next(i for i, s in enumerate(sylls) if s["line"] == line) for line in lines]
    pauses = [times[i][0] - (times[i - 1][1] if i else 0.0) for i in first]
    assert [v["pause_before"] for v in values] == pytest.approx(pauses) and pauses[0] == pytest.approx(2.0, abs=0.05)
    # one word in the wrong place is enough, the words before it are in the right one
    assert values[0]["lead_near"] > 3 and values[1]["lead_near"] < 0 and values[1]["lead_far"] < 0
    # half of the difference between the two copies (log 2), to the median of the two
    assert [v["tempo"] for v in values] == pytest.approx([np.log(2) / 2, 0.0, np.log(2) / 2], abs=0.05)


def test_lines_without_letters_are_not_judged(ctc):
    emission, sylls, times, model, act, onset = aligned(ctc, [ONE, TWO], [ONE, TWO])
    sylls, times = sylls + [dict(text="♪", word_start=True, line=2)], times + [(times[-1][1],) * 2]
    assert list(line_risks(emission, sylls, times, model, act, onset)) == [0, 1]
    graph = build_graph(emission, sylls[-1:], model, act, onset, wildcard=1.0)
    assert start_scores(graph, 0)[1].shape == (len(emission), 0)
    assert line_risks(emission, sylls[-1:], times[-1:], model, act, onset) == {}


def test_direction_of_the_risk():
    """the median line of the validation songs, and the median of the lines with a word more than half a second off"""
    right = dict(lead_near=3.5, lead_far=5.6, letters=-0.31, activity=0.61, tempo=0.0, pause_before=0.5, pause_inside=0.2)
    wrong = dict(right, lead_near=1.35, lead_far=3.55, letters=-1.6, activity=0.55, tempo=0.07, pause_inside=0.4)

    def risk(row, **changes):
        return risk_of(np.array([[dict(row, **changes)[name] for name in FEATURES]]))[0]
    assert risk(right) < 0.01 and risk(wrong) > RISK_LIMIT
    for changes in (dict(lead_near=0.0), dict(lead_far=0.0), dict(letters=-8.0), dict(activity=0.4), dict(tempo=0.5),
                    dict(pause_inside=1.5)):
        assert risk(right, **changes) > 1.3 * risk(right) and risk(wrong, **changes) > risk(wrong), changes
    # beyond the range of the weights nothing changes any more
    assert risk(right, pause_inside=60.0) == risk(right, pause_inside=1.5) and risk(right, tempo=3.0) == risk(right, tempo=0.5)


def test_report_lists_the_lines_with_the_highest_risk_in_the_order_of_the_song():
    sylls = [dict(line=k, text="la", word_start=True) for k in range(10)]
    lines = [(10.0 * k, "line {0}".format(k), 0.3 + 0.01 * (k * 7 % 10)) for k in range(1, 6)]
    result = TimingResult(sylls, 25.0, 0.0, [], uncertain=lines)
    full = lyrics_report(result)
    assert full[0] == "uncertain, perhaps in the wrong place (5 of 10 lines):"
    assert full[1:] == ["  at 0:{0}0  line {0}".format(k) for k in range(1, 6)]
    assert lyrics_report(result, limit=2)[1:] == ["  at 0:10  line 1", "  at 0:40  line 4", "  ... and 3 more"]
    assert lyrics_report(result._replace(uncertain=[])) == []
