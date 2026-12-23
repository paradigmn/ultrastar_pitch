"""lyrics that differ from the singing (lyrics_match.py): lines that are not sung, repeats, singing without lyrics"""

import numpy as np
import pytest
import synth
from test_alignment import all_spans, path_score

from ultrastar_pitch import lyrics, lyrics_match
from ultrastar_pitch.ctc_aligner import ctc_viterbi
from ultrastar_pitch.lyrics import LyricsError
from ultrastar_pitch.lyrics_match import LINE_COST, NEXT_LINE_COST, line_text, match_lyrics
from ultrastar_pitch.timing_pipeline import TimingResult, lyrics_report

ONE, TWO, THREE, FOUR, FIVE, SIX = synth.ENGLISH
AD_LIB = ("Whoa yeah ev-ery-bod-y sing it now", [7, 7, 5, 5, 4, 4, 2, 2, 0])


def match(ctc, sung, written, tail=4.0, language="en", level=15.0, starts=None, **options):
    """the lyrics "written" matched to a song that sings the lines "sung": (notes of the song, result); starts: number
    of a written line -> its start in seconds, given in the lyrics"""
    notes = synth.sing(sung)
    duration = notes[-1].end + tail
    lines = synth.lyrics_of(synth.sing(written), hyphens=True).splitlines()
    for k, start in (starts or {}).items():
        lines[k] = "@{0}:{1:05.2f} {2}".format(int(start) // 60, start % 60, lines[k])
    sylls = lyrics.syllables("\n".join(lines), language)
    probs = synth.cuenet(notes, duration)
    return notes, match_lyrics(synth.emission(notes, duration, level=level), sylls, ctc, probs[0], probs[1], **options)


def text(line):
    return line[0].replace("-", "")


def check(notes, result):
    """every syllable of the result has its place on the timeline, the lines are numbered in the order of the song"""
    starts = {round(n.start, 2): n.text for n in notes}
    assert len(result.sylls) == len(result.times)
    for syll, (start, end) in zip(result.sylls, result.times):
        nearest = min(starts, key=lambda t: abs(t - start))
        assert abs(nearest - start) <= 0.03 and starts[nearest] == syll["text"] and end >= start
    order = [s["line"] for s in result.sylls]
    assert order == sorted(order) and set(order) == set(range(order[-1] + 1))
    assert all(p[1] <= q[0] + 1e-9 for p, q in zip(result.times, result.times[1:]))


def test_complete_lyrics_stay_as_they_are(ctc):
    notes, result = match(ctc, synth.ENGLISH, synth.ENGLISH)
    check(notes, result)
    assert len(result.sylls) == len(notes) and result.left_out == [] and result.added == []
    _, exact = match(ctc, synth.ENGLISH, synth.ENGLISH, exact=True)
    assert exact.times == result.times and exact.sylls == result.sylls


@pytest.mark.parametrize("sung", [[AD_LIB, ONE, TWO, THREE], [ONE, AD_LIB, TWO, THREE], [ONE, TWO, THREE, AD_LIB]])
def test_the_wildcard_takes_up_singing_that_is_not_in_the_lyrics(ctc, sung):
    for exact in (True, False):
        notes, result = match(ctc, sung, [ONE, TWO, THREE], exact=exact)
        check(notes, result)
        assert result.left_out == [] and result.added == [] and len(result.sylls) == 22


@pytest.mark.parametrize("written, after", [
    ([FIVE, ONE, TWO, THREE], 0),                           # before the first, between two and after the last line
    ([ONE, TWO, FIVE, THREE], 2),
    ([ONE, TWO, THREE, FIVE], 3),
])
def test_a_line_that_is_not_sung_is_left_out(ctc, written, after):
    notes, result = match(ctc, [ONE, TWO, THREE], written)
    check(notes, result)
    [(time, line)] = result.left_out
    assert line == text(FIVE) and result.added == [] and len(result.sylls) == len(notes)
    # its time: the end of the line before it (the last letter, not the end of the held note)
    assert time == pytest.approx(max([n.end for n in notes if n.line < after], default=0.0), abs=0.5)
    # exact lyrics: the line stays, whatever is sung
    _, exact = match(ctc, [ONE, TWO, THREE], written, exact=True)
    assert exact.left_out == [] and len(exact.sylls) == len(notes) + len(FIVE[1])


@pytest.mark.parametrize("cost, kept", [(5.0, True), (14.0, False)])
def test_an_unclear_line_is_kept_until_nothing_fits(ctc, cost, kept):
    """the second line is hardly understood: every letter costs this much at its place"""
    notes = synth.sing([ONE, TWO, THREE])
    emission, probs = synth.emission(notes, 16.0, level=15.0), synth.cuenet(notes, 16.0)
    a, b = (int(next(n.start for n in notes if n.line == k) / synth.CTC_FRAME_S) for k in (1, 2))
    letters = emission[a:b, 1:]
    emission[a:b, 1:] = np.where(letters > -1, -cost, letters)
    emission[a:b, 0] = -0.01
    sylls = lyrics.syllables(synth.lyrics_of(notes, hyphens=True), "en")
    result = match_lyrics(emission, sylls, ctc, probs[0], probs[1])
    assert [line for _, line in result.left_out] == ([] if kept else [text(TWO)])


def test_several_lines_in_a_row_are_left_out(ctc):
    notes, result = match(ctc, [ONE, SIX], synth.ENGLISH)
    check(notes, result)
    assert [line for _, line in result.left_out] == [text(x) for x in (TWO, THREE, FOUR, FIVE)]


@pytest.mark.parametrize("sung, written, expected", [
    ([ONE, TWO, THREE, ONE, TWO], [ONE, TWO, THREE], [(3, ONE), (4, TWO)]),                 # after the last line
    ([ONE, TWO, THREE, ONE, TWO, FOUR], [ONE, TWO, THREE, FOUR], [(3, ONE), (4, TWO)]),     # between two lines
    ([TWO, ONE, TWO, THREE], [ONE, TWO, THREE], [(0, TWO)]),                                # before the first line
    ([ONE, TWO, ONE, ONE, ONE], [ONE, TWO], [(2, ONE), (3, ONE), (4, ONE)]),                # the same line again
])
def test_repeats_that_are_not_written_out_are_added(ctc, sung, written, expected):
    notes, result = match(ctc, sung, written)
    check(notes, result)
    starts = {k: next(n.start for n in notes if n.line == k) for k in range(len(sung))}
    assert [line for _, line in result.added] == [text(line) for _, line in expected]
    assert [t for t, _ in result.added] == pytest.approx([starts[k] for k, _ in expected], abs=0.03)
    assert result.left_out == [] and len(result.sylls) == len(notes)
    _, exact = match(ctc, sung, written, exact=True)
    assert exact.added == [] and len({s["line"] for s in exact.sylls}) == len(written)


def test_a_line_may_be_left_out_and_another_one_added(ctc):
    notes, result = match(ctc, [ONE, TWO, THREE, ONE], [ONE, TWO, FIVE, THREE])
    check(notes, result)
    assert [x for _, x in result.left_out] == [text(FIVE)] and [x for _, x in result.added] == [text(ONE)]


def test_very_short_lines_are_not_added(ctc):
    """ "oh" fits everywhere """
    short = ("Oh", [0])
    _, result = match(ctc, [ONE, short, TWO, short, short, short], [ONE, short, TWO])
    assert result.added == [] and result.left_out == []


def test_a_line_without_letters(ctc):
    """a line of symbols has no place of its own, but it is no line that could be left out"""
    notes = synth.sing([ONE, TWO])
    sylls = lyrics.syllables(text(ONE) + "\n♪\n" + text(TWO), "en")
    probs = synth.cuenet(notes, 12.0)
    result = match_lyrics(synth.emission(notes, 12.0), sylls, ctc, probs[0], probs[1])
    k = [s["text"] for s in result.sylls].index("♪")
    assert result.left_out == [] and result.times[k][0] == result.times[k][1] == result.times[k - 1][1]


@pytest.mark.parametrize("copy", [0, 1, 2])
@pytest.mark.parametrize("error", [-0.9, 0.0, 0.9])
def test_a_given_start_decides_between_repeats(ctc, copy, error):
    """the line is sung three times and written once; the time is only right within a second"""
    at = [n.start for n in synth.sing([ONE, TWO, ONE, THREE, ONE]) if n.line == 2 * copy]
    _, result = match(ctc, [ONE, TWO, ONE, THREE, ONE], [ONE], starts={0: at[0] + error}, exact=True)
    assert [t for t, _ in result.times] == pytest.approx(at, abs=0.03)
    _, result = match(ctc, [ONE, TWO, ONE, THREE, ONE], [ONE], starts={0: at[0] + error}, wildcard=False)
    assert abs(result.times[0][0] - at[0] - error) <= 1.0


@pytest.mark.parametrize("copy", [1, 2])
def test_a_given_start_in_the_middle_of_a_line(ctc, copy):
    """the end of the line is sung twice, for example by another voice first"""
    begin, end = ("Down the ri-ver", [5, 4, 2, 0]), ("to the sea", [2, 4, 0])
    notes = synth.sing([begin, end, end])
    at = [n.start for n in notes if n.line in (0, copy)]
    sylls = lyrics.syllables("Down the ri-ver @0:{0:04.1f} to the sea".format(at[4] + 0.4), "en")
    probs = synth.cuenet(notes, 12.0)
    result = match_lyrics(synth.emission(notes, 12.0, level=15.0), sylls, ctc, probs[0], probs[1])
    assert [t for t, _ in result.times[:7]] == pytest.approx(at, abs=0.03)


def test_a_line_with_a_given_start_is_not_left_out(ctc):
    notes = synth.sing([ONE, TWO, THREE])
    start = notes[len(ONE[1])].start - 0.8                  # in the pause before the second line
    _, without = match(ctc, [ONE, TWO, THREE], [ONE, FIVE, TWO, THREE])
    assert [x for _, x in without.left_out] == [text(FIVE)]
    _, result = match(ctc, [ONE, TWO, THREE], [ONE, FIVE, TWO, THREE], starts={1: start})
    assert result.left_out == [] and len(result.sylls) == len(notes) + len(FIVE[1])
    assert abs(result.times[len(ONE[1])][0] - start) <= 1.0


def test_an_added_repeat_has_no_given_start(ctc):
    notes, result = match(ctc, [ONE, TWO, ONE], [ONE, TWO], starts={0: 2.0})
    check(notes, result)
    assert [x for _, x in result.added] == [text(ONE)] and list(result.added_lines) == [2]
    assert [s["line"] for s in result.sylls if "start" in s] == [0]


@pytest.mark.parametrize("starts, message", [
    ({1: 60.0}, "@1:00.0 does not fit"), ({k: 2 + k / 100 for k in range(6)}, "@0:02.0 does not fit")])
def test_given_starts_that_are_not_possible(ctc, starts, message):
    """after the end of the song, or no room for the text between two of them"""
    for options in (dict(), dict(exact=True), dict(wildcard=False)):
        with pytest.raises(LyricsError, match=message):
            match(ctc, synth.ENGLISH, synth.ENGLISH, starts=starts, **options)


def test_lyrics_of_another_song(ctc):
    with pytest.raises(LyricsError, match="no line of the lyrics fits"):
        match(ctc, [("La", [0])], synth.GERMAN, language="de")


def test_a_song_that_is_too_short_for_its_lyrics(ctc):
    sylls = lyrics.syllables("One two three four five six seven", "en")
    quiet = np.zeros(21, dtype=np.float32)
    for options in (dict(exact=True), dict(wildcard=False)):
        with pytest.raises(LyricsError, match="too short"):
            match_lyrics(np.zeros((10, len(synth.LABELS)), dtype=np.float32), sylls, ctc, quiet, quiet, **options)


@pytest.mark.parametrize("cost, jumps", [(0.0, range(1, 30)), (3.0, range(1, 30)), (90.0, [0])])
def test_viterbi_with_a_part_that_may_be_left_out(cost, jumps):
    """the best of all paths, those through every target and those that jump from the first to the last one"""
    targets, mask = [1, 2, 3, 1], np.array([False, True, False, False])
    rng = np.random.RandomState(3)
    jumped = 0
    for _ in range(30):
        emission, bonus = np.log(rng.dirichlet([1.0, 1.0, 0.2, 0.2], 7) + 1e-9), rng.normal(0, 1, 7)
        spans = ctc_viterbi(emission, targets, mask, bonus, jumps=[(0, 3, cost)])
        short = [s for s in all_spans(7, [1, 2]) if s[1][0] == s[0][1]]
        best = max(path_score(emission, targets, mask, bonus, s) for s in all_spans(7, targets))
        best = max(best, max(path_score(emission, [1, 1], [False, False], bonus, s) for s in short) - cost)
        if spans[1] == (-1, -1):
            assert spans[2] == (-1, -1)
            score = path_score(emission, [1, 1], [False, False], bonus, [spans[0], spans[3]]) - cost
            jumped += 1
        else:
            score = path_score(emission, targets, mask, bonus, spans)
        assert score == pytest.approx(best)
    assert jumped in jumps


def all_steps(loop):
    """the score of every step from state to state in the search for repeats, written down one by one (the last state is
    the wildcard)"""
    wild = len(loop.columns)
    step = np.full((wild + 1, wild + 1), -np.inf)
    step[wild, wild] = 0
    for k, (a, b) in enumerate(zip(loop.start, loop.end)):                  # letter, blank, letter, blank, ...
        for s in range(a, b + 1):
            step[s, s] = 0
            if s > a:
                step[s - 1, s] = 0
            if s - 2 >= a and (s - a) % 2 == 0 and loop.columns[s] != loop.columns[s - 2]:
                step[s - 2, s] = 0
        step[wild, a] = -LINE_COST
        for last in (b - 1, b):
            step[last, wild] = 0
            if k + 1 < len(loop.start):
                step[last, loop.start[k + 1]] = -NEXT_LINE_COST
    return step


def test_the_search_for_repeats_finds_the_best_path(ctc):
    """compared with a plain search over the table of all steps"""
    sylls = lyrics.syllables("abba\ncab bag\nbacca", "en")
    loop = lyrics_match._Loop(sylls, lyrics_match._lines(sylls), ctc)
    step, wild, rng, seen = all_steps(loop), len(loop.columns), np.random.RandomState(8), set()
    for _ in range(25):
        emission = np.log(rng.dirichlet(np.full(len(synth.LABELS), 0.3), 60) + 1e-6)
        t = rng.randint(2, 6)
        for k in rng.choice([[0, 1], [1, 2], [2], [0, 1, 2]][rng.randint(4)], 3):      # some lines, close together
            for s in range(loop.start[k], loop.end[k] + rng.randint(2)):
                if t < 60:
                    emission[t] = -9.0
                    emission[t, loop.columns[s]] = -0.01
                    t += 1
        wildcard, bonus = np.full(60, -2.0), rng.normal(0, 0.5, 60)
        state = np.concatenate([emission[:, loop.columns], wildcard[:, None]], axis=1)
        gain = [step + np.append(np.where(loop.first, bonus[t], 0.0), 0.0) * (1 - np.eye(wild + 1)) for t in range(60)]
        score = np.where(np.arange(wild + 1) == wild, state[0], -np.inf)
        for t in range(1, 60):
            score = (score[:, None] + gain[t]).max(axis=0) + state[t]
        best = max(score[wild], score[loop.end].max(), score[loop.end - 1].max())
        path = loop.path(emission, wildcard, bonus)
        own = state[np.arange(60), path].sum() + sum(gain[t][path[t - 1], path[t]] for t in range(1, 60))
        assert own == pytest.approx(best)
        seen |= {(int(p in loop.end - 1), int(p in loop.end)) for p, q in zip(path, path[1:]) if q in loop.start and p != q}
    assert seen == {(0, 0), (1, 0), (0, 1)}                                 # from the wildcard, a letter, a blank


# ------------------------------------------------------------------------------------------------ the report
def result(n_sung, left_out=(), added=(), **counts):
    return TimingResult([dict(line=k, text="a", word_start=True) for k in range(n_sung)], 25.0, 0.0, [], left_out, added,
                        **counts)


def test_report():
    assert lyrics_report(result(10)) == []
    lines = lyrics_report(result(41, [(0.0, "One line"), (83.4, "Other line")], [(3599.9, "Again")], labels=3, written_out=8))
    assert "3 lines without singing" in lines[0] and "8 lines written out" in lines[1]
    assert "1 line without singing" in lyrics_report(result(5, labels=1))[0]
    assert lines[2:] == ["left out, not found in the singing (2 of 42 lines):", "  after 0:00  One line",
                         "  after 1:23  Other line", "added, sung once more (1 line):", "  at 59:59  Again"]


def test_report_is_short_on_request():
    many = [(float(t), "Line {0}".format(t)) for t in range(12)]
    lines = lyrics_report(result(100, many), limit=8)
    assert len(lines) == 10 and lines[-1] == "  ... and 4 more" and len(lyrics_report(result(100, many))) == 13
    long = "a word and " * 9
    assert lyrics_report(result(9, [], [(5.0, long)]), limit=8)[-1] == "  at 0:05  a word and a word and a word and ..."
    assert lyrics_report(result(9, [], [(5.0, long)]))[-1] == "  at 0:05  " + long


@pytest.mark.parametrize("kept, left, warning", [(17, 3, True), (18, 2, False), (0, 5, True)])
def test_report_warns_if_much_was_not_found(kept, left, warning):
    lines = lyrics_report(result(kept, [(0.0, "x")] * left))
    assert ("are these the lyrics of this song" in lines[-1]) == warning


def test_text_of_a_line():
    assert line_text(lyrics.syllables("Okay, everybody!", "en")) == "Okay, everybody!"
