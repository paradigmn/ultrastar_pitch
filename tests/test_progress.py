"""progress, time left and cancel (progress.py)"""

import pytest

from ultrastar_pitch.progress import Cancelled, Progress, Step, time_left

LONG, SHORT, OTHER = Step("long", 6.0, 1.0), Step("short", 2.0, 1.0), Step("other")


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.mark.parametrize("seconds, text", [
    (0, "about 10 s left"), (11, "about 20 s left"), (50, "about 50 s left"), (51, "about 1 min left"),
    (89, "about 1 min left"), (91, "about 2 min left"), (3600, "about 60 min left"), (5400, "about 1 h 30 min left"),
    (7100, "about 2 h left"), (36300, "about 10 h left")])
def test_time_left(seconds, text):
    assert time_left(seconds) == text


@pytest.mark.parametrize("gpu, shares", [(False, [0.0, 0.3, 0.6, 0.7]), (True, [0.0, 0.5 / 3, 1 / 3, 0.5])])
def test_share_of_a_song(gpu, shares):
    """the steps count by their costs, also twice the same"""
    seen = []
    progress = Progress(lambda p: seen.append(p.share), gpu=gpu)
    assert progress.share is None and progress.text() == ""
    progress.plan([LONG, SHORT, SHORT])
    progress.step(LONG)
    progress.part(1, 2)
    progress.step(SHORT)
    progress.part(1, 2)
    assert seen == pytest.approx(shares)
    progress.step(SHORT)
    progress.part(2, 2)
    assert progress.share == pytest.approx(1.0)


def test_changes_of_the_plan():
    progress = Progress(gpu=False)
    progress.plan([LONG, SHORT, SHORT])
    progress.step(OTHER)                                    # not announced: no share, nothing else changes
    assert progress.share == 0 and progress.current == "other"
    progress.step(SHORT)                                    # the long step did not take place
    progress.part(1, 1)
    assert progress.share == pytest.approx(0.5)
    progress.plan([LONG])                                   # the last step in more detail (create -> transform)
    assert progress.share == pytest.approx(0.25)


def test_seconds_left_of_a_song(clock):
    progress = Progress(gpu=False, clock=clock)
    progress.plan([LONG, SHORT, SHORT])
    progress.step(LONG)
    progress.part(0, 6)
    clock.now += 40                                         # loading the model does not count
    progress.part(1, 6)                                     # 10 % of the song
    assert progress.seconds_left() is None and progress.text() == "long (10 %)"
    clock.now += 1
    progress.part(2, 6)
    assert progress.seconds_left() is None                  # 1 s: too early to tell
    clock.now += 19
    progress.part(3, 6)                                     # 20 % in 20 s, 70 % to go
    assert progress.seconds_left() == pytest.approx(70) and progress.text() == "long (30 %, about 1 min left)"
    progress.step(SHORT)                                    # 50 % in 20 s
    assert progress.seconds_left() == pytest.approx(20 / 0.5 * 0.4)


def test_no_time_is_guessed_from_a_tiny_part(clock):
    progress = Progress(gpu=False, clock=clock)
    progress.plan([LONG])
    progress.step(LONG)
    progress.part(1, 100)
    clock.now += 60
    progress.part(5, 100)
    assert progress.seconds_left() is None
    progress.part(7, 100)
    assert progress.seconds_left() == pytest.approx(930)


def test_seconds_left_of_a_folder(clock):
    progress = Progress(gpu=False, clock=clock)
    progress.next_song(5)
    progress.plan([LONG])
    progress.step(LONG)
    progress.part(1, 10)
    clock.now += 8
    progress.part(5, 10)                                    # 0.4 songs in 8 s, 4.5 songs to go
    assert progress.seconds_left() == pytest.approx(90)
    assert progress.text() == "song 1 of 5: long (10 %, about 2 min left)"
    clock.now += 10
    progress.song_done()
    progress.next_song(5)
    progress.song_done(failed=True)                         # says nothing about the time of the others
    progress.next_song(5)
    assert progress.seconds_left() == pytest.approx(60) and progress.song == 3 and progress.current == ""


@pytest.mark.parametrize("call", [
    lambda p: p.step(LONG), lambda p: p.part(1, 2), lambda p: p.next_song(3), lambda p: p.check()])
def test_cancel(call):
    seen = []
    progress = Progress(seen.append, gpu=False)
    call(progress)
    shown = len(seen)
    progress.cancel()
    with pytest.raises(Cancelled):
        call(progress)
    assert progress.cancelled and len(seen) == shown
    assert not issubclass(Cancelled, Exception)             # no error handling on the way may take it for an error
