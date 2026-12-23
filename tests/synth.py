"""
Artificial songs: a timeline of sung syllables and what the models of the automatic timing would return for it
(CTC emission, cuenet probabilities, RMVPE pitch track). So the steps after the models can be tested without a model,
an audio file or a real song. The texts are made up for these tests.
"""

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ultrastar_pitch.ctc_aligner import log_softmax

LABELS = ["<pad>", "|", "'"] + list("abcdefghijklmnopqrstuvwxyz") + ["ä", "ö", "ü", "ß", "<unk>"]
META = {"labels": LABELS, "blank": 0, "sep": 1, "star": None, "hop": 320, "case": "lower", "fold": True}
CTC_FRAME_S = 0.02
FRAME_S = 0.01

ENGLISH = [
    ("Mor-ning light is on the hill", [0, 0, 2, 4, 5, 4, 2]),
    ("No-bod-y is a-wake but me", [0, 0, 2, 4, 5, 7, 5, 4]),
    ("Pa-per boats are sail-ing still", [0, 0, 2, 4, 5, 4, 2]),
    ("Down the ri-ver to the sea", [5, 4, 2, 0, 2, 4, 0]),
    ("Car-ry me o-ver car-ry me home", [7, 7, 9, 7, 5, 7, 7, 9, 5]),
    ("Se-ven more brid-ges made of stone", [4, 4, 5, 7, 5, 4, 2, 0]),
]
GERMAN = [
    ("Ü-ber den Dä-chern wird es hell", [0, 0, 2, 4, 5, 4, 2, 0]),
    ("Zwei Kat-zen lau-fen viel zu schnell", [0, 2, 2, 4, 4, 5, 4, 2]),
    ("Und kei-ner weiß wo-hin sie gehn", [5, 4, 4, 2, 4, 5, 4, 0]),
]


class Note(NamedTuple):
    text: str               # syllable, "~" for a further note of the syllable before
    word_start: bool
    line: int
    start: float
    end: float
    pitch: int              # semitones above C4


def sing(lines: Sequence[Tuple[str, Sequence[int]]], start: float = 2.0, step: float = 0.25,
         pause: float = 1.0) -> List[Note]:
    """every line of (hyphenated text, pitches): one syllable per step, a longer last syllable, then a pause"""
    notes, t = [], start
    for k, (text, pitches) in enumerate(lines):
        parts = [(p, i == 0) for word in text.split() for i, p in enumerate(word.split("-"))]
        assert len(parts) == len(pitches), text
        for i, ((part, first), pitch) in enumerate(zip(parts, pitches)):
            length = step * (0.8 if i + 1 < len(parts) else 1.8)
            notes.append(Note(part, first, k, t, t + length, pitch))
            t += step
        t += pause
    return notes


def lyrics_of(notes: Sequence[Note], hyphens: bool = False) -> str:
    """the lyrics as a user writes them, one line per phrase"""
    lines, last = [], None
    for n in notes:
        if n.text == "~":
            continue
        if n.line != last:
            lines.append(n.text)
        elif n.word_start:
            lines[-1] += " " + n.text
        else:
            lines[-1] += ("-" if hyphens else "") + n.text
        last = n.line
    return "\n".join(lines) + "\n"


def emission(notes: Sequence[Note], duration: float, seed: int = 1, level: float = 8.0) -> np.ndarray:
    """log posteriors of the characters per 20 ms frame: every letter of a syllable is one clear frame, else blank.
    level: how unlikely any other letter is in a blank frame (8 = unsure; the real model has a median of 15)"""
    rng = np.random.RandomState(seed)                       # its stream is the same in every numpy version
    frames = int(round(duration / CTC_FRAME_S))
    logits = rng.normal(0.0, 0.5, (frames, len(LABELS)))
    logits[:, 0] += level
    for n in notes:
        letters = [LABELS.index(c) for c in n.text.lower() if c in LABELS]
        if not letters:
            continue
        f0 = int(round(n.start / CTC_FRAME_S))
        space = max(1, int(0.7 * (n.end - n.start) / CTC_FRAME_S / len(letters)))
        for k, label in enumerate(letters):
            logits[f0 + k * space, label] += level + 6.0
        if n.word_start and f0 > 0:
            logits[f0 - 1, 1] += level + 3.0
    return log_softmax(logits.astype(np.float32)).astype(np.float16).astype(np.float32)


def cuenet(notes: Sequence[Note], duration: float, kinds: Optional[dict] = None) -> np.ndarray:
    """cuenet probabilities [6, frames]: activity, onset, offset, golden, freestyle, rap (kinds: row -> note indices)"""
    size = int(round(duration / FRAME_S)) + 1
    p = np.full((6, size), 0.02, dtype=np.float32)
    for i, n in enumerate(notes):
        a, b = int(round(n.start / FRAME_S)), int(round(n.end / FRAME_S))
        p[0, a:b] = 0.95
        for row, at in ((1, a), (2, b)):
            for d, value in ((-1, 0.4), (0, 0.8), (1, 0.4)):
                if 0 <= at + d < size:
                    p[row, at + d] = max(p[row, at + d], value)
        for row, members in (kinds or {}).items():
            if i in members:
                p[row, a:b] = 0.9
    return p


def pitch_track(notes: Sequence[Note], duration: float) -> np.ndarray:
    """RMVPE track (MIDI number per 10 ms, 0 = unvoiced) with a little vibrato"""
    midi = np.zeros(int(round(duration / FRAME_S)) + 1, dtype=np.float32)
    for n in notes:
        a, b = int(round(n.start / FRAME_S)), int(round(n.end / FRAME_S))
        midi[a:b] = 60 + n.pitch + 0.15 * np.sin(np.arange(b - a) * 0.35)
    return midi


def tones(notes: Sequence[Note], duration: float, rate: int = 16000) -> np.ndarray:
    """the timeline as audio: harmonic tones (-1 .. 1)"""
    t = np.arange(int(duration * rate)) / rate
    x = np.zeros(len(t))
    for n in notes:
        a, b = int(n.start * rate), int(n.end * rate)
        f = 261.6256 * 2 ** (n.pitch / 12)
        fade = np.minimum(1.0, np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / (0.01 * rate))
        x[a:b] += fade * sum(np.sin(2 * np.pi * f * h * t[a:b]) / h for h in range(1, 9))
    return 0.2 * x
