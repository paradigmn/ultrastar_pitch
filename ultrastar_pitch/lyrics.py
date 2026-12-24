#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          lyrics.py
@brief         lyrics -> syllables for the automatic timing (numbers as words, syllable dictionary, pyphen, rules)
@author        paradigm

The lyrics: plain text, one line per sung phrase. clean_lyrics takes out what is not sung in lyrics from the web
(section labels like "[Chorus]", time stamps) and writes out what they abbreviate ("x2", a "[Chorus]" without its text).
Every word is split into syllables (the notes of the file):
  - a word with a hyphen between letters keeps its split ("Lie-be", pre-hyphenated lyrics); with split_compounds the
    words in a compound are split further ("ammonia-scented");
  - a word of the syllable dictionary gets the split the community note files use most for it
    (binaries/syllable_dict.json, English and German, made by dev/syllable_dict.py from the training files);
  - any other word is split by pyphen (hyphenation patterns of LibreOffice);
  - the words of the other languages are split by the rules of syllable_rules.py, English words between them as above.
Digits in English and German lyrics become words (expand_numbers), so they can be aligned and get notes.
A time in front of a word ("@1:23.5 Where is it") is not sung: it says where this word starts, for a passage that the
alignment put in the wrong place. A second more or less does not matter.
Ported from dev/timing_baseline_ctc.py (read_syllables, --syllables dict / hyph, --numbers expand).
"""

import json
import os
import re
import sys
import unicodedata
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from . import syllable_rules

PYPHEN_LANG = {"en": "en_US", "de": "de_DE"}
# the languages of --language and their names in #LANGUAGE; all but the first two are split by syllable_rules.py
LANGUAGE_NAMES = {"en": "English", "de": "German", "es": "Spanish", "fi": "Finnish", "fr": "French", "it": "Italian",
                  "ja": "Japanese (romanized)", "ko": "Korean (romanized)", "nl": "Dutch", "pl": "Polish",
                  "pt": "Portuguese", "sv": "Swedish"}
SYLLABLE_DICT_NAME = "syllable_dict.json"
VOWELS = "aeiouyäöüàáâèéêëìíîïòóôùúûãõåąęœāīūēō"
_SYL_DICT: Dict[str, dict] = {}


# ------------------------------------------------------------------------------------------------ lyrics from the web
# the names of the parts of a song: "[Chorus]" without a text stands for the text it had before, a verse only if its
# number is the same; the others are never sung
_CHORUS = r"chorus|refrain|refräng|refrein|refren|refrão|estribillo|coro|ritornello|kertosäe"
_REPEATED_PARTS = (r"(?:pr[eé]|post)[ -]?(?:" + _CHORUS + ")|esikertosäe|" + _CHORUS +
                   r"|ref\.?|kehrreim|hook|bridge|puente|ponte|pont")
_VERSES = r"verse|verso|vers|strophe|couplet|estrofa|estrofe|strofa|zwrotka|säkeistö"
_OTHER_PARTS = r"intro|outro|interlude|instrumental|solo|break|coda|vorspiel|zwischenspiel|nachspiel"
# a line that is only such a name, with its number and "repeat": "Verse 1", "2. Strophe", "Repeat Chorus"
_PART_RE = re.compile(
    r"(?:(?:repeat|wdh\.?)\s+)?(?:(?P<before>\d{1,2})\s?\.\s?)?(?P<name>" + _REPEATED_PARTS + "|" + _VERSES + "|" +
    _OTHER_PARTS + r")(?:\s*(?P<after>\d{1,2}|\s[ivx]{1,4}))?(?:\s+(?:repeat|wdh\.?|wiederholen|wiederholung))?", re.I)
# these could also be a sung line ("Break", in Portuguese "outro" is "another"): only with brackets, a colon or a number
_UNCLEAR_PARTS = ("ref", "hook", "solo", "break", "coda")
_UNCLEAR_IN = {"pt": ("outro",)}
# other labels only in square brackets, where some texts also have sung background vocals: the tags of an LRC file and
# up to three words with a clear name ("[Guitar solo]")
_TAG_RE = re.compile(r"(?:ti|ar|al|au|by|la|re|ve|id|length|offset|tool|encoding|#)\s*:.*", re.I)
_CLEAR_PARTS_RE = re.compile(r"\b(?:" + _CHORUS + r"|verse|strophe|couplet|intro|outro|interlude|instrumental|solo)\b",
                             re.I)
# "Refrain: first line of the refrain"
_PART_AND_LINE_RE = re.compile(r"(?P<part>(?:\d{1,2}\s?\.\s?)?(?:" + _REPEATED_PARTS + "|" + _VERSES +
                               r")(?:\s*\d{1,2})?)\s*:\s*(?P<line>\S.*)", re.I)
# "x2", "2x", "(x2)", "[2 times]": in a line only at its end, or at its start with brackets, and without brackets only
# 2 to 4 and a small x (an "X5" is a car)
_TIMES = r"(?:[x×]\s?(\d{1,2})|(\d{1,2})\s?(?:[x×]|times|mal))"
_IN_BRACKETS = r"[(\[]\s*" + _TIMES + r"\s*[)\]]"
_LINE_COUNTS = (re.compile(_IN_BRACKETS + r"\s*$", re.I), re.compile(r"^\s*" + _IN_BRACKETS, re.I),
                re.compile(r"(?<!\S)(?:[x×]([2-4])|([2-4])[x×])\s*$"))
_LABEL_COUNTS = (re.compile(r"(?:" + _IN_BRACKETS + r"|(?<!\S)" + _TIMES + r")\s*$", re.I),
                 re.compile(r"^\s*(?:" + _IN_BRACKETS + r"|" + _TIMES + r"(?!\S))", re.I))
_MAX_COUNT = 20
_TIME_STAMP_RE = re.compile(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]|<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
_AND = {"en": "and", "de": "und", "es": "y", "fi": "ja", "fr": "et", "it": "e", "nl": "en", "pl": "i", "pt": "e",
        "sv": "och"}
# "(bis)" in these languages: sung twice
_BIS = ("es", "fr", "it", "pt")
_BIS_RE = re.compile(r"[(\[{]\s*bis\s*[)\]}]", re.I)
# "@1:23.5": the word after it starts at this time
_START_RE = re.compile(r"(?<!\S)@(\d{1,3}):([0-5]?\d(?:[.,]\d{1,3})?)(?!\S)")


class LyricsError(ValueError):
    """ the lyrics cannot be used for this song (no words, too long for the audio, no line fits) """


class CleanLyrics(NamedTuple):
    text: str               # one line per sung phrase
    labels: int             # lines taken out: section labels, tags, lines without a word
    written_out: int        # lines added for counts and for labels without a text


def _take_count(line: str, patterns: Sequence) -> Tuple[str, int]:
    """ (the line without its count, how often it is sung): "la la (x2)" -> ("la la", 2) """
    for regex in patterns:
        match = regex.search(line)
        if match:
            count = int(next(g for g in match.groups() if g))
            if 1 <= count <= _MAX_COUNT:
                return (line[:match.start()] + line[match.end():]).strip(), count
    return line, 1


def _label(line: str, language: str) -> Optional[Tuple[str, int]]:
    """ (name of the part of the song, how often it is sung) if the line is only a label: "[Chorus: singer] x2" ->
        ("chorus", 2); the name is "" for parts without singing, tags and other labels; else None """
    text, count = _take_count(line, _LABEL_COUNTS)
    match = re.fullmatch(r"\[([^\[\]]*)\]\s*:?|\(([^()]*)\)\s*:?|\{([^{}]*)\}\s*:?|([^:]*):", text)
    square = match is not None and match.group(1) is not None
    if match:
        text, inner = _take_count(next(g for g in match.groups() if g is not None).strip().rstrip(":"), _LABEL_COUNTS)
        count = max(count, inner)
        if square and _TAG_RE.fullmatch(text):
            return "", 1
        if square:                                      # "[Chorus: singer]", "[Verse 1 - singer]"
            text, inner = _take_count(re.split(r":| [-–—] ", text, maxsplit=1)[0], _LABEL_COUNTS)
            count = max(count, inner)
    part = _PART_RE.fullmatch(text.strip())
    if part is None:
        return ("", 1) if square and len(text.split()) <= 3 and _CLEAR_PARTS_RE.search(text) else None
    name = re.sub(r"[\W_]", "", part.group("name").lower())
    number = (part.group("before") or part.group("after") or "").strip().lower()
    if name in _UNCLEAR_PARTS + _UNCLEAR_IN.get(language, ()) and not (match or number):
        return None
    if re.fullmatch(_OTHER_PARTS, name):
        return "", 1
    return {"ref": "refrain"}.get(name, name) + number, count


def _without_starts(lines: Sequence[str]) -> List[str]:
    """ for the repeats of a line: a given start ("@1:23") is only true for the first time """
    return [" ".join(_START_RE.sub("", line).split()) if "@" in line else line for line in lines]


def clean_lyrics(text: str, language: str = "en") -> CleanLyrics:
    """ lyrics from the web as they are sung: section labels, tags and time stamps (LRC files) taken out, a line or a
        part with a count ("x2") written that often, a label without a text replaced by the text of this part further
        up; "&" as a word, other words without letters or digits ("-", "♪") taken out. Only clear cases, any other
        line stays: the alignment can leave out what is not sung (lyrics_match.py). Given starts ("@1:23") stay """
    # (kind, text, count, start), kind: label, line, count or empty, start: "@1:23" in front of it
    items = []
    start = ""
    for raw in unicodedata.normalize("NFC", text).splitlines():
        line = _TIME_STAMP_RE.sub("", raw).strip()
        if language in _BIS:
            line = _BIS_RE.sub("(x2)", line)
        match = _START_RE.match(line)
        if match:
            start, line = match.group(0), line[match.end():].strip()
            if not line:
                continue                                # the start of the next line
        label = _label(line, language)
        if label is not None:
            items.append(("label",) + label + (start,))
            start = ""
            continue
        match = _PART_AND_LINE_RE.fullmatch(line)
        if match:
            items.append(("label",) + (_label(match.group("part") + ":", language) or ("", 1)) + ("",))
            line = match.group("line")
        line, count = _take_count(line, _LINE_COUNTS)
        line = re.sub(r"\s+([.,;:!?…]+)(?=\s|$)", r"\1", line)      # "wait ..." -> "wait..."
        words = [_AND.get(language, w) if w == "&" else w for w in line.split()]
        words = [w for w in words if any(c.isalnum() for c in w)]
        kind = "line" if words else "count" if count > 1 else "empty"
        items.append((kind, " ".join(words) or line, count, start if words else ""))
        start = "" if words else start

    def block(k: int) -> Tuple[List[str], int]:
        """ the lines from item k on up to an empty line or a label; the number of the item after them """
        lines: List[str] = []
        while k < len(items) and items[k][0] in ("line", "count"):
            kind, line, count, begin = items[k]
            new = lines if kind == "count" else [(begin + " " + line).strip()]
            lines = (lines if kind != "count" else []) + new + _without_starts(new) * (count - 1)
            k += 1
        return lines, k

    def letters(line: str) -> str:
        return "".join(c for c in line.lower() if c.isalpha())

    out: List[str] = []
    parts: Dict[str, List[str]] = {}                    # name -> its text, also under the name without the number
    k, start = 0, ""
    while k < len(items):
        kind, name, count, begin = items[k]
        if kind == "label" and k + 1 < len(items) and items[k + 1][0] == "count":       # "[Chorus]", below it "(x2)"
            count = max(count, items[k + 1][2])
        lines, after = block(k + (kind != "line"))      # a text belongs to the label directly above it
        k = max(after, k + 1)
        base = re.fullmatch(r"(?:" + _VERSES + r")(.*)", name) if kind == "label" else None
        new: List[str] = []
        if kind != "label" or not name:
            new = lines
        elif lines:
            again = _without_starts(lines)
            parts.setdefault(name, again)
            if not base:
                parts.setdefault(name.rstrip("0123456789"), again)
            new = lines + again * (count - 1)
        elif not base or base.group(1):                 # a label without a text ("[Verse]" could be any of them)
            known = parts.get(name) or (None if base else parts.get(name.rstrip("0123456789")))
            below = next((i for i in range(k, len(items)) if items[i][0] != "empty"), len(items))
            following = block(below)[0]
            if known and not (following and letters(following[0]) == letters(known[0])):
                new = known * count                     # else its text follows after an empty line
        if kind == "label" and begin and (name or lines):       # "@1:23 [Chorus]": its first line starts there, but
            start = begin                                       # nobody sings in "@1:23 [Guitar solo]"
        if start and new:
            new, start = [start + " " + new[0]] + new[1:], ""
        out += new
    n_lines = sum(kind == "line" for kind, *_ in items)
    n_labels = sum(kind in ("label", "count") or (kind == "empty" and bool(line)) for kind, line, *_ in items)
    return CleanLyrics("".join(line + "\n" for line in out), n_labels, len(out) - n_lines)


# ------------------------------------------------------------------------------------------------ numbers
EN_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
           "seventeen eighteen nineteen").split()
EN_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
          "twelve": "twelfth"}
DE_ONES = ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn "
           "siebzehn achtzehn neunzehn").split()
DE_TENS = "- - zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()


def en_number(n: int) -> str:
    """ English cardinal, words separated by spaces (no "and") """
    if n < 20:
        return EN_ONES[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])
    if n < 1000:
        return EN_ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + en_number(n % 100))
    for value, word in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= value:
            return en_number(n // value) + " " + word + ("" if n % value == 0 else " " + en_number(n % value))
    return str(n)


def en_year(n: int) -> str:
    """ 1999 -> nineteen ninety nine, 1905 -> nineteen oh five, 1900 -> nineteen hundred, 2012 -> twenty twelve """
    hi, lo = divmod(n, 100)
    if lo == 0:
        return en_number(hi) + " hundred"
    return en_number(hi) + " " + ("oh " + EN_ONES[lo] if lo < 10 else en_number(lo))


def en_ordinal(n: int) -> str:
    words = en_number(n).split()
    last = words[-1]
    last = EN_ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words[:-1] + [last])


def de_number(n: int, final: bool = True) -> str:
    """ German cardinal as one word (einundzwanzig, zweihundertdrei), millions as separate words """
    if n == 1:
        return "eins" if final else "ein"
    if n < 20:
        return DE_ONES[n]
    if n < 100:
        o = n % 10
        return DE_TENS[n // 10] if o == 0 else ("ein" if o == 1 else DE_ONES[o]) + "und" + DE_TENS[n // 10]
    if n < 1000:
        return ("" if n // 100 == 1 else DE_ONES[n // 100]) + "hundert" + ("" if n % 100 == 0 else de_number(n % 100))
    if n < 10 ** 6:
        return (("" if n // 1000 == 1 else de_number(n // 1000, False)) + "tausend" +
                ("" if n % 1000 == 0 else de_number(n % 1000)))
    m, rest = divmod(n, 10 ** 6)
    return ("eine Million" if m == 1 else de_number(m, False) + " Millionen") + ("" if rest == 0 else " " + de_number(rest))


def de_year(n: int) -> str:
    """ 1999 -> neunzehnhundertneunundneunzig """
    hi, lo = divmod(n, 100)
    return de_number(hi) + "hundert" + ("" if lo == 0 else de_number(lo))


def expand_numbers(line: str, language: str) -> str:
    """ digits in English / German lyrics as words, so that the CTC model (letters only) can align them and every
        syllable gets a note: thousands separators, English ordinals (1st, 22nd), percent, decimals, years
        (1100 - 1999 and in English 2010 - 2099, without a separator), a leading zero digit by digit; digits inside
        words (v1, 4ever) and other languages stay """
    if language not in ("en", "de") or not any(c.isdigit() for c in line):
        return line
    en = language == "en"
    num, year, ones = (en_number, en_year, EN_ONES) if en else (de_number, de_year, DE_ONES)
    sep, point = (",", r"\.") if en else (".", ",")
    mark = "\0"                                         # in front of a number that had separators ("1,250")

    def cardinal(digits: str) -> str:
        marked, digits = digits.startswith(mark), digits.lstrip(mark)
        if len(digits) > 1 and digits.startswith("0"):
            return " ".join(ones[int(d)] for d in digits)
        n = int(digits)
        if not marked and len(digits) == 4 and (1100 <= n <= 1999 or (en and 2010 <= n <= 2099)):
            return year(n)
        return num(n)

    def decimal(m) -> str:
        """ a number and perhaps its decimals (the first two groups of the match) """
        return cardinal(m.group(1)) + ((" point " if en else " Komma ") + " ".join(ones[int(d)] for d in m.group(2))
                                       if m.group(2) else "")

    number = r"(?<![A-Za-z\d])(" + mark + r"?\d+)"
    t = re.sub(r"(?<![\w.,])\d{1,3}(?:" + re.escape(sep) + r"\d{3})+(?!\d)",
               lambda m: mark + m.group(0).replace(sep, ""), line)
    t = re.sub(r"(?<=\d)[/:\-](?=" + mark + r"?\d)", " ", t)       # 24/7, 9:30, 9-5
    if en:
        t = re.sub(number + r"(?:st|nd|rd|th)\b", lambda m: en_ordinal(int(m.group(1).lstrip(mark))), t, flags=re.I)
    t = re.sub(number + "(?:" + point + r"(\d+))?\s?%", lambda m: decimal(m) + (" percent" if en else " Prozent"), t)
    t = re.sub(number + point + r"(\d+)(?![A-Za-z\d])", decimal, t)

    def plain(m) -> str:
        if not en and m.group(1) == "1" and re.match(r"\s+[^\W\d_]", m.string[m.end():]):
            return "ein"                                # "1 Mann": ein / eine / einen, "ein" is the closest
        return cardinal(m.group(1))
    t = re.sub(number + r"(?![A-Za-z\d])", plain, t)
    t = re.sub(mark + r"(\d+)", lambda m: num(int(m.group(1))), t)      # "1,000s"
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------------------------------------ syllables
def syllable_dict_path() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, SYLLABLE_DICT_NAME)  # pylint: disable=protected-access
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "binaries", SYLLABLE_DICT_NAME)


def syllable_dict(language: str) -> dict:
    """ word -> [split, count] from the training note files (binaries/syllable_dict.json), loaded once """
    if not _SYL_DICT:
        with open(syllable_dict_path(), encoding="utf-8") as file:
            _SYL_DICT.update(json.load(file))
    return _SYL_DICT.get(language, {})


def dict_split(word: str, split: str) -> List[str]:
    """ the split "o-kay" of the letters applied to the word as written ("Okay," -> "O", "kay,") """
    cuts, k = set(), 0
    for part in split.split("-")[:-1]:
        k += len(part)
        cuts.add(k)
    parts, cur, letters = [], "", 0
    for c in word:
        if c.isalpha():
            if letters in cuts and cur:
                parts.append(cur)
                cur = ""
            letters += 1
        cur += c
    parts.append(cur)
    return parts


def read_lyrics_file(path: str) -> str:
    """ text of a lyrics file: UTF-8 (with or without byte order mark), UTF-16 with it ("Unicode" in Notepad), else
        Windows-1252 or, in Polish, 1250. LyricsError if it cannot be opened """
    try:
        with open(path, "rb") as file:
            raw = file.read()
    except OSError as err:
        raise LyricsError("can't read the lyrics: {0}".format(err)) from err
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        polish = re.search(rb"[\xb3\xb9][a-z]", raw)    # "ł" and "ą", in Windows-1252 "³" and "¹": no letter follows them
        return raw.decode("cp1250" if polish else "cp1252", errors="replace")


def latin(char: str) -> bool:
    """ a letter of the Latin script, also with accents """
    return char.isalpha() and unicodedata.name(char, "").startswith(("LATIN", "FULLWIDTH LATIN"))


def other_script(text: str) -> float:
    """ the share of the letters that are not Latin ones (0 for a text without letters) """
    letters = [c for c in text if c.isalpha()]
    return sum(not latin(c) for c in letters) / max(1, len(letters))


def syllables(text: str, language: str, mode: str = "dict", numbers: bool = True,
              split_compounds: bool = False) -> List[dict]:
    """ syllables of lyrics: dicts with text, word_start, line (index of the non-empty line). mode "dict": the
        rules of the module docstring; "hyph": the words are already split by "-" (the syllables of a note file,
        for evaluations; numbers are not expanded there). split_compounds: the parts of a word with a hyphen are split
        further if they are words themselves. Of 13,680 words written with their syllables ("to-ge-ther", validation
        songs) this changes 0.1 %, of 580 such words in lyrics from the web 15 %. The first syllable of a word with
        a given start ("@1:23.5") has this time in seconds as "start" """
    if mode not in ("dict", "hyph"):
        raise ValueError("unknown syllable mode {0!r}".format(mode))
    known = language if language in PYPHEN_LANG else "en"       # for English words in the lyrics of other languages
    hyph, sdict = None, {}
    if mode == "dict":
        import pyphen
        hyph = pyphen.Pyphen(lang=PYPHEN_LANG[known])
        sdict = syllable_dict(known)

    def letters(word: str) -> str:
        return "".join(c for c in word.lower() if c.isalpha())

    def split(word: str) -> List[str]:
        """ the syllables of a word without a hyphen between letters """
        if language in syllable_rules.RULES and not syllable_rules.is_foreign(letters(word), language):
            return dict_split(word, "-".join(syllable_rules.split(letters(word), language)))
        if letters(word) in sdict:
            return dict_split(word, sdict[letters(word)][0])
        return [p for p in hyph.inserted(word).split("-") if p] or [word]

    def split_further(part: str) -> List[str]:
        """ a part of a compound; short parts and splits without a vowel in every syllable are syllables already """
        inner = split(part) if len(letters(part)) >= 4 else [part]
        return inner if all(any(c in VOWELS for c in p.lower()) for p in inner) else [part]

    out: List[dict] = []
    li, start, last = 0, None, -1.0
    for line in unicodedata.normalize("NFC", text).splitlines():        # "e" and an accent -> "é", a letter
        pieces, size = _START_RE.split(line), len(out)          # text, minutes, seconds, text, minutes, ...
        for k in range(0, len(pieces), 3):
            if k:
                start = 60 * int(pieces[k - 2]) + float(pieces[k - 1].replace(",", "."))
                if start <= last:
                    raise LyricsError("the times in the lyrics must increase: @{0}:{1}".format(*pieces[k - 2:k]))
                last = start
            wrong = re.search(r"(?<!\S)@\d+:\S*", pieces[k])
            if wrong:
                raise LyricsError("{0} is not a time like @1:23.5".format(wrong.group(0)))
            piece = expand_numbers(pieces[k].strip(), language) if numbers and mode != "hyph" else pieces[k]
            for word in piece.split():
                if mode == "hyph" or re.search(r"[^\W\d_]-[^\W\d_]", word):
                    parts = [p for p in word.split("-") if p] or [word]     # pre-hyphenated ("Lie-be") has priority
                    if mode != "hyph" and split_compounds and letters(word) not in sdict:
                        parts = [q for p in parts for q in split_further(p)]
                else:
                    parts = split(word)
                out += [{"text": part, "word_start": j == 0, "line": li} for j, part in enumerate(parts)]
                if start is not None:
                    out[-len(parts)]["start"], start = start, None
        li += len(out) > size
    return out
