#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          lyrics.py
@brief         lyrics -> syllables for the automatic timing (numbers as words, syllable dictionary, pyphen)
@author        paradigm

The lyrics: plain text, one line per sung phrase, repetitions written out, no "[Chorus]" or "x2". Every word is
split into syllables (the notes of the file):
  - a word with a hyphen between letters keeps its split ("Lie-be", pre-hyphenated lyrics);
  - a word of the syllable dictionary gets the split the community note files use most for it
    (binaries/syllable_dict.json, English and German, made by dev/syllable_dict.py from the training files);
  - any other word is split by pyphen (hyphenation patterns of LibreOffice).
Digits in English and German lyrics become words (expand_numbers), so they can be aligned and get notes.
Ported from dev/timing_baseline_ctc.py (read_syllables, --syllables dict / hyph, --numbers expand).
"""

import json
import os
import re
import sys
from typing import Dict, List

PYPHEN_LANG = {"en": "en_US", "de": "de_DE"}
LANGUAGE_NAMES = {"en": "English", "de": "German"}
SYLLABLE_DICT_NAME = "syllable_dict.json"
_SYL_DICT: Dict[str, dict] = {}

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
        (1100 - 1999 and in English 2010 - 2099), a leading zero digit by digit; digits inside words (v1, 4ever) and
        other languages stay """
    if language not in ("en", "de") or not any(c.isdigit() for c in line):
        return line
    en = language == "en"
    num, year = (en_number, en_year) if en else (de_number, de_year)

    def cardinal(digits: str) -> str:
        if len(digits) > 1 and digits.startswith("0"):
            return " ".join((EN_ONES if en else DE_ONES)[int(d)] for d in digits)
        n = int(digits)
        if len(digits) == 4 and (1100 <= n <= 1999 or (en and 2010 <= n <= 2099)):
            return year(n)
        return num(n)

    sep = "," if en else "."
    t = re.sub(r"(?<![\w.,])(\d{1,3}(?:" + re.escape(sep) + r"\d{3})+)(?![\d])",
               lambda m: m.group(1).replace(sep, ""), line)
    t = re.sub(r"(?<=\d)[/:\-](?=\d)", " ", t)                    # 24/7, 9:30, 9-5
    if en:
        t = re.sub(r"(?<![A-Za-z\d])(\d+)(st|nd|rd|th)\b", lambda m: en_ordinal(int(m.group(1))), t, flags=re.I)
    t = re.sub(r"(?<![A-Za-z\d])(\d+)\s?%", lambda m: cardinal(m.group(1)) + (" percent" if en else " Prozent"), t)
    dec = r"(?<![A-Za-z\d])(\d+)" + (r"\." if en else ",") + r"(\d+)(?![A-Za-z\d])"
    t = re.sub(dec, lambda m: cardinal(m.group(1)) + (" point " if en else " Komma ") +
               " ".join((EN_ONES if en else DE_ONES)[int(d)] for d in m.group(2)), t)

    def plain(m) -> str:
        if not en and m.group(1) == "1" and re.match(r"\s+[^\W\d_]", m.string[m.end():]):
            return "ein"                                # "1 Mann": ein / eine / einen, "ein" is the closest
        return cardinal(m.group(1))
    t = re.sub(r"(?<![A-Za-z\d])(\d+)(?![A-Za-z\d])", plain, t)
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
    """ text of a lyrics file: UTF-8 (with or without byte order mark), else Windows-1252 """
    with open(path, "rb") as file:
        raw = file.read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def syllables(text: str, language: str, mode: str = "dict", numbers: bool = True) -> List[dict]:
    """ syllables of lyrics: dicts with text, word_start, line (index of the non-empty line). mode "dict": the
        rules of the module docstring; "hyph": the words are already split by "-" (the syllables of a note file,
        for evaluations; numbers are not expanded there) """
    if mode not in ("dict", "hyph"):
        raise ValueError("unknown syllable mode {0!r}".format(mode))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if numbers and mode != "hyph":
        lines = [expand_numbers(ln, language) for ln in lines]
    hyph, sdict = None, {}
    if mode == "dict":
        import pyphen
        hyph = pyphen.Pyphen(lang=PYPHEN_LANG.get(language, "en_US"))
        sdict = syllable_dict(language)
    out = []
    for li, line in enumerate(lines):
        for word in line.split():
            key = "".join(c for c in word.lower() if c.isalpha())
            if mode == "hyph":
                parts = [p for p in word.split("-") if p] or [word]
            elif re.search(r"[^\W\d_]-[^\W\d_]", word):
                parts = [p for p in word.split("-") if p] or [word]     # pre-hyphenated ("Lie-be") has priority
            elif key in sdict:
                parts = dict_split(word, sdict[key][0])
            else:
                parts = [p for p in hyph.inserted(word).split("-") if p] or [word]
            for k, part in enumerate(parts):
                out.append({"text": part, "word_start": k == 0, "line": li})
    return out
