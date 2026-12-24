#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          language_check.py
@brief         do the lyrics look like another language than the chosen one?
@author        paradigm

The language decides how the automatic timing splits the words into syllables. The window starts with English, and if
that stays selected for German lyrics, only 82 instead of 98 % of the words get the right number of syllables. Short,
frequent words (articles, pronouns, conjunctions) give a language away. Every word counts once, however often it is
sung, so "la la la" does not make a song French.
"""

import re
import unicodedata
from typing import Optional, Set

MIN_WORDS = 5               # so many different words have to speak for the other language ...
FACTOR = 2                  # ... and this many times as many as for the chosen one

FREQUENT_WORDS = {key: frozenset(words.split()) for key, words in {
    "en": "the and you i to me my it is that of in your we for all but with be are what no when this can just so on was "
          "not have if do don know she he they will would there from like never up out got get where who how",
    "de": "ich und die der das ist nicht ein eine mich wir mir dich es auf zu wenn mein dir sie von den so was wie nur "
          "noch bin hab du wird sind kein mit für dass im doch schon man er uns alles immer hier nie weil aber dein",
    "es": "que de la y el en mi me tu te se yo es por los con para si una un lo las como pero quiero más no está estoy "
          "soy eres hay al del sin cuando todo nada muy porque ya nunca siempre",
    "fi": "on ja ei en se kun mä sä niin mun sun nyt vain oon mutta kuin jos minä sinä minun oot tää mitä joka vielä ole "
          "sen että hän sinun mua sua aina vaan olen kaikki siellä",
    "fr": "je et de la le les que tu pas un une des en est moi dans pour qui toi mon ma ne sur mais nous j c d l n qu ce "
          "comme si on il elle plus tout vous suis ai avec quand au du mes ton",
    "it": "che di la e non il un mi per sei ti io in una è ma sono con del più se questo come lo tu gli nel della ho ci "
          "da quando al noi tutto solo mai anche cosa",
    "ja": "no wo ga ni wa to de mo na ka yo ne te kimi boku watashi anata ore kara made demo dake nara sono kono ano "
          "doko nani koto mono hito ima mou kitto zutto itsuka itsumo nai inai naide shite suki kokoro yume sora hoshi "
          "kaze namida hikari hitori futari bokura mata",
    "ko": "nae ne neo na neon nan nal neol naega niga nega nege naege nareul neoreul naui neoui uri geu i jeo geot geol "
          "geon neun eun reul eul ui su eopseo eobseo isseo issneun sarang saranghae maeum maeumi modeun modu jeongmal "
          "neomu ije ijen dasi hanbeon hamkke anya ani malhae mal hajima gaseum sesang haru oneul jigeum wae mwo "
          "eotteoke geureon cheoreom kkaji gateun jom deo tto ttae saram nuneul",
    "nl": "ik en de het een je van dat niet is mij die in jij maar wat voor met op zijn er als we zo ben nog mijn naar "
          "heb ook geen dan wil kan nooit altijd weer hij ze jou nu om aan te",
    "pl": "i w nie się na to jest z że ja a jak do mnie co tak ty mi już bo tylko dla ten za ale gdy po ci o czy mam być "
          "kiedy wszystko nas cię",
    "pt": "que de eu não o a e você um uma me meu minha do da pra com te se é mais no na por mas os quando sem tudo só "
          "foi vou está estou em seu ao",
    "sv": "jag och att det du är en som i på vi inte för med har mig dig när om vill så av den kan till där ett nu men "
          "min din ska aldrig alla mitt vad bara",
}.items()}


def _hits(words: Set[str], language: str) -> Set[str]:
    """ the words of the text that speak for a language """
    hits = words & FREQUENT_WORDS[language]
    if language == "ko":                                            # romanized Korean is full of "eo", which is rare
        hits |= {word for word in words if "eo" in word}            # in the other languages
    return hits


def other_language(text: str, language: str) -> Optional[str]:
    """ the language the lyrics seem to be in, if that is clearly not the chosen one, else None (keys of
        lyrics.LANGUAGE_NAMES) """
    text = re.sub(r"(?<=[^\W\d_])[-\u00ad](?=[^\W\d_])", "", unicodedata.normalize("NFC", text).lower())    # "ha-be"
    words = set(re.findall(r"[^\W\d_]+", text))
    hits = {key: _hits(words, key) for key in FREQUENT_WORDS}
    best = max(hits, key=lambda key: len(hits[key]))
    ours, others = len(hits[language] - hits[best]), len(hits[best] - hits[language])
    return best if others >= MIN_WORDS and others >= FACTOR * ours else None
