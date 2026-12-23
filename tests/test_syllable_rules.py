"""the syllables of the other languages (syllable_rules.py)"""

import random

import pytest

from ultrastar_pitch.lyrics import LANGUAGE_NAMES, PYPHEN_LANG, syllables
from ultrastar_pitch.syllable_rules import RULES, is_foreign, split
from test_lyrics import split as split_text


@pytest.mark.parametrize("language, expected", [
    ("es", "Quie-ro bai-lar con-ti-go, gui-ta-rra, co-ra-zón, pa-ís, Ma-rí-a, pin-güi-no, cre-er, te-a-tro"),
    ("fi", "Rak-ka-us on i-kui-nen, yö-tön yö, hy-vää huo-men-ta, au-rin-ko pais-taa, suo-ma-lai-nen"),
    ("fr", "Je crois que l'a-mour est un oi-seau, quel-ques é-toiles bril-lent, en-core, au-jour-d'hui, jus-qu'à toi"),
    ("it", "La not-te è già fi-ni-ta, ciao, mon-ta-gna, per-ché l'ac-qua, vo-glio, vuoi, io"),
    ("ja", "Ki-mi no ha-na, kyou, zu-tto, hon-tou, kon-ni-chi-wa, shin-ji-te-ru, To-kyo"),
    ("ko", "Sa-rang-hae-yo, ha-neul, eon-je-na, u-ri, meol-li, dong-an"),
    ("nl", "Lief-de, al-tijd, re-gen-boog, Bel-gi-ë, leeu-wen, schijnt, een, mooi"),
    ("pl", "Jesz-cze mi-łość, kwia-ty, świat, dziew-czy-na, wszyst-ko, na-u-ka, au-to"),
    ("pt", "Co-ra-ção, sau-da-de, a-vião, á-gua, ca-mi-nho, ri-o, que-ro, mãe"),
    ("sv", "Kär-le-ken kom-mer nu, stjär-nor-na, män-nis-ka, al-drig, ing-en, flick-a"),
])
def test_syllables_of_a_language(language, expected):
    assert split_text(expected.replace("-", ""), language) == expected


@pytest.mark.parametrize("language, native, english", [
    ("es", "noche seamos creado leen yeso desean", "night dream street yes baby feeling"),
    ("fi", "oikea korkeat yö", "sea dreams why"),
    ("fr", "que poing kilo geai", "week baby morning yeah"),
    ("it", "che gli buio", "you why kiss"),
    ("ja", "hontou tsudzuki janai", "love hello tomorrow time"),
    ("ko", "saranghae meolli jilleo", "love yeah forever"),
    ("nl", "altijd schijnt week", "they mother dream"),
    ("pl", "dziecko one jeszcze", "love thing dream"),
    ("pt", "time compreender avião", "baby street you"),
    ("sv", "skjuter natten", "the wonder boys"),
])
def test_english_words_are_recognised(language, native, english):
    assert not any(is_foreign(w, language) for w in native.split())
    assert all(is_foreign(w, language) for w in english.split())


def test_english_words_get_their_own_syllables():
    assert split_text("Te quiero, baby, everybody", "es") == "Te quie-ro, ba-by, eve-ry-bo-dy"
    assert split_text("everybody, aishiteru 99", "ja") == "eve-ry-bo-dy, a-i-shi-te-ru 99"


@pytest.mark.parametrize("language", sorted(RULES))
def test_long_words_take_no_time(language):
    """a pattern for the whole word would need years for these"""
    for part in ("la", "na", "kakka", "anna"):
        assert "".join(s["text"] for s in syllables(part * 40 + "f", language)) == part * 40 + "f"


def test_unknown_languages_are_split_like_english():
    assert split_text("Morning everybody", "xx") == "Mor-ning eve-ry-bo-dy"


def test_every_language_has_its_rules():
    assert set(RULES) | set(PYPHEN_LANG) == set(LANGUAGE_NAMES) and not set(RULES) & set(PYPHEN_LANG)


@pytest.mark.parametrize("language", sorted(RULES))
def test_no_letter_is_lost(language):
    letters = random.Random(0)
    for _ in range(300):
        word = "".join(letters.choice("aeiouyaeioubcdfghklmnpqrstvwxzäöüáéíóúâêãõąęłśçœñ") for _ in range(letters.randint(1, 12)))
        parts = split(word, language)
        assert "".join(parts) == word and all(parts)
