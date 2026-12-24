"""lyrics that look like another language than the chosen one (language_check.py); the texts are made up"""

import unicodedata

import pytest

from ultrastar_pitch.language_check import FREQUENT_WORDS, other_language
from ultrastar_pitch.lyrics import LANGUAGE_NAMES

TEXTS = {
    "en": "I was here and you were there\nwhat can I do when the night is gone\n",
    "de": "Ich war hier und du warst dort\nwas soll ich tun, wenn die Nacht vergeht\nes ist nicht weit\n",
    "es": "Yo estoy aquí y tú no\nqué haces cuando la noche se va\ncon el sol y los pájaros\n",
    "fi": "Minä olen täällä ja sinä et\nmitä sä teet kun yö on ohi\nniin se vain on\n",
    "fr": "Je suis ici et tu n'es pas là\nque fais-tu quand la nuit est finie\navec nous dans le vent\n",
    "it": "Io sono qui e tu non ci sei\ncosa fai quando la notte è finita\ncon il sole che sale\n",
    "ja": "Boku wa koko ni iru yo\nkimi wa doko e iku no\nyoru no sora ga kirei da ne\n",
    "ko": "Naneun yeogi isseo\nneoneun eodi ganeun geoya\nbami jinago naui maeum\ngeu gil wie seo isseo\n",
    "nl": "Ik ben hier en jij bent daar\nwat doe je als de nacht voorbij is\nhet is niet ver van mij\n",
    "pl": "Ja jestem tu, a ty nie\nco się stanie, gdy noc minie\nto jest już blisko i nie wiem jak\n",
    "pt": "Eu estou aqui e você não\no que vai ser quando a noite passar\ncom o sol na minha mão\n",
    "sv": "Jag är här och du är där\nvad gör du när natten är slut\ndet är inte långt till mig\n",
}


def test_every_language_of_the_tool_has_its_words():
    assert set(FREQUENT_WORDS) == set(LANGUAGE_NAMES) == set(TEXTS)
    for words in FREQUENT_WORDS.values():               # as the words of a text are read
        assert all(word.isalpha() and word == unicodedata.normalize("NFC", word.lower()) for word in words)


@pytest.mark.parametrize("language", TEXTS)
def test_the_right_language_is_accepted_and_offered(language):
    text = TEXTS[language]
    assert other_language(text, language) is None
    chosen = "de" if language == "en" else "en"
    assert other_language(text, chosen) == other_language(text.upper(), chosen) == language


@pytest.mark.parametrize("text", [
    "", "123 !?", "la la la la\nda da da da da da\n" * 9, "oh yeah baby\n" * 9, "ich und du\n" * 9])
def test_too_little_to_go_by(text):
    assert [other_language(text, language) for language in LANGUAGE_NAMES] == [None] * len(LANGUAGE_NAMES)


def test_mixed_lyrics():
    """English lines in a German song: a few do not matter, with many both languages are fine"""
    assert other_language(TEXTS["de"] + "baby I love you\n", "en") == "de"
    assert other_language(TEXTS["en"] + TEXTS["de"], "en") is None is other_language(TEXTS["en"] + TEXTS["de"], "de")


def test_words_that_both_languages_have():
    """"que", "de", "me", "te" ... speak for neither of them"""
    text = "Eu não sei o que se passa\nde noite te vejo, me diz por quê\nela está no mar com você\nvou ao sol\n"
    assert other_language(text, "es") == "pt" and other_language(text, "pt") is None


@pytest.mark.parametrize("text, language", [
    ("im-mer a-ber hi-er ei-ne mei-n sch-on\n", "de"),
    ("hi\u00ader al\u00adles ei\u00adne mein schon\n", "de"),                         # soft hyphens
    (unicodedata.normalize("NFD", "mä sä minä sinä mitä vielä että hän siellä\n"), "fi")])     # accents of their own
def test_other_spellings(text, language):
    assert other_language(text, "en") == language
