"""lyrics -> syllables (lyrics.py)"""

import unicodedata

import pytest

from ultrastar_pitch.lyrics import (LyricsError, clean_lyrics, dict_split, expand_numbers, other_script,
                                    read_lyrics_file, syllables)


def split(text, language="en", **options):
    """the syllables as text: "-" between the syllables of a word, "/" between the lines"""
    out = ""
    last = None
    for s in syllables(text, language, **options):
        out += ("" if last is None else "/" if s["line"] != last else " " if s["word_start"] else "-") + s["text"]
        last = s["line"]
    return out


@pytest.mark.parametrize("text, language, expected", [
    ("Morning light is on the hill", "en", "Mor-ning light is on the hill"),
    ("Okay, everybody!", "en", "O-kay, eve-ry-bo-dy!"),
    ("Über den Dächern wird es hell", "de", "Ü-ber den Dä-chern wird es hell"),
    ("Lie-be und to-ge-ther", "de", "Lie-be und to-ge-ther"),             # written with its split
    ("one\n\n  two  \n\nthree", "en", "one/two/three"),                   # empty lines do not count
])
def test_syllables(text, language, expected):
    assert split(text, language) == expected


@pytest.mark.parametrize("text, language, expected", [
    ("ammonia-scented baby-doll", "en", "am-mo-nia-scent-ed ba-by-doll"),
    ("Krabben-Burger-Fest", "de", "Krab-ben-Bur-ger-Fest"),
    ("to-geth-er T-shirt rock-'n'-roll", "en", "to-geth-er T-shirt rock-'n'-roll"),     # these are its syllables
    ("Mer-ry e-very-one, o-vens", "en", "Mer-ry e-very-one, o-vens"),
    ("Dei-ne Lie-be ge-lang-weilt", "de", "Dei-ne Lie-be ge-lang-weilt"),
    ("celui-là a-mour", "fr", "ce-lui-là a-mour"),
    ("manhã-manhã", "pt", "ma-nhã-ma-nhã"),
])
def test_the_words_in_a_compound(text, language, expected):
    assert split(text, language, split_compounds=True) == expected
    assert split(text, language) == text


@pytest.mark.parametrize("text, language", [
    ("[Refrão]\nCoração, amanhã\n\n[Refrão]", "pt"), ("Días así, corazón", "es"), ("J'ai chanté l'été passé", "fr"),
    ("Über den Dächern", "de"), ("Città più bella", "it"), ("Zażółć gęślą", "pl"), ("Hyvää yötä", "fi"), ("Också på ön", "sv"),
])
def test_accents_as_characters_of_their_own(text, language):
    """some programs, mostly on macOS, write "é" as "e" and an accent"""
    apart = unicodedata.normalize("NFD", text)
    assert apart != text and clean_lyrics(apart, language) == clean_lyrics(text, language)
    assert split(apart, language) == split(text, language)


def test_syllables_of_a_note_file():
    assert split("Hel-lo 99 worl-ds", mode="hyph") == "Hel-lo 99 worl-ds"
    with pytest.raises(ValueError):
        syllables("a", "en", mode="other")


@pytest.mark.parametrize("line, language, expected", [
    ("99 red kites", "en", "ninety nine red kites"),
    ("in 1999 and 2012", "en", "in nineteen ninety nine and twenty twelve"),
    ("the 1st and the 22nd", "en", "the first and the twenty second"),
    ("1,250 miles, 50%", "en", "one thousand two hundred fifty miles, fifty percent"),
    ("24/7 on 4.5", "en", "twenty four seven on four point five"),
    ("agent 007", "en", "agent zero zero seven"),
    ("v1 4ever", "en", "v1 4ever"),
    ("21 Tage, 1999", "de", "einundzwanzig Tage, neunzehnhundertneunundneunzig"),
    ("1 Mann, 2.000 Mark", "de", "ein Mann, zweitausend Mark"),
    ("99 globos", "es", "99 globos"),
    # with a thousands separator it is a number like the others, only not a year
    ("1,000% of $1,250.75", "en", "one thousand percent of $one thousand two hundred fifty point seven five"),
    ("the 1,001st of 4,000-5,000", "en", "the one thousand first of four thousand five thousand"),
    ("1,000s of 1250 or 1,250.", "en", "one thousands of twelve fifty or one thousand two hundred fifty."),
    ("100.000 % und 1.999,50", "de", "hunderttausend Prozent und tausendneunhundertneunundneunzig Komma fünf null"),
    ("99.9% or 0.5 %", "en", "ninety nine point nine percent or zero point five percent"),
])
def test_numbers(line, language, expected):
    assert expand_numbers(line, language) == expected


LYRICS = """[ti:Paper boats]
[00:12.10]Paper boats are sailing still
[00:15.00]Down the river - to the sea & me \u266a

[Chorus: Somebody]
Carry me over (x2)
Carry me home

[Verse 2]
Seven more bridges

[Chorus x2]

{0}
"""


@pytest.mark.parametrize("last, lines", [
    ("", []),
    ("[Chorus]\nCarry me home", ["Carry me home"]),                         # its text stands below the label
    ("[Chorus]\n\nCarry me over\nand on", ["Carry me over", "and on"]),    # ... or after an empty line
    ("[Chorus]\n\nBy the sea", ["Carry me over"] * 2 + ["Carry me home", "By the sea"]),
    ("Refrain: By the sea\n(2x)", ["By the sea"] * 2),
    ("By the sea\nAnd on\nx3", ["By the sea", "And on"] * 3),
    ("[Chorus]\n(x2)", (["Carry me over"] * 2 + ["Carry me home"]) * 2),    # the count of the label in a line of its own
    ("[Chorus]\nx2\nBy the sea", ["By the sea"] * 2),
    ("[Verse 2]", ["Seven more bridges"]),
    ("[Verse]\n[Verse 3]\n[Bridge]\n[Guitar solo]\nInstrumental", []),    # no text to repeat
])
def test_lyrics_from_the_web(last, lines):
    chorus = ["Carry me over"] * 2 + ["Carry me home"]
    start = ["Paper boats are sailing still", "Down the river to the sea and me"] + chorus + ["Seven more bridges"]
    result = clean_lyrics(LYRICS.replace("{0}", last), "en")
    assert result.text.splitlines() == start + chorus * 2 + lines


def test_changes_of_the_lyrics_are_counted():
    result = clean_lyrics(LYRICS.replace("{0}", "[Outro]"), "en")
    assert (result.labels, result.written_out) == (5, 7)            # the tag and four labels; 12 lines from 5
    plain = "Paper boats\nare sailing still\n"
    assert clean_lyrics(plain + "\n\n") == (plain, 0, 0) and clean_lyrics("") == ("", 0, 0)


@pytest.mark.parametrize("line, expected", [
    ("Chorus", ""), ("(Repeat Chorus)", ""), ("2. Strophe", ""), ("Verse 1:", ""), ("Pre-Chorus (2x)", ""), ("Solo:", ""),
    ("[Guitar Solo]", ""), ("[Verse 1 - Somebody]", ""), ("[offset:100]", ""), ("[]", ""), ("- -", ""),
    ("<00:12.30>Hello <00:13.10>there", "Hello there"), ("wait ... what ?", "wait... what?"),
    ("Du & ich", "Du und ich"), ("la la x2", "la la|la la"), ("(3 times) la la", "la la|la la|la la"),
    # sung lines that look similar
    ("Break", "Break"), ("Solo", "Solo"), ("Refrain from that", "Refrain from that"), ("My chorus", "My chorus"),
    ("(la la la)", "(la la la)"), ("[could be wrong, could be wrong]", "[could be wrong, could be wrong]"),
    ("{ wieder da }", "wieder da"), ("Mit dem X5", "Mit dem X5"),
    ("Das hab ich 10 mal", "Das hab ich 10 mal"), ("Und dann:", "Und dann:"), ("(x2000)", "(x2000)"),
])
def test_only_clear_cases_are_changed(line, expected):
    assert clean_lyrics(line, "de").text.splitlines() == [x for x in expected.split("|") if x]


@pytest.mark.parametrize("line, language, expected", [
    ("[Couplet 1]", "fr", ""), ("[Refrain x2]", "fr", ""), ("Pré-refrain", "fr", ""), ("[Estribillo]", "es", ""), ("(Coro)", "es", ""),
    ("Verso 2:", "es", ""), ("[Ritornello]", "it", ""), ("[Strofa 1]", "it", ""), ("[Refrão]", "pt", ""), ("[Zwrotka 2]", "pl", ""),
    ("Outro", "de", ""), ("Outro", "pt", "Outro"), ("[Outro]", "pt", ""),                  # Portuguese: "another"
    ("Refren", "pl", ""), ("[Refrein]", "nl", ""), ("[Refräng]", "sv", ""), ("[Säkeistö 1]", "fi", ""), ("Kertosäe", "fi", ""),
    ("toi & moi (bis)", "fr", "toi et moi|toi et moi"), ("tú & yo [Bis]", "es", "tú y yo|tú y yo"),
    ("bis morgen (bis)", "de", "bis morgen (bis)"), ("la la bis", "fr", "la la bis"),
])
def test_labels_in_other_languages(line, language, expected):
    assert clean_lyrics(line, language).text.splitlines() == [x for x in expected.split("|") if x]


def test_labels_with_accents_name_a_part():
    text = "[Refräng]\nhej hej\n\n[Vers 1]\nen dag\n\n[Refräng]\n\n[Säkeistö 1]\nyksi\n\n[Säkeistö 2]\nkaksi\n\n[Säkeistö 1]\n\n[Säkeistö]"
    assert clean_lyrics(text, "sv").text.splitlines() == ["hej hej", "en dag", "hej hej", "yksi", "kaksi", "yksi"]


def test_letters_of_other_scripts():
    assert other_script("Łódź, œuvre, señor, İstanbul, ß 1999!") == 0 and other_script("99 - ?") == 0
    assert other_script("любовь моя") == 1 and other_script("愛 ai") == pytest.approx(1 / 3)


def with_starts(text, language="en", exact=False):
    """the lines of the syllables, a given start in seconds in front of its word"""
    lines = {}
    for s in syllables(text if exact else clean_lyrics(text, language).text, language):
        word = "{0}{1}".format("<{0:g}> ".format(s["start"]) if "start" in s else "", s["text"])
        lines[s["line"]] = lines.get(s["line"], "") + (" " if s["word_start"] else "-") + word
    return [x.strip() for x in lines.values()]


@pytest.mark.parametrize("text, expected", [
    ("@1:23.5 Where is it\nla la", ["<83.5> Where is it", "la la"]),
    ("Where @1:23 is it @01:25,25 now", ["Where <83> is it <85.25> now"]),
    ("@0:20\nhey you\n\n@0:30\n\nmy friend", ["<20> hey you", "<30> my friend"]),       # on a line of its own
    ("@0:20 24/7 all day", ["<20> twen-ty four se-ven all day"]),
    # the time belongs to the first of several repeats, or to the first line of a chorus
    ("@0:20 la la (x2)\n(x2)", ["<20> la la", "la la", "la la", "la la"]),
    ("[Chorus]\n@0:20 hey you\nmy friend\n\n[Chorus]\n\n@1:10 [Chorus] x2", [
        "<20> hey you", "my friend", "hey you", "my friend", "<70> hey you", "my friend", "hey you", "my friend"]),
    ("@0:20 [Chorus]\n\n[Verse]\nhey you", ["<20> hey you"]),
    ("hey you\n@0:20 [Guitar solo]\n\n[Verse]\nmy friend", ["hey you", "my friend"]),       # nobody sings there
    ("@0:20 [Intro]\nhey you", ["<20> hey you"]),
    ("me@home at 1:20", ["me@home at one twen-ty"]),
])
def test_given_starts(text, expected):
    assert with_starts(text) == expected
    if "x2" not in text and "[" not in text:
        assert with_starts(text, exact=True) == expected


@pytest.mark.parametrize("text, message", [
    ("@1:23 la\n@1:20 la", "must increase: @1:20"), ("@1:23 la @1:23 la", "must increase"),
    ("@1:75 la", "@1:75 is not a time"), ("@1:23.5la la", "is not a time")])
def test_wrong_given_starts(text, message):
    for exact in (False, True):
        with pytest.raises(LyricsError, match=message):
            with_starts(text, exact=exact)


def test_a_split_keeps_the_punctuation():
    assert dict_split("(Okay,", "o-kay") == ["(O", "kay,"]
    assert dict_split("Don't", "don't") == ["Don't"]


def test_lyrics_files(tmp_path):
    path = tmp_path / "lyrics.txt"
    for raw in ("Träume\n".encode("utf-8-sig"), "Träume\n".encode("utf-8"), "Träume\n".encode("cp1252"),
                b"\xff\xfe" + "Träume\n".encode("utf-16-le"), b"\xfe\xff" + "Träume\n".encode("utf-16-be")):
        path.write_bytes(raw)
        assert read_lyrics_file(str(path)) == "Träume\n"
    for text, encoding in (("Żółty był mój świat, bądź\n", "cp1250"), ("¿Qué será? La façade à l'œil\n", "cp1252"),
                           ("10 m² Größe, x³ + y³\n", "cp1252")):
        path.write_bytes(text.encode(encoding))
        assert read_lyrics_file(str(path)) == text
