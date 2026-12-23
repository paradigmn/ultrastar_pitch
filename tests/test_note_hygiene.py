"""checks and fixes of the note file structure (note_hygiene.py), also for whole folders"""

import shutil

import pytest
from conftest import read

from ultrastar_pitch import note_hygiene
from ultrastar_pitch.detection_pipeline import check_note_file, find_note_files


def test_selftest(capsys):
    note_hygiene._selftest()
    assert "ok" in capsys.readouterr().out


def test_fix_all_gives_the_expected_file(data, tmp_path):
    song = tmp_path / "messy.txt"
    shutil.copy(data("messy.txt"), song)
    before = read(song)
    result = check_note_file(str(song), style=True, fixes=note_hygiene.FIXES)
    assert result.has_errors and result.written == str(tmp_path / "messy_fixed.txt")
    assert read(result.written) == read(data("messy_fixed.txt"))
    assert read(song) == before                                           # the original stays as it is
    again = check_note_file(result.written, fixes=note_hygiene.FIXES)
    assert not again.has_errors and again.fixed == {} and again.written is None


def test_a_clean_file_has_no_findings(data):
    result = check_note_file(data("english.txt"))
    assert result.error is None and not result.has_errors and not result.parser_warnings


def test_the_written_files_follow_the_line_break_rules(data):
    """the automatic timing puts its line breaks where the own style check expects them"""
    result = check_note_file(data("english.txt"), style=True)
    assert not [i for i in result.issues if i.kind in ("break_position", "note_at_break", "trailing_space")]


def test_folder(data, tmp_path):
    (tmp_path / "a").mkdir()
    for name in ("messy.txt", "messy_fixed.txt", "english.txt"):
        shutil.copy(data(name), tmp_path / "a" / name)
    (tmp_path / "license.txt").write_text("no note file", encoding="utf-8")
    files, skipped = find_note_files(str(tmp_path))
    assert [f.rsplit("a", 1)[1][1:] for f in files] == ["english.txt", "messy.txt"] and skipped == 1


@pytest.mark.parametrize("text, expected", [("all", note_hygiene.FIXES), ("whitespace, structure", ("structure", "whitespace"))])
def test_names_of_the_fixes(text, expected):
    assert note_hygiene.parse_fixes(text) == expected


def test_unknown_fix():
    with pytest.raises(ValueError, match="colour"):
        note_hygiene.parse_fixes("structure,colour")
