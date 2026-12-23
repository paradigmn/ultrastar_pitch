"""the command line: messages, exit codes, what is written (ultrastar_pitch.py)"""

import os
import shutil
import subprocess
import sys

import pytest
import synth
from conftest import needs_ffmpeg, read, write, write_wav

from ultrastar_pitch import timing_pipeline, ultrastar_pitch
from ultrastar_pitch.lyrics import LANGUAGE_NAMES, LyricsError
from ultrastar_pitch.timing_pipeline import TimingResult


@pytest.fixture
def run(monkeypatch, capsys, tmp_path):
    """run(arguments ...) -> (exit code, output); the working folder is a temporary folder"""
    monkeypatch.chdir(tmp_path)

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["ultrastar-pitch"] + [str(a) for a in args])
        try:
            ultrastar_pitch.main()
            code = 0
        except SystemExit as stop:
            code = stop.code
            if isinstance(code, str):                                      # sys.exit("message")
                print(code)
                code = 1
        out = capsys.readouterr()
        return code or 0, out.out + out.err
    return call


def test_check_only(run, data, tmp_path):
    shutil.copy(data("messy.txt"), tmp_path / "notes.txt")
    code, out = run("--check-only", "--lint")
    assert code == 0 and "note starts before the end of the previous note" in out and "style:" in out
    code, out = run("--check-only", "--fix", "all", ".")
    assert code == 0 and "1 note files checked" in out and "1 fixed copies written" in out
    assert read(tmp_path / "notes_fixed.txt") == read(data("messy_fixed.txt"))


@pytest.mark.parametrize("args, message", [
    (["--check-only", "missing.txt"], "no such file"),
    (["--fix", "colour"], "unknown fix"),
    (["--check-only", "--lyrics", "x.txt"], "can't be combined"),
    (["--separate"], "needs the vocal separation model"),
    (["missing.mp3", "--lyrics", "lyrics.txt", "--language", "en"], "no such audio file"),
    (["song.wav", "--lyrics", "missing.txt", "--language", "en"], "no such file"),
    (["song.wav", "--lyrics", "lyrics.txt"], "needs --language"),
    (["song.wav", "--lyrics", "lyrics.txt", "--language", "en"], "give --artist and --title"),
    (["lyrics.txt", "--lyrics", "lyrics.txt", "--language", "en"], "not a note file"),
])
def test_wrong_arguments(run, tmp_path, args, message):
    (tmp_path / "song.wav").write_bytes(b"")
    (tmp_path / "lyrics.txt").write_text("la la", encoding="utf-8")
    code, out = run(*args)
    assert code == 2 and message in out


@needs_ffmpeg
def test_pitches_of_a_song(run, tmp_path):
    notes = synth.sing(synth.ENGLISH[:2])
    write_wav(tmp_path / "song.wav", synth.tones(notes, notes[-1].end + 1))
    lines = [": {0} {1} 0 {2}".format(round(n.start * 32), round((n.end - n.start) * 32), n.text) for n in notes]
    head = "#TITLE:a\n#ARTIST:b\n#MP3:song.wav\n#BPM:480\n#GAP:0\n"
    write(tmp_path / "notes.txt", head + "\n".join(lines) + "\nE\n")
    code, out = run()
    assert code == 0 and "models: pitchnet+context, audio: mix" in out and "rmvpe.onnx not found" in out
    assert [int(x.split()[3]) % 12 for x in read(tmp_path / "notes_new.txt").splitlines() if x[0] == ":"] == [
        n.pitch % 12 for n in notes]


@pytest.fixture
def song(monkeypatch, tmp_path):
    """an audio file, lyrics, and an automatic timing that only records its arguments"""
    (tmp_path / "Test Artist - Test Song.mp3").write_bytes(b"")
    write(tmp_path / "lyrics.txt", "la la\n")
    calls = []

    def create(self, audio, text, language, artist, title, output, **options):
        calls.append(dict(audio=audio, text=text, language=language, artist=artist, title=title, output=output, **options))
        calls[-1].update(exact=self.exact_lyrics, wildcard=self.wildcard, cache=self.cache)
        with open(output, "w", encoding="utf-8") as file:
            file.write("new")
        note = dict(kind=":", beat=0, length=4, pitch=0, text="la", line=0)
        return TimingResult([], 25.0, 1000.0, [note, dict(note, kind="*", line=1)])
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "create", create)
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "missing_models", lambda self: [])
    return calls


ARGS = ["Test Artist - Test Song.mp3", "--lyrics", "lyrics.txt", "--language", "de"]


def test_lyrics(run, song, tmp_path):
    code, out = run(*ARGS)
    assert code == 0 and "2 lines, 2 notes (1 golden" in out
    assert (song[0]["artist"], song[0]["title"], song[0]["language"]) == ("Test Artist", "Test Song", "de")
    assert song[0]["output"] == "Test Artist - Test Song.txt" and song[0]["text"] == "la la\n"
    # an existing file is only replaced on request
    (tmp_path / "Test Artist - Test Song.txt").write_text("mine", encoding="utf-8")
    code, out = run(*ARGS)
    assert code == 1 and "--force" in out and read(tmp_path / "Test Artist - Test Song.txt") == "mine" and len(song) == 1
    code, out = run(*(ARGS + ["--force", "--artist", "Other"]))
    assert code == 0 and song[1]["artist"] == "Other" and read(tmp_path / "Test Artist - Test Song.txt") == "new"


@pytest.mark.parametrize("flags, exact, wildcard", [
    ([], False, True), (["--exact-lyrics"], True, True), (["--no-wildcard"], True, False)])
def test_how_the_lyrics_are_matched(run, song, flags, exact, wildcard):
    assert run(*(ARGS + flags))[0] == 0
    assert (song[0]["exact"], song[0]["wildcard"]) == (exact, wildcard)


def test_every_language_can_be_chosen(run, song):
    for language in LANGUAGE_NAMES:
        assert run(*(ARGS[:-1] + [language, "--force"]))[0] == 0 and song[-1]["language"] == language
    code, out = run(*(ARGS[:-1] + ["xx"]))
    assert code == 2 and "invalid choice" in out and len(song) == len(LANGUAGE_NAMES) >= 12


@pytest.fixture
def report(run, song, monkeypatch):
    """what is printed for a result with other lyrics or uncertain lines"""
    original = timing_pipeline.TimingPipeline.create

    def printed(**changes):
        monkeypatch.setattr(timing_pipeline.TimingPipeline, "create",
                            lambda self, *args, **options: original(self, *args, **options)._replace(**changes))
        code, out = run(*(ARGS + ["--force"]))
        assert code == 0
        return out
    return printed


def test_changed_lyrics_are_reported(report):
    out = report(left_out=[(83.0, "Never sung")], added=[(130.5, "Once more")], labels=2)
    assert "  after 1:23  Never sung" in out and "  at 2:10  Once more" in out
    assert "2 lines without singing" in out and "--exact-lyrics" in out and "@1:15" in out


def test_uncertain_lines_are_reported(report):
    out = report(uncertain=[(75.2, "Where is it", 0.4)])
    assert "uncertain, perhaps in the wrong place (1 of " in out and "  at 1:15  Where is it" in out
    assert "check these passages" in out and "@1:15" in out and "--exact-lyrics" not in out
    assert "check these passages" not in report()


@pytest.mark.parametrize("flags, cache", [([], True), (["--no-cache"], False)])
def test_the_analysis_is_kept(run, song, flags, cache):
    assert run(*(ARGS + flags))[0] == 0 and song[0]["cache"] == cache


@pytest.mark.parametrize("error", [LyricsError("the lyrics contain no words"), timing_pipeline.TimingModelError("no model")])
def test_errors_of_the_automatic_timing(run, song, monkeypatch, error):
    def create(self, *_args, **_options):
        raise error
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "create", create)
    code, out = run(*ARGS)
    assert code == 1 and "error: " + str(error) in out and "Traceback" not in out


def test_both_onnxruntime_packages_are_reported(run, song, monkeypatch, caplog):
    monkeypatch.setattr(ultrastar_pitch, "package_conflict", lambda: "remove both")
    assert run(*ARGS)[0] == 0 and [r.getMessage() for r in caplog.records].count("remove both") == 1


def test_lyrics_without_the_models(run, tmp_path):
    (tmp_path / "Test Artist - Test Song.mp3").write_bytes(b"")
    write(tmp_path / "lyrics.txt", "la la\n")
    code, out = run(*ARGS)
    assert code == 1 and "lyrics, vocals, rmvpe" in out and "--download-models" in out and "Traceback" not in out


def test_old_models_are_deleted_only_after_a_yes(run, isolated, monkeypatch):
    folder = isolated / "ultrastar_pitch"
    folder.mkdir()
    part = folder / "rmvpe.onnx.abc.part"
    part.write_bytes(b"x")
    os.utime(part, (0, 0))
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert "nothing deleted" in run("--remove-old-models")[1] and part.exists()
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert "deleted 1 file" in run("--remove-old-models")[1] and not part.exists()
    assert "no old model files" in run("--remove-old-models")[1]


PROBE = """
import builtins, os
original = builtins.__import__
def spy(name, *args, **kwargs):
    if name == "onnxruntime":                       # stop here: its telemetry must not start in a test
        print(os.environ.get("ORT_DISABLE_TELEMETRY"), flush=True)
        os._exit(0)
    return original(name, *args, **kwargs)
builtins.__import__ = spy
import ultrastar_pitch
"""


@pytest.mark.parametrize("value, expected", [(None, "1"), ("0", "0")])
def test_telemetry_is_off_before_onnxruntime_is_loaded(value, expected):
    """a value set by the user stays"""
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    if value is not None:
        env["ORT_DISABLE_TELEMETRY"] = value
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join([root] + [p for p in [env.get("PYTHONPATH")] if p])
    done = subprocess.run([sys.executable, "-c", PROBE], env=env, stdout=subprocess.PIPE, check=True)
    assert done.stdout.decode().strip() == expected
