"""the command line: messages, exit codes, what is written (ultrastar_pitch.py)"""

import io
import os
import shutil
import subprocess
import sys

import pytest
import synth
from conftest import needs_ffmpeg, read, write, write_wav

from ultrastar_pitch import model_files, timing_pipeline, ultrastar_pitch, webgpu, webgpu_check
from ultrastar_pitch.lyrics import LANGUAGE_NAMES, LyricsError
from ultrastar_pitch.model_download import ModelDownloadError
from ultrastar_pitch.progress import PITCHES, Progress
from ultrastar_pitch.project_parser import AudioFileNotFoundError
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
    (["--accept-new", "--check-only"], "can't be combined"),
    (["--accept-new", "--lyrics", "x.txt"], "can't be combined"),
    (["--accept-new", "-o", "x.txt"], "can't be combined"),
    (["--accept-new", "missing.txt"], "no such file or folder"),
    (["--separate"], "needs the vocal separation model"),
    (["--separate", "--vocal-model", "missing.onnx"], "--vocal-model: no such file: missing.onnx"),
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
    new = read(tmp_path / "notes_new.txt")
    assert [int(x.split()[3]) % 12 for x in new.splitlines() if x[0] == ":"] == [n.pitch % 12 for n in notes]
    assert new.startswith("#TITLE:a (new)\n#ARTIST:b\n")
    code, out = run("notes.txt", "-o", "mine.txt")                          # the title stays with a name of one's own
    assert code == 0 and read(tmp_path / "mine.txt") == new.replace("#TITLE:a (new)\n", "#TITLE:a\n")
    os.remove(tmp_path / "mine.txt")
    old = read(tmp_path / "notes.txt")
    code, out = run("--accept-new")                                         # after a look at it
    assert code == 0 and "notes.txt is the new version now, the old one is notes_old.txt.bak" in out
    assert read(tmp_path / "notes.txt") == new.replace("#TITLE:a (new)\n", "#TITLE:a\n")
    assert read(tmp_path / "notes_old.txt.bak") == old and not (tmp_path / "notes_new.txt").exists()
    assert "or one that was accepted: 1, --force" in run(".")[1] and not (tmp_path / "notes_new.txt").exists()
    code, out = run("--accept-new")
    assert code == 1 and "there is no new file" in out and "next to notes.txt" in out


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


@pytest.mark.parametrize("args, name", [([], "Test Artist - Test Song.txt"), (["-o", "lyrics.txt"], "lyrics.txt"),
                                        (["-o", ARGS[0]], ARGS[0])])
def test_the_note_file_never_replaces_the_lyrics_or_the_audio(run, song, tmp_path, args, name):
    """also not with --force, which the program recommends for corrected lyrics"""
    lyrics = "lyrics.txt" if args else name                 # named like the song: the default name of the note file
    write(tmp_path / lyrics, "mine")
    before = (tmp_path / name).read_bytes()
    code, out = run(ARGS[0], "--lyrics", lyrics, "--language", "de", "--force", *args)
    assert code == 1 and "would replace the " + ("audio" if name == ARGS[0] else "lyrics") + " file" in out
    assert (tmp_path / name).read_bytes() == before and not song


def test_lyrics_that_cannot_be_opened(run, song, monkeypatch):
    def fail(path, *_args):
        raise PermissionError(13, "Permission denied", path)
    monkeypatch.setattr("ultrastar_pitch.lyrics.open", fail, raising=False)
    code, out = run(*ARGS)
    assert code == 1 and "error: can't read the lyrics" in out and "Traceback" not in out and not song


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


def test_a_hint_at_the_new_separation_model(run, song, isolated):
    new, old = model_files.VOCAL_MODEL_FILE_NAMES[:2]
    folder = isolated / "ultrastar_pitch"
    folder.mkdir()
    (folder / old).write_bytes(b"x")
    hint = ("note: the vocal separation still uses the model of an earlier version (download the new one, 32 MB, with: "
            "ultrastar-pitch --download-models vocals)")
    code, out = run(*ARGS)
    assert code == 0 and hint in out and len(song) == 1
    assert hint in run("missing.txt", "-s")[1] and hint not in run("missing.txt")[1]       # only with the separation
    assert hint not in run(*(ARGS + ["--force", "--vocal-model", str(folder / old)]))[1]    # chosen by the user
    (folder / new).write_bytes(b"x")
    assert hint not in run(*(ARGS + ["--force"]))[1] + run("missing.txt", "-s")[1] and len(song) == 3


def test_lyrics_in_another_language(run, song, tmp_path):
    """a warning, the chosen language is used"""
    write(tmp_path / "lyrics.txt", "Ich und du und der da\nwir sind hier und nicht mehr dort\n")
    code, out = run(*(ARGS[:-1] + ["en"]))
    assert code == 0 and "warning: the lyrics look like German (de), but --language is en." in out
    assert song[0]["language"] == "en" and "warning" not in run(*(ARGS + ["--force"]))[1]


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


@pytest.mark.parametrize("name", ["rmvpe.onnx", "webgpu-0.6.0.whl"])
def test_old_models_are_deleted_only_after_a_yes(run, isolated, monkeypatch, name):
    folder = isolated / "ultrastar_pitch"
    folder.mkdir()
    part = folder / (name + ".abc.part")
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


# ------------------------------------------------------------------------------------------------ folder, Ctrl+C, terminal
@pytest.fixture
def songs(monkeypatch, tmp_path):
    """three songs in folders, and a pitch detection that only records its calls; fail: name -> exception"""
    for name in ("A", "B", "C"):
        (tmp_path / "songs" / name).mkdir(parents=True)
        write(tmp_path / "songs" / name / (name + ".txt"), "#TITLE:a\n#ARTIST:b\n#MP3:x.mp3\n")
    write(tmp_path / "songs" / "readme.txt", "no note file")

    class Calls(list):
        fail = {}
    calls = Calls()

    def transform(self, old, new, postproc=True, separate_vocals=False, progress=None, **_options):
        name = os.path.splitext(os.path.basename(old))[0]
        calls.append((name, postproc, separate_vocals))
        progress.plan([PITCHES])
        progress.step(PITCHES)
        if name in calls.fail:
            raise calls.fail[name]
        self.last_fixes = {"line breaks moved": 2} if self.fixes else {}
        write(new, "new " + name)
        return [], []
    monkeypatch.setattr(ultrastar_pitch.DetectionPipeline, "transform", transform)
    calls.new = lambda: [n for n in "ABC" if (tmp_path / "songs" / n / (n + "_new.txt")).exists()]
    return calls


def test_folder(run, songs, tmp_path):
    code, out = run("songs", "--no-postproc", "--fix", "linebreaks")
    assert code == 0 and songs == [(n, False, False) for n in "ABC"] and songs.new() == ["A", "B", "C"]
    assert "3 note files in songs (1 other .txt files skipped)" in out and "[2/3] " + os.path.join("B", "B.txt") in out
    assert out.count("fixed: 2 line breaks moved") == 3 and "3 of 3 new note files written" in out and "failed" not in out
    assert read(tmp_path / "songs" / "A" / "A.txt") == "#TITLE:a\n#ARTIST:b\n#MP3:x.mp3\n"
    songs.clear()
    os.remove(tmp_path / "songs" / "B" / "B_new.txt")
    code, out = run("songs")                                                # only what is missing
    assert code == 0 and songs == [("B", True, False)] and "or one that was accepted: 2, --force" in out
    songs.clear()
    code, out = run("songs")
    assert code == 0 and songs == [] and "written" not in out
    code, out = run("songs", "--force")
    assert code == 0 and [c[0] for c in songs] == ["A", "B", "C"] and "already" not in out


def test_the_new_file_of_a_song_is_next_to_it(run, songs, tmp_path):
    """also if the command is started in another folder: --accept-new and the window look for it there"""
    folder = tmp_path / "songs" / "A"
    code, out = run(os.path.join("songs", "A", "A.txt"))
    assert code == 0 and songs == [("A", True, False)] and read(folder / "notes_new.txt") == "new A"
    code, out = run(os.path.join("songs", "A", "A.txt"), "-o", "mine.txt")
    assert code == 0 and read(tmp_path / "mine.txt") == "new A" and not (tmp_path / "notes_new.txt").exists()


@pytest.fixture
def new_files(monkeypatch, tmp_path):
    """three songs with new files, the old file of C was changed later; answers to the question of --accept-new"""
    answers = []
    monkeypatch.setattr("builtins.input", lambda prompt: print(prompt) or answers.pop())
    for name in "ABC":
        folder = tmp_path / "songs" / name
        folder.mkdir(parents=True)
        for file, title, time in ((name + ".txt", name, 2 if name == "C" else 0), (name + "_new.txt", name + " (new)", 1)):
            write(folder / file, "#TITLE:{0}\n#ARTIST:b\n#BPM:300\n: 0 4 {1} la\nE\n".format(title, time))
            os.utime(folder / file, (1600000000 + time, 1600000000 + time))
    return answers


def text_files(folder):
    return {str(path.relative_to(folder)).replace(os.sep, "/"): read(path) for path in folder.rglob("*.*")}


@pytest.mark.parametrize("answer", ["", "n", "yep", None])
def test_new_files_are_accepted_only_after_a_yes(run, new_files, tmp_path, monkeypatch, answer):
    new_files.append(answer)
    if answer is None:                                                      # no console
        monkeypatch.setattr("builtins.input", lambda prompt: (_ for _ in ()).throw(EOFError()))
    before = text_files(tmp_path)
    code, out = run("--accept-new", "songs")
    assert code == 0 and "nothing changed" in out and text_files(tmp_path) == before and len(before) == 6


def test_accept_new_files_of_a_folder(run, new_files, tmp_path):
    new_files.append("y")
    before = text_files(tmp_path / "songs")
    code, out = run("--accept-new", "songs")
    assert code == 1 and "new note files to accept in songs: 2\n  " + os.path.join("A", "A_new.txt") + "\n" in out
    assert "left alone:\n  " + os.path.join("C", "C_new.txt") + ": the old file was changed later (--force" in out
    assert "let the 2 new files take the place of the old ones" in out and "2 of 2 new note files accepted" in out
    assert text_files(tmp_path / "songs") == {
        "A/A.txt": before["A/A_new.txt"].replace(" (new)", ""), "A/A_old.txt.bak": before["A/A.txt"],
        "B/B.txt": before["B/B_new.txt"].replace(" (new)", ""), "B/B_old.txt.bak": before["B/B.txt"],
        "C/C.txt": before["C/C.txt"], "C/C_new.txt": before["C/C_new.txt"]}
    code, out = run("--accept-new", "songs")                                # no question
    assert code == 1 and "to accept in songs: 0" in out and "left alone" in out and "[y/N]" not in out
    code, out = run("--accept-new", os.path.join("songs", "C", "C.txt"))
    assert code == 1 and "error: C_new.txt is left alone: the old file was changed later (--force" in out
    code, out = run("--accept-new", "--force", os.path.join("songs", "C", "C_new.txt"))
    assert code == 0 and "C.txt is the new version now" in out
    code, out = run("--accept-new", "songs")
    assert code == 0 and "to accept in songs: 0" in out and "left alone" not in out


def test_force_does_not_choose_between_two_new_files(run, new_files, tmp_path):
    folder = tmp_path / "songs" / "C"
    write(folder / "notes_new.txt", read(folder / "C_new.txt"))
    os.utime(folder / "notes_new.txt", (1600000001, 1600000001))
    code, out = run("--accept-new", "songs/C")
    assert code == 1 and out.count("the old file was changed later (--force accepts it all the same)") == 2
    code, out = run("--accept-new", "--force", "songs/C")
    assert code == 1 and out.count("two new files") == 2 and "(--force" not in out


def test_a_new_file_that_cannot_be_accepted(run, new_files, tmp_path):
    """does not stop the others"""
    new_files.append("YES ")
    write(tmp_path / "songs" / "A" / "A_new.txt", "#TITLE:A (new)\n#ARTIST:b\n#BPM:300\n: 0 x 1 la\nE\n")
    code, out = run("--accept-new", "--force", "songs")
    assert code == 1 and "error: " + os.path.join("A", "A_new.txt") + ": line 4: invalid note" in out
    assert "2 of 3 new note files accepted" in out and (tmp_path / "songs" / "C" / "C_old.txt.bak").exists()
    assert not (tmp_path / "songs" / "A" / "A_old.txt.bak").exists()


def test_a_song_of_a_folder_fails(run, songs):
    songs.fail["B"] = AudioFileNotFoundError("audio file referenced by #MP3 not found: 'x.mp3'")
    code, out = run("songs")
    assert code == 1 and songs.new() == ["A", "C"] and "2 of 3 new note files written" in out and "1 failed" in out
    assert "failed: {0} (audio file referenced by #MP3 not found: 'x.mp3')".format(os.path.join("B", "B.txt")) in out


def test_ctrl_c(run, songs):
    songs.fail["B"] = KeyboardInterrupt()
    code, out = run("songs")
    assert code == 130 and songs.new() == ["A"]
    assert "1 of 3 new note files written" in out and "goes on with the missing" in out
    code, out = run("songs", "--force")
    assert code == 130 and "cancelled" in out and "goes on" not in out      # it would begin with the first song again
    code, out = run(os.path.join("songs", "B", "B.txt"))
    assert code == 130 and out.endswith("\ncancelled\n") and "Traceback" not in out


@pytest.mark.parametrize("option", [["-o", "x.txt"], ["--accuracy"]])
def test_options_of_a_single_file(run, songs, option):
    code, out = run("songs", *option)
    assert code == 2 and "needs a single note file" in out and songs == []


def test_song_names_that_the_output_cannot_show(run, songs, tmp_path, monkeypatch):
    """e.g. windows writes a log file in cp1252"""
    os.rename(tmp_path / "songs" / "B", tmp_path / "songs" / "\u6b4c")
    log = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", log)
    assert run("songs")[0] == 0 and len(songs) == 3
    log.flush()
    assert "[3/3] \\u6b4c" in log.buffer.getvalue().decode("cp1252")


def test_an_error_is_one_line(run):
    code, out = run("missing.txt")
    assert code == 1 and "error: can't read 'missing.txt'" in out and "Traceback" not in out


def test_program_without_a_console(monkeypatch):
    """the windows program has no standard output"""
    monkeypatch.setattr(ultrastar_pitch.sys, "stdout", None)
    ultrastar_pitch.Console().line("text")


def test_progress_on_a_terminal(run, songs, song, monkeypatch):
    """one line that changes and is gone when something else is printed; nothing of it in a log file"""
    assert "\r" not in run("songs")[1]
    monkeypatch.setattr(ultrastar_pitch.shutil, "get_terminal_size", lambda: os.terminal_size((61, 20)))
    monkeypatch.setattr(ultrastar_pitch.sys.stdout, "isatty", lambda: True)
    out = run("songs", "--force")[1]
    assert "song 2 of 3: pitches (33 %)".ljust(60) + "\r" in out
    changing = [part for line in out.split("\n") for part in line.split("\r")[:-1]]
    assert changing and all(len(part) == 60 for part in changing)
    assert all(line.split("\r")[-2].strip() == "" for line in out.split("\n") if "\r" in line)


def test_a_finished_step_leaves_an_empty_line(monkeypatch, capsys):
    """the next output may be a warning"""
    monkeypatch.setattr(ultrastar_pitch.sys.stdout, "isatty", lambda: True)
    progress = Progress(ultrastar_pitch.Console().show, gpu=False)
    progress.plan([PITCHES, PITCHES])
    progress.step(PITCHES)
    for part in (1, 2):
        progress.part(part, 2)
    assert [text.strip() for text in capsys.readouterr().out.split("\r")[:-1]] == ["pitches (0 %)", "pitches (25 %)", ""]


@pytest.fixture
def card(monkeypatch, tmp_path):
    """--graphics-card with one model; card["result"] is what the test finds, card["answer"] what the user types"""
    state = {"result": webgpu_check.Result(webgpu_check.FASTER, "a card", "1002:731f", ["vocals"], 150.0, 25.0),
             "answer": "y", "tested": [], "asked": 0}
    (tmp_path / "vocals.onnx").write_bytes(b"model")
    monkeypatch.setenv(model_files.VOCAL_MODEL_ENV_VAR, str(tmp_path / "vocals.onnx"))
    monkeypatch.setattr(webgpu, "unsupported", lambda: None)

    def run_test(models, progress):
        state["tested"].append(models)
        progress.step(webgpu_check.DOWNLOAD)
        if isinstance(state["result"], Exception):
            raise state["result"]
        return state["result"]

    def answer(question):
        state["asked"] += 1
        print(question, end="")
        return state["answer"]
    monkeypatch.setattr(webgpu_check, "run_test", run_test)
    monkeypatch.setattr("builtins.input", answer)
    return state


def test_graphics_card(run, card, tmp_path):
    code, out = run("--graphics-card")
    assert code == 0 and card["tested"] == [{"vocals": str(tmp_path / "vocals.onnx")}] and card["asked"] == 1
    order = ["The graphics card is used only if you agree", "downloading the plugin", "about 6 times as fast",
             "What it means if you use it", "ultrastar-pitch --graphics-card off", "Use the graphics card from now on?",
             "the graphics card is switched on"]
    assert [out.index(text) for text in order] == sorted(out.index(text) for text in order)
    assert webgpu.status([tmp_path / "vocals.onnx"]) == webgpu.ON
    code, out = run("--graphics-card", "off")
    assert code == 0 and "switched off" in out and webgpu.status() == webgpu.OFF and len(card["tested"]) == 1
    assert run("--graphics-card", "off")[0] == 0


@pytest.mark.parametrize("answer, verdict, asked", [("n", webgpu_check.FASTER, 1), ("", webgpu_check.SIMILAR, 1),
                                                    ("y", webgpu_check.SLOWER, 0), ("y", webgpu_check.WRONG, 0)])
def test_the_graphics_card_stays_off(run, card, answer, verdict, asked):
    """also if an earlier test had switched it on"""
    webgpu.switch_on("1002:731f", "a card", [])
    card.update(answer=answer, result=card["result"]._replace(verdict=verdict))
    code, out = run("--graphics-card", "test")
    assert code == 0 and card["asked"] == asked and webgpu.status() == webgpu.OFF
    assert "the CPU computes" in out and "switched on" not in out


def test_graphics_card_not_possible(run, card, monkeypatch):
    card["result"] = ModelDownloadError("no connection")
    code, out = run("--graphics-card")
    assert code == 1 and "error: no connection" in out and webgpu.status() == webgpu.OFF
    monkeypatch.delenv(model_files.VOCAL_MODEL_ENV_VAR)
    code, out = run("--graphics-card")
    assert code == 1 and "--download-models" in out and len(card["tested"]) == 1
    monkeypatch.setattr(webgpu, "unsupported", lambda: "too old")
    code, out = run("--graphics-card")
    assert code == 1 and "too old" in out and len(card["tested"]) == 1
    assert run("--graphics-card", "on")[0] == 2


def test_a_note_if_the_graphics_card_must_be_tested_again(run, card, tmp_path):
    note = "note: a model, ONNX Runtime or the plugin has changed since the last test of the graphics card."
    run("--graphics-card")
    assert note not in run("missing.txt")[1]
    (tmp_path / "vocals.onnx").write_bytes(b"another model")
    out = run("missing.txt")[1]
    assert note in out and "Repeat it with: ultrastar-pitch --graphics-card" in out
    run("--graphics-card", "off")
    assert note not in run("missing.txt")[1]


def test_the_process_of_the_graphics_card_test_is_the_program_itself(run, monkeypatch):
    seen = []

    def worker(arguments):
        seen.append(arguments)
        raise SystemExit(0)
    monkeypatch.setattr(webgpu_check, "worker", worker)
    code, out = run(webgpu_check.WORKER_OPTION, "report.txt", "vocals=a b.onnx")
    assert (code, out, seen) == (0, "", [["report.txt", "vocals=a b.onnx"]])
    assert webgpu_check.WORKER_OPTION not in run("--help")[1]
