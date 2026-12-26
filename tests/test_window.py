"""the windows (gui.py): fields, buttons, messages. They need a display (on a server: xvfb-run pytest), else skipped"""

import gc
import os
import threading
import time
import weakref

import pytest

tk = pytest.importorskip("tkinter")

from conftest import read, write  # noqa: E402

from ultrastar_pitch import gui, model_files, progress, timing_pipeline, webgpu, webgpu_check  # noqa: E402
from ultrastar_pitch.lyrics import LANGUAGE_NAMES  # noqa: E402
from ultrastar_pitch.model_download import ModelDownloadError  # noqa: E402
from ultrastar_pitch.timing_pipeline import TimingResult  # noqa: E402


class Pipeline:
    """the settings of the DetectionPipeline"""
    vocal_model = rmvpe_model = None
    correct_timing, fixes, style_check = True, (), False
    last_timing, last_hygiene, last_fixes, last_models, last_sources = None, [], {}, "pitchnet", "mix"

    def __init__(self):
        self.calls, self.go_on, self.released = [], threading.Event(), 0
        self.go_on.set()                            # cleared: the pitch detection does not end until it is cancelled

    def release_models(self):
        self.released += 1

    def transform(self, old, new, postproc, **options):
        self.calls.append((old, new, postproc, options))
        options["progress"].step(progress.PITCHES)
        while not self.go_on.is_set():
            time.sleep(0.005)
            options["progress"].part(1, 2)
        if "broken" in old:
            raise ValueError("no notes")
        write(new, "new")


@pytest.fixture
def window(monkeypatch):
    # the windows of the tests before: if the thread of a job collected them, each of their variables would hold it up
    # for a second, because the tests run without a mainloop
    gc.collect()
    for _ in range(3):
        try:
            root = tk.Tk()
            break
        except tk.TclError as err:                  # also on windows, now and then: Tcl 8.6 can't read its own files
            problem = err                           # while pytest captures the output; the next attempt works
    else:
        pytest.skip("no display: {0}".format(problem))
    root.mainloop = lambda: None
    shown, answers = [], {}
    for name in ("showinfo", "showwarning", "showerror", "askyesno", "askokcancel", "askyesnocancel"):
        monkeypatch.setattr(gui.messagebox, name,
                            lambda *a, _kind=name, **k: shown.append((_kind,) + a) or answers.get(_kind, True))
    app = gui.Gui(Pipeline(), root)
    app.shown, app.answers = shown, answers
    yield app
    app.detection_pipeline.go_on.set()
    if app.job:
        app.job._progress.cancel()
        app.job.wait(10)
    try:
        root.destroy()
    except tk.TclError:                             # closed by the test
        pass


def wait(app, label, start):
    """run the window until its status text begins with start"""
    end = time.time() + 10
    while not label.cget("text").startswith(start):
        app.root.update()
        assert time.time() < end, label.cget("text")
        time.sleep(0.01)


def windows(app, kind):
    return [w for w in app.root.winfo_children() if isinstance(w, kind)]


def dialog_of(app):
    app.open_lyrics_dialog()
    app.root.update()
    return windows(app, gui.LyricsDialog)[0]


def test_run_passes_the_settings_on(window, tmp_path):
    window.path_txt.delete(0, tk.END)
    window.path_txt.insert(0, str(tmp_path / "notes.txt"))
    window.separate_chk_state.set(True)
    window.fix_chk_states["structure"].set(True)
    window.predict_pitches()
    wait(window, window.done_lbl, "done")
    [(old, new, postproc, options)] = window.detection_pipeline.calls
    assert (old, new, postproc) == (str(tmp_path / "notes.txt"), str(tmp_path / "notes_new.txt"), True)
    assert options["separate_vocals"] and options["mark_title"] and window.detection_pipeline.fixes == ("structure",)


def set_path(window, path):
    window.path_txt.delete(0, tk.END)
    window.path_txt.insert(0, str(path))


def states(*buttons):
    return [str(button.cget("state")) for button in buttons]


def during(window, monkeypatch, question, action):
    """action happens while this message box is open. On windows, a box blocks only the window it belongs to, so the user
    can go on in the others; and a job can end at any time"""
    def ask(*args, **_options):
        window.shown.append((question,) + args)
        action()
        return True
    monkeypatch.setattr(gui.messagebox, question, ask)


def finish(window):
    """let the running job end"""
    window.detection_pipeline.go_on.set()
    end = time.time() + 10
    while window.job is not None:
        window.root.update()
        assert time.time() < end
        time.sleep(0.01)


def test_cancel(window, tmp_path):
    buttons = (window.run_btn, window.download_btn, window.cancel_btn)
    set_path(window, tmp_path / "notes.txt")
    assert states(*buttons) == ["normal", "normal", "disabled"]
    window.detection_pipeline.go_on.clear()
    window.predict_pitches()
    assert states(*buttons) == ["disabled", "disabled", "normal"]
    wait(window, window.done_lbl, "pitches")
    for other in (window.predict_pitches, window.check_notes, window.download, window.accept_new):
        other()                                     # one job at a time
        assert window.shown.pop()[:2] == ("showinfo", "busy") and not window.shown
    window.cancel_btn.invoke()
    window.job._events.put(("progress", "late news"))
    window.job._poll()
    assert window.done_lbl.cget("text") in ("stopping ...", "cancelled") and states(window.cancel_btn) == ["disabled"]
    wait(window, window.done_lbl, "cancelled")
    assert states(*buttons) == ["normal", "normal", "disabled"] and window.job is None and not window.shown
    assert len(window.detection_pipeline.calls) == 1 and not list(tmp_path.iterdir())
    window.detection_pipeline.go_on.set()           # the next run is not affected
    window.predict_pitches()
    wait(window, window.done_lbl, "done")
    assert read(tmp_path / "notes_new.txt") == "new" and states(*buttons) == ["normal", "normal", "disabled"]


def test_the_job_ends_while_busy_is_shown(window, monkeypatch, tmp_path):
    """what was refused does not start then"""
    set_path(window, tmp_path / "notes.txt")
    window.detection_pipeline.go_on.clear()
    window.predict_pitches()
    during(window, monkeypatch, "showinfo", lambda: finish(window))
    window.predict_pitches()
    assert window.job is None and len(window.detection_pipeline.calls) == 1 and window.shown[-1][1] == "busy"


def test_close_stops_the_job(window, tmp_path):
    """and waits until it has cleaned up"""
    original, cleaned = window.detection_pipeline.transform, []

    def transform(*args, **options):
        try:
            original(*args, **options)
        finally:
            time.sleep(0.3)
            cleaned.append(True)
    window.detection_pipeline.transform = transform
    set_path(window, tmp_path / "notes.txt")
    window.detection_pipeline.go_on.clear()
    window.predict_pitches()
    window.close()
    assert cleaned and not list(tmp_path.iterdir())
    with pytest.raises(tk.TclError):
        window.root.state()


def test_a_closed_dialog_leaves_no_tk_variable(window):
    """else the garbage collection may remove it in the thread of a job, which waits for the window then, while the
    window waits for the job (close)"""
    dialog = dialog_of(window)
    variables = [weakref.ref(value) for value in vars(dialog).values() if isinstance(value, tk.Variable)]
    dialog.close()
    assert variables and not any(variable() for variable in variables)


@pytest.fixture
def folder(window, monkeypatch, tmp_path):
    """three songs, one of them broken; chosen with the button"""
    for name in ("a", "broken", "c"):
        write(tmp_path / (name + ".txt"), "#TITLE:x\n")
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **_k: str(tmp_path))
    window.load_folder()
    assert window.path_txt.get() == str(tmp_path)
    return tmp_path


def names(window):
    return [os.path.basename(old) for old, *_ in window.detection_pipeline.calls]


def report(window):
    return [w.text.get("1.0", "end-1c") for w in windows(window, gui.FolderReport)]


def test_folder(window, folder):
    window.predict_pitches()
    wait(window, window.done_lbl, "done")
    assert names(window) == ["a.txt", "broken.txt", "c.txt"] and read(folder / "c_new.txt") == "new"
    assert "2 of 3 new note files written" in window.done_lbl.cget("text") and "1 failed" in window.done_lbl.cget("text")
    [(kind, _, message)] = window.shown
    assert kind == "askokcancel" and "Note files found: 3" in message and "\"(new)\" behind the title" in message
    assert all(options["mark_title"] for *_, options in window.detection_pipeline.calls)
    assert report(window) == ["Failed:\nbroken.txt\n  - no notes"]


@pytest.mark.parametrize("answer, songs", [
    (True, ["a.txt", "broken.txt", "c.txt"]), (False, ["broken.txt", "c.txt"]), (None, [])])
def test_songs_with_a_new_file(window, folder, answer, songs):
    write(folder / "a_new.txt", "older")
    window.answers["askyesnocancel"] = answer
    window.predict_pitches()
    wait(window, window.done_lbl, "done" if songs else "nothing to do")
    assert names(window) == songs and "have a new note file already, or one that was accepted: 1." in window.shown[0][2]
    assert read(folder / "a_new.txt") == ("new" if answer else "older")


def test_folder_is_not_started_without_consent(window, folder, monkeypatch, tmp_path_factory):
    window.answers["askokcancel"] = False
    window.predict_pitches()
    wait(window, window.done_lbl, "nothing to do")
    set_path(window, tmp_path_factory.mktemp("empty"))
    window.predict_pitches()
    wait(window, window.done_lbl, "looking")
    wait(window, window.done_lbl, "nothing to do")
    assert names(window) == [] and [x[0] for x in window.shown] == ["askokcancel", "showinfo"] and window.job is None


def test_cancel_of_a_folder_keeps_the_finished_songs(window, folder):
    original = window.detection_pipeline.transform

    def transform(old, *args, **options):
        if "c.txt" in old:
            window.detection_pipeline.go_on.clear()
        original(old, *args, **options)
    window.detection_pipeline.transform = transform
    window.predict_pitches()
    wait(window, window.done_lbl, "song 3 of 3: pitches")
    window.cancel_btn.invoke()
    wait(window, window.done_lbl, "cancelled, 1 of 3 new note files written")
    assert (folder / "a_new.txt").exists() and not (folder / "c_new.txt").exists() and len(report(window)) == 1


def test_folder_without_the_separation_model(window, folder):
    window.separate_chk_state.set(True)
    set_path(window, folder)
    window.predict_pitches()
    assert window.shown[-1][0] == "showerror" and "separation model" in window.shown[-1][2] and window.job is None


def test_check_of_a_folder(window, folder):
    window.check_notes()
    assert window.shown[-1][0] == "showinfo" and "--check-only" in window.shown[-1][2]


def song(name, mark="", pitch=0):
    return "#TITLE:{0}{1}\n#ARTIST:x\n#MP3:a.mp3\n#BPM:300\n: 0 4 {2} la\nE\n".format(name, mark, pitch)


@pytest.fixture
def new_files(window, tmp_path):
    """A and B: a new file; C: the old file was changed later; D: the new file is that of another song"""
    for name in "ABCD":
        write(tmp_path / (name + ".txt"), song(name))
        write(tmp_path / (name + "_new.txt"), song(name.replace("D", "E"), " (new)", 7))
        os.utime(tmp_path / (name + "_new.txt"), (1600000000 if name == "C" else 2000000000,) * 2)
    set_path(window, tmp_path)
    return tmp_path


def listed(window):
    """the dialog of the accept button, its list and what is selected in it"""
    window.accept_btn.invoke()
    wait(window, window.done_lbl, "new files found")
    [dialog] = windows(window, gui.AcceptDialog)
    return dialog, dialog.listbox.get(0, tk.END), dialog.listbox.curselection()


def test_accept_new_files(window, new_files):
    before = {path.name: read(path) for path in new_files.iterdir()}
    dialog, names, selected = listed(window)
    assert names == ("A_new.txt", "B_new.txt", "(old file changed later) C_new.txt") and selected == (0, 1)
    assert dialog.left_text.get("1.0", "end-1c") == "D_new.txt: its artist or title is not that of the old file"
    assert {path.name: read(path) for path in new_files.iterdir()} == before
    dialog.listbox.selection_clear(1)
    dialog.accept_btn.invoke()
    wait(window, window.done_lbl, "done! 1 of 1 new files accepted")
    after = dict(before, **{"A.txt": song("A", pitch=7), "A_old.txt.bak": song("A")})
    del after["A_new.txt"]
    assert {path.name: read(path) for path in new_files.iterdir()} == after
    assert not windows(window, gui.AcceptDialog) and not window.shown and not report(window)


def test_select_all_or_none(window, new_files):
    dialog, _, _ = listed(window)
    for selected in ((0, 1, 2), (), (0, 1, 2)):
        dialog.all_btn.invoke()
        assert dialog.listbox.curselection() == selected
        if not selected:
            dialog.accept_btn.invoke()
            assert "No file is selected" in window.shown.pop()[2] and dialog.winfo_exists() and window.job is None
    dialog.accept_btn.invoke()                      # also the one whose old file was changed later
    wait(window, window.done_lbl, "done! 3 of 3 new files accepted")
    assert read(new_files / "C.txt") == song("C", pitch=7) and read(new_files / "C_old.txt.bak") == song("C")


def test_accept_the_new_file_of_one_song(window, new_files):
    set_path(window, new_files / "B.txt")
    dialog, names, selected = listed(window)
    assert names == ("B_new.txt",) and selected == (0,) and not dialog.left_text.winfo_ismapped()
    dialog.accept_btn.invoke()
    wait(window, window.done_lbl, "done! 1 of 1 new files accepted")
    assert read(new_files / "B.txt") == song("B", pitch=7) and (new_files / "A_new.txt").exists()


def test_a_new_file_that_cannot_be_accepted(window, new_files):
    set_path(window, new_files / "D.txt")
    dialog, names, _ = listed(window)
    assert not names and states(dialog.accept_btn, dialog.all_btn) == ["disabled"] * 2
    dialog.close_btn.invoke()
    assert not windows(window, gui.AcceptDialog)


def test_no_new_files(window, folder):
    window.accept_btn.invoke()
    wait(window, window.done_lbl, "new files found: 0")
    set_path(window, folder / "gone.txt")
    window.accept_btn.invoke()
    assert [x[0] for x in window.shown] == ["showinfo", "showerror"] and not windows(window, gui.AcceptDialog)
    assert window.job is None


def test_the_search_for_new_files_can_be_cancelled(window, new_files, monkeypatch):
    original = gui.find_new_files

    def find(path, progress):
        while not progress.cancelled:
            time.sleep(0.005)
        return original(path, progress=progress)
    monkeypatch.setattr(gui, "find_new_files", find)
    window.accept_btn.invoke()
    assert window.done_lbl.cget("text").startswith("looking for new files")
    window.cancel_btn.invoke()
    wait(window, window.done_lbl, "cancelled")
    assert window.job is None and not windows(window, gui.AcceptDialog) and not window.shown


def test_only_one_new_file_for_a_song(window, new_files):
    write(new_files / "notes_new.txt", song("C", " (new)", 5))
    os.utime(new_files / "notes_new.txt", (1600000000,) * 2)
    dialog, names, _ = listed(window)
    assert len(names) == 4
    dialog.all_btn.invoke()
    dialog.accept_btn.invoke()
    assert "same song" in window.shown.pop()[2] and dialog.winfo_exists() and window.job is None
    assert read(new_files / "A.txt") == song("A")


def test_problems_and_cancel_while_accepting(window, new_files, monkeypatch):
    original, go_on = gui.accept, threading.Event()

    def accept(new):
        if "A_new" in new.path:
            raise gui.ProjectParserError("locked")
        go_on.wait(10)
        return original(new)
    monkeypatch.setattr(gui, "accept", accept)
    dialog, _, _ = listed(window)
    dialog.all_btn.invoke()
    window.predict_pitches()                        # another job: the dialog has to wait
    wait(window, window.done_lbl, "looking")
    dialog.accept_btn.invoke()
    assert window.shown.pop()[1] == "busy" and dialog.winfo_exists()
    window.answers["askyesnocancel"] = window.answers["askokcancel"] = None
    wait(window, window.done_lbl, "nothing to do")
    dialog.accept_btn.invoke()
    wait(window, window.done_lbl, "accepting the new files (33 %")
    window.cancel_btn.invoke()                      # B is finished, C is not begun
    go_on.set()
    wait(window, window.done_lbl, "cancelled, 1 of 3 new files accepted")
    assert report(window) == ["A_new.txt\n  - locked"] and read(new_files / "A.txt") == song("A")
    assert read(new_files / "B.txt") == song("B", pitch=7) and read(new_files / "C.txt") == song("C")


def test_download(window, monkeypatch):
    """a cancel ends the download; models that are there already do not count for the time left"""
    texts, stop = [], threading.Event()
    sizes = {f.file_name: f.size for name in sorted(gui.MODELS) for f in gui.MODELS[name]}
    there = gui.MODELS["rmvpe"][0].file_name                                    # e.g. from version 2.0.0
    others = [name for name in sizes if name != there]
    assert list(sizes).index(there) > 0

    def download(chosen, progress):
        assert chosen == sorted(gui.MODELS)
        for name in sizes:
            for part in (4,) if name == there else (1, 2, 4):
                progress(name, sizes[name] * part // 4, sizes[name])
                while stop.is_set():
                    time.sleep(0.005)
                    progress(name, sizes[name] // 4, sizes[name])
        return []
    monkeypatch.setattr(gui, "download_models", download)
    monkeypatch.setattr(gui, "is_installed", lambda name: name == "rmvpe")
    monkeypatch.setattr(gui, "obsolete_files", lambda: [])
    configure = window.done_lbl.configure
    monkeypatch.setattr(window.done_lbl, "configure", lambda **k: texts.append(k.get("text")) or configure(**k))
    window.download_btn.invoke()
    wait(window, window.done_lbl, "models downloaded")
    share = 100 * sizes[others[0]] / 4 / sum(sizes[n] for n in others)
    assert texts[1] == "{0} (0 %)".format(others[0]) and texts[2] == "{0} ({1:.0f} %)".format(others[0], share)
    assert texts[-2] == "{0} (100 %)".format(others[-1]) and not any(text.startswith(there + " ") for text in texts)
    assert states(window.download_btn, window.run_btn, window.cancel_btn) == ["normal", "normal", "disabled"]
    stop.set()
    window.download_btn.invoke()
    wait(window, window.done_lbl, others[0])
    window.cancel_btn.invoke()
    wait(window, window.done_lbl, "cancelled")
    assert not window.shown


@pytest.fixture
def separation_model(request, isolated):
    """the file of a separation model in the user data folder, before the window opens"""
    folder = isolated / "ultrastar_pitch"
    folder.mkdir()
    (folder / request.param).write_bytes(b"x")
    return request.param


@pytest.mark.parametrize("separation_model", model_files.VOCAL_MODEL_FILE_NAMES, indirect=True)
def test_a_hint_at_the_new_separation_model(separation_model, window):
    assert window.model_txt.get().endswith(separation_model)
    new = separation_model == model_files.VOCAL_MODEL_FILE_NAMES[0]
    assert window.done_lbl.cget("text") == ("" if new else "\"Download models\" loads a newer separation model (32 MB)")
    window.root.update()
    assert window.root.winfo_width() >= window.root.winfo_reqwidth()


def test_all_widgets_fit_into_the_window(window, new_files):
    for top in (window.root, dialog_of(window), listed(window)[0]):
        top.update()
        assert top.winfo_width() >= top.winfo_reqwidth() and top.winfo_height() >= top.winfo_reqheight()


def test_audio_file_fills_in_the_other_fields(window, monkeypatch, tmp_path):
    dialog = dialog_of(window)
    audio = str(tmp_path / "Test Artist - Test Song.mp3")
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_k: audio)
    dialog._set("title", "My title")
    dialog.browse("audio")
    assert {k: e.get() for k, e in dialog.entries.items()} == {
        "audio": audio, "lyrics": "", "artist": "Test Artist", "title": "My title", "output": audio[:-4] + ".txt"}


@pytest.fixture
def filled(window, monkeypatch, tmp_path):
    """the lyrics dialog with all fields filled in, and an automatic timing that records its arguments"""
    calls = []

    def create(self, audio, text, language, artist, title, output, **options):
        calls.append(dict(text=text, language=language, artist=artist, title=title, exact=self.exact_lyrics,
                          cache=self.cache, **options))
        options["progress"].step(progress.NOTES)
        with open(output, "w", encoding="utf-8") as file:
            file.write("new")
        sylls = [dict(line=k, text="la", word_start=True) for k in range(3)]
        return TimingResult(sylls, 25.0, 0.0, [dict(kind="*", beat=0, length=4, pitch=0, text="la", line=0)],
                            [(83.0, "Never sung")], [(130.5, "Once more")], [(75.2, "Where is it", 0.4)])
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "create", create)
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "missing_models", lambda self: [])
    (tmp_path / "song.mp3").write_bytes(b"")
    write(tmp_path / "lyrics.txt", "la la\n")
    dialog = dialog_of(window)
    for key, value in (("audio", tmp_path / "song.mp3"), ("lyrics", tmp_path / "lyrics.txt"), ("artist", "A"),
                       ("title", "B"), ("output", tmp_path / "out.txt")):
        dialog._set(key, str(value))
    dialog.calls = calls
    return dialog


def test_note_file_from_lyrics(window, filled, tmp_path):
    assert "Japanese (romanized)" in filled.language.cget("values") and filled.language.get() == "English"
    filled.language.set("German")
    filled.create()
    wait(window, filled.status_lbl, "done")
    assert (filled.calls[0]["text"], filled.calls[0]["language"], filled.calls[0]["exact"]) == ("la la\n", "de", False)
    assert read(tmp_path / "out.txt") == "new"
    kind, _, message = window.shown[-1]
    assert kind == "showinfo" and "1 lines, 1 notes (1 golden)" in message
    assert "after 1:23  Never sung" in message and "at 2:10  Once more" in message and "at 1:15  Where is it" in message
    assert "@1:15" in message and filled.calls[0]["cache"]


@pytest.fixture
def endless(filled, monkeypatch):
    """the dialog, its automatic timing does not end by itself"""
    separation = progress.SEPARATION

    def create(self, *_args, progress, **_options):
        filled.pipeline = weakref.ref(self)
        progress.plan([separation])
        progress.step(separation)
        while True:
            time.sleep(0.005)
            progress.part(1, 30)
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "create", create)
    return filled


@pytest.fixture
def waiting(endless):
    """the dialog with a running automatic timing"""
    endless.create()
    return endless


def test_the_dialog_starts_a_job_during_the_question_about_a_folder(window, folder, endless, monkeypatch):
    """two jobs would use the same models at the same time and mix up the pitches of their songs"""
    during(window, monkeypatch, "askokcancel", endless.create)
    window.predict_pitches()
    wait(window, window.done_lbl, "not started")
    assert window.job is endless._job is not None and not window.detection_pipeline.calls
    assert [x[1] for x in window.shown] == ["folder", "busy"]


@pytest.mark.parametrize("question", ["askyesno", "askyesnocancel"])
def test_the_main_window_starts_a_job_during_a_question_of_the_dialog(window, filled, monkeypatch, tmp_path, question):
    if question == "askyesno":                      # "overwrite?"
        write(tmp_path / "out.txt", "mine")
    else:                                           # "language?"
        write(tmp_path / "lyrics.txt", "Ich und du und der da\nwir sind hier und nicht mehr dort\nweil es so ist\n")
    set_path(window, tmp_path / "notes.txt")
    window.detection_pipeline.go_on.clear()
    during(window, monkeypatch, question, window.predict_pitches)
    filled.create()
    assert window.job is not None and filled._job is None and [x[0] for x in window.shown] == [question, "showinfo"]
    finish(window)
    assert not filled.calls and len(window.detection_pipeline.calls) == 1


def test_cancel_of_the_automatic_timing(window, waiting, tmp_path):
    wait(window, waiting.status_lbl, "separating the vocals (")
    assert states(waiting.create_btn, waiting.cancel_btn, window.cancel_btn) == ["disabled", "normal", "disabled"]
    window.predict_pitches()                        # the main window waits for the dialog, and a second dialog as well
    window.open_lyrics_dialog()
    [w for w in windows(window, gui.LyricsDialog) if w is not waiting][0].create()
    assert [window.shown.pop()[:2] for _ in range(2)] == [("showinfo", "busy")] * 2 and not window.shown
    assert not window.detection_pipeline.calls
    waiting.cancel_btn.invoke()
    wait(window, waiting.status_lbl, "cancelled")
    assert states(waiting.create_btn, waiting.cancel_btn) == ["normal", "disabled"] and window.job is None
    assert not (tmp_path / "out.txt").exists() and not window.shown
    assert waiting.pipeline() is None               # it holds a large model


def test_close_of_the_dialog_stops_its_job(window, waiting):
    window.answers["askyesno"] = False
    waiting.close()
    assert window.shown[-1][0] == "askyesno" and window.job is not None and waiting.winfo_exists()
    window.answers["askyesno"] = True
    waiting.close()
    end = time.time() + 10
    while waiting.winfo_exists():
        window.root.update()
        assert time.time() < end
        time.sleep(0.01)
    assert window.job is None


@pytest.mark.parametrize("answer, language", [(True, "de"), (False, "en"), (None, None)])
def test_lyrics_in_another_language(window, filled, tmp_path, answer, language):
    write(tmp_path / "lyrics.txt", "Ich und du und der da\nwir sind hier und nicht mehr dort\nweil es so ist\n")
    window.answers["askyesnocancel"] = answer

    def questions():
        window.shown.clear()
        filled.status_lbl.configure(text="")
        filled.create()
        if language:
            wait(window, filled.status_lbl, "done")
        assert window.job is None
        return [x[2] for x in window.shown if x[0] == "askyesnocancel"]
    [question] = questions()
    assert "look like German, but English is selected" in question
    assert len(questions()) == (answer is None)             # a clear answer holds for the next time as well
    assert [call["language"] for call in filled.calls] == ([language] * 2 if language else [])
    assert filled.language.get() == ("German" if answer else "English")
    filled.language.current(list(LANGUAGE_NAMES).index("fr"))
    [question] = questions()                                # but not for another choice
    assert "look like German, but French is selected" in question


def test_exact_lyrics(window, filled):
    filled.exact_chk_state.set(True)
    filled.create()
    wait(window, filled.status_lbl, "done")
    assert filled.calls[0]["exact"]


@pytest.mark.parametrize("key", ["lyrics", "audio"])
def test_the_output_replaces_the_lyrics_or_the_audio(window, filled, tmp_path, key):
    """the lyrics are often named like the song, and so is the note file"""
    path = filled.entries[key].get()
    filled._set("output", path)
    before = open(path, "rb").read()
    filled.create()
    [(kind, _, message)] = window.shown
    assert kind == "showerror" and "would replace the {0} file".format(key) in message
    assert not filled.calls and open(path, "rb").read() == before


def test_lyrics_that_cannot_be_opened(window, filled, monkeypatch):
    def fail(path, *_args):
        raise PermissionError(13, "Permission denied", path)
    monkeypatch.setattr("ultrastar_pitch.lyrics.open", fail, raising=False)
    filled.create()
    [(kind, _, message)] = window.shown
    assert kind == "showerror" and "can't read the lyrics" in message and not filled.calls


def test_missing_fields_are_reported(window, filled):
    filled._set("artist", "")
    filled.create()
    assert window.shown[-1][0] == "showerror" and "artist" in window.shown[-1][2] and not filled.calls


def test_an_error_is_shown(window, filled, monkeypatch):
    def fail(self, *_args, **_kwargs):
        raise ValueError("the lyrics contain no words")
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "create", fail)
    filled.create()
    wait(window, filled.status_lbl, "failed")
    assert window.shown[-1] == ("showerror", "error", "the lyrics contain no words")
    assert str(filled.create_btn.cget("state")) == "normal"


# --------------------------------------------------------------------------- #
# the graphics card
# --------------------------------------------------------------------------- #
@pytest.fixture
def card(window, tmp_path, monkeypatch):
    """a window with one large model; card.result is what the test finds, card.tested the models it was called with"""
    path = tmp_path / "vocals.onnx"
    path.write_bytes(b"model")
    window.model_txt.delete(0, tk.END)
    window.model_txt.insert(0, str(path))
    window.tested, window.failed = [], None
    window.result = webgpu_check.Result(webgpu_check.FASTER, "a card", "1002:731f", ["vocals"], 150.0, 25.0)

    def run_test(models, progress):
        window.tested.append(models)
        progress.step(webgpu_check.DOWNLOAD)
        while not window.detection_pipeline.go_on.is_set():
            time.sleep(0.005)
            progress.part(1, 2)
        if isinstance(window.result, Exception):
            raise window.result
        return window.result
    monkeypatch.setattr(webgpu_check, "run_test", run_test)
    monkeypatch.setattr(webgpu, "unsupported", lambda: None)
    monkeypatch.setattr(webgpu, "failure", lambda: window.failed)
    return window


def card_dialog(app):
    """the only dialog that is open: heading, text, the buttons that are shown"""
    app.root.update()
    [dialog] = windows(app, gui.CardDialog)
    return dialog, dialog.heading_lbl.cget("text"), dialog.text_lbl.cget("text"), [b.cget("text") for b in dialog.buttons]


def result_of_the_test(app):
    """press the button, start the test, wait for its result"""
    app.card_btn.invoke()
    card_dialog(app)[0].buttons[0].invoke()
    finish(app)
    return card_dialog(app)


def test_the_graphics_card_is_tested_and_used_only_after_both_questions(card):
    assert card.card_btn.cget("text") == "Test graphics card..."
    card.card_btn.invoke()
    dialog, heading, text, buttons = card_dialog(card)
    assert heading == "Test the graphics card of this computer?" and "only if you agree after the test" in text
    assert buttons == ["Start the test", "Not now"] and not card.tested and card.job is None
    dialog.buttons[-1].invoke()
    assert not windows(card, gui.CardDialog) and not card.tested
    dialog, heading, text, buttons = result_of_the_test(card)
    assert card.tested == [{"vocals": card.model_txt.get()}] and card.detection_pipeline.released
    assert heading == "The graphics card is about 6 times as fast as the CPU." and "What it means if you use it" in text
    assert buttons == ["Use the graphics card", "Not now"] and webgpu.status() == webgpu.OFF
    dialog.buttons[-1].invoke()
    assert webgpu.status() == webgpu.OFF and card.card_btn.cget("text") == "Test graphics card..."
    released = card.detection_pipeline.released
    result_of_the_test(card)[0].buttons[0].invoke()
    assert webgpu.status([card.model_txt.get()]) == webgpu.ON and webgpu.tested_card() == "a card"
    assert card.card_btn.cget("text") == "Switch graphics card off" and not windows(card, gui.CardDialog)
    assert card.detection_pipeline.released > released + 1 and not card.shown       # loaded again, now for the graphics card
    card.answers["askyesno"] = False
    card.card_btn.invoke()
    assert "a card" in card.shown[-1][2] and webgpu.status() == webgpu.ON
    card.answers["askyesno"] = True
    card.card_btn.invoke()
    assert webgpu.status() == webgpu.OFF and card.card_btn.cget("text") == "Test graphics card..."
    assert len(card.tested) == 2


@pytest.mark.parametrize("verdict", [webgpu_check.SLOWER, webgpu_check.WRONG, webgpu_check.NO_CARD, webgpu_check.FAILED,
                                     webgpu_check.CRASHED, webgpu_check.TOO_SLOW])
def test_results_that_leave_nothing_to_decide(card, verdict):
    """another test had switched it on: it is off now"""
    webgpu.switch_on("1002:731f", "a card", [])
    card.result = webgpu_check.Result(verdict, "a card", "1002:731f", ["vocals"], 100.0, 200.0, "a reason")
    dialog, heading, _, buttons = result_of_the_test(card)
    assert buttons == ["Close"] and heading == webgpu_check.describe(card.result).heading
    assert webgpu.status() == webgpu.OFF and card.card_btn.cget("text") == "Test graphics card..."
    dialog.event_generate("<Escape>")
    dialog.buttons[-1].invoke()
    assert not windows(card, gui.CardDialog)


@pytest.mark.parametrize("recommended", [True, False])
def test_every_button_of_the_result_is_on_the_screen(card, recommended):
    """also with the longest text; the button for the safe choice has the focus if the graphics card brings little"""
    card.result = card.result._replace(verdict=webgpu_check.FASTER if recommended else webgpu_check.SIMILAR,
                                       name="NVIDIA Quadro RTX 5000 with Max-Q Design", networks=list(webgpu_check.NETWORKS))
    dialog = result_of_the_test(card)[0]
    dialog.update()
    for button in dialog.buttons:
        assert button.winfo_viewable() and button.winfo_rootx() + button.winfo_width() <= dialog.winfo_screenwidth()
        assert button.winfo_rooty() + button.winfo_height() <= dialog.winfo_screenheight()
    assert dialog.focus_lastfor() == dialog.buttons[0 if recommended else -1]


def test_no_test_without_a_model_or_a_plugin(card, monkeypatch):
    card.model_txt.delete(0, tk.END)
    card.card_btn.invoke()
    assert card.shown.pop()[2] == webgpu_check.NO_MODELS and not windows(card, gui.CardDialog)
    monkeypatch.setattr(webgpu, "unsupported", lambda: "too old")
    card.card_btn.invoke()
    assert card.shown.pop()[2] == "too old" and not windows(card, gui.CardDialog)


def test_cancel_and_errors_of_the_test(card):
    card.detection_pipeline.go_on.clear()
    card.card_btn.invoke()
    waiting = card_dialog(card)[0]                      # a second click opens a second question
    card.card_btn.invoke()
    [second] = [w for w in windows(card, gui.CardDialog) if w is not waiting]
    waiting.buttons[0].invoke()
    assert states(card.run_btn, card.card_btn, card.cancel_btn) == ["disabled", "disabled", "normal"]
    second.buttons[0].invoke()                          # nothing starts beside the running test
    assert card.shown and second.winfo_exists() and len(windows(card, gui.CardDialog)) == 1
    second.buttons[-1].invoke()
    wait(card, card.done_lbl, "downloading the plugin")
    card.cancel_btn.invoke()
    wait(card, card.done_lbl, "cancelled")
    assert states(card.run_btn, card.card_btn, card.cancel_btn) == ["normal", "normal", "disabled"]
    assert len(card.tested) == 1 and not windows(card, gui.CardDialog) and webgpu.status() == webgpu.OFF
    card.detection_pipeline.go_on.set()
    card.result = ModelDownloadError("no connection")
    card.card_btn.invoke()
    card_dialog(card)[0].buttons[0].invoke()
    finish(card)
    assert "no connection" in str(card.shown[-1]) and not windows(card, gui.CardDialog)


def test_another_model_needs_another_test(card, tmp_path):
    result_of_the_test(card)[0].buttons[0].invoke()
    (tmp_path / "newer.onnx").write_bytes(b"newer model")
    card.model_txt.insert(0, str(tmp_path / "newer.onnx"))
    card.model_txt.delete(len(str(tmp_path / "newer.onnx")), tk.END)
    card.card_btn.invoke()                              # no question about switching off
    assert card.card_btn.cget("text") == "Test graphics card again..." and not card.shown
    dialog, heading, text, buttons = card_dialog(card)
    assert heading == "Test the graphics card of this computer?" and text.startswith("A model, ONNX Runtime or the plugin has")
    assert buttons == ["Start the test", "Switch graphics card off", "Not now"]
    dialog.buttons[1].invoke()
    assert webgpu.status() == webgpu.OFF and card.card_btn.cget("text") == "Test graphics card..."
    assert len(card.tested) == 1 and not windows(card, gui.CardDialog)


def test_a_failure_is_told_once(card, tmp_path):
    set_path(card, tmp_path / "notes.txt")
    result_of_the_test(card)[0].buttons[0].invoke()
    for failed, messages in ((None, 0), ("device lost", 1), ("device lost", 1), ("out of memory", 2)):
        card.failed = failed
        card.predict_pitches()
        finish(card)
        warnings = [shown for shown in card.shown if shown[0] == "showwarning" and "graphics card" in shown[1]]
        assert len(warnings) == messages and (not failed or failed in warnings[-1][2])


def test_after_a_failure_it_can_be_switched_off(card, monkeypatch):
    result_of_the_test(card)[0].buttons[0].invoke()
    monkeypatch.setattr(webgpu, "_failure", "device lost")
    card.failed = "device lost"
    card.card_btn.invoke()
    dialog, _, text, buttons = card_dialog(card)
    assert text.startswith("The graphics card has failed") and buttons[1] == "Switch graphics card off" and not card.shown
    dialog.buttons[1].invoke()
    assert webgpu.status() == webgpu.OFF and card.card_btn.cget("text") == "Test graphics card..."


def test_the_decision_cannot_be_written(card, monkeypatch):
    dialog = result_of_the_test(card)[0]

    def full(*_args):
        raise OSError("no space left")
    monkeypatch.setattr(webgpu, "switch_on", full)
    dialog.buttons[0].invoke()
    assert "no space left" in str(card.shown[-1]) and card.card_btn.cget("text") == "Test graphics card..."
