"""the windows (gui.py): fields, buttons, messages. They need a display (on a server: xvfb-run pytest), else skipped"""

import os
import threading
import time
import weakref

import pytest

tk = pytest.importorskip("tkinter")

from conftest import read, write  # noqa: E402

from ultrastar_pitch import gui, progress, timing_pipeline  # noqa: E402
from ultrastar_pitch.timing_pipeline import TimingResult  # noqa: E402


class Pipeline:
    """the settings of the DetectionPipeline"""
    vocal_model = rmvpe_model = None
    correct_timing, fixes, style_check = True, (), False
    last_timing, last_hygiene, last_fixes, last_models, last_sources = None, [], {}, "pitchnet", "mix"

    def __init__(self):
        self.calls, self.go_on = [], threading.Event()
        self.go_on.set()                            # cleared: the pitch detection does not end until it is cancelled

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
    try:
        root = tk.Tk()
    except tk.TclError as err:
        pytest.skip("no display: {0}".format(err))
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


def dialog_of(app):
    app.open_lyrics_dialog()
    app.root.update()
    return next(w for w in app.root.winfo_children() if isinstance(w, gui.LyricsDialog))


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


def test_cancel(window, tmp_path):
    buttons = (window.run_btn, window.download_btn, window.cancel_btn)
    set_path(window, tmp_path / "notes.txt")
    assert states(*buttons) == ["normal", "normal", "disabled"]
    window.detection_pipeline.go_on.clear()
    window.predict_pitches()
    assert states(*buttons) == ["disabled", "disabled", "normal"]
    wait(window, window.done_lbl, "pitches")
    for other in (window.predict_pitches, window.check_notes, window.download):     # one job at a time
        other()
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
    return [w.text.get("1.0", "end-1c") for w in window.root.winfo_children() if isinstance(w, gui.FolderReport)]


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


def test_all_widgets_fit_into_the_window(window):
    dialog = dialog_of(window)
    for top in (window.root, dialog):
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
def waiting(filled, monkeypatch):
    """the dialog with a running automatic timing that does not end by itself"""
    separation = progress.SEPARATION

    def create(self, *_args, progress, **_options):
        filled.pipeline = weakref.ref(self)
        progress.plan([separation])
        progress.step(separation)
        while True:
            time.sleep(0.005)
            progress.part(1, 30)
    monkeypatch.setattr(timing_pipeline.TimingPipeline, "create", create)
    filled.create()
    return filled


def test_cancel_of_the_automatic_timing(window, waiting, tmp_path):
    wait(window, waiting.status_lbl, "separating the vocals (")
    assert states(waiting.create_btn, waiting.cancel_btn, window.cancel_btn) == ["disabled", "normal", "disabled"]
    window.predict_pitches()                        # the main window waits for the dialog, and a second dialog as well
    window.open_lyrics_dialog()
    [w for w in window.root.winfo_children() if isinstance(w, gui.LyricsDialog) and w is not waiting][0].create()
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


def test_exact_lyrics(window, filled):
    filled.exact_chk_state.set(True)
    filled.create()
    wait(window, filled.status_lbl, "done")
    assert filled.calls[0]["exact"]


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
