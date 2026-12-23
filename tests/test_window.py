"""the windows (gui.py): fields, buttons, messages. They need a display (on a server: xvfb-run pytest), else skipped"""

import time

import pytest

tk = pytest.importorskip("tkinter")

from conftest import read, write  # noqa: E402

from ultrastar_pitch import gui, timing_pipeline  # noqa: E402
from ultrastar_pitch.timing_pipeline import TimingResult  # noqa: E402


class Pipeline:
    """the settings of the DetectionPipeline"""
    vocal_model = rmvpe_model = None
    correct_timing, fixes, style_check = True, (), False
    last_timing, last_hygiene, last_fixes, last_models, last_sources = None, [], {}, "pitchnet", "mix"

    def __init__(self):
        self.calls = []

    def transform(self, old, new, postproc, **options):
        self.calls.append((old, new, postproc, options))


@pytest.fixture
def window(monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as err:
        pytest.skip("no display: {0}".format(err))
    root.mainloop = lambda: None
    shown = []
    for name in ("showinfo", "showwarning", "showerror", "askyesno"):
        monkeypatch.setattr(gui.messagebox, name, lambda *a, _kind=name, **k: shown.append((_kind,) + a) or True)
    app = gui.Gui(Pipeline(), root)
    app.shown = shown
    yield app
    root.destroy()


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
    assert options["separate_vocals"] and window.detection_pipeline.fixes == ("structure",)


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
        options["status"]("notes")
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
