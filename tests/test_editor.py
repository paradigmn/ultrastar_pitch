"""Qt Song Editor (ultrastar_pitch/editor/) tests and headless CLI isolation checks."""

from __future__ import annotations

import builtins
import os
import sys

import pytest

from ultrastar_pitch import editor, ultrastar_pitch
from ultrastar_pitch.version import __version__


@pytest.fixture(autouse=True)
def _isolate_editor_prefs(request, tmp_path, monkeypatch):
    """Keep editor_prefs.json (recent files, toolbar prefs) isolated from the user's real data dir."""
    if "qapp" not in request.fixturenames and "demo_window" not in request.fixturenames:
        return
    from ultrastar_pitch.editor import dialogs as dlg_mod

    monkeypatch.setattr(dlg_mod, "user_model_dir", lambda: str(tmp_path / "_editor_prefs"))


# --------------------------------------------------------------------------- #
# Headless / minimal CLI install checks (must pass even without [gui] extra)
# --------------------------------------------------------------------------- #

def test_importing_editor_package_is_lazy(monkeypatch):
    """Importing ultrastar_pitch.editor must not eagerly pull in PySide6."""
    sys.modules.pop("ultrastar_pitch.editor.window", None)
    real_import = builtins.__import__

    def block_pyside6(name, *args, **kwargs):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ModuleNotFoundError("No module named 'PySide6'", name="PySide6")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pyside6)
    with pytest.raises(editor.GuiDependencyError, match=r"ultrastar-pitch\[gui\]"):
        editor.launch_editor()

    # Non-ModuleNotFoundError ImportError (e.g. missing libEGL.so.1) preserves original OS error detail
    def fail_libegl(name, *args, **kwargs):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ImportError("libEGL.so.1: cannot open shared object file", name="PySide6.QtGui")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_libegl)
    with pytest.raises(editor.GuiDependencyError, match=r"libEGL\.so\.1"):
        editor.launch_editor()


def test_cli_gui_flag_without_extra_prints_clear_hint(monkeypatch, capsys, tmp_path):
    """`ultrastar-pitch --gui` without [gui] extra exits cleanly with an install hint."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ultrastar-pitch", "--gui"])

    def fail_launch(**_kwargs):
        raise editor.GuiDependencyError(editor.GUI_INSTALL_HINT)

    monkeypatch.setattr(editor, "launch_editor", fail_launch)
    with pytest.raises(SystemExit) as stop:
        ultrastar_pitch.main()
    assert isinstance(stop.value.code, str)
    assert "ultrastar-pitch[gui]" in stop.value.code


# --------------------------------------------------------------------------- #
# Qt Editor UI tests (skipped gracefully when [gui] extra is not installed)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtCore = pytest.importorskip("PySide6.QtCore")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    QtCore.QLocale.setDefault(
        QtCore.QLocale(QtCore.QLocale.Language.English, QtCore.QLocale.Country.UnitedStates)
    )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from ultrastar_pitch.editor.theme import apply_dark_theme

    apply_dark_theme(app)
    return app


@pytest.fixture
def demo_window(qapp):
    from ultrastar_pitch.editor.models import create_demo_song
    from ultrastar_pitch.editor.window import SongEditorWindow

    win = SongEditorWindow(create_demo_song())
    win.show()
    qapp.processEvents()
    yield win
    win._stop_playback()
    win.project.modified = False
    win.close()
    qapp.processEvents()


def test_editor_defaults_and_controls(demo_window, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    win = demo_window
    assert __version__ in win.windowTitle()
    assert not hasattr(win, "btn_hygiene")

    # Background and Top-3 Candidates default to OFF
    assert win.roll.background_mode == "none"
    assert not win.roll.show_waveform
    assert win._bg_actions["none"].isChecked()
    assert not any(b.isChecked() for b in win._bg_buttons.values())
    assert not win.roll.show_pitch_candidates
    assert not win._overlay_buttons["show_pitch_candidates"].isChecked()
    assert win.roll.show_rmvpe and win._overlay_buttons["show_rmvpe"].isChecked()

    # Right inspector has 5 clean tabs (Note | Lyrics | AI | DRC | Song) and AI & Timing jumps to AI tab
    drc_idx = win.inspector.indexOf(win.inspector._hygiene_tab)
    assert win.inspector.tabText(drc_idx).startswith("DRC (")
    ai_idx = win.inspector.indexOf(win.inspector._ai_tab)
    assert win.inspector.tabText(ai_idx) == "AI"
    win.btn_ai_tab.click()
    assert win.inspector.currentWidget() is win.inspector._ai_tab
    win.inspector.show_note_tab()

    # Audio XOR buttons: Mix / Vocals / Mute
    btns = win.transport._audio_buttons
    assert set(btns) == {"mix", "vocals", "mute"}
    assert btns["vocals"].isChecked() and sum(b.isChecked() for b in btns.values()) == 1
    btns["mix"].click()
    assert btns["mix"].isChecked() and win.roll.waveform_source == "mix"
    btns["mute"].click()
    assert btns["mute"].isChecked() and sum(b.isChecked() for b in btns.values()) == 1

    # MIDI and Metronome default OFF and toggle cleanly via shortcuts I / K
    assert not win._midi_enabled and not win.transport.btn_midi.isChecked()
    assert not win._metronome_enabled and not win.transport.btn_metronome.isChecked()
    assert win._handle_editor_key(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_I, Qt.KeyboardModifier.NoModifier))
    assert win._midi_enabled and win.transport.btn_midi.isChecked() and win.act_midi.isChecked()
    assert win._handle_editor_key(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier))
    assert win._metronome_enabled and win.transport.btn_metronome.isChecked() and win.act_metronome.isChecked()

    # Simulated playback highlights active MIDI key on piano gutter and clears on stop
    note = win.project.note_by_id(win.roll.selected_note_id)
    assert note is not None
    win._start_playback(win.project.beat_to_ms(note.start + 1))
    qapp.processEvents()
    assert win.roll._playing_midi_pitch == note.pitch
    win._stop_playback()
    assert win.roll._playing_midi_pitch is None


def test_first_space_press_toggles_play_not_open_dialog(demo_window, qapp, monkeypatch):
    """Regression: pressing Space right after startup or after clicking buttons must Play, never Open."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QFileDialog

    win = demo_window
    opened = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (opened.append(True), ("", ""))[1])

    # Send real Space key event -> plays ONLY the selected note ('time'), never opens file dialog
    sel_note = win.project.note_by_id(win.roll.selected_note_id)
    assert sel_note is not None
    target = QApplication.focusWidget() or win.roll
    ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, ev)
    assert win._playing is True
    assert not opened
    assert win.roll.playhead_ms == pytest.approx(win.project.beat_to_ms(sel_note.start))
    assert win._play_stop_ms == pytest.approx(win.project.beat_to_ms(sel_note.end))
    assert not win._playback_midi_active

    # Space again stops playback
    QApplication.sendEvent(target, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    assert win._playing is False

    # Shift + Space plays selection with temporary MIDI only (audio muted, persistent toggles untouched)
    assert not win._midi_enabled and win.transport._audio_source == "vocals"
    QApplication.sendEvent(target, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier))
    assert win._playing is True
    assert win._playback_midi_active is True
    assert win.audio.mixer._midi_enabled is True
    assert win.audio.mixer._audio_source == "mute"
    assert not win._midi_enabled  # persistent toggle remains OFF
    assert win.roll._playing_midi_pitch == sel_note.pitch

    # Ctrl + Space plays selection with Audio + MIDI together
    QApplication.sendEvent(target, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier))
    assert win._playing is True
    assert win.audio.mixer._midi_enabled is True
    assert win.audio.mixer._audio_source == "vocals"

    # Stopping restores persistent audio/MIDI mixer settings cleanly
    win._stop_playback()
    assert win.audio.mixer._midi_enabled is False
    assert win.audio.mixer._audio_source == "vocals"

    # Shift + P plays the entire active line with MIDI only
    b0, b1 = win.project.line_beat_range(win.roll.active_line_index)
    QApplication.sendEvent(target, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_P, Qt.KeyboardModifier.ShiftModifier))
    assert win._playing is True
    assert win.roll.playhead_ms == pytest.approx(win.project.beat_to_ms(b0))
    assert win._play_stop_ms == pytest.approx(win.project.beat_to_ms(b1))
    assert win.audio.mixer._midi_enabled is True and win.audio.mixer._audio_source == "mute"
    win._stop_playback()

    # Clicking toolbar/transport buttons must not steal focus for Space
    win.transport.btn_midi.click()
    win._bg_buttons["waveform"].click()
    target2 = QApplication.focusWidget() or win.roll
    QApplication.sendEvent(target2, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    assert win._playing is True
    assert not opened
    win._stop_playback()


def test_background_cycle_candidates_and_undo(demo_window):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    win = demo_window
    for expected in ("waveform", "spectrum_mix", "spectrum_vocals", "none"):
        win._cycle_background_mode()
        assert win.roll.background_mode == expected

    # Apply Top-3 candidate #1 via key '1' (C5, RMVPE target) and revert via undo
    note = win.project.note_by_id(win.roll.selected_note_id)
    assert note is not None and note.text.strip() == "time"
    orig_pitch = note.pitch
    cand1_pitch = note.pitch_candidates[0][0]
    assert cand1_pitch != orig_pitch
    assert win._handle_editor_key(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier))
    assert win.project.note_by_id(note.id).pitch == cand1_pitch
    win.undo_stack.undo()
    assert win.project.note_by_id(note.id).pitch == orig_pitch


def test_lyrics_panel_selection_sync(demo_window):
    win = demo_window
    lyrics_ed = win.inspector.lyrics_panel.editor
    multi_word = next(w for w in lyrics_ed._word_spans if len(w.note_ids) >= 2)
    win._on_lyrics_selection(list(multi_word.note_ids), "word", True)
    assert set(win.roll.selected_note_ids) == set(multi_word.note_ids)


def test_load_real_ultrastar_file_and_exact_drc_parity(qapp, data):
    from conftest import read
    from ultrastar_pitch.editor.models import load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    messy_path = str(data("messy.txt"))
    proj = load_ultrastar_file(messy_path)
    assert len(proj.notes) > 0
    assert not any(n.has_pitch_candidates for n in proj.notes)
    assert all(line.risk is None for line in proj.lines)

    raw_orig = read(data("messy.txt")).replace("\r\n", "\n")
    if not raw_orig.endswith("\n"):
        raw_orig += "\n"
    raw_fixed = read(data("messy_fixed.txt")).replace("\r\n", "\n")
    if not raw_fixed.endswith("\n"):
        raw_fixed += "\n"

    assert proj.export_ultrastar_text() == raw_orig

    win = SongEditorWindow(proj)
    win.show()
    qapp.processEvents()
    try:
        kinds = {i.kind for i in win._issues}
        assert {"overlap", "break_early", "double_break", "after_end", "trailing_space", "break_position"} <= kinds
        win._run_autofix()
        assert win.project.export_ultrastar_text() == raw_fixed
        assert not any(i.fixable for i in win._issues)
        # Undo must losslessly restore double breaks & lines after E
        win.undo_stack.undo()
        assert win.project.export_ultrastar_text() == raw_orig
        assert not win.project.modified
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()


def test_v2_format_custom_headers_and_atomic_save(qapp, tmp_path):
    from ultrastar_pitch.editor.models import load_ultrastar_file, save_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    song_file = tmp_path / "v2_song.txt"
    (tmp_path / "track.ogg").write_bytes(b"")
    text = (
        "#VERSION:2.0.0\n"
        "#TITLE:Version Two\n"
        "#ARTIST:Tester\n"
        "#LANGUAGE:English\n"
        "#GENRE:Pop\n"
        "#YEAR:2026\n"
        "#CREATOR:CustomAuthor\n"
        "#AUDIO:track.ogg\n"
        "#BPM:120\n"
        "#GAP:1000\n"
        ": 0 4 0 Hel\n"
        ": 4 4 2 lo\n"
        "- 10 12\n"
        "* 14 4 4 world\n"
        "E\n"
    )
    song_file.write_text(text, encoding="utf-8")

    proj = load_ultrastar_file(str(song_file))
    assert proj.version == (2, 0, 0)
    assert proj.version_major == 2
    assert proj.ms_per_beat == pytest.approx(500.0)  # v2: 60000 / 120
    assert proj.analysis.audio_mix_path == str(tmp_path / "track.ogg")
    assert proj.lines[1].break_beat == 10 and proj.lines[1].break_beat2 == 12

    win = SongEditorWindow(proj)
    win.show()
    qapp.processEvents()
    try:
        assert win.inspector._audio_header_key == "#AUDIO"
        assert win.inspector._ed_audio.text() == "track.ogg"
        assert not win.inspector.chk_fix_all.isChecked()
        out_path = tmp_path / "v2_saved.txt"
        save_ultrastar_file(win.project, str(out_path), apply_drc_fixes=False)
        assert out_path.read_text(encoding="utf-8") == text
        assert not win.project.modified
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()


def test_duet_loading_voice_focus_and_roundtrip(qapp, tmp_path):
    from ultrastar_pitch.editor.models import load_ultrastar_file, save_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    duet_file = tmp_path / "duet.txt"
    text = (
        "#VERSION:1.1.0\n"
        "#TITLE:Duet Song\n"
        "#ARTIST:Two Singers\n"
        "#LANGUAGE:English\n"
        "#GENRE:Pop\n"
        "#YEAR:2026\n"
        "#P1:Alice\n"
        "#P2:Bob\n"
        "#MP3:duet.mp3\n"
        "#BPM:200\n"
        "#GAP:500\n"
        "P1\n"
        ": 0 4 4 First\n"
        "- 6\n"
        ": 8 4 7 line\n"
        "P2\n"
        ": 12 4 0 Sec\n"
        ": 16 4 2 ond\n"
        "E\n"
    )
    duet_file.write_text(text, encoding="utf-8")

    proj = load_ultrastar_file(str(duet_file))
    assert proj.is_duet and proj.voices == [1, 2]
    assert [ln.voice for ln in proj.lines] == [1, 1, 2]

    win = SongEditorWindow(proj)
    win.show()
    qapp.processEvents()
    try:
        assert win._voice_host.isVisible()
        assert win.line_panel.list_widget.count() == 3
        win._set_active_voice(2)
        assert win.project.active_voice == 2
        assert win.line_panel.list_widget.count() == 1
        assert win.project.note_by_id(win.roll.selected_note_id).voice == 2

        saved = tmp_path / "duet_out.txt"
        save_ultrastar_file(win.project, str(saved))
        assert saved.read_text(encoding="utf-8") == text
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()


def test_cp1252_legacy_encoding_detected_and_upgraded_to_utf8(tmp_path):
    from ultrastar_pitch.editor.models import check_hygiene, load_ultrastar_file, save_ultrastar_file

    legacy_file = tmp_path / "legacy.txt"
    raw = (
        "#ENCODING:CP1252\n"
        "#TITLE:Schön\n"
        "#ARTIST:Sänger\n"
        "#MP3:song.mp3\n"
        "#BPM:200\n"
        "#GAP:0\n"
        ": 0 4 0 Schön\n"
        "E\n"
    ).encode("cp1252")
    legacy_file.write_bytes(raw)

    proj = load_ultrastar_file(str(legacy_file))
    assert proj.encoding == "cp1252"
    assert proj.notes[0].text == "Schön"
    assert any(i.kind == "encoding" for i in check_hygiene(proj))

    save_ultrastar_file(proj, str(legacy_file))
    saved_text = legacy_file.read_text(encoding="utf-8")
    assert "#ENCODING:UTF-8\n" in saved_text and "Schön" in saved_text
    assert not any(i.kind == "encoding" for i in check_hygiene(proj))


def test_unsaved_changes_guard_cancel_save_and_discard(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox
    from ultrastar_pitch.editor.models import load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    path = tmp_path / "guard.txt"
    path.write_text("#TITLE:Guard\n#ARTIST:Test\n#MP3:a.mp3\n#BPM:200\n#GAP:0\n: 0 4 0 Hi\nE\n", encoding="utf-8")
    win = SongEditorWindow(load_ultrastar_file(str(path)))
    win.show()
    qapp.processEvents()

    # Mutate note -> modified=True
    n = win.project.notes[0]
    win._commit_note_edit(n.id, (n.start, n.duration, n.pitch, n.kind, n.text), (0, 4, 5, ":", "Hi"), "Pitch")
    assert win.project.modified

    # 1. Cancel blocks close
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Cancel)
    ev = QCloseEvent()
    win.closeEvent(ev)
    assert not ev.isAccepted() and win.project.modified

    # 2. Save writes atomically & accepts close
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Save)
    ev2 = QCloseEvent()
    win.closeEvent(ev2)
    assert ev2.isAccepted() and not win.project.modified
    assert ": 0 4 5 Hi\n" in path.read_text(encoding="utf-8")

    # 3. Discard accepts close without writing new edit
    win._commit_note_edit(n.id, (0, 4, 5, ":", "Hi"), (0, 4, 9, ":", "Hi"), "Pitch 2")
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Discard)
    ev3 = QCloseEvent()
    win.closeEvent(ev3)
    assert ev3.isAccepted()
    assert ": 0 4 5 Hi\n" in path.read_text(encoding="utf-8")
    win.close()
    qapp.processEvents()


# --------------------------------------------------------------------------- #
# Real-time AudioEngine / AudioMixer DSP & integration tests (Milestone 2)
# --------------------------------------------------------------------------- #

def _dominant_freq_hz(samples_mono, sr: int) -> float:
    import numpy as np

    win = np.hanning(len(samples_mono))
    spec = np.abs(np.fft.rfft(samples_mono * win))
    freqs = np.fft.rfftfreq(len(samples_mono), 1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


def test_audio_mixer_xor_mix_vocals_mute():
    pytest.importorskip("PySide6")
    import numpy as np
    from ultrastar_pitch.editor.audio_engine import PLAYBACK_SR, AudioMixer

    sr = PLAYBACK_SR
    t = np.arange(sr, dtype=np.float32) / sr
    mix = np.stack([0.5 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=1)
    voc = np.stack([0.5 * np.sin(2 * np.pi * 880.0 * t)] * 2, axis=1)

    mixer = AudioMixer(sr)
    mixer.set_tracks(mix=mix, vocals=voc)
    mixer.set_audio_source("vocals")
    mixer.start(0.0, 900.0)

    # Vocals -> 880 Hz
    b_voc = mixer.render_block(4096)
    assert abs(_dominant_freq_hz(b_voc[:, 0], sr) - 880.0) < 12.0

    # Switch to Mix -> settle crossfade then verify 440 Hz
    mixer.set_audio_source("mix")
    _ = mixer.render_block(512)
    b_mix = mixer.render_block(4096)
    assert abs(_dominant_freq_hz(b_mix[:, 0], sr) - 440.0) < 12.0

    # Switch to Mute -> settle crossfade then verify silence
    mixer.set_audio_source("mute")
    _ = mixer.render_block(512)
    b_mute = mixer.render_block(2048)
    assert float(np.max(np.abs(b_mute))) < 1e-5


def test_audio_mixer_midi_synth_and_piano_preview():
    pytest.importorskip("PySide6")
    import numpy as np
    from ultrastar_pitch.editor.audio_engine import PLAYBACK_SR, AudioMixer
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject

    sr = PLAYBACK_SR
    proj = SongProject(
        bpm=120.0,
        gap_ms=0.0,
        version=(2, 0, 0),  # 500 ms/beat
        lines=[SongLine(index=0)],
        notes=[Note(id=1, kind=":", start=0, duration=2, pitch=9, text="La", line_index=0)],  # A4 = 440 Hz
    )
    mixer = AudioMixer(sr)
    mixer.sync_project(proj)
    mixer.set_audio_source("mute")
    mixer.set_midi_enabled(True)
    mixer.start(50.0, 800.0)

    blk = mixer.render_block(8192)
    assert float(np.max(np.abs(blk))) > 0.05
    assert abs(_dominant_freq_hz(blk[:, 0], sr) - 440.0) < 8.0

    # Stop playback and test one-shot piano-key audition at C5 (pitch=12 -> 523.25 Hz)
    mixer.stop()
    mixer.preview_pitch(12, duration_ms=220.0)
    prev_blk = mixer.render_block(8192)
    assert float(np.max(np.abs(prev_blk))) > 0.05
    assert abs(_dominant_freq_hz(prev_blk[:, 0], sr) - 523.25) < 10.0


def test_audio_mixer_metronome_beats_and_downbeat_accent():
    pytest.importorskip("PySide6")
    import numpy as np
    from ultrastar_pitch.editor.audio_engine import PLAYBACK_SR, AudioMixer, musical_beat_step
    from ultrastar_pitch.editor.models import SongLine, SongProject

    # Musical beat step prevents buzzing on high-BPM v1 files (e.g. BPM 375 -> 40 ms/beat)
    assert musical_beat_step(15000.0 / 124.0, version_major=1) == 4
    assert musical_beat_step(15000.0 / 375.0, version_major=1) == 8
    assert musical_beat_step(60000.0 / 120.0, version_major=2) == 1

    sr = PLAYBACK_SR
    proj = SongProject(bpm=120.0, gap_ms=0.0, version=(2, 0, 0), lines=[SongLine(index=0)], notes=[])
    mixer = AudioMixer(sr)
    mixer.sync_project(proj)
    mixer.set_audio_source("mute")
    mixer.set_metronome_enabled(True)
    mixer.start(0.0, 1200.0)

    chunks = [mixer.render_block(1024) for _ in range(int(sr * 1.1 / 1024))]
    full = np.concatenate(chunks, axis=0)[:, 0]

    # Downbeat at t=0.0s should be louder than beat 2 at t=0.5s, with silence in between (t=0.25s)
    p0 = float(np.max(np.abs(full[: int(0.04 * sr)])))
    p_mid = float(np.max(np.abs(full[int(0.20 * sr) : int(0.30 * sr)])))
    p1 = float(np.max(np.abs(full[int(0.49 * sr) : int(0.55 * sr)])))
    assert p0 > p1 > 0.10
    assert p_mid < 1e-4


def test_audio_mixer_wsola_preserves_pitch_at_half_speed():
    pytest.importorskip("PySide6")
    import numpy as np
    from ultrastar_pitch.editor.audio_engine import PLAYBACK_SR, AudioMixer

    sr = PLAYBACK_SR
    t = np.arange(sr * 2, dtype=np.float32) / sr
    mix = np.stack([0.5 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=1)

    mixer = AudioMixer(sr)
    mixer.set_tracks(mix=mix)
    mixer.set_audio_source("mix")
    mixer.set_speed(0.5)
    mixer.start(0.0, 1800.0)

    # Pull 0.5 s of output -> song position should advance ~250 ms while pitch stays 440 Hz
    blocks = [mixer.render_block(2048) for _ in range(11)]
    out = np.concatenate(blocks, axis=0)[:, 0]
    assert 220.0 <= mixer.position_ms <= 280.0
    # Skip initial WSOLA ramp-in and check pitch preservation
    assert abs(_dominant_freq_hz(out[4096:], sr) - 440.0) < 15.0


def test_audio_decode_and_window_auto_selects_available_track(qapp, tmp_path):
    import time
    import numpy as np
    from conftest import write_wav
    from ultrastar_pitch.editor.audio_engine import decode_audio_stereo_44k, stereo_44k_to_mono_16k
    from ultrastar_pitch.editor.models import load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    t = np.arange(16_000, dtype=np.float32) / 16_000.0
    wav_path = tmp_path / "song.wav"
    write_wav(wav_path, (0.4 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32), rate=16_000)

    stereo = decode_audio_stereo_44k(str(wav_path))
    assert stereo is not None and stereo.ndim == 2 and stereo.shape[1] == 2
    mono16 = stereo_44k_to_mono_16k(stereo)
    assert 15_500 <= len(mono16) <= 16_500

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(
        "#TITLE:Wave Test\n#ARTIST:Synth\n#MP3:song.wav\n#BPM:200\n#GAP:0\n: 0 4 0 La\nE\n",
        encoding="utf-8",
    )
    win = SongEditorWindow(load_ultrastar_file(str(txt_path)))
    win.show()
    try:
        # Wait up to 5s for background audio decode signal to hydrate the UI
        deadline = time.monotonic() + 5.0
        while not win.audio.mixer.has_track("mix") and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        qapp.processEvents()
        assert win.audio.mixer.has_track("mix")
        assert not win.audio.mixer.has_track("vocals")
        # Auto-switched from Vocals -> Mix since only Mix exists; Vocal Spectrum & Vocals button disabled
        assert win.transport._audio_source == "mix"
        assert win.roll._spectrum_cache.is_real_audio("mix")
        assert win._bg_buttons["spectrum_mix"].isEnabled()
        assert not win._bg_buttons["spectrum_vocals"].isEnabled()
        assert not win._bg_actions["spectrum_vocals"].isEnabled()
        assert not win.transport._audio_buttons["vocals"].isEnabled()
        # Cycling background via W skips unavailable Vocal Spectrum cleanly
        for expected in ("waveform", "spectrum_mix", "none"):
            win._cycle_background_mode()
            assert win.roll.background_mode == expected
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()


# --------------------------------------------------------------------------- #
# Real AI Pipelines, QThread Workers, Top-3 Candidates & Cache (Milestone 3)
# --------------------------------------------------------------------------- #

def _make_synth_song(tmp_path, lines_spec=None, *, wrong_pitches: bool = True, kind: str = ":"):
    import numpy as np
    import synth
    from conftest import write_wav
    from ultrastar_pitch.note_timing import render_note_file

    beat_ms = 31.25
    notes = synth.sing(lines_spec or synth.ENGLISH[:2])
    duration = notes[-1].end + 0.8
    audio_f32 = synth.tones(notes, duration)
    wav_path = tmp_path / "song.wav"
    write_wav(wav_path, audio_f32, rate=16_000)
    events = [
        dict(
            kind=kind,
            beat=round(n.start * 1000.0 / beat_ms),
            length=max(1, round((n.end - n.start) * 1000.0 / beat_ms)),
            pitch=0 if wrong_pitches else n.pitch,
            text=n.text,
            line=n.line,
        )
        for n in notes
    ]
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(
        render_note_file(["#TITLE:Synth Song", "#ARTIST:Tester", "#LANGUAGE:English", "#MP3:song.wav"], beat_ms, 0.0, events),
        encoding="utf-8",
    )
    mix_i16 = np.clip(np.rint(audio_f32 * 32768.0), -32768, 32767).astype(np.int16)
    return notes, txt_path, wav_path, mix_i16


def test_detection_pipeline_exposes_probs_rmvpe_and_in_memory_mode(tmp_path):
    import numpy as np
    from ultrastar_pitch import rmvpe
    from ultrastar_pitch.audio_preprocessor import AudioPreprocessor
    from ultrastar_pitch.detection_pipeline import DetectionPipeline
    from ultrastar_pitch.pitch_classifier import PitchClassifier
    from ultrastar_pitch.project_parser import ProjectParser
    from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor

    notes, txt_path, _wav_path, mix_i16 = _make_synth_song(tmp_path)
    seconds = len(mix_i16) / 16_000.0
    midi = np.zeros(int(seconds * 100) + 1, dtype=np.float32)
    for n in notes:
        midi[int(round(n.start * 100)) : int(round(n.end * 100))] = 60.0 + n.pitch
    sal = np.where(
        (midi > 0)[:, None],
        0.8 * np.exp(-0.5 * ((rmvpe.BIN_MIDI[None] - midi[:, None]) / 0.2) ** 2),
        0.0,
    ).astype(np.float32)

    pipe = DetectionPipeline(
        ProjectParser(),
        AudioPreprocessor(stride=128),
        PitchClassifier(),
        StochasticPostprocessor(),
        use_rmvpe=True,
    )
    before, after = pipe.transform(
        str(txt_path),
        None,  # in-memory mode: no file written
        postproc=True,
        audio=(mix_i16, None),
        saliences=(sal, None),
    )
    truth = [n.pitch % 12 for n in notes]
    assert before.tolist() == [0] * len(notes)
    assert after.tolist() == truth
    assert pipe.last_note_probs is not None
    assert pipe.last_note_probs.shape == (len(notes), 12)
    assert np.allclose(pipe.last_note_probs.sum(axis=1), 1.0, atol=1e-4)
    assert pipe.last_note_probs.argmax(axis=1).tolist() == truth
    assert pipe.last_rmvpe_midi is not None
    assert len(pipe.last_rmvpe_midi) == len(sal)
    # Check voiced median matches first note MIDI pitch
    n0 = notes[0]
    seg = pipe.last_rmvpe_midi[int(round(n0.start * 100)) : int(round(n0.end * 100))]
    assert float(np.median(seg[seg > 0])) == pytest.approx(60.0 + n0.pitch, abs=0.25)

    # Also verify unpitched (Rap) notes populate last_free_probs cleanly
    rap_dir = tmp_path / "rap"
    rap_dir.mkdir()
    rap_notes, rap_txt, _rap_wav, rap_i16 = _make_synth_song(rap_dir, kind="R")
    pipe_rap = DetectionPipeline(
        ProjectParser(), AudioPreprocessor(stride=128), PitchClassifier(), StochasticPostprocessor(), use_rmvpe=False
    )
    pipe_rap.transform(str(rap_txt), None, postproc=True, audio=(rap_i16, None))
    assert pipe_rap.last_free_probs is not None
    assert pipe_rap.last_free_probs.shape == (len(rap_notes), 12)
    assert np.allclose(pipe_rap.last_free_probs.sum(axis=1), 1.0, atol=1e-4)


def test_worker_helpers_candidates_onsets_and_anchored_lyrics():
    pytest.importorskip("PySide6")
    import numpy as np
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject, format_prob_pct
    from ultrastar_pitch.editor.workers import (
        extract_cuenet_onsets,
        format_anchor_timestamp,
        language_code_from_header,
        probs_to_top3_candidates,
        project_to_anchored_lyrics,
    )
    from ultrastar_pitch.lyrics import LyricsError

    # Top-3 candidates preserve nearest octave to reference pitch and drop <1% ('0%') noise
    probs = np.full(12, 0.001, dtype=np.float32)
    probs[2] = 0.60  # D
    probs[0] = 0.25  # C
    probs[11] = 0.06  # B
    cands = probs_to_top3_candidates(probs, ref_pitch=14)  # D5
    assert [p for p, _ in cands] == [14, 12, 11]  # D5, C5, B4
    assert cands[0][1] > cands[1][1] > cands[2][1]

    # Confident note with negligible (<1%) runner-ups keeps only meaningful candidates (no 0% entries)
    sharp = np.full(12, 1e-5, dtype=np.float32)
    sharp[4] = 0.999
    sharp_cands = probs_to_top3_candidates(sharp, ref_pitch=4)
    assert len(sharp_cands) == 1 and sharp_cands[0][0] == 4
    assert format_prob_pct(sharp_cands[0][1]) == ">99%"
    assert format_prob_pct(0.841) == "84%"
    assert format_prob_pct(0.002) == "<1%"

    # CueNet onset peak picking + NMS
    stream = np.zeros(40, dtype=np.float32)
    stream[5] = 0.8
    stream[7] = 0.6  # within min_gap_frames=5 of 5 -> suppressed
    stream[20] = 0.5
    stream[21] = 0.9  # stronger peak wins
    onsets = extract_cuenet_onsets(stream, hop_ms=10.0, threshold=0.35, min_gap_frames=5)
    assert len(onsets) == 2
    assert onsets[0][0] == pytest.approx(50.0) and onsets[1][0] == pytest.approx(210.0)

    # Anchor timestamp edge rounding (59.99s wraps cleanly to @1:00.0)
    assert format_anchor_timestamp(59_990.0) == "@1:00.0"
    assert format_anchor_timestamp(16_800.0) == "@0:16.8"

    # Anchored lyrics serialization (skips '~', reconstructs hyphenated words, enforces monotonic anchors)
    proj = SongProject(
        headers={"#LANGUAGE": "Deutsch"},
        lines=[SongLine(index=0, anchor_ms=2000.0), SongLine(index=1, break_beat=10)],
        notes=[
            Note(id=1, kind=":", start=0, duration=2, pitch=0, text="Hal", line_index=0),
            Note(id=2, kind=":", start=2, duration=2, pitch=0, text="lo", line_index=0),
            Note(id=3, kind=":", start=4, duration=2, pitch=0, text="~", line_index=0),
            Note(id=4, kind=":", start=6, duration=2, pitch=0, text=" Welt", line_index=0),
            Note(id=5, kind=":", start=12, duration=2, pitch=2, text="hier", line_index=1),
        ],
    )
    assert language_code_from_header(proj) == "de"
    text = project_to_anchored_lyrics(proj, override_anchor=(1, 5500.0))
    assert text == "@0:02.0 Hal-lo Welt\n@0:05.5 hier\n"
    with pytest.raises(LyricsError):
        project_to_anchored_lyrics(proj, override_anchor=(1, 1500.0))


def test_pipeline_worker_progress_error_and_cancel(qapp):
    import threading
    import time
    from ultrastar_pitch.editor.workers import PipelineWorker
    from ultrastar_pitch.progress import PITCHES

    def _wait_worker(worker: PipelineWorker, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while worker.isRunning() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        worker.wait(2000)
        qapp.processEvents()

    # 1. Success + progress emission
    seen_progress = []
    seen_ok = []

    def ok_work(prog):
        prog.plan([PITCHES])
        prog.step(PITCHES)
        prog.part(1, 2)
        prog.part(2, 2)
        return "done-value"

    w_ok = PipelineWorker(ok_work)
    w_ok.progress_changed.connect(lambda t, p: seen_progress.append((t, p)))
    w_ok.finished_ok.connect(seen_ok.append)
    w_ok.start()
    _wait_worker(w_ok)
    assert seen_ok == ["done-value"]
    assert any(p >= 50 for _, p in seen_progress)

    # 2. Failure signal
    seen_err = []
    w_err = PipelineWorker(lambda _p: (_ for _ in ()).throw(RuntimeError("boom")))
    w_err.failed.connect(seen_err.append)
    w_err.start()
    _wait_worker(w_err)
    assert seen_err == ["boom"]

    # 3. Cooperative cancellation emits cancelled (NOT failed)
    started = threading.Event()
    seen_cancel = []
    seen_cancel_err = []

    def slow_work(prog):
        started.set()
        for _ in range(200):
            prog.check()
            time.sleep(0.01)
        return "should-not-finish"

    w_cancel = PipelineWorker(slow_work)
    w_cancel.cancelled.connect(lambda: seen_cancel.append(True))
    w_cancel.failed.connect(seen_cancel_err.append)
    w_cancel.start()
    assert started.wait(2.0)
    w_cancel.cancel()
    _wait_worker(w_cancel)
    assert seen_cancel == [True]
    assert not seen_cancel_err


def test_real_detect_pitches_end_to_end_in_window_and_undo(qapp, tmp_path):
    import time
    from ultrastar_pitch.audio_preprocessor import AudioPreprocessor
    from ultrastar_pitch.detection_pipeline import DetectionPipeline
    from ultrastar_pitch.editor.models import load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow
    from ultrastar_pitch.pitch_classifier import PitchClassifier
    from ultrastar_pitch.project_parser import ProjectParser
    from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor

    notes, txt_path, _wav_path, _mix_i16 = _make_synth_song(tmp_path)
    pipe = DetectionPipeline(
        ProjectParser(),
        AudioPreprocessor(stride=128),
        PitchClassifier(),
        StochasticPostprocessor(),
        use_rmvpe=False,
    )
    proj = load_ultrastar_file(str(txt_path))
    win = SongEditorWindow(proj, detection_pipeline=pipe)
    win.show()
    try:
        # Wait for audio decode so _mix_16k is ready
        deadline = time.monotonic() + 5.0
        while win._mix_16k is None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)

        # Unanalyzed .txt file must have all analysis overlay pills OFF & disabled on startup
        for attr in ("show_rmvpe", "show_pitch_candidates", "show_onsets", "show_original_ghosts"):
            assert not getattr(win.roll, attr)
            assert not win._overlay_buttons[attr].isChecked()
            assert not win._overlay_buttons[attr].isEnabled()
        assert all(not n.has_pitch_candidates for n in win.project.notes)
        win._run_pitch_detection()
        deadline = time.monotonic() + 15.0
        while win._is_pipeline_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        qapp.processEvents()

        truth = [n.pitch % 12 for n in notes]
        assert [n.pitch % 12 for n in win.project.notes] == truth
        assert all(n.original_pitch == 0 for n in win.project.notes)
        assert all(1 <= len(n.pitch_candidates) <= 3 for n in win.project.notes)
        assert all(all(p >= 0.01 for _, p in n.pitch_candidates[1:]) for n in win.project.notes)
        assert all(n.pitch_candidates[0][0] == n.pitch for n in win.project.notes)
        assert not win._is_pipeline_running()
        assert win.inspector.btn_ai_detect.isEnabled()
        # Candidates enabled (OFF by default), Original Diff auto-enabled; RMVPE/Onsets still OFF (use_rmvpe=False)
        assert win._overlay_buttons["show_pitch_candidates"].isEnabled()
        assert not win._overlay_buttons["show_pitch_candidates"].isChecked()
        assert win._overlay_buttons["show_original_ghosts"].isEnabled()
        assert win._overlay_buttons["show_original_ghosts"].isChecked()
        assert not win._overlay_buttons["show_rmvpe"].isEnabled() and not win._overlay_buttons["show_rmvpe"].isChecked()
        assert not win._overlay_buttons["show_onsets"].isEnabled() and not win._overlay_buttons["show_onsets"].isChecked()

        # Inject a note with uncertain pitch candidates -> 'Uncertain' line filter surfaces it
        win.project.notes[0].pitch_candidates = [(win.project.notes[0].pitch, 0.62), (win.project.notes[0].pitch + 1, 0.31)]
        win._refresh_all(select_note_id=win.project.notes[0].id)
        win.line_panel._set_filter("uncertain")
        assert win.line_panel.list_widget.count() >= 1
        assert "? 62%" in win.line_panel.list_widget.item(0).text()
        # Inspector hides 0% candidates and shows only valid pills
        assert win.inspector._cand_btns[0].isVisible() and "62%" in win.inspector._cand_btns[0].text()
        assert win.inspector._cand_btns[1].isVisible() and "31%" in win.inspector._cand_btns[1].text()
        assert not win.inspector._cand_btns[2].isVisible()
        win.line_panel._set_filter("all")

        # Undo cleanly restores pre-detection state (pitches, empty candidates & disabled overlays)
        win.undo_stack.undo()
        assert [n.pitch for n in win.project.notes] == [0] * len(notes)
        assert all(not n.has_pitch_candidates for n in win.project.notes)
        assert not win._overlay_buttons["show_pitch_candidates"].isEnabled()
        assert not win._overlay_buttons["show_original_ghosts"].isChecked()
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()


def test_create_from_lyrics_dialog_autofill_and_language_check(qapp, tmp_path):
    from ultrastar_pitch.editor.dialogs import CreateFromLyricsDialog

    audio_file = tmp_path / "Daft Punk - Harder Better.mp3"
    audio_file.write_bytes(b"")
    dlg = CreateFromLyricsDialog(initial_audio=str(audio_file), check_models=False)
    try:
        assert dlg.ed_artist.text() == "Daft Punk"
        assert dlg.ed_title.text() == "Harder Better"
        assert dlg.cb_lang.currentData() == "en"

        # Paste unmistakably German lyrics -> live language_check warns & offers one-click switch
        dlg.txt_lyrics.setPlainText(
            "Ich bin hier und die Nacht ist nicht mehr weit\n"
            "Wenn wir das noch für dich tun mit mir\n"
        )
        qapp.processEvents()
        assert dlg._suggested_lang == "de"
        assert not dlg._lang_warn_host.isHidden()

        dlg.btn_switch_lang.click()
        qapp.processEvents()
        assert dlg.cb_lang.currentData() == "de"
        assert dlg._lang_warn_host.isHidden()

        params = dlg.get_params()
        assert params["audio_path"] == str(audio_file)
        assert params["artist"] == "Daft Punk"
        assert params["title"] == "Harder Better"
        assert params["language"] == "de"
        assert params["use_cache"] is True
    finally:
        dlg.close()


def test_timing_retime_and_analysis_cache_hydration(qapp, tmp_path, monkeypatch):
    import time
    import numpy as np
    from PySide6.QtWidgets import QMessageBox
    from ultrastar_pitch import analysis_cache, rmvpe
    from ultrastar_pitch.audio_preprocessor import AudioPreprocessor
    from ultrastar_pitch.cuenet import COMBO_MODEL_NAME, KINDS_MODEL_NAME
    from ultrastar_pitch.detection_pipeline import DetectionPipeline
    from ultrastar_pitch.editor.models import load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow
    from ultrastar_pitch.editor.workers import run_timing_from_lyrics_job
    from ultrastar_pitch.pitch_classifier import PitchClassifier
    from ultrastar_pitch.project_parser import ProjectParser
    from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor
    from ultrastar_pitch.timing_pipeline import Analysis, TimingResult

    notes, txt_path, wav_path, mix_i16 = _make_synth_song(tmp_path)
    n_frames = len(mix_i16) // 160 + 1
    midi = np.zeros(n_frames, dtype=np.float32)
    probs = np.zeros((3, n_frames), dtype=np.float32)
    for n in notes:
        s_f = int(round(n.start * 100))
        e_f = min(n_frames, int(round(n.end * 100)))
        midi[s_f:e_f] = 60.0 + n.pitch
        if 0 <= s_f < n_frames:
            probs[1, s_f] = 0.85
        probs[0, s_f:e_f] = 0.9
    sal = np.where(
        (midi > 0)[:, None],
        0.8 * np.exp(-0.5 * ((rmvpe.BIN_MIDI[None] - midi[:, None]) / 0.2) ** 2),
        0.0,
    ).astype(np.float16)
    fake_analysis = Analysis(
        vocals=mix_i16.copy(),
        probs=probs,
        kind_probs=np.zeros((6, n_frames), dtype=np.float32),
        midi=midi,
        emission=np.zeros((n_frames // 2 + 1, 30), dtype=np.float16),
        salience_mix=sal,
        salience_vocals=sal,
    )

    beat_ms = 31.25
    events = [
        dict(
            kind=":",
            beat=round(n.start * 1000.0 / beat_ms),
            length=max(1, round((n.end - n.start) * 1000.0 / beat_ms)),
            pitch=n.pitch,
            text=n.text,
            line=n.line,
        )
        for n in notes
    ]
    line1_start_s = next(e["beat"] for e in events if e["line"] == 1) * beat_ms / 1000.0

    class FakeTimingPipeline:
        def __init__(self, exact_lyrics=False, cache=True):
            self.exact_lyrics = exact_lyrics
            self.cache = cache
            self._models = {}

        def analyse(self, _audio_path, lyrics_text, _language, mode="dict", progress=None):
            # Shift gap slightly when an @anchor is provided so retiming produces an observable timing change
            gap = 120.0 if "@" in lyrics_text else 0.0
            res = TimingResult(
                sylls=[{"text": n.text.strip(), "word_start": True, "line": n.line} for n in notes],
                beat_ms=beat_ms,
                gap_ms=gap,
                notes=events,
                uncertain=[(line1_start_s, "line 2", 0.72)] if "@" not in lyrics_text else [],
            )
            return res, mix_i16, fake_analysis

    pipe = DetectionPipeline(
        ProjectParser(), AudioPreprocessor(stride=128), PitchClassifier(), StochasticPostprocessor(), use_rmvpe=False
    )

    # 1. End-to-end Create from Lyrics outcome hydration in SongEditorWindow
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    outcome = run_timing_from_lyrics_job(
        str(wav_path),
        "Tester",
        "Synth Song",
        "en",
        "Line one\nLine two",
        detection_pipeline=pipe,
        timing_pipeline=FakeTimingPipeline(),
    )
    win = SongEditorWindow(detection_pipeline=pipe)
    win._timing_pipeline_factory = FakeTimingPipeline
    win.show()
    try:
        win._apply_timing_outcome((pipe, outcome))
        qapp.processEvents()
        assert len(win.project.notes) == len(notes)
        assert win.project.lines[1].is_uncertain and win.project.lines[1].risk == pytest.approx(0.72)
        assert len(win.project.analysis.rmvpe_pitch) == n_frames
        assert len(win.project.analysis.onsets) >= 2
        assert all(1 <= len(n.pitch_candidates) <= 3 for n in win.project.notes)
        assert all(all(p >= 0.01 for _, p in n.pitch_candidates[1:]) for n in win.project.notes)
        # Separated vocals.wav + sidecar are saved directly in the song folder by default
        assert (tmp_path / "vocals.wav").is_file()
        assert (tmp_path / "vocals.wav.json").is_file()
        assert win.project.analysis.audio_vocals_path == str(tmp_path / "vocals.wav")
        probe = ProjectParser()
        probe.load_note_file(str(txt_path))
        assert probe.find_vocals_file() == str(tmp_path / "vocals.wav")

        # Wait for vocals track to become playable
        deadline = time.monotonic() + 5.0
        while not win.audio.mixer.has_track("vocals") and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert win.audio.mixer.has_track("vocals")

        # 2. Cached retime with @Anchor preserves BOTH timing & pitch Original Diff, updates GAP/anchor, and reverts via Ctrl+Z
        orig_start_ms_0 = win.project.beat_to_ms(win.project.notes[0].start)
        old_gap = win.project.gap_ms
        retime_warned = []
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *_a, **_kw: (retime_warned.append(True) or QMessageBox.StandardButton.Yes),
        )
        win._run_cached_retime(1, 2500.0)
        assert retime_warned == [True]
        deadline = time.monotonic() + 10.0
        while win._is_pipeline_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        qapp.processEvents()
        assert win.project.gap_ms == pytest.approx(120.0)
        assert win.project.lines[1].anchor_ms == pytest.approx(2500.0)
        assert not win.project.lines[1].is_uncertain
        # Original Diff shows the 120 ms timing shift even when pitch itself didn't change!
        assert win.project.notes[0].original_start_ms == pytest.approx(orig_start_ms_0)
        assert win.project.note_timing_changed(win.project.notes[0])
        assert win._overlay_buttons["show_original_ghosts"].isEnabled()
        assert win._overlay_buttons["show_original_ghosts"].isChecked()

        win.undo_stack.undo()
        assert win.project.gap_ms == pytest.approx(old_gap)
        assert win.project.lines[1].anchor_ms is None
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()

    # Remove vocals.wav before Part 3 so Part 3 still verifies hydrating vocals from analysis_cache
    for fname in ("vocals.wav", "vocals.wav.json"):
        p = tmp_path / fname
        if p.exists():
            p.unlink()

    # 3. Background analysis_cache hydration when reopening an existing .txt file
    cache_root = tmp_path / "cache"
    m_voc = tmp_path / "voc.onnx"
    m_rmv = tmp_path / "rmv.onnx"
    m_ctc = tmp_path / "ctc.onnx"
    for m in (m_voc, m_rmv, m_ctc):
        m.write_bytes(b"stub-model")
    monkeypatch.setattr(analysis_cache, "cache_dir", lambda: str(cache_root))
    import ultrastar_pitch.editor.workers as workers_mod

    monkeypatch.setattr(workers_mod, "default_vocal_path", lambda: str(m_voc))
    monkeypatch.setattr(workers_mod.rmvpe_mod, "default_model_path", lambda: str(m_rmv))
    monkeypatch.setattr(workers_mod, "default_ctc_path", lambda: str(m_ctc))

    key = analysis_cache.song_key(str(wav_path), (str(m_voc), str(m_rmv), str(m_ctc)), COMBO_MODEL_NAME, KINDS_MODEL_NAME, __version__)
    analysis_cache.save(key, fake_analysis._asdict())

    win2 = SongEditorWindow(load_ultrastar_file(str(txt_path)))
    win2.show()
    try:
        deadline = time.monotonic() + 5.0
        while not win2.project.analysis.rmvpe_pitch and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        qapp.processEvents()
        assert len(win2.project.analysis.rmvpe_pitch) == n_frames
        assert len(win2.project.analysis.onsets) >= 2
        assert win2.project.notes[0].rmvpe_pitch is not None
        assert win2.audio.mixer.has_track("vocals")
        assert win2._bg_buttons["spectrum_vocals"].isEnabled()
        assert win2.transport._audio_buttons["vocals"].isEnabled()
        assert win2._overlay_buttons["show_rmvpe"].isEnabled() and win2._overlay_buttons["show_rmvpe"].isChecked()
        assert win2._overlay_buttons["show_onsets"].isEnabled() and win2._overlay_buttons["show_onsets"].isChecked()
    finally:
        win2.project.modified = False
        win2.close()
        qapp.processEvents()


# --------------------------------------------------------------------------- #
# Milestone 4: ModelsDialog, GraphicsCardDialog, Batch, AcceptNew & Tools
# --------------------------------------------------------------------------- #

def test_models_dialog_status_download_and_obsolete_cleanup(qapp, tmp_path, monkeypatch):
    import time
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox
    from ultrastar_pitch import model_download
    from ultrastar_pitch.editor import dialogs as dialogs_mod
    from ultrastar_pitch.editor.dialogs import ModelsDialog

    monkeypatch.setattr(model_download, "user_model_dir", lambda: str(tmp_path))
    monkeypatch.setattr(dialogs_mod, "user_model_dir", lambda: str(tmp_path))
    monkeypatch.setattr(dialogs_mod.rmvpe_mod, "default_model_path", lambda: None)
    monkeypatch.setattr(dialogs_mod, "default_vocal_path", lambda: None)
    monkeypatch.setattr(dialogs_mod, "default_ctc_path", lambda: None)

    # Create a stale interrupted download (.part > 1h old) so obsolete cleanup is enabled
    stale_part = tmp_path / "rmvpe.onnx.abc123.part"
    stale_part.write_bytes(b"x" * 2048)
    old_ts = time.time() - (model_download.PART_FILE_MIN_AGE_S + 60.0)
    os.utime(stale_part, (old_ts, old_ts))

    dlg = ModelsDialog()
    changed_events = []
    dlg.models_changed.connect(lambda: changed_events.append(True))
    try:
        assert set(dlg.selected_model_names()) == {"rmvpe", "vocals", "lyrics"}
        assert dlg.btn_clean.isEnabled()

        # Select only 'vocals' and run mocked download through PipelineWorker
        for row in range(2, 5):
            item = dlg.table.item(row, 0)
            key = item.data(Qt.ItemDataRole.UserRole)
            item.setCheckState(Qt.CheckState.Checked if key == "vocals" else Qt.CheckState.Unchecked)
        assert dlg.selected_model_names() == ["vocals"]

        downloaded = []

        def fake_download(names, progress=None):
            downloaded.extend(names)
            if progress:
                progress("scformer_vocals_2026_12_25.onnx", 16_000_000, 32_000_000)
                progress("scformer_vocals_2026_12_25.onnx", 32_000_000, 32_000_000)
            return [str(tmp_path / "scformer.onnx")]

        monkeypatch.setattr(model_download, "download_models", fake_download)
        dlg._start_download()
        deadline = time.monotonic() + 5.0
        while dlg._is_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()
        assert downloaded == ["vocals"]
        assert len(changed_events) == 1
        assert "verified" in dlg.lbl_status.text().lower()

        # Clean up obsolete .part file
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
        dlg._clean_obsolete()
        assert not stale_part.exists()
        assert not dlg.btn_clean.isEnabled()
    finally:
        dlg.close()


def test_graphics_card_dialog_status_and_test_flow(qapp, tmp_path, monkeypatch):
    import time
    from PySide6.QtWidgets import QMessageBox
    from ultrastar_pitch import onnx_providers, webgpu, webgpu_check
    from ultrastar_pitch.editor.dialogs import GraphicsCardDialog

    fake_rmvpe = tmp_path / "rmvpe.onnx"
    fake_rmvpe.write_bytes(b"stub")

    gpu_state = {"on": False}
    monkeypatch.setattr(onnx_providers, "gpu_available", lambda: False)
    monkeypatch.setattr(webgpu, "unsupported", lambda: None)
    monkeypatch.setattr(webgpu, "is_downloaded", lambda: True)
    monkeypatch.setattr(webgpu, "status", lambda _paths=(): webgpu.ON if gpu_state["on"] else webgpu.OFF)
    monkeypatch.setattr(webgpu, "tested_card", lambda: "Mock Radeon RX")
    monkeypatch.setattr(webgpu, "switch_off", lambda: gpu_state.__setitem__("on", False))
    monkeypatch.setattr(webgpu_check, "switch_on", lambda _res, _m: gpu_state.__setitem__("on", True))
    monkeypatch.setattr(
        webgpu_check,
        "installed_models",
        lambda *_a, **_k: {"rmvpe": str(fake_rmvpe)},
    )
    monkeypatch.setattr(
        webgpu_check,
        "run_test",
        lambda _models, _prog: webgpu_check.Result(
            verdict=webgpu_check.FASTER,
            name="Mock Radeon RX",
            card="1002:1234",
            networks=("rmvpe",),
            cpu_s=60.0,
            card_s=15.0,
        ),
    )

    dlg = GraphicsCardDialog(rmvpe_model=str(fake_rmvpe))
    changed = []
    dlg.gpu_changed.connect(lambda: changed.append(True))
    try:
        assert dlg.btn_test.isEnabled()
        assert not dlg.btn_off.isEnabled()

        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
        dlg._start_test()
        deadline = time.monotonic() + 5.0
        while dlg._is_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert gpu_state["on"] is True
        assert dlg.btn_off.isEnabled()
        assert "Mock Radeon RX" in dlg.lbl_status.text()
        assert "4 times" in dlg.txt_result.toPlainText()
        assert len(changed) == 1

        dlg.btn_off.click()
        assert gpu_state["on"] is False
        assert not dlg.btn_off.isEnabled()
        assert len(changed) == 2
    finally:
        dlg.close()


def test_batch_folder_dialog_check_detect_and_accept_new(qapp, tmp_path, monkeypatch):
    import time
    from PySide6.QtWidgets import QMessageBox
    from ultrastar_pitch.audio_preprocessor import AudioPreprocessor
    from ultrastar_pitch.detection_pipeline import DetectionPipeline
    from ultrastar_pitch.editor.batch_dialogs import AcceptNewDialog, BatchFolderDialog
    from ultrastar_pitch.pitch_classifier import PitchClassifier
    from ultrastar_pitch.project_parser import ProjectParser
    from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor

    dir_a = tmp_path / "song_a"
    dir_b = tmp_path / "song_b"
    dir_a.mkdir()
    dir_b.mkdir()
    _make_synth_song(dir_a)
    _make_synth_song(dir_b)
    # Introduce a fixable trailing space in song_b so check-only writes notes_fixed.txt
    txt_b = dir_b / "notes.txt"
    txt_b.write_text(txt_b.read_text(encoding="utf-8").replace("\nE\n", "\nE\nextra after end\n"), encoding="utf-8")

    pipe = DetectionPipeline(
        ProjectParser(), AudioPreprocessor(stride=128), PitchClassifier(), StochasticPostprocessor(), use_rmvpe=False
    )

    dlg = BatchFolderDialog(initial_folder=str(tmp_path), detection_pipeline=pipe)
    try:
        assert "2 song(s) found" in dlg.lbl_scan.text()
        assert "2 pending" in dlg.lbl_scan.text()

        # 1. Batch Check Only with DRC auto-fixes
        dlg.cb_mode.setCurrentIndex(1)  # "check"
        dlg.chk_fixes.setChecked(True)
        dlg._start_batch()
        deadline = time.monotonic() + 10.0
        while dlg._is_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        qapp.processEvents()
        assert dlg.table.rowCount() == 2
        assert (dir_b / "notes_fixed.txt").is_file()

        # 2. Batch Pitch Detection writes <name>_new.txt with " (new)" in #TITLE
        dlg.cb_mode.setCurrentIndex(0)  # "detect"
        dlg.chk_fixes.setChecked(False)
        dlg._start_batch()
        deadline = time.monotonic() + 25.0
        while dlg._is_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        qapp.processEvents()
        assert dlg.table.rowCount() == 2
        assert (dir_a / "notes_new.txt").is_file()
        assert (dir_b / "notes_new.txt").is_file()
        assert "#TITLE:Synth Song (new)" in (dir_a / "notes_new.txt").read_text(encoding="utf-8")
        assert "0 pending" in dlg.lbl_scan.text()
    finally:
        dlg.close()

    # 3. AcceptNewDialog promotes both _new.txt files and keeps _old.txt.bak backups
    acc = AcceptNewDialog(initial_path=str(tmp_path))
    try:
        assert len(acc.selected_new_files()) == 2
        assert acc.btn_accept.isEnabled()
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
        acc._accept_selected()
        assert not (dir_a / "notes_new.txt").exists()
        assert not (dir_b / "notes_new.txt").exists()
        assert (dir_a / "notes_old.txt.bak").is_file()
        assert (dir_b / "notes_old.txt.bak").is_file()
        assert "#TITLE:Synth Song\n" in (dir_a / "notes.txt").read_text(encoding="utf-8")
        assert not acc.btn_accept.isEnabled()
    finally:
        acc.close()


def test_insert_delete_notes_draggable_linebreak_and_drag_drop(demo_window, qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeyEvent, QMouseEvent
    from PySide6.QtWidgets import QApplication

    win = demo_window
    orig_count = len(win.project.notes)
    sel_before = win.project.note_by_id(win.roll.selected_note_id)
    assert sel_before is not None

    # 1. Insert note via Insert key + undo
    assert win._handle_editor_key(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Insert, Qt.KeyboardModifier.NoModifier))
    assert len(win.project.notes) == orig_count + 1
    inserted = win.project.note_by_id(win.roll.selected_note_id)
    assert inserted is not None and inserted.id != sel_before.id
    assert inserted.start == sel_before.end and inserted.line_index == sel_before.line_index
    win.undo_stack.undo()
    assert len(win.project.notes) == orig_count

    # 2. Delete all notes of the last line -> cleans up empty line, undo restores cleanly
    orig_lines = len(win.project.lines)
    last_line_notes = win.project.notes_in_line(orig_lines - 1)
    assert last_line_notes
    win.roll.select_notes([n.id for n in last_line_notes])
    assert win._handle_editor_key(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier))
    assert len(win.project.lines) == orig_lines - 1
    assert len(win.project.notes) == orig_count - len(last_line_notes)
    win.undo_stack.undo()
    assert len(win.project.lines) == orig_lines
    assert len(win.project.notes) == orig_count

    # 3. Draggable '-' line-break marker in ruler + undo
    win.roll.fit_line(2)
    qapp.processEvents()
    orig_break = win.project.lines[2].break_beat
    assert orig_break is not None
    x0 = win.roll.beat_to_x(orig_break) + 6.0  # inside L3 pill
    x1 = win.roll.beat_to_x(orig_break + 4)
    press_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(x0, 24.0),
        QPointF(x0, 24.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move_ev = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(x1, 24.0),
        QPointF(x1, 24.0),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    rel_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(x1, 24.0),
        QPointF(x1, 24.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(win.roll, press_ev)
    assert win.roll._drag_mode == "linebreak" and win.roll._drag_break_line == 2
    QApplication.sendEvent(win.roll, move_ev)
    QApplication.sendEvent(win.roll, rel_ev)
    assert win.project.lines[2].break_beat == orig_break + 4
    win.undo_stack.undo()
    assert win.project.lines[2].break_beat == orig_break

    # 4. Drag & Drop a .txt note file loads it; dropping an audio file triggers CreateFromLyricsDialog
    win.project.modified = False
    drop_txt = tmp_path / "dropped.txt"
    drop_txt.write_text(
        "#TITLE:Dropped Song\n#ARTIST:Dropper\n#MP3:dropped.wav\n#BPM:200\n#GAP:0\n: 0 4 0 Drop\nE\n",
        encoding="utf-8",
    )
    mime_txt = QMimeData()
    mime_txt.setUrls([QUrl.fromLocalFile(str(drop_txt))])
    drag_ev = QDragEnterEvent(QPointF(100, 100).toPoint(), Qt.DropAction.CopyAction, mime_txt, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    win.dragEnterEvent(drag_ev)
    assert drag_ev.isAccepted()
    drop_ev = QDropEvent(QPointF(100, 100), Qt.DropAction.CopyAction, mime_txt, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    win.dropEvent(drop_ev)
    assert win.project.file_path == str(drop_txt)
    assert win.project.headers.get("#TITLE") == "Dropped Song"

    drop_audio = tmp_path / "Artist - Track.mp3"
    drop_audio.write_bytes(b"")
    opened_audio = []
    monkeypatch.setattr(win, "_open_lyrics_dialog", lambda _c=False, *, initial_audio="": opened_audio.append(initial_audio))
    mime_aud = QMimeData()
    mime_aud.setUrls([QUrl.fromLocalFile(str(drop_audio))])
    drop_ev2 = QDropEvent(QPointF(100, 100), Qt.DropAction.CopyAction, mime_aud, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    win.dropEvent(drop_ev2)
    assert opened_audio == [str(drop_audio)]


def test_model_dependent_checkboxes_disabled_when_models_missing(qapp, tmp_path, monkeypatch):
    """RMVPE timing and Separate Vocals checkboxes stay disabled & unchecked when models are missing."""
    from types import SimpleNamespace

    from ultrastar_pitch.editor import batch_dialogs as bd_mod
    from ultrastar_pitch.editor import panels as panels_mod
    from ultrastar_pitch.editor import window as win_mod

    state = {"rmvpe": None, "vocals": None}
    monkeypatch.setattr(panels_mod.rmvpe_mod, "default_model_path", lambda: state["rmvpe"])
    monkeypatch.setattr(panels_mod, "default_vocal_path", lambda: state["vocals"])
    monkeypatch.setattr(win_mod.rmvpe_mod, "default_model_path", lambda: state["rmvpe"])
    monkeypatch.setattr(win_mod, "default_vocal_path", lambda: state["vocals"])
    monkeypatch.setattr(bd_mod, "default_vocal_path", lambda: state["vocals"])

    fake_pipe = SimpleNamespace(
        fixes=(),
        correct_timing=True,
        use_rmvpe=True,
        rmvpe_model=None,
        vocal_model=None,
        release_models=lambda: None,
    )

    win = win_mod.SongEditorWindow(detection_pipeline=fake_pipe)
    try:
        # 1. Neither RMVPE nor vocal model installed -> both checkboxes disabled & unchecked
        assert not win.inspector.chk_rmvpe_timing.isEnabled()
        assert not win.inspector.chk_rmvpe_timing.isChecked()
        assert not win.inspector.chk_sep_vocals.isEnabled()
        assert not win.inspector.chk_sep_vocals.isChecked()
        assert "no model" in win.btn_ai_tab.toolTip()

        # BatchFolderDialog also disables Separate Vocals when missing (and keeps it disabled after busy toggle)
        bdlg = bd_mod.BatchFolderDialog(initial_folder=str(tmp_path), detection_pipeline=fake_pipe)
        assert not bdlg.chk_sep_vocals.isEnabled()
        assert not bdlg.chk_sep_vocals.isChecked()
        bdlg._set_busy(True)
        bdlg._set_busy(False)
        assert not bdlg.chk_sep_vocals.isEnabled()
        bdlg.close()

        # 2. Models become installed (e.g. via Manage Models…) -> checkboxes enable & pipeline paths refresh
        fake_rmvpe = tmp_path / "rmvpe.onnx"
        fake_voc = tmp_path / "scformer_vocals.onnx"
        fake_rmvpe.write_bytes(b"rmvpe")
        fake_voc.write_bytes(b"vocals")
        state["rmvpe"] = str(fake_rmvpe)
        state["vocals"] = str(fake_voc)

        win._on_models_or_gpu_changed()
        assert win.inspector.chk_rmvpe_timing.isEnabled()
        assert win.inspector.chk_rmvpe_timing.isChecked()
        assert win.inspector.chk_sep_vocals.isEnabled()
        assert not win.inspector.chk_sep_vocals.isChecked()
        assert fake_pipe.rmvpe_model == str(fake_rmvpe)
        assert fake_pipe.vocal_model == str(fake_voc)

        bdlg2 = bd_mod.BatchFolderDialog(initial_folder=str(tmp_path), detection_pipeline=fake_pipe)
        assert bdlg2.chk_sep_vocals.isEnabled()
        bdlg2.close()

        # 3. --no-rmvpe disables RMVPE checkbox even when rmvpe.onnx is installed
        fake_pipe.use_rmvpe = False
        win._refresh_model_status()
        assert not win.inspector.chk_rmvpe_timing.isEnabled()
        assert not win.inspector.chk_rmvpe_timing.isChecked()
        assert win.inspector.chk_sep_vocals.isEnabled()
    finally:
        win.close()


def test_toolbar_missing_models_notice_and_hide_pref(qapp, tmp_path, monkeypatch):
    """Missing optional models show a red toolbar notice (no startup popup) that opens details & hides when installed or dismissed."""
    from ultrastar_pitch.editor import dialogs as dlg_mod
    from ultrastar_pitch.editor import window as win_mod

    prefs_dir = tmp_path / "user_data"
    monkeypatch.setattr(dlg_mod, "user_model_dir", lambda: str(prefs_dir))

    # Start with RMVPE & vocals missing, lyrics installed
    fake_ctc = tmp_path / "ctc_lyrics.onnx"
    fake_ctc.write_bytes(b"ctc")
    (tmp_path / "ctc_lyrics.onnx.json").write_text("{}", encoding="utf-8")

    state = {"rmvpe": None, "vocals": None, "ctc": str(fake_ctc)}
    monkeypatch.setattr(dlg_mod.rmvpe_mod, "default_model_path", lambda: state["rmvpe"])
    monkeypatch.setattr(dlg_mod, "default_vocal_path", lambda: state["vocals"])
    monkeypatch.setattr(dlg_mod, "default_ctc_path", lambda: state["ctc"])

    assert dlg_mod.missing_optional_models() == ["rmvpe", "vocals"]
    assert dlg_mod.missing_optional_models(use_rmvpe=False) == ["vocals"]

    win = win_mod.SongEditorWindow()
    try:
        # 1. Red toolbar notice is visible with exact count and feature tooltip
        assert win._act_missing_models.isVisible()
        assert "2 optional models missing" in win.btn_missing_models.text()
        assert "RMVPE" in win.btn_missing_models.toolTip()
        assert "SC-Former" in win.btn_missing_models.toolTip()
        assert "Lyrics Alignment" not in win.btn_missing_models.toolTip()

        # 2. Clicking the notice opens MissingModelsPromptDialog and routes "Manage Models…" to _open_models_dialog
        shown_keys = []
        opened_models = []

        def fake_exec_manage(dlg_self):
            shown_keys.append(list(dlg_self.missing_keys))
            dlg_self._on_manage_clicked()
            return 1

        monkeypatch.setattr(dlg_mod.MissingModelsPromptDialog, "exec", fake_exec_manage)
        monkeypatch.setattr(win, "_open_models_dialog", lambda: opened_models.append(True))

        win.btn_missing_models.click()
        assert shown_keys == [["rmvpe", "vocals"]]
        assert opened_models == [True]

        # 3. Checking "Hide notice in toolbar" persists preference and hides the toolbar notice
        def fake_exec_hide(dlg_self):
            dlg_self.chk_dont_show.setChecked(True)
            return 0

        monkeypatch.setattr(dlg_mod.MissingModelsPromptDialog, "exec", fake_exec_hide)
        win.btn_missing_models.click()
        assert (prefs_dir / dlg_mod.EDITOR_PREFS_FILE).is_file()
        assert dlg_mod.load_editor_prefs().get("hide_missing_models_notice") is True
        assert not win._act_missing_models.isVisible()

        # 4. When all 3 optional models are installed, notice stays hidden even without hide preference
        dlg_mod.save_editor_prefs({})
        fake_rmv = tmp_path / "rmvpe.onnx"
        fake_voc = tmp_path / "scformer.onnx"
        fake_rmv.write_bytes(b"r")
        fake_voc.write_bytes(b"v")
        state["rmvpe"] = str(fake_rmv)
        state["vocals"] = str(fake_voc)
        win._on_models_or_gpu_changed()
        assert dlg_mod.missing_optional_models() == []
        assert not win._act_missing_models.isVisible()
    finally:
        win.close()


def test_empty_startup_workspace_and_load_demo_from_file_menu(qapp):
    """Editor starts with a clean empty workspace; Demo Song can be loaded on demand from File menu."""
    from ultrastar_pitch.editor.window import SongEditorWindow

    win = SongEditorWindow()
    try:
        assert win.project.is_empty
        assert win.project.notes == []
        assert win.project.lines == []
        assert win._issues == []
        assert win.song_title_lbl.text() == "No song loaded"
        assert win.inspector.tabText(win.inspector.indexOf(win.inspector._hygiene_tab)) == "DRC"
        assert not win.lyrics_strip.btn_insert.isEnabled()
        assert not win._bg_buttons["waveform"].isEnabled()
        assert not win._overlay_buttons["show_rmvpe"].isEnabled()
        assert not win._save_file()

        # File -> Load Demo Song populates the workspace on demand
        from PySide6.QtWidgets import QMenu

        file_menu = next(m for m in win.menuBar().findChildren(QMenu) if m.title() == "File")
        demo_act = next(a for a in file_menu.actions() if a.text() == "Load Demo Song")
        demo_act.trigger()

        assert not win.project.is_empty
        assert len(win.project.notes) > 20
        assert "Demo" in win.song_title_lbl.text()
        assert win.lyrics_strip.btn_insert.isEnabled()
        assert win._overlay_buttons["show_rmvpe"].isChecked()
    finally:
        win.close()


def test_pipeline_worker_low_priority_and_job_releases_models(qapp, tmp_path):
    """Background PipelineWorker defaults to LowPriority and pitch detection releases ONNX models after running."""
    import inspect
    from PySide6.QtCore import QThread

    from ultrastar_pitch.editor.workers import PipelineWorker, run_pitch_detection_job
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject

    sig = inspect.signature(PipelineWorker.start)
    assert sig.parameters["priority"].default == QThread.Priority.LowPriority

    released = []

    class _FakePipe:
        correct_timing = True
        fixes = ()
        last_note_probs = None
        last_free_probs = None
        last_rmvpe_midi = None
        last_models = "pitchnet"
        last_sources = "mix"
        last_timing_offset_s = 0.0
        last_timing = None

        class _Parser:
            singable = [{"pitch_out": 2}]
            unpitched = []

            @staticmethod
            def find_vocals_file(expected_separator=None):
                return None

        project_parser = _Parser()

        def transform(self, *_a, **_kw):
            pass

        def release_models(self):
            released.append(True)

    proj = SongProject(
        file_path=str(tmp_path / "song.txt"),
        headers={"#TITLE": "T", "#ARTIST": "A", "#MP3": "a.wav"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[Note(id=1, kind=":", start=0, duration=4, pitch=0, text="Hi", line_index=0)],
        lines=[SongLine(index=0)],
    )
    run_pitch_detection_job(proj, detection_pipeline=_FakePipe())
    assert released == [True]


def test_fixed_job_progress_popup_updates_cancels_and_closes(qapp):
    """Running a pipeline job shows a fixed window-modal progress popup that updates, supports Stop, and closes cleanly."""
    import threading
    import time

    from PySide6.QtCore import Qt

    from ultrastar_pitch.editor.window import SongEditorWindow

    win = SongEditorWindow()
    try:
        gate = threading.Event()
        seen_result = []

        def slow_work(progress):
            progress.plan([progress.step] if False else [])
            # Emit an explicit stage/percentage via the worker callback
            win._worker.progress_changed.emit("Separating vocals… (3/10)", 30)
            while not gate.is_set():
                progress.check()
                time.sleep(0.01)
            return "done"

        win._start_worker(slow_work, "Preparing…", lambda r: seen_result.append(r), "Pitch Detection")
        dlg = win._job_dialog
        assert dlg is not None
        assert dlg.isVisible()
        assert dlg.windowModality() == Qt.WindowModality.WindowModal
        assert dlg.windowTitle() == "Pitch Detection"

        # Wait for 30% progress update to reach the popup
        deadline = time.monotonic() + 5.0
        while dlg.bar.value() != 30 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert dlg.bar.value() == 30
        assert "Separating vocals" in dlg.lbl_stage.text()

        # Pressing Escape while running triggers cancel instead of closing prematurely
        dlg.reject()
        assert not dlg.btn_stop.isEnabled()
        assert "Stopping" in dlg.btn_stop.text()

        deadline = time.monotonic() + 5.0
        while win._is_pipeline_running() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()
        assert win._job_dialog is None
        assert not dlg.isVisible()
        assert seen_result == []
    finally:
        win.close()


def test_double_click_splits_note_at_cursor_and_undo(qapp):
    """Double-clicking a long note splits it at the clicked beat (undoable); Alt+Double-click edits text inline."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.window import SongEditorWindow

    proj = SongProject(
        headers={"#TITLE": "SplitTest", "#ARTIST": "Tester", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=10, pitch=4, text="Hold", line_index=0),
            Note(id=2, kind=":", start=12, duration=1, pitch=6, text=" Hi", line_index=0),
        ],
        lines=[SongLine(index=0)],
    )
    win = SongEditorWindow(proj)
    try:
        win.show()
        qapp.processEvents()
        win.roll.view_start_beat = -2.0
        win.roll.px_per_beat = 20.0

        def _dblclick_at(beat: float, pitch: int, mods=Qt.KeyboardModifier.NoModifier) -> None:
            pt = QPointF(win.roll.beat_to_x(beat), win.roll.pitch_to_y(pitch) + win.roll.px_per_semi * 0.5)
            ev = QMouseEvent(
                QMouseEvent.Type.MouseButtonDblClick,
                pt,
                pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                mods,
            )
            QApplication.sendEvent(win.roll, ev)

        # 1. Double-click the 10-beat note at beat 3 -> splits into (0..3) + (3..10 '~')
        _dblclick_at(3.0, 4)
        assert len(win.project.notes) == 3
        n_left, n_right = win.project.notes[0], win.project.notes[1]
        assert (n_left.start, n_left.duration, n_left.text) == (0, 3, "Hold")
        assert (n_right.start, n_right.duration, n_right.text, n_right.pitch) == (3, 7, "~", 4)
        assert win.roll.selected_note_id == n_right.id

        # Undo restores the exact original 10-beat note
        win.undo_stack.undo()
        assert len(win.project.notes) == 2
        assert (win.project.notes[0].start, win.project.notes[0].duration) == (0, 10)
        assert win.roll.selected_note_id == 1

        # 2. Double-click very close to left edge (beat 0.1) clamps to beat 1 (no 0-beat notes!)
        _dblclick_at(0.1, 4)
        assert len(win.project.notes) == 3
        assert (win.project.notes[0].duration, win.project.notes[1].duration) == (1, 9)
        win.undo_stack.undo()

        # 3. Double-click on a 1-beat note does NOT split
        _dblclick_at(12.5, 6)
        assert len(win.project.notes) == 2

        # 4. Alt+Double-click opens inline syllable text editor instead of splitting
        _dblclick_at(5.0, 4, mods=Qt.KeyboardModifier.AltModifier)
        assert len(win.project.notes) == 2
        assert win.roll._inline_editor is not None
        assert win.roll._inline_editor.isVisible()
    finally:
        win.close()


def test_song_tab_cover_and_background_media_and_drc_clear(qapp, tmp_path):
    """Song tab exposes #COVER, #BACKGROUND, #VIDEO with copy-to-song-folder and live DRC validation."""
    from PySide6.QtGui import QColor, QImage

    from ultrastar_pitch.editor.models import load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    song_dir = tmp_path / "song"
    song_dir.mkdir()
    txt = song_dir / "notes.txt"
    txt.write_text(
        "#VERSION:1.1.0\n"
        "#TITLE:Art Song\n"
        "#ARTIST:Painter\n"
        "#LANGUAGE:English\n"
        "#GENRE:Pop\n"
        "#YEAR:2024\n"
        "#MP3:song.ogg\n"
        "#COVER:cover.jpg\n"
        "#BACKGROUND:background.png\n"
        "#VIDEO:video.webm\n"
        "#BPM:200\n"
        "#GAP:0\n"
        ": 0 4 0 La\n"
        "E\n",
        encoding="utf-8",
    )

    # External image outside song_dir + in-folder cover image
    ext_dir = tmp_path / "pictures"
    ext_dir.mkdir()
    img = QImage(32, 32, QImage.Format.Format_RGB32)
    img.fill(QColor("#38bdf8"))
    ext_bg = ext_dir / "wallpaper.png"
    assert img.save(str(ext_bg))
    local_cov = song_dir / "my_cover.png"
    assert img.save(str(local_cov))

    win = SongEditorWindow(load_ultrastar_file(str(txt)))
    try:
        # Initially all 3 media files are missing in DRC & Song tab
        missing_msgs = [i.message for i in win._issues if i.kind == "file_missing"]
        assert any("#COVER" in m for m in missing_msgs)
        assert any("#BACKGROUND" in m for m in missing_msgs)
        assert any("#VIDEO" in m for m in missing_msgs)
        assert "not found" in win.inspector._media_status_lbls["#BACKGROUND"].text().lower()

        # 1. Pick external PNG for #BACKGROUND -> copied as background.png, clears #BACKGROUND DRC warning
        assert win._assign_header_media_file("#BACKGROUND", str(ext_bg), allow_overwrite_prompt=False)
        assert (song_dir / "background.png").is_file()
        assert win.project.headers["#BACKGROUND"] == "background.png"
        assert "Found" in win.inspector._media_status_lbls["#BACKGROUND"].text()
        assert not win.inspector._media_previews["#BACKGROUND"][0].pixmap().isNull()
        assert not any("#BACKGROUND" in i.message for i in win._issues)

        # 2. Pick in-folder PNG for #COVER -> referenced directly relative to song_dir without copying
        assert win._assign_header_media_file("#COVER", str(local_cov), allow_overwrite_prompt=False)
        assert win.project.headers["#COVER"] == "my_cover.png"
        assert "Found" in win.inspector._media_status_lbls["#COVER"].text()
        assert not any("#COVER" in i.message for i in win._issues)

        # 3. Clear #VIDEO via clear button -> removes header & clears DRC warning
        win.inspector._media_clear_btns["#VIDEO"].click()
        assert "#VIDEO" not in win.project.headers
        assert win.inspector._media_status_lbls["#VIDEO"].text() == "Not set"
        assert not any("#VIDEO" in i.message for i in win._issues)
    finally:
        win.project.modified = False
        win.close()


def test_double_click_moves_playhead_and_lines_tab_follows_playback(qapp):
    """Double-clicking empty canvas moves the red playhead line, and the Lines tab follows audio playback."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.window import SongEditorWindow

    proj = SongProject(
        headers={"#TITLE": "Follow", "#ARTIST": "Tester", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=6, pitch=0, text="One", line_index=0),
            Note(id=2, kind=":", start=20, duration=6, pitch=2, text="Two", line_index=1),
            Note(id=3, kind=":", start=40, duration=6, pitch=4, text="Three", line_index=2),
        ],
        lines=[
            SongLine(index=0, break_beat=None),
            SongLine(index=1, break_beat=14),
            SongLine(index=2, break_beat=34),
        ],
    )
    win = SongEditorWindow(proj)
    try:
        win.show()
        qapp.processEvents()
        win.roll.view_start_beat = -2.0
        win.roll.px_per_beat = 14.0

        # 1. Double-click empty canvas at beat 22 (well above note pitch 2 -> empty space) moves red playhead,
        # clears any selected note, and syncs Line 2
        win.roll.select_note(1)
        assert win.roll.selected_note_id == 1
        target_x = win.roll.beat_to_x(22.0)
        empty_y = win.roll.pitch_to_y(12) + win.roll.px_per_semi * 0.5
        ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonDblClick,
            QPointF(target_x, empty_y),
            QPointF(target_x, empty_y),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(win.roll, ev)
        assert win.roll.selected_note_id is None
        assert win.roll.selected_note_ids == set()
        assert win.roll.playhead_ms == pytest.approx(proj.beat_to_ms(22.0), abs=5.0)
        assert win.line_panel.list_widget.currentItem().data(Qt.ItemDataRole.UserRole) == 1
        assert win.roll.active_line_index == 1

        # Pressing Space with no note selected plays continuously from the newly set playhead position
        win._toggle_play_selection()
        assert win._playing
        assert win._play_stop_ms == pytest.approx(proj.total_ms)
        assert win.audio.position_ms == pytest.approx(win.roll.playhead_ms, abs=150.0)
        win._stop_playback()

        # 2. During playback, Lines tab & bottom lyrics strip automatically follow playback progress across lines
        win._playing = True
        for beat, expected_line in ((2.0, 0), (16.0, 1), (22.0, 1), (36.0, 2), (42.0, 2)):
            win._update_clock(proj.beat_to_ms(beat))
            cur_item = win.line_panel.list_widget.currentItem()
            assert cur_item is not None
            assert cur_item.data(Qt.ItemDataRole.UserRole) == expected_line
            assert win.roll.active_line_index == expected_line
        win._playing = False
        win._update_clock(proj.beat_to_ms(42.0))
    finally:
        win.close()


def test_speed_slider_magnetic_snaps_free_values_and_reset(qapp):
    """Playback speed slider snaps to 0.5x/0.75x/1x/1.25x, allows wider free speeds, and resets on click/double-click."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from ultrastar_pitch.editor.panels import SpeedSlider
    from ultrastar_pitch.editor.window import SongEditorWindow

    # 1. Magnetic snap zones around the 4 presets (0.5x, 0.75x, 1.0x, 1.25x)
    for preset in (50, 75, 100, 125):
        assert SpeedSlider.snap_pct(preset - 4) == preset
        assert SpeedSlider.snap_pct(preset + 4) == preset
    # Outside snap zones -> smooth 5% steps across full 0.25x..2.0x range
    assert SpeedSlider.snap_pct(25) == 25
    assert SpeedSlider.snap_pct(34) == 35
    assert SpeedSlider.snap_pct(61) == 60
    assert SpeedSlider.snap_pct(152) == 150
    assert SpeedSlider.snap_pct(200) == 200
    # Fine mode (Shift held) bypasses snap detents for 1% precision
    assert SpeedSlider.snap_pct(98, fine=True) == 98
    assert SpeedSlider.snap_pct(103, fine=True) == 103

    win = SongEditorWindow()
    try:
        sl = win.transport.sl_speed
        ed = win.transport.ed_speed
        assert sl.rate() == pytest.approx(1.0)
        assert ed.text() == "1×"

        # Setting an extended speed updates editable readout, window state, and audio engine
        sl.set_rate(1.60)
        assert ed.text() == "1.6×"
        assert win._playback_speed == pytest.approx(1.6)
        assert win.audio._fb_speed == pytest.approx(1.6)

        # Typing exact speeds (decimal comma, x/× suffix, percentage, clamping) works cleanly
        for raw_txt, exp_rate, exp_label in (
            ("0,85", 0.85, "0.85×"),
            ("1.13x", 1.13, "1.13×"),
            ("65%", 0.65, "0.65×"),
            ("5.0", 2.0, "2×"),
            ("0.1", 0.25, "0.25×"),
        ):
            ed.setText(raw_txt)
            ed.editingFinished.emit()
            assert sl.rate() == pytest.approx(exp_rate)
            assert ed.text() == exp_label
            assert win._playback_speed == pytest.approx(exp_rate)

        # Invalid text reverts to the current valid speed
        ed.setText("abc")
        ed.editingFinished.emit()
        assert sl.rate() == pytest.approx(0.25)
        assert ed.text() == "0.25×"

        # Double-clicking the slider resets cleanly to 1.0x
        dbl = QMouseEvent(
            QMouseEvent.Type.MouseButtonDblClick,
            QPointF(20.0, 12.0),
            QPointF(20.0, 12.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(sl, dbl)
        assert sl.rate() == pytest.approx(1.0)
        assert ed.text() == "1×"
    finally:
        win.close()


def test_lyrics_strip_chip_double_click_edits_text_inline_and_undo(qapp):
    """Double-clicking a syllable chip in the bottom strip opens an inline QLineEdit, commits with Undo, and Esc cancels."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QMouseEvent
    from PySide6.QtWidgets import QApplication

    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.window import SongEditorWindow

    proj = SongProject(
        headers={"#TITLE": "ChipEdit", "#ARTIST": "Tester", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=0, text="Hel", line_index=0),
            Note(id=2, kind=":", start=4, duration=4, pitch=2, text="lo", line_index=0),
        ],
        lines=[SongLine(index=0)],
    )
    win = SongEditorWindow(proj)
    try:
        win.show()
        qapp.processEvents()

        # Clicking unselected chip #2 keeps the chip widget alive so double-click works seamlessly
        chip2 = win.lyrics_strip._chip_buttons[2]
        chip2.click()
        assert win.lyrics_strip._chip_buttons[2] is chip2

        dbl = QMouseEvent(
            QMouseEvent.Type.MouseButtonDblClick,
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(chip2, dbl)
        ed = win.lyrics_strip._inline_edit
        assert ed is not None and ed.isVisible()
        assert ed.text() == "lo"

        # Edit text & press Enter -> commits undoably and updates chip + preview
        ed.setText(" world")
        ed.editingFinished.emit()
        assert win.project.note_by_id(2).text == " world"
        assert "world" in win.lyrics_strip._chip_buttons[2].text()

        # Undo restores original syllable text
        win.undo_stack.undo()
        assert win.project.note_by_id(2).text == "lo"

        # Escape cancels inline edit without modifying the note
        QApplication.sendEvent(win.lyrics_strip._chip_buttons[1], dbl)
        ed2 = win.lyrics_strip._inline_edit
        assert ed2 is not None
        ed2.setText("ABORTED")
        esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(ed2, esc)
        assert win.lyrics_strip._inline_edit is None
        assert win.project.note_by_id(1).text == "Hel"
    finally:
        win.project.modified = False
        win.close()


def test_open_recent_menu_tracks_opens_saves_missing_and_clear(qapp, tmp_path, monkeypatch):
    """File -> Open Recent persists opened/saved songs, opens them, prunes deleted files, and clears."""
    from PySide6.QtWidgets import QMessageBox

    from ultrastar_pitch.editor.dialogs import load_recent_files
    from ultrastar_pitch.editor.window import SongEditorWindow

    s1_dir = tmp_path / "Alpha"
    s2_dir = tmp_path / "Beta"
    s1_dir.mkdir()
    s2_dir.mkdir()
    f1 = s1_dir / "notes.txt"
    f2 = s2_dir / "song.txt"
    f1.write_text("#TITLE:First\n#ARTIST:A\n#BPM:200\n#GAP:0\n: 0 4 0 One\nE\n", encoding="utf-8")
    f2.write_text("#TITLE:Second\n#ARTIST:B\n#BPM:200\n#GAP:0\n: 0 4 2 Two\nE\n", encoding="utf-8")

    win = SongEditorWindow()
    try:
        # Initially empty -> single disabled placeholder action
        acts = win.menu_recent.actions()
        assert len(acts) == 1 and not acts[0].isEnabled()

        # Opening f1 then f2 records f2 most-recently-used first
        assert win._load_file_path(str(f1))
        assert win._load_file_path(str(f2))
        assert load_recent_files() == [str(f2), str(f1)]
        labels = [a.text() for a in win.menu_recent.actions() if not a.isSeparator()]
        assert labels[0].endswith("Beta/song.txt")
        assert labels[1].endswith("Alpha/notes.txt")
        assert labels[-1] == "Clear Recent Files"

        # Clicking entry for f1 opens f1 and promotes it to #1
        act_f1 = next(a for a in win.menu_recent.actions() if a.text().endswith("Alpha/notes.txt"))
        act_f1.trigger()
        assert win.project.headers.get("#TITLE") == "First"
        assert load_recent_files()[0] == str(f1)

        # Deleting f2 and clicking its recent entry warns cleanly and prunes it
        f2.unlink()
        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: warned.append(True))
        act_f2 = next(a for a in win.menu_recent.actions() if a.text().endswith("Beta/song.txt"))
        act_f2.trigger()
        assert warned == [True]
        assert load_recent_files() == [str(f1)]

        # Clear Recent Files empties the menu
        win._clear_recent_files()
        assert load_recent_files() == []
        acts_after = win.menu_recent.actions()
        assert len(acts_after) == 1 and not acts_after[0].isEnabled()
    finally:
        win.close()


def test_lyrics_tab_edit_mode_roundtrip_apply_undo_and_cancel(qapp):
    """Lyrics tab Edit mode allows lossless syllable editing, handles syllable-count diffs, and supports Undo/Cancel."""
    from ultrastar_pitch.editor.lyrics_panel import (
        format_line_for_lyrics_edit,
        map_edited_lyrics_to_note_updates,
        parse_edited_lyrics_line,
    )
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.window import SongEditorWindow

    proj = SongProject(
        headers={"#TITLE": "LyricEdit", "#ARTIST": "Author", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=3, pitch=0, text="In", line_index=0),
            Note(id=2, kind=":", start=4, duration=3, pitch=2, text=" the", line_index=0),
            Note(id=3, kind=":", start=8, duration=3, pitch=4, text=" qui", line_index=0),
            Note(id=4, kind=":", start=12, duration=3, pitch=4, text="et", line_index=0),
            Note(id=5, kind=":", start=20, duration=3, pitch=5, text="Mid-", line_index=1),
            Note(id=6, kind=":", start=24, duration=3, pitch=7, text="night", line_index=1),
            Note(id=7, kind=":", start=28, duration=3, pitch=7, text="~", line_index=1),
        ],
        lines=[SongLine(index=0, break_beat=None), SongLine(index=1, break_beat=16)],
    )

    # 1. Pure lossless round-trip on multi-syllable, hyphenated, and melisma notes
    line0_txt = format_line_for_lyrics_edit(proj.notes_in_line(0))
    line1_txt = format_line_for_lyrics_edit(proj.notes_in_line(1))
    assert line0_txt == "In the qui·et"
    assert line1_txt == "Mid-·night·~"
    assert parse_edited_lyrics_line(line0_txt) == ["In", " the", " qui", "et"]
    assert parse_edited_lyrics_line(line1_txt) == ["Mid-", "night", "~"]
    no_changes, warns = map_edited_lyrics_to_note_updates(proj, f"{line0_txt}\n{line1_txt}")
    assert no_changes == {} and warns == []

    # 2. Interactive Edit -> Modify -> Apply -> Ctrl+Z Undo -> Cancel in SongEditorWindow
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    win = SongEditorWindow(proj)
    try:
        lp = win.inspector.lyrics_panel
        win.inspector.setCurrentWidget(lp)
        win.show()
        qapp.processEvents()
        assert not lp.is_editing and lp.editor.isReadOnly()

        lp.enter_edit_mode()
        qapp.processEvents()
        assert lp.is_editing and not lp.editor.isReadOnly()
        assert lp.btn_apply.isVisible() and lp.btn_cancel.isVisible()
        assert lp.btn_insert_sep.isVisible() and not lp.btn_edit.isVisible()
        assert lp.editor.toPlainText() == "In the qui·et\nMid-·night·~"

        # Typing global shortcut keys ('g', Space) in Edit mode must NOT alter note kind or start playback
        lp.editor.setFocus()
        qapp.processEvents()
        g_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_G, Qt.KeyboardModifier.NoModifier, "g")
        QApplication.sendEvent(lp.editor, g_ev)
        assert win.project.note_by_id(1).kind == ":"

        # Syllable count mismatch warning: fewer syllables -> padded with '~', extra -> merged into last
        lp.editor.setPlainText("In the night\nOne two three four")
        assert "padded with '~'" in lp.lbl_selection.text()
        mismatch_updates, mismatch_warns = map_edited_lyrics_to_note_updates(
            win.project, lp.editor.toPlainText()
        )
        assert len(mismatch_warns) == 2
        assert mismatch_updates[4] == "~"
        assert mismatch_updates[7] == " three four"

        # Edit both lines with matching syllable counts & apply via Ctrl+Enter
        lp.editor.setPlainText("On a si·lent\nStar-·light·glow")
        assert "syllable(s) changed" in lp.lbl_selection.text()
        ctrl_enter = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier
        )
        QApplication.sendEvent(lp.editor, ctrl_enter)

        assert not lp.is_editing and lp.editor.isReadOnly()
        assert [n.text for n in win.project.notes_in_line(0)] == ["On", " a", " si", "lent"]
        assert [n.text for n in win.project.notes_in_line(1)] == ["Star-", "light", "glow"]

        # Single Ctrl+Z reverts the entire lyrics edit batch cleanly
        win.undo_stack.undo()
        assert [n.text for n in win.project.notes_in_line(0)] == ["In", " the", " qui", "et"]
        assert [n.text for n in win.project.notes_in_line(1)] == ["Mid-", "night", "~"]

        # Escape discards unsaved edits
        lp.enter_edit_mode()
        lp.editor.setPlainText("DISCARDED\nTEXT")
        esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(lp.editor, esc)
        assert not lp.is_editing
        assert [n.text for n in win.project.notes_in_line(0)] == ["In", " the", " qui", "et"]
    finally:
        win.project.modified = False
        win.close()


def test_usdx_preview_windows_lyrics_and_melisma():
    """USDX line-window timing honors '-' and '- <hide> <show>' breaks and suppresses '~' in lyrics."""
    pytest.importorskip("PySide6")
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.usdx_preview import (
        build_usdx_lyric_tokens,
        compute_usdx_line_windows,
        format_plain_lyric_line,
        resolve_usdx_line_at_beat,
    )

    proj = SongProject(
        bpm=200.0,
        gap_ms=2000.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=0, text="O-", line_index=0),
            Note(id=2, kind=":", start=4, duration=4, pitch=2, text="ver", line_index=0),
            Note(id=3, kind="*", start=8, duration=4, pitch=4, text=" roof", line_index=0),
            Note(id=4, kind="*", start=12, duration=4, pitch=5, text="~", line_index=0),
            Note(id=5, kind=":", start=24, duration=4, pitch=7, text="Sec", line_index=1),
            Note(id=6, kind="F", start=28, duration=4, pitch=5, text="ond", line_index=1),
            Note(id=7, kind="R", start=50, duration=6, pitch=0, text="Third", line_index=2),
        ],
        lines=[
            SongLine(index=0, break_beat=None),
            SongLine(index=1, break_beat=20),
            SongLine(index=2, break_beat=36, break_beat2=44),  # '- 36 44' instrumental pause
        ],
    )

    wins = compute_usdx_line_windows(proj)
    assert len(wins) == 3
    assert wins[0].hide_beat == 20.0
    assert wins[1].show_beat == 20.0 and wins[1].hide_beat == 36.0
    assert wins[2].show_beat == 44.0

    # During #GAP intro (beat < 0), line 0 is already visible with line 1 upcoming
    cur, nxt, gap = resolve_usdx_line_at_beat(wins, -5.0)
    assert cur is wins[0] and nxt is wins[1] and not gap

    # Exact switch on break_beat=20
    cur, nxt, gap = resolve_usdx_line_at_beat(wins, 20.0)
    assert cur is wins[1] and nxt is wins[2] and not gap

    # Inside '- 36 44' pause -> active line cleared, line 2 upcoming
    cur, nxt, gap = resolve_usdx_line_at_beat(wins, 40.0)
    assert cur is None and nxt is wins[2] and gap

    # Melisma '~' is hidden in lyric text and extends preceding token 'roof' through beat 16
    toks = build_usdx_lyric_tokens(wins[0].notes)
    assert [t.text for t in toks] == ["O-", "ver", "roof"]
    assert toks[2].start_beat == 8.0 and toks[2].end_beat == 16.0
    assert format_plain_lyric_line(wins[0].notes) == "O-ver roof"
    assert wins[0].max_pitch - wins[0].min_pitch >= 10


def test_usdx_preview_mode_navigation_flagging_and_duet(qapp, tmp_path):
    """USDX Preview integrates into SongEditorWindow with shortcuts, line flagging, artwork, and duet staves."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QImage, QKeyEvent
    from PySide6.QtWidgets import QApplication

    from ultrastar_pitch.editor.models import Note, SongLine, SongProject, create_demo_song
    from ultrastar_pitch.editor.window import SongEditorWindow

    # 1. Empty workspace disables USDX Preview cleanly
    empty_win = SongEditorWindow()
    try:
        assert not empty_win.btn_usdx_preview.isEnabled()
        empty_win.set_usdx_preview_mode(True)
        assert not empty_win.is_usdx_preview_active
    finally:
        empty_win.close()

    # 2. Full demo song: F5 enters USDX Preview, line navigation/flagging/Esc work, editor keys stay safe
    demo = create_demo_song()
    # Attach a real #BACKGROUND & #COVER image in tmp_path to exercise artwork loading
    img = QImage(32, 32, QImage.Format.Format_RGB32)
    img.fill(QColor("#1e3a8a"))
    bg_path = tmp_path / "bg.png"
    cov_path = tmp_path / "cover.png"
    img.save(str(bg_path))
    img.save(str(cov_path))
    demo.file_path = str(tmp_path / "notes.txt")
    demo.headers["#BACKGROUND"] = "bg.png"
    demo.headers["#COVER"] = "cover.png"

    win = SongEditorWindow(demo)
    try:
        win.show()
        qapp.processEvents()
        assert win.btn_usdx_preview.isEnabled()
        assert not win.is_usdx_preview_active
        initial_note_count = len(win.project.notes)

        # F5 opens USDX Preview
        f5 = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_F5, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(win.roll, f5)
        qapp.processEvents()
        assert win.is_usdx_preview_active
        assert win.btn_usdx_preview.isChecked()
        assert win.usdx_preview.canvas._bg_pixmap is not None
        assert not win.usdx_preview.lbl_cover.isHidden()

        # Editor mutation keys (Delete, G) must NOT alter notes while in USDX Preview
        n0_kind = win.project.notes[0].kind
        del_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(win.usdx_preview.canvas, del_ev)
        assert len(win.project.notes) == initial_note_count
        assert win.project.notes[0].kind == n0_kind

        # Home jumps to 0 ms (Line 1), Right jumps to Line 2, M flags Line 2
        home_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Home, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(win.usdx_preview.canvas, home_ev)
        assert win.roll.playhead_ms == 0.0
        assert win.usdx_preview.current_line_index() == 0

        right_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(win.usdx_preview.canvas, right_ev)
        assert win.usdx_preview.current_line_index() == 1

        m_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_M, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(win.usdx_preview.canvas, m_ev)
        assert win.usdx_preview.flagged_lines == {1}
        assert "Flagged" in win.usdx_preview.btn_flag.text()

        # Esc exits USDX Preview cleanly and reports flagged lines in status bar
        esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(win.usdx_preview.canvas, esc_ev)
        assert not win.is_usdx_preview_active
        assert not win.btn_usdx_preview.isChecked()
        assert "L2" in win.transport.status_lbl.text()
    finally:
        win.project.modified = False
        win.close()

    # 3. Duet project renders both P1 and P2 staves simultaneously (and 1 when focused)
    duet = SongProject(
        headers={"#TITLE": "Duet", "#ARTIST": "Duo", "#BPM": "200", "#GAP": "0", "#P1": "Alice", "#P2": "Bob"},
        bpm=200.0,
        gap_ms=0.0,
        voices=[1, 2],
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=0, text="Hi", line_index=0, voice=1),
            Note(id=2, kind="*", start=4, duration=4, pitch=4, text=" there", line_index=0, voice=1),
            Note(id=3, kind=":", start=0, duration=4, pitch=7, text="Hey", line_index=1, voice=2),
            Note(id=4, kind="R", start=4, duration=4, pitch=5, text=" you", line_index=1, voice=2),
        ],
        lines=[SongLine(index=0, voice=1), SongLine(index=1, voice=2)],
    )
    dwin = SongEditorWindow(duet)
    try:
        dwin.set_usdx_preview_mode(True)
        assert dwin.usdx_preview.canvas.active_voices_to_render() == [1, 2]
        dwin._set_active_voice(1)
        assert dwin.usdx_preview.canvas.active_voices_to_render() == [1]
    finally:
        dwin.project.modified = False
        dwin.close()


def test_yin_pitch_detector_and_octave_invariant_usdx_scoring():
    """FFT-YIN tracks vocal frequencies accurately and UsdxScoringSession scores 0..10,000 authentically."""
    pytest.importorskip("PySide6")
    import numpy as np

    from ultrastar_pitch.editor.mic_pitch import (
        MIC_SR,
        MicrophonePitchEngine,
        UsdxScoringSession,
        evaluate_note_hit,
        line_rating_for_accuracy,
        yin_detect_pitch,
    )
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject

    # 1. FFT-YIN pitch estimation across vocal range + noise/silence rejection
    t = np.arange(1024, dtype=np.float32) / MIC_SR
    a4_wave = (0.45 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)
    c3_wave = (0.45 * np.sin(2 * np.pi * 130.81 * t) + 0.2 * np.sin(2 * np.pi * 261.63 * t)).astype(np.float32)

    p_a4, rms_a4, conf_a4 = yin_detect_pitch(a4_wave)
    assert p_a4 is not None and abs(p_a4 - 9.0) < 0.1 and rms_a4 > 0.2 and conf_a4 > 0.9
    p_c3, _, _ = yin_detect_pitch(c3_wave)
    assert p_c3 is not None and abs(p_c3 - (-12.0)) < 0.1

    p_sil, rms_sil, _ = yin_detect_pitch(np.zeros(1024, dtype=np.float32))
    assert p_sil is None and rms_sil == 0.0

    rng = np.random.default_rng(42)
    noise = (0.2 * rng.standard_normal(1024)).astype(np.float32)
    p_noise, rms_noise, _ = yin_detect_pitch(noise)
    assert p_noise is None and rms_noise > 0.1

    # 2. MicrophonePitchEngine offline ring buffer + smoothing
    eng = MicrophonePitchEngine(rms_gate=0.02)
    eng.process_samples(a4_wave)
    pitch, voiced, rms, vu, _conf = eng.snapshot()
    assert voiced and pitch is not None and abs(pitch - 9.0) < 0.1 and rms > 0.2 and vu > 0.5

    # 3. Octave-invariant & difficulty-dependent USDX hit matching
    n_c4 = Note(id=1, kind=":", start=0, duration=4, pitch=0, text="Do", line_index=0)
    n_rap = Note(id=2, kind="R", start=4, duration=4, pitch=0, text="Yo", line_index=0)
    n_free = Note(id=3, kind="F", start=8, duration=4, pitch=0, text="Oh", line_index=0)
    assert evaluate_note_hit(-12.0, n_c4, "hard")[0] is True  # C3 hits C4 (octave-invariant)
    assert evaluate_note_hit(1.5, n_c4, "easy")[0] is True
    assert evaluate_note_hit(1.5, n_c4, "medium")[0] is False
    assert evaluate_note_hit(0.8, n_c4, "medium")[0] is True
    assert evaluate_note_hit(0.8, n_c4, "hard")[0] is False
    assert evaluate_note_hit(None, n_rap, "hard", mic_voiced=True)[0] is True
    assert evaluate_note_hit(None, n_rap, "hard", mic_voiced=False)[0] is False
    assert evaluate_note_hit(0.0, n_free, "easy", mic_voiced=True)[0] is False

    # 4. Full 2-line USDX 10,000-point song scoring + line bonus + reset_line
    proj = SongProject(
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=0, text="One", line_index=0),
            Note(id=2, kind="*", start=4, duration=4, pitch=4, text=" two", line_index=0),
            Note(id=3, kind="F", start=8, duration=4, pitch=7, text=" ah", line_index=0),
            Note(id=4, kind="R", start=16, duration=4, pitch=0, text="Go", line_index=1),
            Note(id=5, kind="G", start=20, duration=4, pitch=0, text=" now", line_index=1),
        ],
        lines=[SongLine(index=0, break_beat=None), SongLine(index=1, break_beat=14)],
    )
    sess = UsdxScoringSession(proj, difficulty="medium")
    for b in range(0, 4):
        sess.record_sample(b + 0.5, -12.0, True, is_playing=True)  # C3 hits C4
    for b in range(4, 8):
        sess.record_sample(b + 0.5, 4.0, True, is_playing=True)    # Golden E4
    for b in range(16, 24):
        sess.record_sample(b + 0.5, None, True, is_playing=True)   # Rap + Golden Rap voiced

    snap = sess.snapshot()
    assert snap.total_score == 10_000
    assert snap.golden_score > 0 and snap.line_bonus == 1_000
    assert snap.accuracy_pct == 100.0
    assert line_rating_for_accuracy(sess.line_accuracy(0)) == "Perfect!"

    # Resetting line 0 clears only line 0 while preserving line 1
    sess.reset_line(0)
    assert sess.line_accuracy(0) is None
    assert sess.line_accuracy(1) == 1.0
    assert sess.snapshot().total_score < 10_000
    sess.reset()
    assert sess.snapshot().total_score == 0


def test_usdx_live_sing_widget_pipeline_latency_and_prefs(qapp):
    """UsdxPreviewWidget polls mic pitch, applies latency offset, persists prefs, and stops mic on exit."""
    import numpy as np

    from ultrastar_pitch.editor.dialogs import load_editor_prefs
    from ultrastar_pitch.editor.mic_pitch import MIC_SR
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.window import SongEditorWindow

    # BPM=150 -> 100 ms per beat so latency_ms=100 shifts evaluation by exactly 1 beat
    proj = SongProject(
        headers={"#TITLE": "SingTest", "#ARTIST": "Tester", "#BPM": "150", "#GAP": "0"},
        bpm=150.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=9, text="La", line_index=0),   # A4 (440 Hz)
            Note(id=2, kind="*", start=4, duration=4, pitch=9, text=" la", line_index=0),
            Note(id=3, kind=":", start=12, duration=4, pitch=9, text="End", line_index=1),
        ],
        lines=[SongLine(index=0, break_beat=None), SongLine(index=1, break_beat=10)],
    )
    win = SongEditorWindow(proj)
    try:
        win.show()
        win.set_usdx_preview_mode(True)
        up = win.usdx_preview
        up.sp_latency.setValue(100)
        up.sp_gate.setValue(3)
        idx_easy = up.cb_difficulty.findData("easy")
        up.cb_difficulty.setCurrentIndex(idx_easy)
        prefs = load_editor_prefs()
        assert prefs["usdx_latency_ms"] == 100
        assert prefs["usdx_mic_gate_pct"] == 3
        assert prefs["usdx_difficulty"] == "easy"

        # Enable offline live scoring and feed a real 440 Hz (A4) sine wave into mic_engine
        up.enable_offline_mic_mode()
        assert up.is_mic_active
        t = np.arange(1024, dtype=np.float32) / MIC_SR
        a4_wave = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        up.mic_engine.process_samples(a4_wave)

        up.set_playing(True)
        # Playhead at beats 1.5..8.5 with latency=100 ms (=1 beat) evaluates beats 0.5..7.5 (all of line 0!)
        for b in range(1, 9):
            up.set_playhead_ms(proj.beat_to_ms(b + 0.5))
            up.tick_mic()

        snap = up.scorer.snapshot()
        assert snap.total_score > 0
        assert snap.hit_beats == 8
        assert "A4" in up.lbl_sung_pitch.text()
        assert up.lbl_accuracy.text() == "100%"
        assert len(up.scorer.trace_for_line(0)) >= 4

        # Restarting the current line resets line 0's hits/trace cleanly
        up.set_playhead_ms(proj.beat_to_ms(2.0))
        up.restart_current_line()
        assert up.scorer.line_accuracy(0) is None
        assert len(up.scorer.trace_for_line(0)) == 0

        # Exiting USDX Preview stops the microphone automatically
        win.set_usdx_preview_mode(False)
        assert not up.is_mic_active
    finally:
        win.project.modified = False
        win.close()


def test_b1_h2_h3_header_bpm_gap_version_and_undo_fidelity(qapp, monkeypatch):
    """Tabbing through BPM/GAP/headers never mutates timing; #VERSION scales BPM; headers undo cleanly."""
    from PySide6.QtWidgets import QMessageBox

    from ultrastar_pitch.editor.models import Note, SongLine, SongProject
    from ultrastar_pitch.editor.window import SongEditorWindow

    proj = SongProject(
        headers={
            "#VERSION": "1.1.0",
            "#TITLE": "Precision",
            "#ARTIST": "Tester",
            "#BPM": "812.5",
            "#GAP": "-350",
        },
        header_order=["#VERSION", "#TITLE", "#ARTIST", "#BPM", "#GAP"],
        bpm=812.5,
        gap_ms=-350.0,
        version=(1, 1, 0),
        notes=[Note(id=1, kind=":", start=16, duration=4, pitch=0, text="Go", line_index=0)],
        lines=[SongLine(index=0)],
    )
    orig_txt = proj.export_ultrastar_text()
    win = SongEditorWindow(proj)
    try:
        # B1: Firing editingFinished without real edits (Tab-through) must NOT clamp, round, or dirty
        win.inspector.sp_bpm.editingFinished.emit()
        win.inspector.sp_gap.editingFinished.emit()
        for ed in win.inspector._header_edits.values():
            ed.editingFinished.emit()
        assert win.project.bpm == 812.5
        assert win.project.gap_ms == -350.0
        assert win.project.headers["#BPM"] == "812.5"
        assert win.project.headers["#GAP"] == "-350"
        assert not win.project.modified
        assert not win.undo_stack.canUndo()

        # High-precision decimal BPM/GAP preserved cleanly (271.8281255 & 12345.67)
        proj2 = SongProject(
            headers={"#VERSION": "1.1.0", "#TITLE": "Dec", "#ARTIST": "T", "#BPM": "271.8281255", "#GAP": "12345.67"},
            header_order=["#VERSION", "#TITLE", "#ARTIST", "#BPM", "#GAP"],
            bpm=271.8281255,
            gap_ms=12345.67,
            version=(1, 1, 0),
            notes=[Note(id=1, kind=":", start=16, duration=4, pitch=0, text="Hi", line_index=0)],
            lines=[SongLine(index=0)],
        )
        win2 = SongEditorWindow(proj2)
        try:
            win2.inspector.sp_bpm.editingFinished.emit()
            win2.inspector.sp_gap.editingFinished.emit()
            assert win2.project.bpm == 271.8281255
            assert win2.project.gap_ms == 12345.67
            assert not win2.project.modified

            # H3: Editing BPM alone leaves GAP untouched and is fully undoable back to clean state
            win2.inspector.sp_bpm.setValue(300.0)
            win2.inspector.sp_bpm.editingFinished.emit()
            assert win2.project.bpm == 300.0
            assert win2.project.headers["#GAP"] == "12345.67"
            assert win2.project.modified
            win2.undo_stack.undo()
            assert win2.project.bpm == 271.8281255
            assert win2.project.headers["#BPM"] == "271.8281255"
            assert not win2.project.modified
        finally:
            win2.project.modified = False
            win2.close()

        # H2: Changing #VERSION from 1.1.0 -> 2.0.0 scales BPM x4 to preserve millisecond timing
        win.inspector.sp_bpm.setValue(300.0)
        win.inspector.sp_bpm.editingFinished.emit()
        beat16_ms_v1 = win.project.beat_to_ms(16)
        win._on_header_changed("#VERSION", "2.0.0")
        assert win.project.version == (2, 0, 0)
        assert win.project.bpm == 1200.0
        assert abs(win.project.beat_to_ms(16) - beat16_ms_v1) < 1e-6

        # Invalid #VERSION like "2.0" is rejected cleanly without silently downgrading to legacy
        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: warned.append(True))
        win._on_header_changed("#VERSION", "2.0")
        assert warned == [True]
        assert win.project.version == (2, 0, 0)

        # Undo #VERSION and #BPM restores byte-identical original text & clean flag
        win.undo_stack.undo()  # undo #VERSION 2.0.0
        assert win.project.version == (1, 1, 0) and win.project.bpm == 300.0
        win.undo_stack.undo()  # undo BPM 300.0
        assert win.project.export_ultrastar_text() == orig_txt
        assert not win.project.modified

        # Anchor pin is session-only and must not mark project modified
        win._set_anchor_at_playhead()
        assert not win.project.modified
    finally:
        win.project.modified = False
        win.close()


def test_b3_m10_dialog_esc_waits_for_worker_and_close_prompts_before_cancel(qapp, tmp_path, monkeypatch):
    """Esc in worker dialogs cancels & waits before closing (B3); closeEvent confirms save before cancelling (M10)."""
    import threading
    import time
    from PySide6.QtWidgets import QMessageBox

    from ultrastar_pitch import model_download
    from ultrastar_pitch.editor.dialogs import ModelsDialog
    from ultrastar_pitch.editor.models import create_demo_song
    from ultrastar_pitch.editor.window import SongEditorWindow
    from ultrastar_pitch.editor.workers import has_active_workers

    # 1. B3: Pressing Esc (reject) while ModelsDialog downloads must keep dialog open until worker finishes
    started_ev = threading.Event()
    release_ev = threading.Event()

    def slow_download(_names, progress=None):
        started_ev.set()
        while not release_ev.is_set():
            if progress is not None:
                progress("rmvpe.onnx", 1, 10)
            time.sleep(0.01)
        return []

    monkeypatch.setattr(model_download, "download_models", slow_download)
    monkeypatch.setattr(model_download, "user_model_dir", lambda: str(tmp_path / "models"))
    monkeypatch.setattr(model_download, "obsolete_files", lambda: [])

    dlg = ModelsDialog()
    win = SongEditorWindow(create_demo_song())
    try:
        from PySide6.QtCore import Qt

        dlg.show()
        dlg.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        qapp.processEvents()
        dlg._start_download()
        assert started_ev.wait(timeout=3.0)
        assert dlg._is_running() and has_active_workers()
        assert win._is_pipeline_running()  # central guard blocks conflicting main-window jobs

        # Esc -> reject() cancels worker, sets close_pending, and does NOT detach/hide prematurely
        dlg.reject()
        qapp.processEvents()
        assert dlg._worker_ctrl.close_pending
        assert dlg._worker is not None and dlg._worker.is_cancelled

        # Worker finishes cooperatively -> dialog closes cleanly without QThread crash
        deadline = time.monotonic() + 5.0
        while has_active_workers() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()
        assert not has_active_workers()
        assert not dlg.isVisible()

        # 2. M10: Closing main window with unsaved changes + running job must NOT cancel job on Save->Cancel
        job_started = threading.Event()
        job_release = threading.Event()

        def long_job(progress):
            job_started.set()
            while not job_release.is_set():
                progress.check()
                time.sleep(0.01)
            return "done"

        win.project.modified = True
        win._start_worker(long_job, "Working…", lambda _r: None, "Test Job")
        assert job_started.wait(timeout=3.0)
        monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Cancel)
        win.close()
        qapp.processEvents()
        assert win._worker is not None and not win._worker.is_cancelled
        assert win._is_pipeline_running()

        # Now discard & close -> cleanly cancels and waits without QThread abort
        job_release.set()
        win.project.modified = False
        win.close()
        deadline = time.monotonic() + 5.0
        while has_active_workers() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert not has_active_workers()
    finally:
        release_ev.set()
        win.project.modified = False
        win.close()
        dlg.close()


def test_h5_h6_h7_h8_m9_audio_generation_disconnect_seek_vocals_and_dc(qapp, tmp_path, monkeypatch):
    """Verify H5 (load gen), H6 (device unplug + mic timeout + DC), H7 (no sync decode), H8 (stale vocals), M9 (seek)."""
    import json
    import time
    import wave
    import numpy as np

    from ultrastar_pitch.editor.audio_engine import AudioEngine, AudioMixer, PLAYBACK_SR
    from ultrastar_pitch.editor.mic_pitch import MIC_SR, MicrophonePitchEngine, yin_detect_pitch
    from ultrastar_pitch.editor.models import Note, SongLine, SongProject, load_ultrastar_file
    from ultrastar_pitch.editor.window import SongEditorWindow

    # 1. H5: Switching to an audio-less song bumps load_gen so stale decodes from Song A are dropped
    win = SongEditorWindow()
    try:
        g0 = win.audio.current_load_gen
        win.project = SongProject(
            headers={"#TITLE": "Silent", "#ARTIST": "None", "#BPM": "120", "#GAP": "0"},
            bpm=120.0,
            gap_ms=0.0,
            notes=[Note(id=1, kind=":", start=0, duration=4, pitch=0, text="Hi", line_index=0)],
            lines=[SongLine(index=0)],
        )
        win._begin_audio_load()
        assert win.audio.current_load_gen == g0 + 1
        # Stale callback carrying g0 is ignored
        win._on_audio_decoded(g0, np.ones((100, 2), dtype=np.float32), None, np.ones(100, dtype=np.float32), None)
        assert win._mix_16k is None
    finally:
        win.close()

    # 2. M9: Seeking past stop_ms clears _stop_samples / _fb_stop_ms instead of jumping back
    mixer = AudioMixer(sample_rate=PLAYBACK_SR)
    mixer.start(start_ms=1000.0, stop_ms=2000.0)
    mixer.seek(3500.0)
    assert mixer._stop_samples is None
    assert abs(mixer.position_ms - 3500.0) < 1.0
    mixer.render_block(512)
    assert mixer.position_ms > 3500.0

    # 3. H6 (Playback): Simulated device disconnect triggers smooth wall-clock handover without freezing
    eng = AudioEngine(headless=False)

    class _FakePlaybackDev:
        def __init__(self):
            self.running = True
            self.stop_callback = None

        def stop(self):
            self.running = False

        def close(self):
            self.running = False

    fake_dev = _FakePlaybackDev()
    eng._device = fake_dev
    eng._device_running = True
    eng._last_callback_ts = time.monotonic()
    eng.mixer.start(500.0, 5000.0)
    # Simulate sudden unplug (running flips False and stop_callback fires)
    fake_dev.running = False
    eng._on_device_stopped()
    assert not eng.hardware_active
    assert eng.is_playing  # handed over seamlessly to wall-clock fallback
    time.sleep(0.03)
    assert eng.position_ms > 500.0
    eng.stop()

    # 4. H6 (Mic) + DC offset nitpick: DC-only bias is silent; stale hardware mic expires after 200 ms
    dc_only = np.full(1024, 0.25, dtype=np.float32)
    p_dc, rms_dc, _ = yin_detect_pitch(dc_only)
    assert p_dc is None and rms_dc < 1e-6

    mic = MicrophonePitchEngine(rms_gate=0.015)
    t = np.arange(1024, dtype=np.float32) / MIC_SR
    a4 = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    mic.process_samples(a4)
    assert mic.snapshot()[0] is not None and mic.snapshot()[1] is True

    class _FakeCapDev:
        running = True

        def stop(self):
            self.running = False

        def close(self):
            self.running = False

    mic._device = _FakeCapDev()
    mic._running = True
    mic._last_sample_ts = time.monotonic() - 0.5  # older than 200 ms
    p_stale, v_stale, _, _, _ = mic.snapshot(max_age_s=0.20)
    assert p_stale is None and not v_stale
    mic.stop()

    # 5. H8: Outdated HTDemucs vocals.wav is NOT loaded when SC-Former separator is expected
    song_dir = tmp_path / "stale_voc"
    song_dir.mkdir()
    audio_file = song_dir / "song.wav"
    with wave.open(str(audio_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(1600, dtype="<i2").tobytes())
    voc_file = song_dir / "vocals.wav"
    voc_file.write_bytes(audio_file.read_bytes())
    (song_dir / "vocals.wav.json").write_text(
        json.dumps({"audio": "song.wav", "size": audio_file.stat().st_size, "separator": "htdemucs_vocals.onnx"}),
        encoding="utf-8",
    )
    txt = song_dir / "notes.txt"
    txt.write_text("#TITLE:OldVoc\n#ARTIST:T\n#MP3:song.wav\n#BPM:120\n#GAP:0\n: 0 4 0 Hi\nE\n", encoding="utf-8")
    monkeypatch.setattr("ultrastar_pitch.editor.models.default_vocal_path", lambda: "/fake/scformer_small.onnx")
    loaded = load_ultrastar_file(str(txt))
    assert loaded.analysis.audio_vocals_path is None

    # 6. H7: PianoRollWidget.set_project must not invoke synchronous ffmpeg decode
    called_sync = []
    monkeypatch.setattr(
        "ultrastar_pitch.editor.spectrum.SpectrumCache.ensure_real_waveforms",
        lambda self: called_sync.append(True),
    )
    win2 = SongEditorWindow(loaded)
    try:
        assert called_sync == []
    finally:
        win2.close()


def test_h4_m3_m4_m5_m6_m7_m8_lyrics_roundtrip_save_pitch_and_usdx_edges(qapp, tmp_path, monkeypatch):
    """Verify H4 (lyrics internal spaces, line count lock, pending edit), M3-M8, zero-note save, and speed latency."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QMessageBox

    from ultrastar_pitch.editor.lyrics_panel import (
        format_line_for_lyrics_edit,
        map_edited_lyrics_to_note_updates,
        parse_edited_lyrics_line,
    )
    from ultrastar_pitch.editor.mic_pitch import UsdxScoringSession
    from ultrastar_pitch.editor.models import (
        Note,
        SongLine,
        SongProject,
        load_ultrastar_file,
        save_ultrastar_file,
    )
    from ultrastar_pitch.editor.usdx_preview import compute_usdx_line_windows, resolve_usdx_line_at_beat
    from ultrastar_pitch.editor.window import SongEditorWindow

    # 1. H4: Internal spaces inside a syllable ('elle le ') survive lossless round-trip & line-count mismatch locks Apply
    proj_h4 = SongProject(
        headers={"#TITLE": "French", "#ARTIST": "T", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=0, text="elle le ", line_index=0),
            Note(id=2, kind=":", start=4, duration=4, pitch=2, text="sait", line_index=0),
            Note(id=3, kind=":", start=12, duration=4, pitch=4, text="fin", line_index=1),
        ],
        lines=[SongLine(index=0), SongLine(index=1, break_beat=10)],
    )
    fmt0 = format_line_for_lyrics_edit(proj_h4.notes_in_line(0))
    assert "␣" in fmt0
    assert parse_edited_lyrics_line(fmt0) == ["elle le", " sait"]
    # Changing ONLY the last syllable on line 0 keeps 'elle le' on note 1 and updates only note 2 to 'voit'
    upd_ok, warns_ok = map_edited_lyrics_to_note_updates(proj_h4, fmt0.replace("sait", "voit") + "\nfin")
    assert warns_ok == []
    assert upd_ok.get(1, proj_h4.notes[0].text).strip() == "elle le"
    assert upd_ok[2].strip() == "voit"
    # Deleting a newline blocks apply cleanly
    upd_bad, warns_bad = map_edited_lyrics_to_note_updates(proj_h4, fmt0 + " fin")
    assert upd_bad == {} and any("Line count changed" in w for w in warns_bad)

    win = SongEditorWindow(proj_h4)
    try:
        lp = win.inspector.lyrics_panel
        lp.enter_edit_mode()
        lp.editor.setPlainText("merged single line")
        assert not lp.btn_apply.isEnabled()
        assert lp.apply_edit_mode() is False
        assert lp.is_editing

        # Structural note change while editing cancels Lyrics edit mode so stale Apply cannot corrupt notes
        lp.editor.setPlainText("elle␣le voit\nfin")
        win._delete_selected_notes()
        assert not lp.is_editing

        # Pending unsaved lyrics edit prompts on Save (Apply commits before writing)
        lp.enter_edit_mode()
        lp.editor.setPlainText("voit\nfin2")
        assert lp.has_unsaved_edits()
        monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Apply)
        out_txt = tmp_path / "saved_lyrics.txt"
        assert win._save_to_path(str(out_txt))
        assert not lp.is_editing
        assert win.project.note_by_id(3).text == "fin2"

        # Zero-note save is refused cleanly
        win.project.notes.clear()
        warned_empty = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: warned_empty.append(True))
        assert win._save_to_path(str(out_txt)) is False
        assert warned_empty == [True]
    finally:
        win.project.modified = False
        win.close()

    # 2. M3: Failed save with apply_drc_fixes=True must NOT mutate in-memory project
    bad_proj = SongProject(
        headers={"#TITLE": "M3", "#ARTIST": "T", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=6, pitch=0, text="A", line_index=0),
            Note(id=2, kind=":", start=4, duration=4, pitch=2, text=" B", line_index=0),  # overlaps note 1
        ],
        lines=[SongLine(index=0)],
    )
    orig_dur = bad_proj.notes[0].duration
    try:
        save_ultrastar_file(bad_proj, str(tmp_path / "no_such_dir" / "notes.txt"), apply_drc_fixes=True)
        assert False, "Expected OSError"
    except OSError:
        pass
    assert bad_proj.notes[0].duration == orig_dur

    # 3. M4: Round-trip preserves empty/duplicate headers, body comments, P2-only marker, and break before P2
    tricky = tmp_path / "tricky.txt"
    tricky_text = (
        "#TITLE:Tricky\n"
        "#ARTIST:Author\n"
        "#EDITION:\n"
        "#COMMENT:First\n"
        "#COMMENT:Second\n"
        "#BPM:200\n"
        "#GAP:0\n"
        "P2\n"
        "; custom body comment\n"
        ": 0 4 0 One\n"
        "- 8\n"
        "P1\n"
        ": 12 4 2 Two\n"
        "E\n"
    )
    tricky.write_text(tricky_text, encoding="utf-8")
    loaded_tricky = load_ultrastar_file(str(tricky))
    exported = loaded_tricky.export_ultrastar_text()
    assert "#EDITION:\n" in exported
    assert "#COMMENT:First\n" in exported and "#COMMENT:Second\n" in exported
    assert "; custom body comment\n" in exported
    assert exported.index("- 8\n") < exported.index("P1\n")

    p2_only = tmp_path / "p2_only.txt"
    p2_only.write_text("#TITLE:P2\n#ARTIST:A\n#BPM:200\n#GAP:0\nP2\n: 0 4 0 SoloP2\nE\n", encoding="utf-8")
    loaded_p2 = load_ultrastar_file(str(p2_only))
    assert "P2\n" in loaded_p2.export_ultrastar_text()

    # 4. M5: Pitch shift arrows and Inspector allow pitches outside -24..36
    high_proj = SongProject(
        headers={"#TITLE": "High", "#ARTIST": "A", "#BPM": "200", "#GAP": "0"},
        bpm=200.0,
        gap_ms=0.0,
        notes=[Note(id=1, kind=":", start=0, duration=4, pitch=44, text="Hi", line_index=0)],
        lines=[SongLine(index=0)],
    )
    hwin = SongEditorWindow(high_proj)
    try:
        hwin.roll.select_note(1)
        up_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(hwin.roll, up_ev)
        assert hwin.project.note_by_id(1).pitch == 45
        assert hwin.inspector.sp_pitch.value() == 45
    finally:
        hwin.project.modified = False
        hwin.close()

    # 5. M6 & M7: Coarse UI ticks at fast BPM + zero-length/overlapping notes still reach 10,000 pts
    fast_proj = SongProject(
        bpm=400.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=0, pitch=0, text="Zero", line_index=0),  # 0-len ignored
            Note(id=2, kind=":", start=0, duration=6, pitch=0, text="A", line_index=0),
            Note(id=3, kind=":", start=4, duration=4, pitch=0, text="B", line_index=0),     # overlaps beats 4..5
            Note(id=4, kind="*", start=12, duration=6, pitch=0, text="C", line_index=1),
        ],
        lines=[SongLine(index=0), SongLine(index=1, break_beat=10)],
    )
    sess = UsdxScoringSession(fast_proj, difficulty="medium")
    # Simulate coarse 50 ms UI ticks (jumping 2+ beats per tick at BPM 400!)
    for b in (0.2, 2.5, 5.1, 7.6):
        sess.record_sample(b, 0.0, True, is_playing=True)
    for b in (12.2, 14.8, 17.5):
        sess.record_sample(b, 0.0, True, is_playing=True)
    assert sess.snapshot().total_score == 10_000

    # 6. M8: Malformed line breaks never make a non-empty line invisible
    broken_proj = SongProject(
        bpm=200.0,
        gap_ms=0.0,
        notes=[
            Note(id=1, kind=":", start=0, duration=4, pitch=0, text="L1", line_index=0),
            Note(id=2, kind=":", start=10, duration=4, pitch=2, text="L2", line_index=1),
            Note(id=3, kind=":", start=20, duration=4, pitch=4, text="L3", line_index=2),
        ],
        lines=[
            SongLine(index=0),
            SongLine(index=1, break_beat=12),
            SongLine(index=2, break_beat=8),  # broken: earlier than line 1's break!
        ],
    )
    bwins = compute_usdx_line_windows(broken_proj)
    assert len(bwins) == 3
    for w in bwins:
        assert w.hide_beat > w.show_beat
    cur_l2, _, _ = resolve_usdx_line_at_beat(bwins, 13.0)
    assert cur_l2 is bwins[1]


def test_gui_smoke_test_mode_and_check_exe_qt_verification(qapp, monkeypatch):
    """Verify ULTRASTAR_PITCH_GUI_SMOKE_TEST=1 exits 0 cleanly and check_exe.py validates Qt + miniaudio."""
    import importlib.util
    import os
    from pathlib import Path

    from ultrastar_pitch.editor.window import launch_editor

    # 1. Real launch_editor smoke test path used by build.yml for .exe and .AppImage
    monkeypatch.setenv("ULTRASTAR_PITCH_GUI_SMOKE_TEST", "1")
    assert launch_editor() == 0

    # 2. Validate .github/scripts/check_exe.py qt_gui_and_audio() helper against mock Linux/Windows builds
    check_exe_path = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "check_exe.py"
    if check_exe_path.is_file():
        spec = importlib.util.spec_from_file_location("check_exe_mod", str(check_exe_path))
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except ImportError:
            # PyInstaller not installed in minimal test env
            return

        class _FakeBuild:
            def __init__(self, entries):
                self.entries = {e: e for e in entries}

        good_entries = (
            [
                "PySide6/QtWidgets.pyd",
                "PySide6/plugins/platforms/qwindows.dll",
                "_miniaudio.pyd",
                "_cffi_backend.cp314-win_amd64.pyd",
            ]
            if mod.WINDOWS
            else [
                "PySide6/QtWidgets.abi3.so",
                "PySide6/Qt/plugins/platforms/libqxcb.so",
                "PySide6/Qt/plugins/platforms/libqoffscreen.so",
                "_miniaudio.abi3.so",
                "_cffi_backend.cpython-313-x86_64-linux-gnu.so",
            ]
        )
        results = mod.qt_gui_and_audio(_FakeBuild(good_entries), {"ultrastar_pitch.editor.window"})
        assert all(ok for ok, _desc in results), results

        bad_entries = good_entries + ["_tcl_data/init.tcl"]
        bad_results = mod.qt_gui_and_audio(_FakeBuild(bad_entries), set())
        assert not all(ok for ok, _desc in bad_results)
