"""Qt Song Editor (ultrastar_pitch/editor/) tests and headless CLI isolation checks."""

from __future__ import annotations

import builtins
import os
import sys

import pytest

from ultrastar_pitch import editor, ultrastar_pitch
from ultrastar_pitch.version import __version__


# --------------------------------------------------------------------------- #
# Headless / minimal CLI install checks (must pass even without [gui] extra)
# --------------------------------------------------------------------------- #

def test_importing_editor_package_is_lazy(monkeypatch):
    """Importing ultrastar_pitch.editor must not eagerly pull in PySide6."""
    sys.modules.pop("ultrastar_pitch.editor.window", None)
    real_import = builtins.__import__

    def block_pyside6(name, *args, **kwargs):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ImportError("No module named 'PySide6'", name="PySide6")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pyside6)
    with pytest.raises(editor.GuiDependencyError, match=r"ultrastar-pitch\[gui\]"):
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

    # Right inspector tabs include DRC (not Hygiene)
    drc_idx = win.inspector.indexOf(win.inspector._hygiene_tab)
    assert win.inspector.tabText(drc_idx).startswith("DRC (")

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
        # Auto-switched from Vocals -> Mix since only Mix exists
        assert win.transport._audio_source == "mix"
        assert win.roll._spectrum_cache.is_real_audio("mix")
    finally:
        win.project.modified = False
        win.close()
        qapp.processEvents()
