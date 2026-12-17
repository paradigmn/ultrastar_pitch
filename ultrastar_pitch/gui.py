#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          gui.py
@brief         gui implementation for ultrastar-pitch
@author        paradigm
"""

import os
import sys
import queue
import threading
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from subprocess import CalledProcessError
import logging

from .detection_pipeline import DetectionPipeline, check_note_file
from .vocal_separator import default_model_path
from .rmvpe import default_model_path as default_rmvpe_path
from .model_download import MODELS, download_models
from . import note_hygiene


class Gui(tk.Frame):
    """ basic graphical interface for user interaction """

    def __init__(self, detection_pipeline: DetectionPipeline, root: tk.Tk = None):
        """ configure gui widgets for the main application window """
        root = root or tk.Tk()
        tk.Frame.__init__(self, root)
        self.root = root
        self.detection_pipeline = detection_pipeline
        # messages from the worker thread (progress text or the final result)
        self._events = queue.Queue()
        self._worker = None
        # build window
        root.title("ultrastar_pitch")
        root.geometry("600x385")
        # set icon depending on os and execution method
        if getattr(sys, "frozen", False):
            icon_path = sys._MEIPASS
        else:
            icon_path = os.path.join(os.path.dirname(__file__), "binaries")
        if sys.platform == "win32":
            root.iconbitmap(os.path.join(icon_path, "icon.ico"))
        else:
            root.iconphoto(True, tk.PhotoImage(file=os.path.join(icon_path, "icon.png")))
        # text labels
        path_lbl = tk.Label(root, text="notes.txt:")
        path_lbl.place(x=160, y=60)
        self.done_lbl = tk.Label(root, text="")
        self.done_lbl.place(x=160, y=150)
        # text field
        self.path_txt = tk.Entry(root)
        self.path_txt.insert(0, "notes.txt")
        self.path_txt.bind("<Return>", (lambda event: self.predict_pitches()))
        self.path_txt.place(width=275, x=160, y=80)
        self.path_txt.focus()
        # load and run buttons
        load_btn = tk.Button(root, text="Load", command=self.load_notes)
        load_btn.place(width=85, x=160, y=110)
        # check the note file only (no pitch detection), see note_hygiene.py
        self.check_btn = tk.Button(root, text="Check", command=self.check_notes)
        self.check_btn.place(width=85, x=255, y=110)
        self.run_btn = tk.Button(root, text="Run", command=self.predict_pitches)
        self.run_btn.place(width=85, x=350, y=110)
        # automatic timing: a new note file from an audio file and its lyrics (own dialog)
        self.lyrics_btn = tk.Button(root, text="Create from lyrics...", command=self.open_lyrics_dialog)
        self.lyrics_btn.place(width=145, x=445, y=110)
        # postprocessing checkbutton
        self.postproc_chk_state = tk.BooleanVar()
        self.postproc_chk_state.set(True)
        postproc_chk = tk.Checkbutton(
            root, text="Enable Postprocessing", var=self.postproc_chk_state
        )
        postproc_chk.place(x=10, y=200)
        # timing correction checkbutton (needs RMVPE)
        self.timing_chk_state = tk.BooleanVar()
        self.timing_chk_state.set(detection_pipeline.correct_timing)
        timing_chk = tk.Checkbutton(
            root, text="Correct timing for the analysis (RMVPE)", var=self.timing_chk_state
        )
        timing_chk.place(x=230, y=200)
        # vocal separation: checkbutton and model path
        self.separate_chk_state = tk.BooleanVar()
        self.separate_chk_state.set(False)
        separate_chk = tk.Checkbutton(
            root, text="Separate vocals first (slow, result is saved as vocals.wav)",
            var=self.separate_chk_state,
        )
        separate_chk.place(x=10, y=225)
        # note file hygiene (note_hygiene.py): fixes of the written file and the style report
        self.fix_chk_states = {}
        for i, (name, text) in enumerate((
            ("structure", "Fix structure"),
            ("linebreaks", "Fix line breaks"),
            ("whitespace", "Fix spaces"),
        )):
            state = tk.BooleanVar()
            state.set(name in detection_pipeline.fixes)
            tk.Checkbutton(root, text=text, var=state).place(x=10 + 125 * i, y=250)
            self.fix_chk_states[name] = state
        self.style_chk_state = tk.BooleanVar()
        self.style_chk_state.set(detection_pipeline.style_check)
        tk.Checkbutton(root, text="Style hints", var=self.style_chk_state).place(x=385, y=250)
        model_lbl = tk.Label(root, text="Separation model:")
        model_lbl.place(x=10, y=280)
        self.model_txt = tk.Entry(root)
        self.model_txt.insert(0, detection_pipeline.vocal_model or default_model_path() or "")
        self.model_txt.place(width=350, x=130, y=280)
        model_btn = tk.Button(root, text="...", command=self.load_model)
        model_btn.place(width=30, x=485, y=278)
        # RMVPE pitch model (optional, combined with the built-in classifier)
        rmvpe_lbl = tk.Label(root, text="RMVPE model:")
        rmvpe_lbl.place(x=10, y=310)
        self.rmvpe_txt = tk.Entry(root)
        self.rmvpe_txt.insert(0, detection_pipeline.rmvpe_model or default_rmvpe_path() or "")
        self.rmvpe_txt.place(width=350, x=130, y=310)
        rmvpe_btn = tk.Button(root, text="...", command=self.load_rmvpe)
        rmvpe_btn.place(width=30, x=485, y=308)
        # download of the optional models into the user data folder
        size = sum(f.size for files in MODELS.values() for f in files) / 1e6
        self.download_btn = tk.Button(root, text="Download models ({0:.0f} MB)".format(size), command=self.download)
        self.download_btn.place(width=200, x=130, y=343)
        root.mainloop()

    def load_notes(self):
        """ callback for load button, load a project notes.txt with a filedialog """
        self.done_lbl.configure(text="")
        note_file = filedialog.askopenfile(
            filetypes=(("Text files", "*.txt"), ("all files", "*.*"))
        )
        if note_file is None:
            return
        self.path_txt.delete(0, tk.END)
        self.path_txt.insert(0, note_file.name)

    def load_model(self):
        """ callback for the model button, choose the vocal separation model """
        model_file = filedialog.askopenfile(
            filetypes=(("ONNX models", "*.onnx"), ("all files", "*.*"))
        )
        if model_file is None:
            return
        self.model_txt.delete(0, tk.END)
        self.model_txt.insert(0, model_file.name)

    def load_rmvpe(self):
        """ callback for the RMVPE button, choose the pitch model """
        model_file = filedialog.askopenfile(
            filetypes=(("ONNX models", "*.onnx"), ("all files", "*.*"))
        )
        if model_file is None:
            return
        self.rmvpe_txt.delete(0, tk.END)
        self.rmvpe_txt.insert(0, model_file.name)

    def download(self):
        """ callback for the download button, loads both optional models in a worker thread """
        if self._worker is not None and self._worker.is_alive():
            return
        self.download_btn.configure(state=tk.DISABLED)
        self.run_btn.configure(state=tk.DISABLED)

        def progress(file_name: str, done: int, total: int):
            self._events.put(("progress", "{0}: {1:.0f} / {2:.0f} MB".format(file_name, done / 1e6, total / 1e6)))

        def work():
            try:
                paths = download_models(sorted(MODELS), progress=progress)
                self._events.put(("downloaded", paths))
            except Exception as err:  # reported in the gui thread
                self._events.put(("error", err))

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()
        self.root.after(100, self._poll_events)

    def check_notes(self):
        """ callback for the check button: the note file hygiene without the pitch detection (takes a
            fraction of a second), with fixes a fixed copy <name>_fixed.txt is written """
        if self._worker is not None and self._worker.is_alive():
            return
        fixes = tuple(name for name in note_hygiene.FIXES if self.fix_chk_states[name].get())
        style = self.style_chk_state.get()
        result = check_note_file(self.path_txt.get(), style=style, fixes=fixes)
        lines = result.report()
        if result.error:
            self.done_lbl.configure(text="check: the file can't be read")
        else:
            self.done_lbl.configure(text="check: {0}".format(
                "problems found" if result.has_errors or result.parser_warnings else "no problems found"))
        text = "\n".join("- " + line for line in lines) or "no problems found"
        if style and not result.error and not any(i.severity == note_hygiene.STYLE for i in result.issues):
            text += "\n- style: no hints"
        if result.has_errors or result.parser_warnings or result.write_error:
            messagebox.showwarning("check the note file", text)
        else:
            messagebox.showinfo("check the note file", text)

    def busy(self) -> bool:
        """ True while a worker thread (pitch detection, timing or download) runs """
        return self._worker is not None and self._worker.is_alive()

    def apply_settings(self):
        """ the settings of the main window into the detection pipeline """
        self.detection_pipeline.vocal_model = self.model_txt.get().strip() or None
        self.detection_pipeline.rmvpe_model = self.rmvpe_txt.get().strip() or None
        self.detection_pipeline.correct_timing = self.timing_chk_state.get()
        self.detection_pipeline.fixes = tuple(name for name in note_hygiene.FIXES if self.fix_chk_states[name].get())
        self.detection_pipeline.style_check = self.style_chk_state.get()

    def open_lyrics_dialog(self):
        """ callback for the lyrics button: the dialog of the automatic timing """
        LyricsDialog(self)

    def predict_pitches(self):
        """ callback for run button, predicts new pitches in a worker thread (the separation
            takes minutes) and generates a new notes.txt """
        if self._worker is not None and self._worker.is_alive():
            return
        notes_org = self.path_txt.get()
        notes_new = os.path.join(os.path.dirname(notes_org), "notes_new.txt")
        postproc = self.postproc_chk_state.get()
        separate = self.separate_chk_state.get()
        self.apply_settings()
        logging.debug("predicting file: %s", notes_org)
        logging.debug("postprocessing: %s, separate vocals: %s", postproc, separate)
        self.done_lbl.configure(text="working ...")
        self.run_btn.configure(state=tk.DISABLED)

        def progress(done: int, total: int):
            self._events.put(("progress", "separating vocals: chunk {0}/{1}".format(done, total)))

        def work():
            try:
                self.detection_pipeline.transform(
                    notes_org, notes_new, postproc, separate_vocals=separate, progress=progress
                )
                self._events.put(("done", None))
            except Exception as err:  # reported in the gui thread
                self._events.put(("error", err))

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()
        self.root.after(100, self._poll_events)

    def _poll_events(self):
        """ show the messages of the worker thread (tk is not thread safe) """
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "progress":
                    self.done_lbl.configure(text=payload)
                elif kind == "downloaded":
                    self.done_lbl.configure(text="models downloaded")
                    self.download_btn.configure(state=tk.NORMAL)
                    self.run_btn.configure(state=tk.NORMAL)
                    self.rmvpe_txt.delete(0, tk.END)
                    self.rmvpe_txt.insert(0, default_rmvpe_path() or "")
                    self.model_txt.delete(0, tk.END)
                    self.model_txt.insert(0, default_model_path() or "")
                    return
                elif kind == "done":
                    timing = self.detection_pipeline.last_timing
                    shift = ", timing {0:+.0f} ms".format(1000 * timing.applied_s) if timing and timing.applied_s else ""
                    self.done_lbl.configure(text="done! ({0}, {1}{2})".format(
                        self.detection_pipeline.last_models, self.detection_pipeline.last_sources, shift))
                    self.run_btn.configure(state=tk.NORMAL)
                    logging.info("predicted pitches successfully!")
                    self._show_report(timing)
                    return
                else:
                    self.done_lbl.configure(text="failed!")
                    self.run_btn.configure(state=tk.NORMAL)
                    self.download_btn.configure(state=tk.NORMAL)
                    self._show_error(payload)
                    return
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _show_report(self, timing):
        """ warnings of the timing check and the note file hygiene, style hints and fixes """
        pipe = self.detection_pipeline
        warnings = list(timing.warnings) if timing else []
        errors = note_hygiene.summarize(pipe.last_hygiene, note_hygiene.ERROR, pipe.fixes)
        if errors:
            warnings.append("note file:\n- " + "\n- ".join(errors))
        notes = []
        if pipe.style_check:
            hints = note_hygiene.summarize(pipe.last_hygiene, note_hygiene.STYLE, pipe.fixes)
            notes.append("style hints:\n- " + "\n- ".join(hints) if hints else "style hints: none")
        if pipe.last_fixes:
            notes.append("fixed in notes_new.txt:\n- " + "\n- ".join(
                "{0} {1}".format(count, what) for what, count in pipe.last_fixes.items()))
        if warnings:
            messagebox.showwarning("check the song", "\n\n".join(warnings + notes))
        elif notes:
            messagebox.showinfo("note file", "\n\n".join(notes))

    @staticmethod
    def _show_error(err: Exception):
        if isinstance(err, KeyError):
            logging.error("input file error: %s", err)
            messagebox.showerror("error", "invalid input file!\n" + str(err))
        elif isinstance(err, CalledProcessError):
            logging.error("audio file error: %s", err)
            messagebox.showerror("error", "invalid audio file!\n" + str(err))
        else:
            logging.error("error: %s", err)
            messagebox.showerror("error", str(err))


class LyricsDialog(tk.Toplevel):
    """ automatic timing: a complete note file from an audio file and its lyrics (timing_pipeline.py); the
        settings of the main window (models, postprocessing, timing correction, fixes) are used for the pitches """

    def __init__(self, gui: Gui):
        tk.Toplevel.__init__(self, gui.root)
        self.gui = gui
        self.title("Create note file from lyrics")
        self.geometry("580x300")
        self.resizable(False, False)
        self._events = queue.Queue()
        self._auto = {"artist": "", "title": "", "output": ""}   # values filled in from the audio file name
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._running = False
        self.entries = {}
        for i, (label, key) in enumerate((("Audio file:", "audio"), ("Lyrics file:", "lyrics"))):
            tk.Label(self, text=label).place(x=10, y=15 + 35 * i)
            entry = tk.Entry(self)
            entry.place(width=380, x=110, y=15 + 35 * i)
            self.entries[key] = entry
            tk.Button(self, text="...", command=lambda k=key: self.browse(k)).place(width=30, x=500, y=12 + 35 * i)
        tk.Label(self, text="Language:").place(x=10, y=85)
        self.language = tk.StringVar(value="en")
        tk.Radiobutton(self, text="English", variable=self.language, value="en").place(x=110, y=85)
        tk.Radiobutton(self, text="German", variable=self.language, value="de").place(x=200, y=85)
        for i, (label, key) in enumerate((("Artist:", "artist"), ("Title:", "title"))):
            tk.Label(self, text=label).place(x=10, y=120 + 35 * i)
            entry = tk.Entry(self)
            entry.place(width=380, x=110, y=120 + 35 * i)
            self.entries[key] = entry
        tk.Label(self, text="Output:").place(x=10, y=190)
        entry = tk.Entry(self)
        entry.place(width=380, x=110, y=190)
        self.entries["output"] = entry
        tk.Button(self, text="...", command=lambda: self.browse("output")).place(width=30, x=500, y=187)
        self.create_btn = tk.Button(self, text="Create", command=self.create)
        self.create_btn.place(width=85, x=110, y=230)
        self.status_lbl = tk.Label(self, text="", anchor="w", justify="left")
        self.status_lbl.place(width=360, x=205, y=233)

    def close(self):
        """ the window stays open while its note file is made (the worker reports to it) """
        if self._running:
            messagebox.showinfo("busy", "wait until the note file is written", parent=self)
            return
        self.destroy()

    def _set(self, key: str, value: str, auto: bool = False):
        entry = self.entries[key]
        if auto and entry.get() not in ("", self._auto.get(key, "")):
            return                                      # typed by the user, keep it
        entry.delete(0, tk.END)
        entry.insert(0, value)
        if auto:
            self._auto[key] = value

    def browse(self, key: str):
        """ file dialogs; the audio file fills in artist, title (from "Artist - Title.ext") and the output """
        if key == "output":
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".txt",
                                                filetypes=(("Text files", "*.txt"), ("all files", "*.*")))
        elif key == "lyrics":
            path = filedialog.askopenfilename(parent=self, filetypes=(("Text files", "*.txt"), ("all files", "*.*")))
        else:
            path = filedialog.askopenfilename(parent=self, filetypes=(
                ("Audio files", "*.mp3 *.ogg *.opus *.m4a *.flac *.wav"), ("all files", "*.*")))
        if not path:
            return
        self._set(key, path)
        if key == "audio":
            stem = os.path.splitext(os.path.basename(path))[0]
            parts = stem.split(" - ", 1)
            if len(parts) == 2:
                self._set("artist", parts[0].strip(), auto=True)
                self._set("title", parts[1].strip(), auto=True)
            self._set("output", os.path.splitext(path)[0] + ".txt", auto=True)

    def create(self):
        """ callback for the create button: checks the input, then the timing in a worker thread """
        from .lyrics import read_lyrics_file
        from .timing_pipeline import TimingPipeline

        if self.gui.busy():
            messagebox.showinfo("busy", "wait until the running job is finished", parent=self)
            return
        values = {key: entry.get().strip() for key, entry in self.entries.items()}
        if not os.path.isfile(values["audio"]):
            messagebox.showerror("error", "choose the audio file", parent=self)
            return
        if not os.path.isfile(values["lyrics"]):
            messagebox.showerror("error", "choose the lyrics file (plain text, one line per sung phrase)", parent=self)
            return
        if not values["artist"] or not values["title"]:
            messagebox.showerror("error", "enter artist and title", parent=self)
            return
        output = values["output"] or os.path.splitext(values["audio"])[0] + ".txt"
        if os.path.exists(output) and not messagebox.askyesno(
                "overwrite?", "{0} exists. Overwrite it?".format(output), parent=self):
            return
        self.gui.apply_settings()
        pipe = self.gui.detection_pipeline
        timing = TimingPipeline(vocal_model=pipe.vocal_model, rmvpe_model=pipe.rmvpe_model)
        missing = timing.missing_models()
        if missing:
            messagebox.showerror("models missing", "the automatic timing needs these models: {0}\n\nUse "
                                 "\"Download models\" in the main window.".format(", ".join(missing)), parent=self)
            return
        text = read_lyrics_file(values["lyrics"])
        postproc = self.gui.postproc_chk_state.get()
        self.create_btn.configure(state=tk.DISABLED)
        self.status_lbl.configure(text="working ...")
        self._running = True

        def progress(done: int, total: int):
            self._events.put(("progress", "separating the vocals: chunk {0}/{1}".format(done, total)))

        def status(text_: str):
            self._events.put(("progress", text_))

        def work():
            try:
                result = timing.create(values["audio"], text, self.language.get(), values["artist"],
                                       values["title"], output, detection_pipeline=pipe, postproc=postproc,
                                       progress=progress, status=status)
                self._events.put(("done", (output, result)))
            except Exception as err:  # reported in the gui thread
                self._events.put(("error", err))

        self.gui._worker = threading.Thread(target=work, daemon=True)
        self.gui._worker.start()
        self.after(100, self._poll_events)

    def _poll_events(self):
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "progress":
                    self.status_lbl.configure(text=payload)
                    continue
                self.create_btn.configure(state=tk.NORMAL)
                self._running = False
                if kind == "done":
                    output, result = payload
                    golden = sum(n["kind"] in ("*", "G") for n in result.notes)
                    self.status_lbl.configure(text="done: {0} notes".format(len(result.notes)))
                    messagebox.showinfo("done", "wrote {0}\n{1} lines, {2} notes ({3} golden)\n\nThe note file names "
                                        "the audio file (#MP3), keep it next to it.".format(
                                            output, len({n["line"] for n in result.notes}), len(result.notes),
                                            golden), parent=self)
                else:
                    self.status_lbl.configure(text="failed!")
                    Gui._show_error(payload)
                return
        except queue.Empty:
            pass
        self.after(100, self._poll_events)
