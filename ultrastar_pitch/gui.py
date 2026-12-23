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
from .model_download import MODELS, describe_obsolete, download_models, obsolete_files, remove_files
from .model_files import user_model_dir
from . import note_hygiene

# The windows use the grid layout: the cells take the sizes of the texts in the fonts of the system, which differ
# between windows, linux and macOS (and with the screen scaling), so no text is cut off. Widths of entries in
# characters, gaps in pixels.
ENTRY_WIDTH = 50
GAP = 10
MAX_LYRICS_LINES = 6            # left out, added and uncertain lines of the lyrics in a message, of each kind


def status_label(parent: tk.Misc) -> tk.Label:
    """ a label for changing status texts: it takes the width of its grid cell instead of the width of its text (a
        long text does not widen the window) and wraps a text that is longer than the cell """
    label = tk.Label(parent, text="", width=1, anchor="w", justify="left")

    def wrap(event):
        border = sum(label.winfo_pixels(label.cget(name)) for name in ("borderwidth", "highlightthickness", "padx"))
        label.configure(wraplength=max(1, event.width - 2 * border))

    label.bind("<Configure>", wrap)
    return label


class Gui(tk.Frame):
    """ basic graphical interface for user interaction """

    def __init__(self, detection_pipeline: DetectionPipeline, root: tk.Tk = None):
        """ configure gui widgets for the main application window """
        root = root or tk.Tk()
        tk.Frame.__init__(self, root, padx=GAP, pady=GAP)
        self.root = root
        self.detection_pipeline = detection_pipeline
        # messages from the worker thread (progress text or the final result)
        self._events = queue.Queue()
        self._worker = None
        # build window
        root.title("ultrastar_pitch")
        # set icon depending on os and execution method
        if getattr(sys, "frozen", False):
            icon_path = sys._MEIPASS
        else:
            icon_path = os.path.join(os.path.dirname(__file__), "binaries")
        if sys.platform == "win32":
            root.iconbitmap(os.path.join(icon_path, "icon.ico"))
        else:
            root.iconphoto(True, tk.PhotoImage(file=os.path.join(icon_path, "icon.png")))
        # grid: labels in column 0, entries in column 1 (takes the extra width of a larger window), "..." in column 2
        self.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        # note file: path, buttons and status
        tk.Label(self, text="notes.txt:").grid(row=0, column=0, sticky="w", padx=(0, GAP))
        self.path_txt = tk.Entry(self, width=ENTRY_WIDTH)
        self.path_txt.insert(0, "notes.txt")
        self.path_txt.bind("<Return>", (lambda event: self.predict_pitches()))
        self.path_txt.grid(row=0, column=1, sticky="ew")
        self.path_txt.focus()
        # load and run buttons
        buttons = tk.Frame(self)
        buttons.grid(row=1, column=1, columnspan=2, sticky="w", pady=(GAP // 2, 0))
        load_btn = tk.Button(buttons, text="Load", command=self.load_notes)
        # check the note file only (no pitch detection), see note_hygiene.py
        self.check_btn = tk.Button(buttons, text="Check", command=self.check_notes)
        self.run_btn = tk.Button(buttons, text="Run", command=self.predict_pitches)
        # automatic timing: a new note file from an audio file and its lyrics (own dialog)
        self.lyrics_btn = tk.Button(buttons, text="Create from lyrics...", command=self.open_lyrics_dialog)
        for column, button in enumerate((load_btn, self.check_btn, self.run_btn, self.lyrics_btn)):
            button.grid(row=0, column=column, sticky="ew", padx=(0, GAP))
        buttons.columnconfigure((0, 1, 2), uniform="buttons")   # Load, Check and Run equally wide
        self.done_lbl = status_label(self)
        self.done_lbl.grid(row=2, column=1, columnspan=2, sticky="ew", pady=(GAP // 2, 0))
        # options in a grid of their own (the checkbuttons are wider than the labels of column 0)
        options = tk.Frame(self)
        options.grid(row=3, column=0, columnspan=3, sticky="w", pady=GAP)
        # postprocessing checkbutton
        self.postproc_chk_state = tk.BooleanVar()
        self.postproc_chk_state.set(True)
        postproc_chk = tk.Checkbutton(
            options, text="Enable Postprocessing", variable=self.postproc_chk_state
        )
        postproc_chk.grid(row=0, column=0, sticky="w", padx=(0, GAP))
        # timing correction checkbutton (needs RMVPE)
        self.timing_chk_state = tk.BooleanVar()
        self.timing_chk_state.set(detection_pipeline.correct_timing)
        timing_chk = tk.Checkbutton(
            options, text="Correct timing for the analysis (RMVPE)", variable=self.timing_chk_state
        )
        timing_chk.grid(row=0, column=1, sticky="w")
        # vocal separation: checkbutton (the model path is below)
        self.separate_chk_state = tk.BooleanVar()
        self.separate_chk_state.set(False)
        separate_chk = tk.Checkbutton(
            options, text="Separate vocals first (slow, result is saved as vocals.wav)",
            variable=self.separate_chk_state,
        )
        separate_chk.grid(row=1, column=0, columnspan=2, sticky="w")
        # note file hygiene (note_hygiene.py): fixes of the written file and the style report, in equally wide
        # columns
        hygiene = tk.Frame(options)
        hygiene.grid(row=2, column=0, columnspan=2, sticky="w")
        hygiene.columnconfigure((0, 1, 2, 3), uniform="hygiene")
        self.fix_chk_states = {}
        for i, (name, text) in enumerate((
            ("structure", "Fix structure"),
            ("linebreaks", "Fix line breaks"),
            ("whitespace", "Fix spaces"),
        )):
            state = tk.BooleanVar()
            state.set(name in detection_pipeline.fixes)
            tk.Checkbutton(hygiene, text=text, variable=state).grid(row=0, column=i, sticky="w", padx=(0, GAP))
            self.fix_chk_states[name] = state
        self.style_chk_state = tk.BooleanVar()
        self.style_chk_state.set(detection_pipeline.style_check)
        tk.Checkbutton(hygiene, text="Style hints", variable=self.style_chk_state).grid(row=0, column=3, sticky="w",
                                                                                         padx=(0, GAP))
        # vocal separation model
        model_lbl = tk.Label(self, text="Separation model:")
        model_lbl.grid(row=4, column=0, sticky="w", padx=(0, GAP))
        self.model_txt = tk.Entry(self, width=ENTRY_WIDTH)
        self.model_txt.insert(0, detection_pipeline.vocal_model or default_model_path() or "")
        self.model_txt.grid(row=4, column=1, sticky="ew")
        model_btn = tk.Button(self, text="...", command=self.load_model)
        model_btn.grid(row=4, column=2, padx=(GAP // 2, 0), pady=2)
        # RMVPE pitch model (optional, combined with the built-in classifier)
        rmvpe_lbl = tk.Label(self, text="RMVPE model:")
        rmvpe_lbl.grid(row=5, column=0, sticky="w", padx=(0, GAP))
        self.rmvpe_txt = tk.Entry(self, width=ENTRY_WIDTH)
        self.rmvpe_txt.insert(0, detection_pipeline.rmvpe_model or default_rmvpe_path() or "")
        self.rmvpe_txt.grid(row=5, column=1, sticky="ew")
        rmvpe_btn = tk.Button(self, text="...", command=self.load_rmvpe)
        rmvpe_btn.grid(row=5, column=2, padx=(GAP // 2, 0), pady=2)
        # download of the optional models into the user data folder
        size = sum(f.size for files in MODELS.values() for f in files) / 1e6
        self.download_btn = tk.Button(self, text="Download models ({0:.0f} MB)".format(size), command=self.download)
        self.download_btn.grid(row=6, column=1, sticky="w", pady=(GAP // 2, 0))
        # the window opens at the size of its content; it can grow (the entries get wider), but not shrink below it
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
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
                self._events.put(("downloaded", (paths, obsolete_files())))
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
                    self._offer_removal(payload[1])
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

    def _offer_removal(self, files):
        """ after a download: ask whether the model files that this version no longer needs (files of earlier
            versions, interrupted downloads) are deleted; the default answer is no """
        if not files:
            return
        lines, note = describe_obsolete(files)
        detail = "\n".join("- " + line for line in lines)
        if note:
            detail += "\n\nNote: " + note + "."
        detail += "\n\nFolder: " + user_model_dir()
        if not messagebox.askyesno("Old model files", "Delete the model files that this version no longer needs?",
                                   detail=detail, default=messagebox.NO):
            return
        failures = remove_files([path for path, _ in files])
        failed = {path for path, _ in failures}
        freed = sum(size for path, size in files if path not in failed)
        self.done_lbl.configure(text="models downloaded, old files deleted ({0:.0f} MB freed)".format(freed / 1e6))
        if failures:
            messagebox.showwarning("Old model files", "Could not delete:\n" + "\n".join(
                "- {0}: {1}".format(path, error) for path, error in failures))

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
        tk.Toplevel.__init__(self, gui.root, padx=GAP, pady=GAP)
        self.gui = gui
        self.title("Create note file from lyrics")
        self.resizable(False, False)
        self._events = queue.Queue()
        self._auto = {"artist": "", "title": "", "output": ""}   # values filled in from the audio file name
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._running = False
        # grid as in the main window: labels, entries, "..." buttons for the files
        self.entries = {}
        for row, (label, key, browse) in enumerate((
            ("Audio file:", "audio", True),
            ("Lyrics file:", "lyrics", True),
            ("Language:", None, False),
            ("Artist:", "artist", False),
            ("Title:", "title", False),
            ("Output:", "output", True),
        )):
            tk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=(0, GAP))
            if key is None:
                continue
            entry = tk.Entry(self, width=ENTRY_WIDTH)
            entry.grid(row=row, column=1, sticky="ew")
            self.entries[key] = entry
            if browse:
                tk.Button(self, text="...", command=lambda k=key: self.browse(k)).grid(
                    row=row, column=2, padx=(GAP // 2, 0), pady=2)
        self.rowconfigure(tuple(range(7)), uniform="rows")    # equally high rows, also those without a button
        self.exact_chk_state = tk.BooleanVar(value=False)
        tk.Checkbutton(self, text="Lyrics are exact (leave no line out, add no repeats)",
                       variable=self.exact_chk_state).grid(row=6, column=1, sticky="w")
        self.language = tk.StringVar(value="en")
        languages = tk.Frame(self)
        languages.grid(row=2, column=1, sticky="w")
        tk.Radiobutton(languages, text="English", variable=self.language, value="en").grid(row=0, column=0)
        tk.Radiobutton(languages, text="German", variable=self.language, value="de").grid(row=0, column=1,
                                                                                            padx=(GAP, 0))
        # create button and status
        bottom = tk.Frame(self)
        bottom.grid(row=7, column=1, columnspan=2, sticky="ew", pady=(GAP, 0))
        bottom.columnconfigure(1, weight=1)
        self.create_btn = tk.Button(bottom, text="Create", command=self.create)
        self.create_btn.grid(row=0, column=0, sticky="w", padx=(0, GAP))
        self.status_lbl = status_label(bottom)
        self.status_lbl.grid(row=0, column=1, sticky="ew")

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
        timing = TimingPipeline(vocal_model=pipe.vocal_model, rmvpe_model=pipe.rmvpe_model,
                                exact_lyrics=self.exact_chk_state.get(), cache=True)
        missing = timing.missing_models()
        if missing:
            messagebox.showerror("models missing", "the automatic timing needs these models: {0}\n\nUse "
                                 "\"Download models\" in the main window.".format(", ".join(missing)), parent=self)
            return
        text = read_lyrics_file(values["lyrics"])
        language = self.language.get()                  # the worker thread must not read the widgets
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
                result = timing.create(values["audio"], text, language, values["artist"], values["title"], output,
                                       detection_pipeline=pipe, postproc=postproc, progress=progress, status=status)
                self._events.put(("done", (output, result)))
            except Exception as err:  # reported in the gui thread
                self._events.put(("error", err))

        self.gui._worker = threading.Thread(target=work, daemon=True)
        self.gui._worker.start()
        self.after(100, self._poll_events)

    def _poll_events(self):
        from .timing_pipeline import lyrics_report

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
                    report = lyrics_report(result, limit=MAX_LYRICS_LINES)
                    if result.left_out or result.added or result.uncertain:
                        report += ["", "To correct a line, write its start in front of it in the lyrics file "
                                       "(\"@1:15 the text of the line\") and create the file again. This is much "
                                       "faster than the first time."]
                    messagebox.showinfo("done", "wrote {0}\n{1} lines, {2} notes ({3} golden)\n\nThe note file names "
                                        "the audio file (#MP3), keep it next to it.{4}".format(
                                            output, len({n["line"] for n in result.notes}), len(result.notes),
                                            golden, "\n\n" + "\n".join(report) if report else ""), parent=self)
                else:
                    self.status_lbl.configure(text="failed!")
                    Gui._show_error(payload)
                return
        except queue.Empty:
            pass
        self.after(100, self._poll_events)
