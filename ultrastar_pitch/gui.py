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
from tkinter import font as tkfont
from tkinter import messagebox
from tkinter import ttk
from subprocess import CalledProcessError
from typing import Callable, Dict, List, Optional
import logging

from .accept_new import NewFile, accept, find_new_files
from .detection_pipeline import NEW_FILE_NAME, DetectionPipeline, check_note_file
from .vocal_separator import default_model_path
from .rmvpe import default_model_path as default_rmvpe_path
from .model_download import (MODELS, describe_obsolete, download_models, is_installed, newer_model, obsolete_files,
                             remove_files)
from .model_files import user_model_dir
from .language_check import other_language
from .lyrics import LANGUAGE_NAMES
from .progress import Cancelled, Progress, Step
from .project_parser import ProjectParserError
from .song_folder import SongResult, Songs, detect_song, find_songs, problems, song_warnings, summary
from . import note_hygiene, webgpu, webgpu_check

# The windows use the grid layout: the cells take the sizes of the texts in the fonts of the system, which differ
# between windows, linux and macOS (and with the screen scaling), so no text is cut off. Widths of entries in
# characters, gaps in pixels.
PATH_WIDTH = 72                 # main window
TEXT_WIDTH = 90                 # dialog of the graphics card
ENTRY_WIDTH = 50                # lyrics dialog
LIST_WIDTH = 90
GAP = 10
MAX_LYRICS_LINES = 6            # left out, added and uncertain lines of the lyrics in a message, of each kind
POLL_MS = 100                   # how often a window looks for news of its job
STOP_TIMEOUT_S = 15             # so long a closed window waits for its job to clean up


def status_label(parent: tk.Misc) -> tk.Label:
    """ a label for changing status texts: it takes the width of its grid cell instead of the width of its text (a
        long text does not widen the window) and wraps a text that is longer than the cell """
    label = tk.Label(parent, text="", width=1, anchor="w", justify="left")

    def wrap(event):
        border = sum(label.winfo_pixels(label.cget(name)) for name in ("borderwidth", "highlightthickness", "padx"))
        label.configure(wraplength=max(1, event.width - 2 * border))

    label.bind("<Configure>", wrap)
    return label


class Job:
    """ work(progress) in a thread of its own. The window hears of it in its own thread (tk is not thread safe):
        show(text) while it runs, then end(kind, value) once: "done" and the result of work, "error" and the exception,
        or "cancelled" and None """

    def __init__(self, window: tk.Misc, work: Callable[[Progress], object], show: Callable[[str], None],
                 end: Callable[[str, object], None]):
        self._window, self._show, self._end = window, show, end
        self._events = queue.Queue()
        self._progress = Progress(lambda progress: self._events.put(("progress", progress.text())))

        def run():
            try:
                self._events.put(("done", work(self._progress)))
            except Cancelled:
                self._events.put(("cancelled", None))
            except Exception as err:  # shown by the window
                self._events.put(("error", err))

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        window.after(POLL_MS, self._poll)

    def _poll(self):
        try:
            while True:
                kind, value = self._events.get_nowait()
                if kind != "progress":
                    self._end(kind, value)
                    return
                if not self._progress.cancelled:
                    self._show(value)
        except queue.Empty:
            self._window.after(POLL_MS, self._poll)

    def cancel(self):
        """ the job ends with its current step or part of a step, usually within seconds """
        self._progress.cancel()
        self._show("stopping ...")

    def wait(self, seconds: float):
        """ until the job has ended, but not longer than this """
        self._thread.join(seconds)


class Gui(tk.Frame):
    """ basic graphical interface for user interaction """

    def __init__(self, detection_pipeline: DetectionPipeline, root: tk.Tk = None):
        """ configure gui widgets for the main application window """
        root = root or tk.Tk()
        tk.Frame.__init__(self, root, padx=GAP, pady=GAP)
        self.root = root
        self.detection_pipeline = detection_pipeline
        self.job = None  # type: Optional[Job]     # what runs (pitch detection, timing or download), one at a time
        # build window
        root.title("ultrastar_pitch")
        root.protocol("WM_DELETE_WINDOW", self.close)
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
        # note file or folder: path, buttons and status
        tk.Label(self, text="Note file or folder:").grid(row=0, column=0, sticky="w", padx=(0, GAP))
        self.path_txt = tk.Entry(self, width=PATH_WIDTH)
        self.path_txt.insert(0, "notes.txt")
        self.path_txt.bind("<Return>", (lambda event: self.predict_pitches()))
        self.path_txt.grid(row=0, column=1, sticky="ew")
        self.path_txt.focus()
        # load and run buttons
        buttons = tk.Frame(self)
        buttons.grid(row=1, column=1, columnspan=2, sticky="w", pady=(GAP // 2, 0))
        load_btn = tk.Button(buttons, text="Load", command=self.load_notes)
        folder_btn = tk.Button(buttons, text="Load folder", command=self.load_folder)
        # check the note file only (no pitch detection), see note_hygiene.py
        self.check_btn = tk.Button(buttons, text="Check", command=self.check_notes)
        self.run_btn = tk.Button(buttons, text="Run", command=self.predict_pitches)
        self.cancel_btn = tk.Button(buttons, text="Cancel", command=self.cancel, state=tk.DISABLED)
        for column, button in enumerate((load_btn, folder_btn, self.check_btn, self.run_btn, self.cancel_btn)):
            button.grid(row=0, column=column, sticky="ew", padx=(0, GAP))
        buttons.columnconfigure((0, 2, 3, 4), uniform="buttons")    # all but the long one equally wide
        # second row: automatic timing (a new note file from an audio file and its lyrics), and what comes after a run:
        # the new files take the place of the old ones
        self.lyrics_btn = tk.Button(buttons, text="Create from lyrics...", command=self.open_lyrics_dialog)
        self.lyrics_btn.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0, GAP), pady=(GAP // 2, 0))
        self.accept_btn = tk.Button(buttons, text="Accept new files...", command=self.accept_new)
        self.accept_btn.grid(row=1, column=2, columnspan=3, sticky="ew", padx=(0, GAP), pady=(GAP // 2, 0))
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
        self.model_txt = tk.Entry(self, width=PATH_WIDTH)
        self.model_txt.insert(0, detection_pipeline.vocal_model or default_model_path() or "")
        self.model_txt.grid(row=4, column=1, sticky="ew")
        model_btn = tk.Button(self, text="...", command=self.load_model)
        model_btn.grid(row=4, column=2, padx=(GAP // 2, 0), pady=2)
        # RMVPE pitch model (optional, combined with the built-in classifier)
        rmvpe_lbl = tk.Label(self, text="RMVPE model:")
        rmvpe_lbl.grid(row=5, column=0, sticky="w", padx=(0, GAP))
        self.rmvpe_txt = tk.Entry(self, width=PATH_WIDTH)
        self.rmvpe_txt.insert(0, detection_pipeline.rmvpe_model or default_rmvpe_path() or "")
        self.rmvpe_txt.grid(row=5, column=1, sticky="ew")
        rmvpe_btn = tk.Button(self, text="...", command=self.load_rmvpe)
        rmvpe_btn.grid(row=5, column=2, padx=(GAP // 2, 0), pady=2)
        # download of the optional models into the user data folder
        size = sum(f.size for files in MODELS.values() for f in files) / 1e6
        speed = tk.Frame(self)
        speed.grid(row=6, column=1, sticky="w", pady=(GAP // 2, 0))
        self.download_btn = tk.Button(speed, text="Download models ({0:.0f} MB)".format(size), command=self.download)
        self.download_btn.grid(row=0, column=0, padx=(0, GAP))
        # the graphics card (webgpu.py): test, or back to the CPU
        self.card_btn = tk.Button(speed, command=self.graphics_card)
        self.card_btn.grid(row=0, column=1)
        self._card_failure = None               # what the user was told about it
        self._show_card_state()
        newer = newer_model(self.model_txt.get())
        if newer:
            self.done_lbl.configure(text="\"Download models\" loads a newer separation model ({0:.0f} MB)".format(
                newer.size / 1e6))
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

    def load_folder(self):
        """ callback for the folder button, choose a folder with songs """
        self.done_lbl.configure(text="")
        folder = filedialog.askdirectory()
        if folder:
            self.path_txt.delete(0, tk.END)
            self.path_txt.insert(0, folder)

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

    # ----------------------------------------------------------------------- #
    # jobs
    # ----------------------------------------------------------------------- #
    def start(self, work: Callable[[Progress], object], done: Callable[[object], None],
              cancelled: Optional[Callable[[], None]] = None):
        """ work(progress) as the job of this window, afterwards done(result) or, if it was stopped, cancelled() """
        def end(kind: str, value: object):
            self.job = None
            for button in (self.run_btn, self.download_btn, self.card_btn):
                button.configure(state=tk.NORMAL)
            self.cancel_btn.configure(state=tk.DISABLED)
            if kind == "done":
                done(value)
            elif kind == "cancelled":
                self.done_lbl.configure(text="cancelled")
                if cancelled is not None:
                    cancelled()
            else:
                self.done_lbl.configure(text="failed!")
                self._show_error(value)
            self.report_card_failure()

        for button in (self.run_btn, self.download_btn, self.card_btn):
            button.configure(state=tk.DISABLED)
        self.cancel_btn.configure(state=tk.NORMAL)
        self.done_lbl.configure(text="working ...")
        self.job = Job(self.root, work, lambda text: self.done_lbl.configure(text=text), end)

    def busy(self, window: Optional[tk.Misc] = None) -> bool:
        """ True and a message in the window while a job runs, also that of the lyrics dialog: one at a time """
        if self.job is None:
            return False
        messagebox.showinfo("busy", "wait until the running job is finished", parent=window or self.root)
        return True                             # also if the job has ended while the message was open

    def cancel(self):
        """ callback for the cancel button """
        self.cancel_btn.configure(state=tk.DISABLED)
        self.job.cancel()

    def close(self):
        """ the window is closed: a running job is stopped first, so that it leaves no temporary files """
        if self.job is not None:
            self.job.cancel()
            self.root.withdraw()
            self.root.update_idletasks()
            self.job.wait(STOP_TIMEOUT_S)
        self.root.destroy()

    def download(self):
        """ callback for the download button, loads the optional models """
        if self.busy():
            return

        def work(progress: Progress):
            steps = {file.file_name: Step(file.file_name, file.size, file.size)
                     for name in sorted(MODELS) if not is_installed(name) for file in MODELS[name]}

            def loaded(file_name: str, done: int, total: int):
                if file_name not in steps:                          # was there already
                    return
                if progress.current != file_name:
                    progress.step(steps[file_name])
                progress.part(done, total)

            progress.plan(list(steps.values()))
            download_models(sorted(MODELS), progress=loaded)
            return obsolete_files()

        def done(obsolete):
            self.done_lbl.configure(text="models downloaded")
            self.rmvpe_txt.delete(0, tk.END)
            self.rmvpe_txt.insert(0, default_rmvpe_path() or "")
            self.model_txt.delete(0, tk.END)
            self.model_txt.insert(0, default_model_path() or "")
            self._show_card_state()
            self._offer_removal(obsolete)

        self.start(work, done)

    # ----------------------------------------------------------------------- #
    # graphics card
    # ----------------------------------------------------------------------- #
    def _card_models(self) -> Dict[str, str]:
        return webgpu_check.installed_models(self.model_txt.get().strip(), self.rmvpe_txt.get().strip())

    def _show_card_state(self):
        """ the button says what it does next """
        self.card_btn.configure(text={
            webgpu.ON: "Switch graphics card off", webgpu.CHANGED: "Test graphics card again...",
        }.get(webgpu.status(list(self._card_models().values())), "Test graphics card..."))

    def graphics_card(self):
        """ callback for the graphics card button: the test after a question, or back to the CPU """
        if self.busy():
            return
        self._show_card_state()                 # the paths of the models may have changed
        models = self._card_models()
        status = webgpu.status(list(models.values()))
        if status == webgpu.ON:
            if messagebox.askyesno("graphics card", "Let the CPU compute again?\n\nIn use: {0}. For the graphics card "
                                   "the test is needed again.".format(webgpu.tested_card())) and not self.busy():
                self.use_card(False)
            return
        problem = webgpu.unsupported() or (None if models else webgpu_check.NO_MODELS)
        if problem:
            messagebox.showinfo("graphics card", problem)
            return
        text, actions = webgpu_check.explanation(), {"Start the test": lambda: self._test_card(models)}
        if status == webgpu.CHANGED:
            text = webgpu_check.reason_to_repeat() + "\n\n" + text
            actions["Switch graphics card off"] = lambda: self.use_card(False)
        CardDialog(self, "Test the graphics card of this computer?", text, actions)

    def _test_card(self, models: Dict[str, str]):
        self.detection_pipeline.release_models()
        self.start(lambda progress: webgpu_check.run_test(models, progress), lambda result: self._show_test(result, models))

    def _show_test(self, result: webgpu_check.Result, models: Dict[str, str]):
        """ the test is done: what it means, and whether the graphics card is used """
        message = webgpu_check.describe(result)
        self.use_card(False)
        actions = {"Use the graphics card": lambda: self.use_card(True, result, models)} if message.question else {}
        CardDialog(self, message.heading, message.text, actions, recommended=message.recommended)

    def use_card(self, use: bool, result: Optional[webgpu_check.Result] = None, models: Optional[Dict[str, str]] = None):
        """ from now on the graphics card, as it was tested, or the CPU """
        try:
            if use:
                webgpu_check.switch_on(result, models)
            else:
                webgpu.switch_off()
        except OSError as err:
            self._show_error(err)
            return
        self.detection_pipeline.release_models()        # loaded again where they belong now
        self._card_failure = None
        self._show_card_state()
        self.done_lbl.configure(text="the graphics card computes the large models from now on" if use else "the CPU computes")

    def report_card_failure(self, parent: Optional[tk.Misc] = None):
        """ after a job: tell once that the graphics card has failed (the binaries show no log) """
        failure = webgpu.failure()
        self._show_card_state()
        if failure and failure != self._card_failure:
            self._card_failure = failure
            messagebox.showwarning("graphics card", "The graphics card has failed. The CPU has computed the rest, and it "
                                   "computes until the program is started again. If this happens more often, switch the "
                                   "graphics card off or test it again (button in the main window).\n\nMessage: " + failure,
                                   parent=parent or self.root)

    def check_notes(self):
        """ callback for the check button: the note file hygiene without the pitch detection (takes a
            fraction of a second), with fixes a fixed copy <name>_fixed.txt is written """
        if self.busy():
            return
        if os.path.isdir(self.path_txt.get()):
            messagebox.showinfo("check the note file", "Choose a single note file. A whole folder can only be checked "
                                "with the Python package, on the command line: ultrastar-pitch --check-only FOLDER")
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
        """ callback for run button: new pitches for the note file or for all note files of the folder """
        if self.busy():
            return
        path = self.path_txt.get()
        postproc = self.postproc_chk_state.get()
        separate = self.separate_chk_state.get()
        self.apply_settings()
        logging.debug("predicting: %s, postprocessing: %s, separate vocals: %s", path, postproc, separate)
        if os.path.isdir(path):
            if separate and not os.path.isfile(self.detection_pipeline.vocal_model or ""):      # every song would fail
                messagebox.showerror("model missing", "The separation model is missing. Choose it below or use "
                                     "\"Download models\".")
                return
            self.start(lambda progress: find_songs(path, progress),
                       lambda songs: self._predict_folder(path, songs, postproc, separate))
            self.done_lbl.configure(text="looking for note files ...")
            return
        notes_new = os.path.join(os.path.dirname(path), NEW_FILE_NAME)
        self.start(lambda progress: self.detection_pipeline.transform(
            path, notes_new, postproc, separate_vocals=separate, progress=progress, mark_title=True), self._show_result)

    def _show_result(self, _pitches):
        """ the pitch detection of a single song is done """
        timing = self.detection_pipeline.last_timing
        shift = ", timing {0:+.0f} ms".format(1000 * timing.applied_s) if timing and timing.applied_s else ""
        self.done_lbl.configure(text="done! ({0}, {1}{2})".format(
            self.detection_pipeline.last_models, self.detection_pipeline.last_sources, shift))
        logging.info("predicted pitches successfully!")
        self._show_report()

    def _predict_folder(self, folder: str, songs: Songs, postproc: bool, separate: bool):
        """ the note files of the folder are known: ask which of them, then the pitch detection one after the other """
        todo = self._choose_songs(songs)
        if not todo:
            self.done_lbl.configure(text="nothing to do")
            return
        if self.busy():                         # on windows a question blocks only its own window, not the lyrics dialog
            self.done_lbl.configure(text="not started")
            return
        results = []  # type: List[SongResult]

        def work(progress: Progress):
            for path in todo:
                progress.next_song(len(todo))
                results.append(detect_song(self.detection_pipeline, path, postproc, separate, progress))

        def show(state: str):
            self.done_lbl.configure(text=state + summary(results, len(todo)))
            lines = problems(results, folder)
            if lines:
                FolderReport(self.root, lines)

        self.start(work, lambda _: show("done! "), lambda: show("cancelled, "))

    @staticmethod
    def _choose_songs(songs: Songs) -> List[str]:
        """ how many note files were found, and whether those with a new file are computed again """
        if not songs.files:
            messagebox.showinfo("folder", "There are no note files in this folder.")
            return []
        text = ("Note files found: {0}. The new ones are written next to them as <name>_new.txt, with \"(new)\" behind "
                "the title.").format(len(songs.files))
        have = len(songs.files) - len(songs.missing)
        if not have:
            return songs.files if messagebox.askokcancel("folder", text + "\n\nStart?") else []
        again = messagebox.askyesnocancel("folder", text + "\n\nSongs that have a new note file already, or one that was "
                                          "accepted: {0}. Compute them again as well?".format(have))
        return [] if again is None else songs.files if again else songs.missing

    def accept_new(self):
        """ callback for the accept button: looks for the new files of the song or of the folder, then a window to
            choose from """
        if self.busy():
            return
        path = self.path_txt.get()
        if not os.path.exists(path):
            messagebox.showerror("error", "There is no such file or folder:\n" + path)
            return
        self.start(lambda progress: find_new_files(path, progress=progress),
                   lambda found: self._show_new_files(path, found))
        self.done_lbl.configure(text="looking for new files ...")

    def _show_new_files(self, path: str, found: List[NewFile]):
        self.done_lbl.configure(text="new files found: {0}".format(len(found)))
        if found:
            AcceptDialog(self, path if os.path.isdir(path) else os.path.dirname(path) or ".", found)
        else:
            messagebox.showinfo("accept new files", "There is no new note file here (<name>_new.txt or "
                                "notes_new.txt).")

    def accept_files(self, files: List[NewFile], folder: str):
        """ the chosen new files take the place of the old ones """
        accepted, failed = [], []

        def work(progress: Progress):
            step = Step("accepting the new files", 1.0, 1.0)
            progress.plan([step])
            progress.step(step)
            for number, new in enumerate(files):
                progress.part(number, len(files))
                try:
                    accepted.append(accept(new))
                except ProjectParserError as err:
                    failed.append("{0}\n  - {1}".format(os.path.relpath(new.path, folder), err))

        def show(state: str):
            self.done_lbl.configure(text="{0}{1} of {2} new files accepted".format(state, len(accepted), len(files)))
            if failed:
                FolderReport(self.root, failed, "Problems with new files")

        self.start(work, lambda _: show("done! "), lambda: show("cancelled, "))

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

    def _show_report(self):
        """ warnings of the timing check and the note file hygiene, style hints and fixes """
        pipe = self.detection_pipeline
        warnings = song_warnings(pipe)
        notes = []
        if pipe.style_check:
            hints = note_hygiene.summarize(pipe.last_hygiene, note_hygiene.STYLE, pipe.fixes)
            notes.append("style hints:\n- " + "\n- ".join(hints) if hints else "style hints: none")
        if pipe.last_fixes:
            notes.append("fixed in " + NEW_FILE_NAME + ":\n- " + "\n- ".join(
                "{0} {1}".format(count, what) for what, count in pipe.last_fixes.items()))
        if warnings:
            messagebox.showwarning("check the song", "\n\n".join(["\n".join("- " + w for w in warnings)] + notes))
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


def with_scrollbar(widget: tk.Misc, row: int):
    """ a list or text in column 0 of its window with a scrollbar next to it """
    widget.grid(row=row, column=0, sticky="nsew")
    scrollbar = tk.Scrollbar(widget.master, command=widget.yview)
    scrollbar.grid(row=row, column=1, sticky="ns")
    widget.configure(yscrollcommand=scrollbar.set)


def report_text(parent: tk.Misc, lines: List[str], height: int) -> tk.Text:
    """ lines that can be read and copied, but not changed """
    text = tk.Text(parent, width=LIST_WIDTH, height=min(height, len(lines) + 1), wrap="word")
    text.insert("1.0", "\n".join(lines))
    text.configure(state=tk.DISABLED)
    text.bind("<Button-1>", lambda event: text.focus_set())     # else nothing can be copied on some systems
    return text


class FolderReport(tk.Toplevel):
    """ the songs of a folder that failed or need a look, in a window of its own: the list can be long """

    def __init__(self, root: tk.Tk, lines: List[str], title: str = "Songs to check"):
        tk.Toplevel.__init__(self, root, padx=GAP, pady=GAP)
        self.title(title)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.text = report_text(self, lines, 25)
        with_scrollbar(self.text, 0)
        tk.Button(self, text="Close", command=self.destroy).grid(row=1, column=0, columnspan=2, pady=(GAP, 0))


class CardDialog(tk.Toplevel):
    """ a heading, a text and what the user can do (actions: text of the button -> function), or nothing of it: the texts
        about the graphics card are too long for a message box """

    def __init__(self, gui: Gui, heading: str, text: str, actions: Dict[str, Callable[[], None]], recommended: bool = True):
        tk.Toplevel.__init__(self, gui.root, padx=2 * GAP, pady=2 * GAP)
        self.gui = gui
        self.title("Graphics card")
        self.resizable(False, False)
        font = tkfont.nametofont("TkDefaultFont")
        self.bold = font.copy()                 # kept: tk forgets a font without a reference
        self.bold.configure(weight="bold")
        width = TEXT_WIDTH * font.measure("0")
        self.heading_lbl = tk.Label(self, text=heading, font=self.bold, justify="left", wraplength=width)
        self.heading_lbl.grid(row=0, column=0, sticky="w", pady=(0, GAP))
        self.text_lbl = tk.Label(self, text=text, justify="left", wraplength=width)
        self.text_lbl.grid(row=1, column=0, sticky="w")
        buttons = tk.Frame(self)
        buttons.grid(row=2, column=0, pady=(2 * GAP, 0))
        self.buttons = [tk.Button(buttons, text=name, command=lambda action=action: self.act(action))
                        for name, action in actions.items()]
        self.buttons.append(tk.Button(buttons, text="Not now" if actions else "Close", command=self.destroy))
        for column, button in enumerate(self.buttons):
            button.grid(row=0, column=column, padx=GAP // 2)
        self.buttons[0 if recommended else -1].focus_set()
        self.bind("<Escape>", lambda event: self.destroy())

    def act(self, action: Callable[[], None]):
        """ callback for the buttons that do something """
        if self.gui.busy(self):
            return
        self.destroy()
        action()


class AcceptDialog(tk.Toplevel):
    """ the new files of a song or a folder: the selected ones take the place of the old files (accept_new.py) """

    def __init__(self, gui: Gui, folder: str, found: List[NewFile]):
        tk.Toplevel.__init__(self, gui.root, padx=GAP, pady=GAP)
        self.gui, self.folder = gui, folder
        self.title("Accept new files")
        self.columnconfigure(0, weight=1)
        self.files = [new for new in found if not new.problem or new.late]
        self.listbox = tk.Listbox(self, selectmode=tk.MULTIPLE, exportselection=False, width=LIST_WIDTH,
                                  height=min(20, len(self.files) + 1))
        for index, new in enumerate(self.files):
            self.listbox.insert(tk.END, ("(old file changed later) " if new.late else "") + self._shown(new))
            if not new.late:                            # the changes would be lost, this has to be chosen
                self.listbox.selection_set(index)
        if self.files:
            tk.Label(self, justify="left", text="The selected files take the place of the old ones, which stay as "
                     "<name>_old.txt.bak.\nClick on a file to leave it out.").grid(row=0, column=0, sticky="w")
            with_scrollbar(self.listbox, 1)
            self.rowconfigure(1, weight=1)
            sideways = tk.Scrollbar(self, orient="horizontal", command=self.listbox.xview)      # many names are long
            sideways.grid(row=2, column=0, sticky="ew")
            self.listbox.configure(xscrollcommand=sideways.set)
        left = ["{0}: {1}".format(self._shown(new), new.problem) for new in found if new.problem and not new.late]
        self.left_text = report_text(self, left, 8)
        if left:
            tk.Label(self, text="Left alone:").grid(row=3, column=0, sticky="w", pady=(GAP // 2, 0))
            with_scrollbar(self.left_text, 4)
        buttons = tk.Frame(self)
        buttons.grid(row=5, column=0, columnspan=2, pady=(GAP, 0))
        state = tk.NORMAL if self.files else tk.DISABLED
        self.accept_btn = tk.Button(buttons, text="Accept", command=self.accept, state=state)
        self.all_btn = tk.Button(buttons, text="All / none", command=self.select, state=state)
        self.close_btn = tk.Button(buttons, text="Close", command=self.destroy)
        for column, button in enumerate((self.accept_btn, self.all_btn, self.close_btn)):
            button.grid(row=0, column=column, padx=GAP // 2)

    def _shown(self, new: NewFile) -> str:
        return os.path.relpath(new.path, self.folder)

    def select(self):
        """ callback for the all / none button: all files, or none if all are selected """
        everything = len(self.listbox.curselection()) == len(self.files)
        (self.listbox.selection_clear if everything else self.listbox.selection_set)(0, tk.END)

    def accept(self):
        """ callback for the accept button """
        if self.gui.busy(self):
            return
        chosen = [self.files[index] for index in self.listbox.curselection()]
        if not chosen:
            messagebox.showinfo("accept new files", "No file is selected.", parent=self)
        elif len({new.old for new in chosen}) < len(chosen):
            messagebox.showinfo("accept new files", "Two of the selected files belong to the same song. Choose one of "
                                "them.", parent=self)
        else:
            self.destroy()
            self.gui.accept_files(chosen, self.folder)


class LyricsDialog(tk.Toplevel):
    """ automatic timing: a complete note file from an audio file and its lyrics (timing_pipeline.py); the
        settings of the main window (models, postprocessing, timing correction, fixes) are used for the pitches """

    def __init__(self, gui: Gui):
        tk.Toplevel.__init__(self, gui.root, padx=GAP, pady=GAP)
        self.gui = gui
        self.title("Create note file from lyrics")
        self.resizable(False, False)
        self._auto = {"artist": "", "title": "", "output": ""}   # values filled in from the audio file name
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._job = None  # type: Optional[Job]
        self._closing = False                   # the window closes as soon as its job has stopped
        self._language_kept = None              # (selected language, that of the lyrics): the user wants it like this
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
        self.language = ttk.Combobox(self, values=list(LANGUAGE_NAMES.values()), state="readonly")
        self.language.current(0)
        self.language.grid(row=2, column=1, sticky="w")
        # create and cancel button, status
        buttons = tk.Frame(self)
        buttons.grid(row=7, column=1, columnspan=2, sticky="w", pady=(GAP, 0))
        self.create_btn = tk.Button(buttons, text="Create", command=self.create)
        self.create_btn.grid(row=0, column=0, padx=(0, GAP))
        self.cancel_btn = tk.Button(buttons, text="Cancel", command=self.cancel, state=tk.DISABLED)
        self.cancel_btn.grid(row=0, column=1)
        self.status_lbl = status_label(self)
        self.status_lbl.grid(row=8, column=1, columnspan=2, sticky="ew", pady=(GAP // 2, 0))

    def cancel(self):
        """ callback for the cancel button """
        self.cancel_btn.configure(state=tk.DISABLED)
        self._job.cancel()

    def close(self):
        """ while the note file is made, the window asks first and closes when the job has stopped """
        if self._closing:
            return
        if self._job is not None and not messagebox.askyesno(
                "stop?", "The note file is not finished. Stop and close this window?", parent=self):
            return
        if self._job is None:               # also if the job has ended during the question
            self.destroy()
            return
        self._closing = True
        self.cancel()

    def destroy(self):
        """ also removes its variable at once: else the garbage collection of Python does it, perhaps in the thread of a
            job, which then waits for the thread of the windows, while that one waits for the job (Gui.close) """
        self.exact_chk_state = None
        super().destroy()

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

    def _ask_for_language(self, text: str) -> Optional[str]:
        """ the selected language, or that of the lyrics if they look like another one and the user agrees; None: the
            user does not want to go on """
        from .lyrics import clean_lyrics

        keys = list(LANGUAGE_NAMES)
        selected = keys[self.language.current()]
        check_text = text if self.exact_chk_state.get() else clean_lyrics(text, selected).text
        other = other_language(check_text, selected)
        if other is None or self._language_kept == (selected, other):
            return selected
        answer = messagebox.askyesnocancel(
            "language?", "The lyrics look like {0}, but {1} is selected. The language decides how the words are split "
            "into syllables.\n\nUse {0}?".format(LANGUAGE_NAMES[other], LANGUAGE_NAMES[selected]), parent=self)
        if answer:
            self.language.current(keys.index(other))
            return other
        self._language_kept = None if answer is None else (selected, other)
        return None if answer is None else selected

    def create(self):
        """ callback for the create button: checks the input, then the timing in a worker thread """
        from .lyrics import LyricsError, read_lyrics_file
        from .timing_pipeline import TimingPipeline, output_problem

        if self.gui.busy(self):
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
        problem = output_problem(output, values["audio"], values["lyrics"])
        if problem:
            messagebox.showerror("error", problem, parent=self)
            return
        if os.path.exists(output) and not messagebox.askyesno(
                "overwrite?", "{0} exists. Overwrite it?".format(output), parent=self):
            return
        try:
            text = read_lyrics_file(values["lyrics"])
        except LyricsError as err:
            messagebox.showerror("error", str(err), parent=self)
            return
        language = self._ask_for_language(text)     # here, because the worker thread must not read the widgets
        if language is None or self.gui.busy(self):     # the main window can start a job during the questions (windows)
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
        postproc = self.gui.postproc_chk_state.get()
        self.create_btn.configure(state=tk.DISABLED)
        self.cancel_btn.configure(state=tk.NORMAL)
        self.status_lbl.configure(text="working ...")
        self._job = self.gui.job = Job(
            self, lambda progress: (output, timing.create(
                values["audio"], text, language, values["artist"], values["title"], output, detection_pipeline=pipe,
                postproc=postproc, progress=progress)),
            lambda status: self.status_lbl.configure(text=status), self._end)

    def _end(self, kind: str, value: object):
        """ the job has ended """
        from .timing_pipeline import lyrics_report

        self._job = self.gui.job = None
        self.create_btn.configure(state=tk.NORMAL)
        self.cancel_btn.configure(state=tk.DISABLED)
        if self._closing:
            self.destroy()
        elif kind == "cancelled":
            self.status_lbl.configure(text="cancelled, no note file was written")
        elif kind == "error":
            self.status_lbl.configure(text="failed!")
            Gui._show_error(value)
        else:
            output, result = value
            golden = sum(n["kind"] in ("*", "G") for n in result.notes)
            self.status_lbl.configure(text="done: {0} notes".format(len(result.notes)))
            report = lyrics_report(result, limit=MAX_LYRICS_LINES)
            if result.left_out or result.added or result.uncertain:
                report += ["", "To correct a line, write its start in front of it in the lyrics file (\"@1:15 the text of "
                               "the line\") and create the file again. This is much faster than the first time."]
            messagebox.showinfo("done", "wrote {0}\n{1} lines, {2} notes ({3} golden)\n\nThe note file names the audio "
                                "file (#MP3), keep it next to it.{4}".format(
                                    output, len({n["line"] for n in result.notes}), len(result.notes), golden,
                                    "\n\n" + "\n".join(report) if report else ""), parent=self)
        self.gui.report_card_failure(None if self._closing else self)
