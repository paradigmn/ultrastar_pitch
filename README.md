# ultrastar_pitch
This python application automates the pitch detection for ultrastar deluxe projects.  

> **AI assistance from version 2.0.0 on:** the 2.x versions are developed with the help of an AI system
> (Anthropic's Claude, used through Claude Code). The new pitch model, the pipeline, the evaluation scripts and
> parts of the documentation were designed, implemented and measured with its help; the maintainer set the goals
> and decided which changes went into the software. If you run into problems with 2.x, version 1.0.1, the last
> version without AI assistance, is still available: `uv tool install --python 3.8 "ultrastar-pitch==1.0.1"`
> (or `pip install ultrastar-pitch==1.0.1` with Python 3.7 or 3.8), and the windows binary of version 1.0.0 is on
> the [releases page](https://github.com/paradigmn/ultrastar_pitch/releases/tag/v1.0.0). Please report problems
> as an [issue](https://github.com/paradigmn/ultrastar_pitch/issues).
  
## usage
The software can be used with user interface or as command line application. The [binaries](https://github.com/paradigmn/ultrastar_pitch/releases) for windows (`ultrastar_pitch.exe`) and linux (`ultrastar_pitch-x86_64.AppImage`) automatically start as a graphical user application.

For cli execution, just run the command in your project folder. Additional flags are listed below. If the usdx file is named "notes.txt", no arguments are needed. Otherwise it has to be explicitly stated:  
`ultrastar-pitch name.txt`  
If everything went well a new file "notes_new.txt" should appear next to it. In case a different output name is desired, it can be changed with the "-o" flag:  
`ultrastar-pitch -o name_new.txt`  

A folder instead of a file stands for all note files in it and its subfolders (gui: "Load folder"):  
`ultrastar-pitch songs/`  
Every song gets a new file `<name>_new.txt` next to the old one, which stays as it is. Songs that have a new file already,
or one that was accepted (below), are left out, so a run that was stopped can be started again where it ended (`--force`
computes them once more). A song that fails, for example because its audio file is missing, does not stop the others and
is listed at the end.

The title in `notes_new.txt` and in the `<name>_new.txt` files ends with "(new)". UltraStar Deluxe lists every note file
of a song folder as a song of its own and shows artist and title, not the file name, so this is how you tell the two
apart (a search for "(new)" in the game lists all new files). With "-o" the title stays as it is.

When you have checked the new files, delete those you do not want. The others can take the place of the old ones, for one
song (its note file) or for all songs of a folder (gui: "Accept new files...", with a list to choose from):  
`ultrastar-pitch --accept-new songs/`  
A new file gets the name and the title of the old one, which stays next to it as `<name>_old.txt.bak`. The game does not
list this backup; to go back, rename it to `<name>.txt`. For a folder the program lists the new files and asks before it
changes anything. It leaves a new file alone, and says why, if artist and title do not show which note file it belongs to,
if a song has two new files, or if the old file was changed later (`--force` accepts it then, in the gui select it in the
list).

While it works, the program shows how much is done and about how much time is left. "Cancel" in the gui or Ctrl+C on the
command line stops it within seconds: the current song gets no file, the finished songs of a folder keep theirs. Vocals
that are separated already (`vocals.wav`) stay as well and save time in the next run.

### optional models (better accuracy, automatic timing)
Three large models are not part of the package, because of their size (407 MB together). They are published in the
pre-releases [models-v1](https://github.com/paradigmn/ultrastar_pitch/releases/tag/models-v1),
[models-v3](https://github.com/paradigmn/ultrastar_pitch/releases/tag/models-v3) and
[models-v4](https://github.com/paradigmn/ultrastar_pitch/releases/tag/models-v4) and can be downloaded with
`ultrastar-pitch --download-models` (or the button in the gui), which checks the SHA-256 checksums and puts
them into the user data folder. The tool looks for them in
`$ULTRASTAR_PITCH_RMVPE_MODEL` / `$ULTRASTAR_PITCH_VOCAL_MODEL` / `$ULTRASTAR_PITCH_CTC_MODEL`, next to the binary,
in the user data folder (`%LOCALAPPDATA%\ultrastar_pitch` on windows, `~/.local/share/ultrastar_pitch` on linux) and
in a `models/` folder next to the sources; the path can also be given with `--rmvpe-model` / `--vocal-model` /
`--ctc-model` or chosen in the gui.

* **rmvpe.onnx** (186 MB, MIT): the [RMVPE](https://huggingface.co/Scicom-intl/rmvpe-onnx) vocal pitch model.
  If present, its result is combined with the built-in classifier and the timing of the notes is checked
  against the singing. Measured on 197 songs with the models of version 2.0.0 the built-in classifier alone
  finds 75 % of the pitch classes (timing of the file, without postprocessing); with RMVPE, the timing check,
  the tuning correction and the postprocessing the tool finds 84 %. Without it the built-in classifier is used
  alone.
* **scformer_vocals_2026_12_25.onnx** (32 MB, MIT, models-v4): the vocal separation model, SC-Former Small of
  [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24)
  by Roman Solovyev (export instructions in `dev/`). With `-s` the vocals are isolated first (slow: about 22 s per
  minute of audio on a cpu with 8 threads, seconds on a gpu) and saved as `vocals.wav` next to the note file, so it is
  only done once. Both models then run on the mix and on the vocals and the votes are combined: another +0.8 points
  (83.8 % -> 84.6 % on 197 songs with the models of version 2.0.0; newer numbers under accuracy). An existing
  `vocals.wav` or a `#VOCALS` header (e.g. from [spleeter](https://github.com/deezer/spleeter)) is used automatically.
  The pitch detection works without this model, `-s` and the automatic timing need it.  
  License: the author publishes code and weights under the MIT license. The network was trained on MUSDB18-HQ and
  MoisesDB, whose recordings may only be used for education and non-commercial research. Whether that restricts the
  weights is not settled (details in
  [THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md)).  
  The versions 2.0 to 2.2 separated the vocals with [Demucs](https://github.com/adefossez/demucs). Its file is still used
  if the new one is missing (the program then points to the download), and a `vocals.wav` that they saved stays in use:
  delete it to separate the song again.
* **ctc_lyrics_2026_12_14.onnx** with `ctc_lyrics_2026_12_14.onnx.json` (189 MB, MIT, models-v3): the lyrics
  alignment model of the automatic timing (below), a [wav2vec 2.0](https://huggingface.co/facebook/wav2vec2-base)
  model fine-tuned for sung lyrics (English, German and other languages in Latin letters).

The downloads stay in the user data folder until they are deleted (it is not a temporary folder). Files of earlier
versions are not deleted automatically: after a download, the gui lists the files this version no longer needs
(the Demucs files, which the new vocal model replaces: `htdemucs_vocals_nostft_2026_12_15.onnx` of the versions 2.1 and
2.2, `htdemucs_vocals.onnx` of version 2.0; and leftovers of interrupted downloads) and deletes them only if you agree;
on the command line `ultrastar-pitch --remove-old-models` does the same. The older versions still use their files and
download them again if they are missing. To remove all models, delete the folder.

### automatic timing (new note files)
Besides the pitches of an existing note file, the tool can write a complete note file from an audio file and its
lyrics:  
`ultrastar-pitch "Artist - Title.mp3" --lyrics lyrics.txt --language en`  
(gui: "Create from lyrics..."). The lyrics are plain text with one line per sung phrase (the lines of the note
file); a word can be pre-hyphenated ("Lie-be") to set its syllables. The note file is
written next to the audio file as `<audio name>.txt` (`-o` for another name; an existing file is only replaced with
`--force`), artist and title come from the file name "Artist - Title" or from `--artist` / `--title`.

Languages (`--language`): English (en), German (de), Spanish (es), Finnish (fi), French (fr), Italian (it), Japanese
(ja), Korean (ko), Dutch (nl), Polish (pl), Portuguese (pt) and Swedish (sv). English words between the lines of
another language keep their own syllables. The program reads Latin letters only, so Japanese and Korean lyrics have to
be romanized ("sakura no hana"), like lyrics in any other script. Digits are read as words in English and German, in
the other languages write numbers as words. The language decides how the words are split into syllables. If the lyrics
look like another one than the chosen one, the gui asks which is right, and the command line gives a warning.

Lyrics from the web work as they are, although they rarely match the recording line by line:

* labels ("[Chorus]", "Verse 2:") and the time stamps of LRC files are taken out, "x2" and a "[Chorus]" without its
  text are written out
* a line that is not sung is left out
* a line that is sung more often than it is written gets its notes there as well
* singing that is not in the lyrics (ad-libs) gets no notes, and the lines around it stay in their place

The program lists the lines it left out or added with their times, so that they can be checked. If the lyrics are
complete and nothing may be left out or added, `--exact-lyrics` (gui: "Lyrics are exact") uses every line once and in
this order, exactly as it is written; the times are about as good. `--no-wildcard` also expects all singing to be in the
lyrics, like version 2.1.0.

The program also lists the lines that may be in the wrong place, about two per song. If one of them is, write the right
time in front of it in the lyrics and run the program again with `--force` (gui: "Create" once more):

    @1:15 Where is it now

The time may be a second off, and it can also stand in front of a word in the middle of a line ("Where is @1:17.5 it
now"). The word then starts there, the other lines are placed around it, and its line is not left out. The second run
takes seconds instead of minutes, because the analysis of the last five songs is kept (about 30 MB per song, in
`~/.cache/ultrastar_pitch`, on windows `%LOCALAPPDATA%\ultrastar_pitch\cache`; the folder can be deleted at any time,
`--no-cache` keeps nothing).

How it works: the vocals are separated; a small note model (cuenet, part of the package) reads vocals and mix and
finds per 10 ms where notes start, sound and end and which notes are golden or freestyle; the lyrics are split into
syllables (in English and German the splits the community note files use most for a word, else the hyphenation
patterns of [Pyphen](https://github.com/Kozea/Pyphen), in the other languages written rules) and the character model
aligns their letters to the vocals, helped by the note model, with a wildcard between the lines for singing that is
not in the lyrics; passages with singing that no line covers are then searched for lines that are sung once more. The
start of every syllable is chosen among the note starts nearby by a small learned scorer.
Melisma notes (`~`) come from pitch changes inside a syllable (RMVPE), `#BPM` and `#GAP` from the tempo of the note
starts, the pauses between notes and the line breaks follow the conventions of the community files (line breaks by
the rules of [ultrastar-scripts](https://github.com/barbeque-squared/ultrastar-scripts)), and the pitches come from
the pitch detection above (mix and vocals). It needs all three optional models.

Version 2.1.0 was measured on 288 songs not used for training or tuning (138 German, 111 English, 39 in other
languages; earlier runs on them helped decide which changes ship), with the lyrics and the syllables of their note
files as input and against the timing of these files (means over the songs):
51 % of the words start within 50 ms of the file, 83 % within 100 ms, and 2.5 % are more than half a second off; 81 %
of the lines start within 100 ms (German 54 / 85 / 1.7 / 82 %, English 46 / 82 / 3.7 / 79 %). The syllable split of
the tool itself (dictionary, else Pyphen) was not part of this measurement. On 249 validation songs, with the text of
their note files, it moved these measures by at most 0.12 points in English and German compared with the syllables of
the note files (mean differences; within the 95 % intervals English line starts could lose up to 0.37 points), and
slightly fewer note starts match the file within 50 ms (F1 -0.2 / -0.4 points).

Version 2.1.0 split the words of all other languages as if they were English. With the rules of their own language
59.9 % instead of 55.7 % of the note starts match the file within 50 ms (F1), 60.4 % with the syllables of the note
files (338 songs in the ten languages, 319 of them training songs measured with models that did not hear them). The
rules find the number of syllables of the note files for 91 to 98 % of the words, in Japanese for 87 %, because the
files follow two customs there ("hon-tou" and "ho-n-to-u"); this was measured on 357 songs whose words had not been
looked at before. The last refinements of the rules came after that, and for them words of all songs were looked at.

The wildcard and the search for repeats are new in version 2.2.0. They were measured on validation songs, on which their
settings were chosen as well, so the gain may be a little smaller on other songs:

| lyrics | measure | 2.1.0 | 2.2.0 |
|---|---|---|---|
| from the web (188 songs) | words more than half a second off | 3.2 % | 1.2 % |
| | words found within 100 ms (missing and additional words count as errors) | 79.2 % | 81.8 % |
| text of the note file (249 songs) | words more than half a second off | 2.1 % | 1.5 % (`--exact-lyrics`: 1.4 %) |
| | lines that start within 100 ms | 86.0 % | 87.0 % |

These numbers were measured with the vocal separation of the versions 2.1 and 2.2 (Demucs). With SC-Former (version
2.3.0), on the same songs, 1.6 instead of 1.5 % of the words are more than half a second off with the text of the note
file, and 1.5 instead of 1.2 % with lyrics from the web; the other measures stay the same within 0.2 points.

On the 288 songs above, on which none of these settings was chosen, the gain of version 2.2.0 is confirmed, and both
separations are equally good (lyrics and syllables of the note files):

| measure | 2.1.0 | 2.2.0 (Demucs) | 2.3.0 (SC-Former) |
|---|---|---|---|
| words more than half a second off | 2.5 % | 1.7 % | 1.5 % |
| words that start within 50 ms | 50.9 % | 51.4 % | 51.6 % |
| words that start within 100 ms | 83 % | 84 % | 84 % |
| lines that start within 100 ms | 81 % | 82 % | 82 % |

Over all songs the difference between the two separations is not more than chance. German songs lost a little (1.0 instead
of 0.7 % of the words more than half a second off), English songs gained (2.2 instead of 2.9 %); a few songs make up most
of both.

The list of uncertain lines was checked on the validation songs with version 2.2.0. With the text of the note file 3.4 % of
the lines are listed; they hold 65 % of the words that are more than half a second off, and 59 % of them really have such a
word. With lyrics from the web 5.0 % are listed, 46 % and 39 %. Correcting them once with `@1:15` removed 39 % of the words
that are more than half a second off (web: 24 %), simulated with times that are up to half a second off themselves. On the
288 songs the list finds less: version 2.3.0 lists 3.4 % of the lines, and they hold 47 % of these words (version 2.2.0:
53 %); 54 % of the lines really have one, and correcting them once removed 30 %.

The result is a first draft to check and correct in an editor: first the lines the program lists, then ad-libs and
backing vocals that are as loud as the lead, which can still pull a syllable away from its place. With the lyrics of
another song or version the program often leaves out many lines and then says so, but not always.

### note file hygiene
Besides the pitches the tool checks the structure of the note file and reports problems as warnings: overlapping notes, line breaks before the end of a note or after the start of the next one, double line breaks, notes without length or text, lines after `E`. On request it also fixes the output file (`--fix`, checkboxes in the gui):

* `structure`: overlapping notes are shortened, line breaks are moved into the pause, double line breaks and lines after `E` are removed
* `linebreaks`: every line break is put where the [ultrastar-scripts](https://github.com/barbeque-squared/ultrastar-scripts) of barbeque-squared put it (a fixed distance before the next line, depending on the pause); in files with very short beats (under about 30 ms, twice the usual `#BPM`) a line break at the same time as in a file with the usual beats is also accepted
* `whitespace`: a space at the end of a syllable moves to the start of the next one (ultrastar-scripts)

`ultrastar-pitch --fix all` applies all three, `--fix structure,linebreaks` a selection; without `--fix` only the pitches change. `--lint` (gui: "Style hints") also lists style hints: line break positions, spaces, the share of golden notes, missing `#YEAR`, `#LANGUAGE`, `#GENRE` or `#VERSION`, missing cover, background or video files.
A new pitch is written in the octave closest to the old note, so a note whose pitch class is right stays as it is and the melody keeps its contour (until 1.x every note was written as 0 .. 11).
Freestyle, rap and golden rap notes (`F`, `R`, `G`) get a pitch as well, although the game does not score it: the same note scores and the key of the song decide, each note on its own, so the pitches of the regular notes are exactly the same as without them. A file may consist of freestyle / rap notes only (a rap song).

The checks also run alone, without the pitch detection (no audio, no models, a fraction of a second per file): `ultrastar-pitch --check-only notes.txt` checks one file, `ultrastar-pitch --check-only songs/` all note files of a folder and its subfolders (13,000 files in about 30 s, without the new files that this tool has written next to them) and lists only the files with findings. With `--fix` a fixed copy `<name>_fixed.txt` is written next to every file a fix changes, the originals stay as they are; `--lint` adds the style hints. In the gui the "Check" button does the same for the chosen file.

## installation
If you are using the [binary](https://github.com/paradigmn/ultrastar_pitch/releases), everything should run out of the box.  
In case of an error on windows, try to install Microsoft Visual C++ Redistributable x64 (2010+2015).  
On linux, make the AppImage executable and start it: `chmod +x ultrastar_pitch-x86_64.AppImage`, then `./ultrastar_pitch-x86_64.AppImage`. It runs on x86_64 systems with glibc 2.28 or newer (for example Ubuntu 20.04, Debian 10, AlmaLinux/RHEL 8 and newer). Where FUSE is not available (for example in containers), add `--appimage-extract-and-run`. Like the windows binary it opens the window; `--lyrics`, `--check-only`, `--accept-new` and `--download-models` also work without a window.  
  
If you want to use the Python application, install [uv](https://docs.astral.sh/uv/) first and then do the following:
### windows
Install the newest version of [Python 3](https://www.python.org/downloads/windows/)  
Install the newest build of [ffmpeg](https://de.wikihow.com/FFmpeg-unter-Windows-installieren)  
Open CMD/PowerShell and type:
`uv tool install ultrastar-pitch`

The telemetry of ONNX Runtime is on by default in its official builds. Since version 2.2.0 the tool switches
it off: it sets the environment variable `ORT_DISABLE_TELEMETRY=1`, unless you have set it yourself.
With version 2.1.0 you can set it by hand.

The command-line mode does not require Tkinter. For the optional graphical interface,
install Tkinter on Ubuntu with:
`sudo apt install python3-tk`
### linux (debian)
Open a terminal and type:
`sudo apt-get install ffmpeg`
`uv tool install ultrastar-pitch`
### NVIDIA graphics card (optional)
The Python package computes on the CPU, like the binaries. An NVIDIA graphics card is much faster, above all for the
vocal separation and the automatic timing. It needs 3.5 GB of free graphics memory, the driver, CUDA and cuDNN in the
versions [ONNX Runtime asks for](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements),
and the package `onnxruntime-gpu` (windows x64, linux x86_64) instead of `onnxruntime`. Both packages contain the same
files, so only one of them may be installed.

With uv (0.10.8 or newer), which remembers this for later updates:  
`echo onnxruntime > exclude.txt`  
`uv tool install ultrastar-pitch --with onnxruntime-gpu --excludes exclude.txt`

With pip, in the environment of the program:  
`pip uninstall -y onnxruntime onnxruntime-gpu`  
`pip install onnxruntime-gpu`

pip installs `onnxruntime` again with every update of ultrastar-pitch. Then both packages are there and the graphics card is
no longer used (the program says so): run the two commands again.

Up to version 2.1.0 `onnxruntime-gpu` was installed by default on these systems. An update from there with uv replaces it
with `onnxruntime`; after an update with pip run the two commands above, for the CPU with `pip install onnxruntime` as the
second one.
  
## flags
Command line options for non-graphical execution:  
  
| flag | description                           |
|------|---------------------------------------|
| -h   | show this help message and exit       |
| -o   | specify output file name              |
| -g   | enable graphical user interface       |
| -m   | disable stochastic postprocessing     |
| -s   | separate the vocals first (needs the separation model), result is reused next time |
| --vocal-model | path of the vocal separation model (scformer_vocals_2026_12_25.onnx) |
| --rmvpe-model | path of the RMVPE pitch model (rmvpe.onnx)       |
| --no-rmvpe | use the built-in classifier only                    |
| --no-timing-correction | analyse the notes exactly at the timing of the file |
| --no-context-model | postprocess without the note context network |
| --pitchnet-model | path of another pitch classifier (e.g. the 1.x model pitchnet_2020_12_14.onnx) |
| --accept-new | new files (of a song or a folder) take the place of the old ones, which stay as `<name>_old.txt.bak` |
| --check-only | only check the note file (or all note files of a folder), no pitch detection |
| --fix | fix the output file: structure, linebreaks, whitespace (comma separated) or all |
| --lint | also report style hints (ultrastar-scripts conventions, missing headers and files) |
| --download-models | download the optional models (rmvpe, vocals, lyrics or all) and exit |
| --remove-old-models | list the model files this version no longer needs, delete them after a question and exit |
| --lyrics | automatic timing: write a note file for the audio file (first argument) and these lyrics |
| --language | with --lyrics: language of the lyrics (en, de, es, fi, fr, it, ja, ko, nl, pl, pt, sv) |
| --exact-lyrics | with --lyrics: every line once, in this order and as it is written (no line left out or added) |
| --no-wildcard | with --lyrics: like --exact-lyrics, and all singing is in the lyrics (alignment of version 2.1.0) |
| --artist, --title | with --lyrics: #ARTIST and #TITLE (default: from the file name "Artist - Title") |
| --ctc-model | with --lyrics: path of the lyrics alignment model (ctc_lyrics_2026_12_14.onnx) |
| --force | with --lyrics: overwrite an existing note file; with a folder: compute the songs again that have a new file already, or one that was accepted; with --accept-new: also if the old file was changed later |
| --no-cache | with --lyrics: do not keep the analysis of the song for a faster second run, and use none that was kept |
| -a   | show prediction accuracy (debug flag) |
| -l   | set logging level (debug flag)        |
  
## developer information
### build instructions
The software can be compiled into a standalone binary. The GitHub workflow `.github/workflows/build.yml` does this: started by hand (Actions tab, "Run workflow"), it leaves `ultrastar_pitch.exe` (windows) and `ultrastar_pitch-x86_64.AppImage` (linux) as downloads of the run; a pushed tag `v*` that matches the version of the package also creates a draft release with the binaries, the wheel and the source code of the bundled ffmpeg. It builds with Python 3.14 and the dependencies of `uv.lock`.  
  
The workflow also lets each binary compute a part of two freely licensed songs from [UltraStar-Deluxe/songs](https://github.com/UltraStar-Deluxe/songs): `.github/scripts/check_song.py` downloads the songs, lets the program download its models and make note files from the lyrics, and compares them with the published note files. This takes a few minutes and also works with a binary built by hand:  
`python .github/scripts/check_song.py --ffmpeg ffmpeg/bin/ffmpeg.exe --work song-check dist/ultrastar_pitch.exe`  
  
To build the binary by hand on Windows, place an `ffmpeg.exe` at "ffmpeg\bin\ffmpeg.exe" within the project root directory (see setup.spec). The workflow uses a small audio-only build made on Linux with `bash .github/scripts/build_ffmpeg_audio.sh windows <folder>` (packages mingw-w64, gcc, nasm, make, curl, xz-utils). Then install the dependencies and run PyInstaller within CMD/PowerShell:  
`uv sync --group dev`  
`uv run pyinstaller setup.spec`  
  
On linux, setup.spec makes a folder (`dist/ultrastar_pitch/`) instead of a single file, and `bash .github/scripts/build_appimage.sh dist/ultrastar_pitch ultrastar_pitch-x86_64.AppImage` packs it into the AppImage (with pinned releases of appimagetool and the AppImage runtime). Its ffmpeg comes from `bash .github/scripts/build_ffmpeg_audio.sh native <folder>` and goes to "ffmpeg/bin/ffmpeg". The libraries of the build system end up in the AppImage, so build on an old system: the workflow uses an AlmaLinux 8 container (glibc 2.28) with the packages gcc, make, nasm, curl, xz, binutils and git.
### local development
Create the project environment and install all locked dependencies with:
`uv sync`

The command-line application can then be run with:
`uv run ultrastar-pitch`

or, to use an NVIDIA graphics card, with:
`uv run --with onnxruntime-gpu ultrastar-pitch`

An environment made for version 2.1.0 or older still contains `onnxruntime-gpu`. Run `uv sync` there before the next
`uv run`, which would leave both packages in it.

Dependencies are declared without version pins in `pyproject.toml` and resolved in `uv.lock`.
Refresh the lockfile to the newest compatible versions with:
`uv lock --upgrade`
### tests
The tests in `tests/` run without songs and without the downloaded models, on artificial songs whose texts are made up:
`uv run --group test pytest`

They take about a minute. Without ffmpeg, a display (gui) or the downloaded models the tests that need them are
skipped. Complete note files are compared with fixed examples in `tests/data/`; after an intended change of the
results `UPDATE_GOLDEN=1 uv run --group test pytest` writes them again, and `git diff` shows what became different.
GitHub runs the tests with every push to `master` and every pull request (`.github/workflows/tests.yml`).
### implementation
The software takes a timed usdx project file and the corresponding audio file. The song is converted into a mono 16 kHz wav and its power spectrum is computed per 10 ms frame. The neuronal network (`pitchnet_2026_12_12`, 17,155 parameters, structure and training in `dev/pitchnet_2026.ipynb`; it is `pitchnet_2026_11_13` of version 2.0.0, trained on without the training notes whose label four other votes contradict) maps every frame onto a log-frequency axis, stacks the harmonics and yields the log probabilities of the 12 pitch classes per frame, which are summed over the frames of every note. If the RMVPE model is installed, it first estimates the tuning of the voice and the spectrum is shifted by it before the network runs, so detuned songs (e.g. 432 Hz) are analysed as if they were in tune; its salience map is summed per note, folded to the 12 pitch classes and combined with the probabilities above (log-linear, weight 0.25). With separated vocals the models run on the mix and on the vocals and both votes are combined (vocals weight 0.5). Measured end-to-end on 197 songs with the models of version 2.0.0, the complete pipeline gets 83.8 % of the notes exact (84.6 % with vocals) against 78.8 % (80.3 %) with the model of the 1.x versions, and only 12.3 % of the notes are more than one semitone off (11.3 % with vocals); the network alone gets 75.4 % against 68.4 %. The old model `pitchnet_2020_12_14` stays in `ultrastar_pitch/binaries/` for comparisons (`--pitchnet-model`), and the numbers of the timing check, the repetition pooling and the key prior below were measured with it. With RMVPE the timing of the notes is checked first: the voicing of the mix (how clearly someone sings, per 10 ms) is cross-correlated with the on/off signal of the notes. A clear offset (wrong `#GAP`) is used for the analysis, the note file keeps its timing (end-to-end on 197 songs +3.2 points, 75.3 % -> 78.8 % on the mix and 76.8 % -> 80.3 % with vocals; with the thresholds chosen on one half of the songs and tested on the other +2.9 points; songs that are 60 ms or more off gain 9 to 27 points). Notes and audio that hardly fit together (wrong audio file) and a timing that drifts through the song (wrong `#BPM`) are reported as warnings. The postprocessing first shares the evidence of repeated phrases: notes at the same position of phrases with the same lyrics or the same rhythm (chorus, repeated lines) get the mean scores of their repetitions, each shifted by the transposition that fits best (key changes). This helps short notes most (+2.6 points below 60 ms). Then the pseudo key of the song is determined and its pitch class probabilities are added as a soft prior to the scores, so only uncertain notes are moved towards the key (the old hard correction snapped every out-of-key note and lost accuracy within one semitone). Measured end-to-end on 197 songs at the timing of the file: repetition pooling +1.6 points on the mix (73.6 % -> 75.3 %), +1.2 points with vocals (75.5 % -> 76.8 %). Finally small recurrent networks (four bidirectional GRUs of 98k parameters each, their log probabilities averaged, about 20 ms per song) read the whole sequence of notes, their scores before and after the pooling, the key, the pauses, the note lengths and the phrase starts, and correct uncertain notes from their neighbours: +2.1 points on the mix (81.7 % -> 83.8 %) and +1.7 with vocals (82.9 % -> 84.6 %), switched off with `--no-context-model`.
  
The deep learning model was trained on a large karaoke database. Details for building your own model can be found in the dev/ folder.
  
### accuracy
The precision of this method changes greatly with the analyzed audio. For example a ballad with slow background music and a strong female voice can get an accuracy of over 90%, while a rock song with loud background music and a rough male voice can drop below 30%.  

Measured end-to-end on the 288 songs of the timing measurement above (not used for training or tuning), version 2.1.0
gets 84.8 % of the notes exact (85.6 % with vocals), version 2.0.0 84.9 % (85.8 %). Version 2.2.0 uses the models of
2.1.0 and gives the same pitches; version 2.3.0 does so too without vocals and gets 85.7 % with those of SC-Former.
These models were trained without the notes whose label four other votes contradict
(RMVPE and the network of version 2.0.0, each on the mix and on the vocals, agree on another pitch class; in listening
checks of such notes of at least 0.15 s the label alone was right in none of 55 decided cases). On the 94 % of the notes
without this flag they get 89.0 % (90.0 % with vocals), the models of 2.0.0 88.8 % (89.8 %); on the flagged notes they
agree with the note file less often (16.6 % against 22.4 %, with vocals 14.4 % against 21.3 %).

### api
The software consists of various modules:  
  
| module                  | description                                                |
|-------------------------|------------------------------------------------------------|
| ProjectParser           | parse note.txt project file for singable and freestyle / rap audio segments |
| AudioPreprocessor       | transform audio segments into features for pitch detection |
| PitchClassifier         | predict pitches from features                              |
| StochasticPostprocessor | increase prediction accuracy by applying stochastics       |
| repetition_pooling      | share the scores of repeated phrases (postprocessing)      |
| context_model           | correct uncertain notes from their neighbours (postprocessing) |
| VocalSeparator          | isolate the vocals with SC-Former, or Demucs files of earlier versions (optional) |
| rmvpe                   | RMVPE pitch model and the note features derived from it    |
| tuning_correction       | tuning offset, pitch class per segment, global transposition |
| timing_check            | offset, fit and tempo drift between notes and singing      |
| note_hygiene            | check and fix the structure of the note file (not the pitches) |
| DetectionPipeline       | execute the models above in one pipeline                   |
| song_folder             | the pipeline for all songs of a folder                     |
| accept_new              | new note files take the place of the old ones, which stay as a backup |
| progress                | what a run is doing, the time left, and the request to stop it |
| lyrics                  | lyrics -> syllables (labels and counts, syllable dictionary, pyphen, numbers as words) |
| syllable_rules          | syllables of the languages other than English and German   |
| language_check          | whether the lyrics look like another language than the chosen one |
| cuenet                  | note activity, start, end and note kinds per 10 ms (automatic timing) |
| ctc_aligner             | align the letters of the lyrics to the vocals (CTC model)  |
| lyrics_match            | leave out lines that are not sung, add repeats that are not written out |
| line_confidence         | which lines may be in the wrong place                      |
| analysis_cache          | keep the output of the networks for another run with corrected lyrics |
| onset_reranker          | choose the start of every syllable among the note starts   |
| note_timing             | notes, melisma, pauses, tempo grid, note kinds, line breaks |
| TimingPipeline          | lyrics + audio -> complete note file                       |
  
Each module can be used in your own project. Just import it like this:  
`from ultrastar_pitch import module`  
  
### changelog
| version | changelog                                                                             |
|---------|---------------------------------------------------------------------------------------|
| 2.3.0   | vocal separation (`-s` and automatic timing) with SC-Former Small instead of Demucs: code and weights are published under the MIT license (the recordings it was trained on are not free, see optional models), 32 instead of 91 MB, 2.5 instead of 3.7 GB of memory on the CPU, on independent songs as good as before; new download in the pre-release models-v4 (`ultrastar-pitch --download-models`, gui "Download models"), until then the file of the earlier versions is used and the program points to the download |
| 2.2.0   | automatic timing: lyrics from the web work as they are (lines that are not sung are left out, repeats that are not written out are added, "[Chorus]" and "x2" are resolved, the program lists what it changed; `--exact-lyrics` switches this off), singing that is not in the lyrics hardly pulls the lines away from their place any more (`--no-wildcard` for the alignment of 2.1.0), uncertain lines are listed and a time in the lyrics ("@1:15") corrects them, another run for one of the last five songs takes seconds (`--no-cache` keeps nothing), ten more languages, a question if the lyrics look like another language; pitch detection for all songs of a folder (`ultrastar-pitch FOLDER`, gui "Load folder"), "(new)" behind the title of the new files, `--accept-new` (gui "Accept new files...") lets them take the place of the old ones, `notes_new.txt` is written next to the note file and not into the current folder; cancel button and time left; the Python package installs the CPU package of ONNX Runtime, an NVIDIA graphics card needs one more step (see installation, also for updates); 3.5 GB of free graphics memory are enough (the automatic timing of 2.1.0 stopped with 8 GB or less); the telemetry of ONNX Runtime is switched off; the binaries contain only the hyphenation dictionaries the tool uses; written note files get the usual permissions (linux, macOS); the note file of the automatic timing never replaces the lyrics file, messages instead of tracebacks for a missing file, unusable lyrics and Ctrl+C; the windows binary opens no console windows any more; in python code, `progress` of the pipelines is a `Progress` object instead of a function; automatic tests |
| 2.1.0   | automatic timing: complete note files from audio and lyrics (`--lyrics`, gui "Create from lyrics..."); pitch model pitchnet_2026_12_12 and note context network trained without the notes whose labels four other votes contradict; vocal separation without the STFT in the model file (91 MB) and with chunks that overlap by 0.16 s (about a quarter faster); new downloads in the pre-release models-v3; linux binary (AppImage); the binaries contain an audio-only FFmpeg 9.0.3 (LGPL); gui layout that adapts to the system fonts; old model files are deleted on request (gui, `--remove-old-models`); python 3.10 or newer; the CPU package of onnxruntime where no GPU package exists (e.g. macOS) |
| 2.0.0   | new pitch model pitchnet_2026_11_13 (per frame, tuning corrected) and note context network (197 test songs 78.8 % -> 83.8 % of the notes exact), note file format v1/v2, optional RMVPE ensemble and vocal separation, timing check, repetition pooling and soft key prior, note file checks and fixes (rules of ultrastar-scripts) also without the pitch detection for whole folders, pitches keep their octave, evaluation scripts in dev/ |
| 1.0.1   | fixed encoding issues and enforce python version                                      |
| 1.0.0   | minimalistic gui, new preprocessing algo, new model, api restructuring                |
| 0.82    | use dynamic stride to accelerate processing, removed model initializer, minor fixes   |
| 0.81    | fixed exception for silent audio input                                                |
| 0.80    | switched to onnx framework for model load and inference                               |
| 0.73    | added support for ansi encoded note.txt files                                         |
| 0.72    | optimized performance with micro optimizations                                        |
| 0.71    | switched from median to highest likelihood pitch evaluation                           |
| 0.70    | use statistical distribution to improve the prediction                                |
| 0.64    | switched from scipy.io to wave library to load audio                                  |
| 0.6x    | improved model accuracy and prediction speed                                          |
| 0.60    | switching from average to median pitch evaluation, changed license                    |
| 0.50    | implemented PCA, bumped tensorflow to version 2 and improved model accuracy and speed |
| 0.41    | fixed behavior for some edge cases                                                    |
| 0.40    | complete restructuring and application works as command line application              |
| 0.34    | bug fixes                                                                             |
| 0.33    | using absolute paths instead of relative ones                                         |
| 0.32    | added model to PyPi repo -> is now used by default                                    |
| 0.31    | substitute license field with classifier and updated installer script                 |
| 0.30    | added deep learning support and improved source code readability                      |
| 0.21    | got pyinstaller running -> binary doesn't need separate ffmpeg anymore                |
| 0.20    | replaced pydub by subprocess and scipy wavfile read -> faster processing              |
| 0.10    | first running implementation                                                          |

### credits
The line break rules, the whitespace fix and the style checks of `note_hygiene` are adapted from [ultrastar-scripts](https://github.com/barbeque-squared/ultrastar-scripts) by barbeque-squared, used under the MIT license (see [THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md)). Thanks for sharing them!
The automatic timing splits unknown words with [Pyphen](https://github.com/Kozea/Pyphen) and its hyphenation
dictionaries, and its lyrics alignment model is a fine-tuning of
[oliverguhr/wav2vec2-base-german-cv9](https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9) (MIT), itself a
fine-tuning of [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) (Apache 2.0). The other two optional
models are [RMVPE](https://github.com/Dream-High/RMVPE), in the ONNX version of
[Scicom](https://huggingface.co/Scicom-intl/rmvpe-onnx), and the vocal separation network SC-Former Small of Roman
Solovyev's [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training). All licenses
are in [THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md).

### todo
* automatic timing: number words for the languages other than English and German

### citation
The pitch detection of version 2.0 is described in a technical report. If you use ultrastar_pitch or its results in your work, please cite:

R. Prokscha, "Note-Level Pitch Classification for Community-Annotated Karaoke Files," technical report, 2026, doi: [10.13140/RG.2.2.15537.83040](https://doi.org/10.13140/RG.2.2.15537.83040).

```bibtex
@techreport{prokscha2026pitch,
  author      = {Prokscha, Ruben},
  title       = {Note-Level Pitch Classification for Community-Annotated Karaoke Files},
  institution = {ultrastar\_pitch project},
  type        = {Technical Report},
  year        = {2026},
  doi         = {10.13140/RG.2.2.15537.83040},
  url         = {https://doi.org/10.13140/RG.2.2.15537.83040}
}
```  
