# Changelog

## next
* the large models can run on graphics cards of NVIDIA, AMD, Intel and Apple, without CUDA and also with the binaries: "Test graphics card..." in the gui (`--graphics-card`) downloads a plugin of ONNX Runtime (a beta version of Microsoft, 18 MB on windows, 7 MB on linux), compares the graphics card with the CPU and explains the result; the card is used only if you agree (see [installation](docs/installation.md#graphics-card))

## 2.3.0
* vocal separation (`-s` and automatic timing) with SC-Former Small instead of Demucs: code and weights are published under the MIT license (the recordings it was trained on are not free, see [optional models](docs/models.md)), 32 instead of 91 MB, 2.5 instead of 3.7 GB of memory on the CPU, on independent songs as good as before
* new download in the pre-release models-v4 (`ultrastar-pitch --download-models`, gui "Download models"), until then the file of the earlier versions is used and the program points to the download
* short README, the details are on pages of their own in [docs/](docs/)

## 2.2.0
* automatic timing: lyrics from the web work as they are (lines that are not sung are left out, repeats that are not written out are added, "[Chorus]" and "x2" are resolved, the program lists what it changed; `--exact-lyrics` switches this off)
* singing that is not in the lyrics hardly pulls the lines away from their place any more (`--no-wildcard` for the alignment of 2.1.0)
* uncertain lines are listed and a time in the lyrics ("@1:15") corrects them
* another run for one of the last five songs takes seconds (`--no-cache` keeps nothing)
* ten more languages, a question if the lyrics look like another language
* pitch detection for all songs of a folder (`ultrastar-pitch FOLDER`, gui "Load folder")
* "(new)" behind the title of the new files, `--accept-new` (gui "Accept new files...") lets them take the place of the old ones
* `notes_new.txt` is written next to the note file and not into the current folder
* cancel button and time left
* the Python package installs the CPU package of ONNX Runtime, an NVIDIA graphics card needs one more step (see [installation](docs/installation.md#nvidia-graphics-card), also for updates)
* 3.5 GB of free graphics memory are enough (the automatic timing of 2.1.0 stopped with 8 GB or less)
* the telemetry of ONNX Runtime is switched off
* the binaries contain only the hyphenation dictionaries the tool uses
* written note files get the usual permissions (linux, macOS)
* the note file of the automatic timing never replaces the lyrics file, messages instead of tracebacks for a missing file, unusable lyrics and Ctrl+C
* the windows binary opens no console windows any more
* in python code, `progress` of the pipelines is a `Progress` object instead of a function
* automatic tests

## 2.1.0
* automatic timing: complete note files from audio and lyrics (`--lyrics`, gui "Create from lyrics...")
* pitch model pitchnet_2026_12_12 and note context network trained without the notes whose labels four other votes contradict
* vocal separation without the STFT in the model file (91 MB) and with chunks that overlap by 0.16 s (about a quarter faster)
* new downloads in the pre-release models-v3
* linux binary (AppImage)
* the binaries contain an audio-only FFmpeg 9.0.3 (LGPL)
* gui layout that adapts to the system fonts
* old model files are deleted on request (gui, `--remove-old-models`)
* python 3.10 or newer
* the CPU package of onnxruntime where no GPU package exists (e.g. macOS)

## 2.0.0
* new pitch model pitchnet_2026_11_13 (per frame, tuning corrected) and note context network (197 test songs 78.8 % -> 83.8 % of the notes exact)
* note file format v1/v2
* optional RMVPE ensemble and vocal separation
* timing check, repetition pooling and soft key prior
* note file checks and fixes (rules of ultrastar-scripts) also without the pitch detection for whole folders
* pitches keep their octave
* evaluation scripts in dev/

## 1.0.1 and older

| version | changelog |
|---|---|
| 1.0.1 | fixed encoding issues and enforce python version |
| 1.0.0 | minimalistic gui, new preprocessing algo, new model, api restructuring |
| 0.82 | use dynamic stride to accelerate processing, removed model initializer, minor fixes |
| 0.81 | fixed exception for silent audio input |
| 0.80 | switched to onnx framework for model load and inference |
| 0.73 | added support for ansi encoded note.txt files |
| 0.72 | optimized performance with micro optimizations |
| 0.71 | switched from median to highest likelihood pitch evaluation |
| 0.70 | use statistical distribution to improve the prediction |
| 0.64 | switched from scipy.io to wave library to load audio |
| 0.6x | improved model accuracy and prediction speed |
| 0.60 | switching from average to median pitch evaluation, changed license |
| 0.50 | implemented PCA, bumped tensorflow to version 2 and improved model accuracy and speed |
| 0.41 | fixed behavior for some edge cases |
| 0.40 | complete restructuring and application works as command line application |
| 0.34 | bug fixes |
| 0.33 | using absolute paths instead of relative ones |
| 0.32 | added model to PyPi repo -> is now used by default |
| 0.31 | substitute license field with classifier and updated installer script |
| 0.30 | added deep learning support and improved source code readability |
| 0.21 | got pyinstaller running -> binary doesn't need separate ffmpeg anymore |
| 0.20 | replaced pydub by subprocess and scipy wavfile read -> faster processing |
| 0.10 | first running implementation |
