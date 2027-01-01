# Development

[Overview](../README.md)

## Local development

Create the project environment and install all locked dependencies (including the Qt Song Editor `[gui]` extra) with:  
`uv sync --extra gui`

Run the command-line tool or the Song Editor with:  
`uv run ultrastar-pitch`  
`uv run ultrastar-pitch-gui`

To work on the lean CLI/API only (without PySide6 or miniaudio):  
`uv sync`

or, to use an NVIDIA graphics card, with:  
`uv run --with onnxruntime-gpu ultrastar-pitch`

An environment made for version 2.1.0 or older still contains `onnxruntime-gpu`. Run `uv sync` there before the next
`uv run`, which would leave both packages in it.

Dependencies are declared without version pins in `pyproject.toml` and resolved in `uv.lock`.
Refresh the lockfile to the newest compatible versions with:  
`uv lock --upgrade`

## Tests

The tests in `tests/` run without songs and without the downloaded models, on artificial songs whose texts are made up:  
`QT_QPA_PLATFORM=offscreen uv run --extra gui --group test pytest`

CLI-only tests (verifying lazy imports without PySide6/miniaudio) run with:  
`uv run --group test pytest`

They take about a minute. Without ffmpeg, a display (gui) or the downloaded models the tests that need them are
skipped. Complete note files are compared with fixed examples in `tests/data/`; after an intended change of the
results `UPDATE_GOLDEN=1 uv run --group test pytest` writes them again, and `git diff` shows what became different.
GitHub runs the tests with every push to `master` and every pull request (`.github/workflows/tests.yml`).

## Build the binaries

The software can be compiled into a standalone binary. The GitHub workflow `.github/workflows/build.yml` does this: started by hand (Actions tab, "Run workflow"), it leaves `ultrastar_pitch.exe` (windows) and `ultrastar_pitch-x86_64.AppImage` (linux) as downloads of the run; a pushed tag `v*` that matches the version of the package also creates a draft release with the binaries, the wheel and the source code of the bundled ffmpeg. Windows builds with Python 3.14; the Linux AppImage builds on AlmaLinux 8 with Python 3.13 (selecting `PySide6-Essentials <6.10` `manylinux_2_28` wheels for glibc 2.28 compatibility), both with `--extra gui` and the locked dependencies of `uv.lock`.

The workflow checks the archive contents (`.github/scripts/check_exe.py`), starts the packaged Qt Song Editor in headless smoke-test mode (`ULTRASTAR_PITCH_GUI_SMOKE_TEST=1`), and lets each binary compute a part of two freely licensed songs from [UltraStar-Deluxe/songs](https://github.com/UltraStar-Deluxe/songs): `.github/scripts/check_song.py` downloads the songs, lets the program download its models and make note files from the lyrics, and compares them with the published note files. Then it runs the test of the graphics card (`--graphics-card`), which must end with a result although the computers of GitHub have none. This takes a few minutes and also works with a binary built by hand:  
`python .github/scripts/check_song.py --ffmpeg ffmpeg/bin/ffmpeg.exe --work song-check dist/ultrastar_pitch.exe`

To build the binary by hand on Windows, place an `ffmpeg.exe` at "ffmpeg\bin\ffmpeg.exe" within the project root directory (see setup.spec). The workflow uses a small audio-only build made on Linux with `bash .github/scripts/build_ffmpeg_audio.sh windows <folder>` (packages mingw-w64, gcc, nasm, make, curl, xz-utils). Then install the dependencies and run PyInstaller within CMD/PowerShell:  
`uv sync --extra gui --group dev`  
`uv run pyinstaller setup.spec`

On linux, setup.spec makes a folder (`dist/ultrastar_pitch/`) instead of a single file, and `bash .github/scripts/build_appimage.sh dist/ultrastar_pitch ultrastar_pitch-x86_64.AppImage` packs it into the AppImage (with pinned releases of appimagetool and the AppImage runtime). Its ffmpeg comes from `bash .github/scripts/build_ffmpeg_audio.sh native <folder>` and goes to "ffmpeg/bin/ffmpeg". The libraries of the build system end up in the AppImage, so build on an old system: the workflow uses an AlmaLinux 8 container (glibc 2.28) with the packages gcc, make, nasm, curl, xz, binutils and git. The old C++ library of that system would keep the graphics drivers of newer ones from loading, so `.github/scripts/system_libraries.py`, which runs before the program, takes the library of the user's system if it is newer.

## To do

* automatic timing: number words for the languages other than English and German
