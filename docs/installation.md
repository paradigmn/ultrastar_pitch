# Installation

[Overview](../README.md)

## Windows and Linux programs

The [binaries](https://github.com/paradigmn/ultrastar_pitch/releases) for windows (`ultrastar_pitch.exe`) and linux (`ultrastar_pitch-x86_64.AppImage`) automatically start as a graphical user application. Everything should run out of the box.

If the windows binary does not start, install the current [Microsoft Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).

On linux, make the AppImage executable and start it: `chmod +x ultrastar_pitch-x86_64.AppImage`, then `./ultrastar_pitch-x86_64.AppImage`. It runs on x86_64 systems with glibc 2.28 or newer (for example Ubuntu 20.04, Debian 10, AlmaLinux/RHEL 8 and newer). Where FUSE is not available (for example in containers), add `--appimage-extract-and-run`. Like the windows binary it opens the window; `--lyrics`, `--check-only`, `--accept-new` and `--download-models` also work without a window.

## Python package

Install [uv](https://docs.astral.sh/uv/) first. It also downloads Python if it is missing. Then do the following.

### Windows

Install the newest build of [ffmpeg](https://ffmpeg.org/download.html) ([instructions in German](https://de.wikihow.com/FFmpeg-unter-Windows-installieren))  
Open CMD/PowerShell and type:  
* with the Qt Song Editor: `uv tool install "ultrastar-pitch[gui]"` (or `pip install "ultrastar-pitch[gui]"`)  
* command line / Python API only (without Qt or miniaudio): `uv tool install ultrastar-pitch`

Start the Song Editor with `ultrastar-pitch-gui` or `ultrastar-pitch -g`.

### Linux (Debian, Ubuntu)

Open a terminal and type:  
`sudo apt-get install ffmpeg`  
* with the Qt Song Editor: `uv tool install "ultrastar-pitch[gui]"`  
* command line / Python API only: `uv tool install ultrastar-pitch`

The Song Editor uses Qt 6 (`PySide6-Essentials`) and `miniaudio` (no Tkinter required). On minimal Linux desktops where Qt X11 reports a missing cursor or OpenGL library, install:  
`sudo apt-get install libxcb-cursor0 libegl1`

## Graphics card

The program computes on the CPU. The large models (vocal separation, RMVPE, lyrics alignment) can also run on a graphics
card of NVIDIA, AMD, Intel or Apple, in the binaries too and without CUDA. Whether it computes right and whether it is faster
depends on the card and its driver, so there is a test: "Test graphics card..." in the window, or  
`ultrastar-pitch --graphics-card`

The first time, the test downloads a plugin of ONNX Runtime by Microsoft from pypi.org into the user data folder
(`onnxruntime-ep-webgpu`, MIT license, a beta version; 18 MB on windows, 7 MB on linux). Then the CPU and the graphics card
compute the same sound, in a process of its own, because a driver can crash. This takes about a minute, longer on slow
computers. Afterwards the program explains the result:

| result | what happens |
|---|---|
| the graphics card is faster, or hardly faster | the program asks whether you want to use it |
| the graphics card is slower | the CPU goes on; this is common for graphics that are built into the processor |
| it computes wrong results, crashes, hangs or has too little memory | the CPU goes on; a newer driver can help |
| there is no graphics card the program can use | the CPU goes on; the program says what is missing |

If you use the graphics card:

* A song of 4:48 minutes took 49 instead of 170 s with the automatic timing, 32 instead of 133 s for the pitch detection
  with `-s` and 10 instead of 16 s without it (Quadro RTX 5000 and Xeon Silver 4110, linux). Cards of AMD, Intel and Apple
  are not measured yet.
* It needs up to 4 GB of graphics memory while a song is computed, and the screen can react slowly.
* Now and then a note differs from the result of the CPU by the smallest step of the time grid.
* If the graphics card fails, the CPU goes on with the song, and the program says so.
* The test is needed again after a change: another graphics card, another file of a large model, an update of ONNX Runtime
  or of the plugin. Until then the CPU computes, and the program says so.
* If the program crashes, hangs or writes strange notes, switch the graphics card off again, with the same button or with
  `ultrastar-pitch --graphics-card off`.

It needs:

* windows: a graphics card with Direct3D 12 and a current driver of its maker
* linux: a Vulkan driver (the package `mesa-vulkan-drivers`, or the driver of NVIDIA) and `libvulkan.so.1` (the package
  `libvulkan1` or `vulkan-loader`)
* macOS: a computer with an Apple processor and macOS 14 or newer
* the Python package: Python 3.11 or newer and ONNX Runtime 1.24.4 or newer

To remove the plugin, delete the folder `webgpu-0.6.0` in the [user data folder](models.md).

## NVIDIA graphics card

With CUDA an NVIDIA graphics card is a bit faster still (35 instead of 49 s in the example above), but there is more to
install, and the binaries can't use it. It needs 3.5 GB of free graphics memory, the driver, CUDA and cuDNN in the versions
[ONNX Runtime asks for](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements),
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

## Telemetry

The telemetry of ONNX Runtime is on by default in its official builds. Since version 2.2.0 the tool switches
it off: it sets the environment variable `ORT_DISABLE_TELEMETRY=1`, unless you have set it yourself.
With version 2.1.0 you can set it by hand. The plugin for the graphics card follows the same variable.
