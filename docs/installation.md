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
`uv tool install ultrastar-pitch`

### Linux (Debian, Ubuntu)

Open a terminal and type:  
`sudo apt-get install ffmpeg`  
`uv tool install ultrastar-pitch`

The command-line mode does not require Tkinter. For the optional graphical interface,
install Tkinter on Ubuntu with:  
`sudo apt install python3-tk`

## NVIDIA graphics card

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

## Telemetry

The telemetry of ONNX Runtime is on by default in its official builds. Since version 2.2.0 the tool switches
it off: it sets the environment variable `ORT_DISABLE_TELEMETRY=1`, unless you have set it yourself.
With version 2.1.0 you can set it by hand.
