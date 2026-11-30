# Third party notices

## ultrastar-scripts

Source: https://github.com/barbeque-squared/ultrastar-scripts

Used in `ultrastar_pitch/note_hygiene.py`: the line break rules of `fix_linebreaks.py`, the whitespace fix of
`fix_whitespace.py` and the style checks of `check.py`, adapted (the adapted parts are marked in the source).

```
MIT License

Copyright (c) 2020 barbeque.squared@gmail.com

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## FFmpeg (Windows binary only)

Source: https://ffmpeg.org

The Windows binary (`ultrastar_pitch.exe`, built with `setup.spec`) contains an unmodified `ffmpeg.exe`, which decodes
the audio files. The Python package does not contain FFmpeg; it calls the `ffmpeg` installed on the system.

- Release 2.0.0: FFmpeg 9.0.2, "release essentials" build by gyan.dev (https://www.gyan.dev/ffmpeg/builds/).
- License: FFmpeg itself is licensed under the GNU LGPL v2.1 or later; the gyan.dev builds enable GPL parts and are
  licensed under the GNU GPL v3 (https://www.gnu.org/licenses/gpl-3.0.html). The license text and the build
  configuration come with the build archive.
- Source code of FFmpeg 9.0.2: https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz (all releases:
  https://ffmpeg.org/download.html); the configuration of the build is listed by `ffmpeg -version`.

FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project. The GPL applies to `ffmpeg.exe` only;
ultrastar_pitch runs it as a separate program and stays under the MIT license.
