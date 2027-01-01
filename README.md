# ultrastar_pitch
This python application helps to make songs for UltraStar Deluxe:

* it finds the **pitches** of an existing note file, for one song or for a whole folder
* it writes a **complete new note file** (timing, syllables and pitches) from an audio file and its lyrics
* it includes an interactive **Qt Song Editor** (piano-roll, waveform & log-frequency spectrogram, audio/MIDI/metronome playback, editable lyrics, and a **USDX Preview & Live Test-Sing** mode with microphone scoring)
* it **checks** note files and fixes overlapping notes, line breaks, spaces, and missing headers/media

It has a graphical Song Editor and a lean command line (usable without Qt) and runs on Windows and Linux.

> **AI assistance from version 2.0.0 on:** versions 2.x and 3.x are developed with the help of AI systems
> (Anthropic's Claude and Google's Gemini). The pitch models, pipelines, evaluation scripts, the v3.0 Qt Song Editor,
> and parts of the documentation were designed, implemented and measured with their help; the maintainer set the goals
> and decided which changes went into the software. If you run into problems with newer versions, version 1.0.1, the last
> version without AI assistance, is still available: `uv tool install --python 3.8 "ultrastar-pitch==1.0.1"`
> (or `pip install ultrastar-pitch==1.0.1` with Python 3.7 or 3.8), and the windows binary of version 1.0.0 is on
> the [releases page](https://github.com/paradigmn/ultrastar_pitch/releases/tag/v1.0.0). Please report problems
> as an [issue](https://github.com/paradigmn/ultrastar_pitch/issues).

## installation
**Program for Windows or Linux:** download `ultrastar_pitch.exe` or `ultrastar_pitch-x86_64.AppImage` from the
[releases page](https://github.com/paradigmn/ultrastar_pitch/releases) and start it. On Linux make it executable first:  
`chmod +x ultrastar_pitch-x86_64.AppImage`.

**Python package:** install [uv](https://docs.astral.sh/uv/) and ffmpeg, then:  
* with the graphical Song Editor: `uv tool install "ultrastar-pitch[gui]"` (start with `ultrastar-pitch-gui` or `ultrastar-pitch -g`)  
* command line / Python API only (no Qt or audio dependencies): `uv tool install ultrastar-pitch`

More details and help with problems: [installation](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/installation.md)

### graphics card
A graphics card can be much faster than the CPU, above all for the automatic timing. "Test graphics card..." in the window
(`ultrastar-pitch --graphics-card`) tests the one of your computer, explains the result and uses the card if you agree:
[details](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/installation.md#graphics-card). The Python package
can use NVIDIA cards with CUDA instead: [instructions](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/installation.md#nvidia-graphics-card).

## usage
| what you want | Song Editor (GUI) | command line |
|---|---|---|
| edit notes, lyrics, timing & play back | `File → Open…` (or drag & drop) | `ultrastar-pitch -g name.txt` / `ultrastar-pitch-gui` |
| test-sing like UltraStar Deluxe (with optional mic scoring) | `USDX Preview` (`F5`) | — |
| pitches for one song | `AI Timing + Pitch` → **Detect Pitches** | `ultrastar-pitch name.txt` |
| pitches for all songs of a folder | `AI` tab → **Batch Process Folder…** | `ultrastar-pitch songs/` |
| replace the old files by the new ones (backups stay) | `AI` tab → **Accept New Files…** | `ultrastar-pitch --accept-new songs/` |
| a new note file from audio and lyrics | `File → Create from Audio File…` | `ultrastar-pitch "Artist - Title.mp3" --lyrics lyrics.txt --language en` |
| check & auto-fix note files (DRC) | `DRC` tab → **Fix all fixable issues** | `ultrastar-pitch --check-only songs/` |
| download the optional models | `AI` tab → **Manage Models…** | `ultrastar-pitch --download-models` |
| see whether the graphics card is faster than the CPU | `AI` tab → **Graphics Card (GPU)…** | `ultrastar-pitch --graphics-card` |

The pitch detection does not change the old note file. The new one, `notes_new.txt` or in a folder `<name>_new.txt`, is
written next to it and has "(new)" behind the title, so you can tell the two apart in the game.

A note file from lyrics is a first draft to check and correct in an editor. The program lists the lines that may be in the
wrong place.

## optional models
Three large models are not part of the package. "Download models" loads them all (407 MB):

| model | size | needed for | license |
|---|---|---|---|
| RMVPE | 186 MB | automatic timing; much better pitches | MIT |
| SC-Former Small | 32 MB | automatic timing; separated vocals (`-s`) | MIT, but see below |
| lyrics alignment | 189 MB | automatic timing | MIT |

SC-Former was trained on MUSDB18-HQ and MoisesDB, whose recordings may only be used for education and non-commercial
research. Whether that restricts the weights is not settled (details in
[THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md)).

## how good is it?
Measured on 288 songs that were not used for training or tuning, against their note files:

* **pitches:** 86.5 % of the notes are right on the mix, 87.2 % with separated vocals (version 2.3.0: 84.8 % / 85.7 %)
* **automatic timing:** 84.6 % of the words start within 0.1 s, 1.4–1.5 % are more than half a second off; the list of uncertain lines (3.5 % of lines) holds 51 % of the gross errors (59 % precision)

It depends on the song: with separated vocals half of the songs get between 82 and 93 % of the pitches right (version 2.3.0), one in twenty
less than about 65 %. More numbers: [accuracy](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/accuracy.md)

## documentation
* [pitches for existing note files](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/pitch-detection.md): folders, accepting the new files, cancelling
* [automatic timing](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/automatic-timing.md): languages, lyrics from the web, correcting a line
* [checks and fixes for note files](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/note-file-checks.md)
* [optional models](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/models.md): where they are stored, licenses, removing old files
* [command line options](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/command-line.md)
* [installation](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/installation.md): graphics card, updates, telemetry
* [accuracy](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/accuracy.md) and [how it works](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/how-it-works.md)
* [development](https://github.com/paradigmn/ultrastar_pitch/blob/master/docs/development.md): tests, building the binaries; training and evaluation: [dev/](https://github.com/paradigmn/ultrastar_pitch/blob/master/dev/README.md)
* [changelog](https://github.com/paradigmn/ultrastar_pitch/blob/master/CHANGELOG.md)

## credits
The line break rules, the whitespace fix and the style checks of `note_hygiene` are adapted from [ultrastar-scripts](https://github.com/barbeque-squared/ultrastar-scripts) by barbeque-squared, used under the MIT license (see [THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md)). Thanks for sharing them!
The automatic timing splits unknown words with [Pyphen](https://github.com/Kozea/Pyphen) and its hyphenation
dictionaries, and its lyrics alignment model is a fine-tuning of
[oliverguhr/wav2vec2-base-german-cv9](https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9) (MIT), itself a
fine-tuning of [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) (Apache 2.0). The other two optional
models are [RMVPE](https://github.com/Dream-High/RMVPE), in the ONNX version of
[Scicom](https://huggingface.co/Scicom-intl/rmvpe-onnx), and the vocal separation network SC-Former Small of Roman
Solovyev's [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training). All licenses
are in [THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md).

## citation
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
