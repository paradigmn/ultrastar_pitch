# Checks and fixes for note files

[Overview](../README.md)

Besides the pitches the tool checks the structure of the note file and reports problems as warnings: overlapping notes, line breaks before the end of a note or after the start of the next one, double line breaks, notes without length or text, lines after `E`. On request it also fixes the output file (`--fix`, checkboxes in the gui):

* `structure`: overlapping notes are shortened, line breaks are moved into the pause, double line breaks and lines after `E` are removed
* `linebreaks`: every line break is put where the [ultrastar-scripts](https://github.com/barbeque-squared/ultrastar-scripts) of barbeque-squared put it (a fixed distance before the next line, depending on the pause); in files with very short beats (under about 30 ms, twice the usual `#BPM`) a line break at the same time as in a file with the usual beats is also accepted
* `whitespace`: a space at the end of a syllable moves to the start of the next one (ultrastar-scripts)

`ultrastar-pitch --fix all` applies all three, `--fix structure,linebreaks` a selection; without `--fix` only the pitches change. `--lint` (gui: "Style hints") also lists style hints: line break positions, spaces, the share of golden notes, missing `#YEAR`, `#LANGUAGE`, `#GENRE` or `#VERSION`, missing cover, background or video files.

## Without the pitch detection

The checks also run alone, without the pitch detection (no audio, no models, a fraction of a second per file): `ultrastar-pitch --check-only notes.txt` checks one file, `ultrastar-pitch --check-only songs/` all note files of a folder and its subfolders (13,000 files in about 30 s, without the new files that this tool has written next to them) and lists only the files with findings. With `--fix` a fixed copy `<name>_fixed.txt` is written next to every file a fix changes, the originals stay as they are; `--lint` adds the style hints. In the gui the "Check" button does the same for the chosen file.
