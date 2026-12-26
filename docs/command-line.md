# Command line options

[Overview](../README.md)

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
| --graphics-card | test the graphics card and use it if you agree, `--graphics-card off`: back to the CPU ([details](installation.md#graphics-card)) |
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
