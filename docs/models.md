# Optional models

[Overview](../README.md)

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

## The three models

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
  (83.8 % -> 84.6 % on 197 songs with the models of version 2.0.0; newer numbers under [accuracy](accuracy.md)). An existing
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
  alignment model of the [automatic timing](automatic-timing.md), a [wav2vec 2.0](https://huggingface.co/facebook/wav2vec2-base)
  model fine-tuned for sung lyrics (English, German and other languages in Latin letters).

## Old files, and how to remove the models

The downloads stay in the user data folder until they are deleted (it is not a temporary folder). Files of earlier
versions are not deleted automatically: after a download, the gui lists the files this version no longer needs
(the Demucs files, which the new vocal model replaces: `htdemucs_vocals_nostft_2026_12_15.onnx` of the versions 2.1 and
2.2, `htdemucs_vocals.onnx` of version 2.0; and leftovers of interrupted downloads) and deletes them only if you agree;
on the command line `ultrastar-pitch --remove-old-models` does the same. The older versions still use their files and
download them again if they are missing. To remove all models, delete the folder.
