## Models for ultrastar_pitch: vocal separation with SC-Former Small

This pre-release only hosts an ONNX model. **It is not a program release**; the application itself is published separately (see the latest regular release). The files of the pre-releases `models-v1` to `models-v3` stay unchanged, so older versions of the application keep working.

The model separates the vocals from a song. The versions of ultrastar_pitch after 2.2.0 use it for the option `-s` and for the automatic timing (lyrics + audio → note file), instead of the Demucs files of `models-v1` and `models-v3`. The application downloads it with `ultrastar-pitch --download-models` or the button "Download models".

| File | Size | Purpose |
|---|---|---|
| `scformer_vocals_2026_12_25.onnx` | 32 MB | vocal separation: SC-Former Small, vocals only |
| `LICENSE-MIT-SC-Former.txt` | 1 KB | license of the network and its weights |
| `models-v4.sha256` | | SHA-256 checksums of these files |

### What changed against the Demucs file of `models-v3`

| | `htdemucs_vocals_nostft_2026_12_15.onnx` | this file |
|---|---|---|
| file size | 91 MB | 32 MB |
| 60 s of audio on a CPU with 8 threads | 23.9 s | 21.8 s |
| peak memory of that run | 3.7 GB | 2.5 GB |
| song of 170 s on an NVIDIA RTX 5000 | 7.4 s | 4.9 s |

Results of the application with both files, on songs that were not used for training (difference with its 95 % interval; the other networks were trained with vocals from Demucs and are unchanged here, training them on vocals from SC-Former gave no gain). First 288 songs on which no setting of the application was chosen:

| | Demucs | SC-Former | difference |
|---|---|---|---|
| automatic timing with the text of the note files: words more than 0.5 s off | 1.66 % | 1.53 % | -0.13 [-0.60, +0.21] |
| words within 50 ms | 51.45 % | 51.63 % | +0.18 [-0.18, +0.56] |
| line starts within 100 ms | 82.11 % | 82.49 % | +0.38 [-0.10, +0.83] |
| pitch detection with mix and vocals: notes with the right pitch class | 85.60 % | 85.74 % | +0.15 [-0.01, +0.36] |

Both are equally good: without the five songs that change the most, the words more than 0.5 s off differ by -0.01 [-0.12, +0.11] points. German songs did a little worse (0.69 -> 1.00 %), English songs better (2.93 -> 2.23 %). The validation songs, on which settings were chosen:

| | Demucs | SC-Former | difference |
|---|---|---|---|
| automatic timing with the text of the note files, 249 songs: words more than 0.5 s off | 1.49 % | 1.61 % | +0.11 [-0.08, +0.34] |
| words within 50 ms | 62.59 % | 62.51 % | -0.08 [-0.45, +0.30] |
| line starts within 100 ms | 87.05 % | 87.07 % | +0.03 [-0.33, +0.38] |
| automatic timing with lyrics from the web, 188 songs: words more than 0.5 s off | 1.25 % | 1.48 % | +0.23 [+0.03, +0.46] |
| pitch detection with mix and vocals, 249 songs: notes with the right pitch class | 89.60 % | 89.63 % | +0.02 [-0.11, +0.15] |

### Use
The application needs no settings. Interface for other programs: input `spec` [1, 4, 2048, 348], float32, the STFT of 352,800 samples (8 s) of stereo audio at 44.1 kHz, which is not normalised: real and imaginary part of the left, then of the right channel; n_fft 4096, hop 1024, window `0.5 * (1 - cos(2 * pi * (k + 1) / 4097))` for k = 0 .. 4095, no scaling, 3072 zeros in front of the signal and zeros behind it up to 348 frames, without the highest bin (22.05 kHz). Output `mask` [1, 4, 2048, 348], a complex mask in the same order; the vocals are the inverse STFT of the product of mask and STFT. `mask_stft` and `mask_istft` in `ultrastar_pitch/vocal_separator.py` do both with numpy. The ONNX metadata names the samples of a chunk (`segment`).

Check the download with:

    sha256sum -c models-v4.sha256

### Source and license
SC-Former Small of [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) by Roman Solovyev (ZFTurbo), [release v1.0.24](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24), file `scformer_fp16_musdb_moises_sdr_9.3759.ckpt`. Code and weights are published under the MIT license (text in `LICENSE-MIT-SC-Former.txt`; the author [confirms it for the weights of his models](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245)).

Changes: exported to ONNX with `dev/export_scformer_vocals.py` of the repository, without the parts for drums, bass and other instruments and without the STFT; the Fourier transforms inside the network are written as products with constant tables. The values of the weights are not changed. On a test signal the exported file differs from the original network by at most 0.00012 (peak of the signal 0.28).

**The recordings the network was trained on are not free:** [MUSDB18-HQ](https://zenodo.org/records/3338373) is provided for educational purposes only, [MoisesDB](https://github.com/moises-ai/moises-db) under the Creative Commons license BY-NC-SA 4.0. The model file contains no recordings. Whether such restrictions pass from the training data to the weights is not settled legally.

### Disclaimer
The model file is provided **as is and without any warranty** and is uploaded at the maintainer's own responsibility. All rights remain with the respective rights holders. If you are a rights holder and object to the distribution of the file, please open an issue; the file will be removed promptly.

Whether and how you may use the file (in particular commercially) is your own responsibility.
