## Models for ultrastar_pitch: lyrics alignment (CTC), second version, and a smaller vocal separation file

This pre-release only hosts ONNX models. **It is not a program release**; the application itself is published separately (see the latest regular release). The files of the pre-releases `models-v1` and `models-v2` stay unchanged, so older versions of the application keep working.

The lyrics model finds the time of every character of the lyrics in the sung vocals. The automatic timing of ultrastar_pitch 2.1.0 and later (lyrics + audio → note file) uses it, together with the vocal separation. The application downloads both files with `ultrastar-pitch --download-models` or the button "Download models".

| File | Size | Purpose |
|---|---|---|
| `ctc_lyrics_2026_12_14.onnx` | 189 MB | character model (CTC) for the alignment of sung lyrics: English, German and other languages written in Latin letters |
| `ctc_lyrics_2026_12_14.onnx.json` | 1 KB | characters and settings of the model, needed next to the ONNX file |
| `htdemucs_vocals_nostft_2026_12_15.onnx` | 91 MB | vocal separation: the model of `htdemucs_vocals_fp16.onnx` (`models-v1`, 154 MB) without the STFT inside the file |
| `LICENSE-Apache-2.0.txt` | 11 KB | license text of the base model facebook/wav2vec2-base |
| `models-v3.sha256` | | SHA-256 checksums of these files |

### What changed against `models-v2`
Same architecture, characters and interface; the training recipe of `ctc_lyrics.onnx` was run with twice the training steps (12 instead of 6 passes over the training lines). Checked with three training runs of each recipe, the longer training places fewer words more than 0.5 s off in the automatic timing, most of all in lines where backing vocals are as loud as the lead.

Automatic timing on the 197 test songs (full timing pipeline; song means):

| | words within 50 ms | words more than 0.5 s off | line starts within 100 ms |
|---|---|---|---|
| speech models used before `models-v2` | 53.1 % | 10.5 % | 68.3 % |
| `models-v2` (`ctc_lyrics.onnx`) | 58.1 % | 5.3 % | 77.8 % |
| `models-v3` (this model) | 58.1 % | 5.2 % | 78.1 % |
| English (139): v2 → v3 | 61.6 % → 61.7 % | 5.2 % → 5.1 % | 79.8 % → 80.3 % |
| German (39): v2 → v3 | 52.5 % → 52.4 % | 2.6 % → 2.6 % | 75.5 % → 75.3 % |

The differences between v2 and v3 on the test songs are small and, except the English line starts, within the statistical uncertainty. Used alone, without the onset step of the timing pipeline, this model places about 1 point fewer words within 50 ms than `ctc_lyrics.onnx`; the full pipeline makes this up.

The model computes as fast as `ctc_lyrics.onnx` (same architecture and size; about 19 s per 4 minutes of audio on a CPU with 8 threads, measured for `ctc_lyrics.onnx`).

### Vocal separation without the STFT in the file
`htdemucs_vocals_fp16.onnx` (`models-v1`) contains, besides the network, the STFT and inverse STFT of the export as large fixed tables (67 MB). In `htdemucs_vocals_nostft_2026_12_15.onnx` the application computes both with numpy instead; the network and its weights are the same. The weights are stored in 16 bits where this is exact (all but one small table, which stays in 32 bits), so the file computes exactly like its 32-bit export.

| | `htdemucs_vocals_fp16.onnx` | this file |
|---|---|---|
| file size | 154 MB | 91 MB |
| time for three songs (4.0, 5.4 and 13.7 min) on a CPU with 8 threads, decoding included | 570 s | 548 s (-3.7 %) |
| peak memory of that run | 5.05 GB | 4.93 GB |

Measured on 249 songs, the separated vocals (16 kHz, as the application uses them) differ from those of `htdemucs_vocals_fp16.onnx` by 73.5 dB (median signal to difference ratio, lowest song 58.9 dB); against a PyTorch reference the new file is slightly closer than `htdemucs_vocals_fp16.onnx`, whose STFT tables are rounded to 16 bits.

### Use
The application needs no further settings. To use the lyrics model with the development scripts of the repository, keep `ctc_lyrics_2026_12_14.onnx` and `ctc_lyrics_2026_12_14.onnx.json` in the same folder and pass the model, e.g.:

    python dev/timing_baseline_ctc.py --model onnx:/path/to/ctc_lyrics_2026_12_14.onnx ...

`htdemucs_vocals_nostft_2026_12_15.onnx` has the inputs `input` [1, 2, 343980] (7.8 s of stereo audio at 44.1 kHz, normalised with mean and standard deviation of the whole song, as for `htdemucs_vocals.onnx`) and `spec` [1, 2, 2048, 336, 2] (its STFT as real and imaginary part: n_fft 4096, hop 1024, periodic Hann window, normalised, reflect padding as in `HTDemucs._spec` of Demucs); outputs `spec_out` [1, 1, 2, 2048, 336, 2] and `time_out` [1, 1, 2, 343980]; the vocals are `time_out` plus the inverse STFT of `spec_out` (as in `HTDemucs._ispec`). The ONNX metadata key `stft` repeats this.

Check the download with:

    sha256sum -c models-v3.sha256

Interface of the lyrics model (the same as in `models-v2`): input `audio` [1, samples], float32, 16 kHz mono vocals, normalised to zero mean and unit variance (`"normalize": true` in the JSON file; the scripts feed chunks of 30 s with 2 s of context on each side and normalise every chunk); output `logits` [1, frames, 34], one frame per 20 ms. The JSON file lists the 34 outputs: blank (index 0), word separator `|` (index 1), apostrophe, a-z, ä ö ü ß and `<unk>`.

### Sources and licenses
* **ctc_lyrics_2026_12_14.onnx**: own model of ultrastar_pitch, published under the MIT license of ultrastar_pitch (see `LICENSE` in the repository). It is a fine-tuning of [oliverguhr/wav2vec2-base-german-cv9](https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9) (MIT license as declared on its model page), which is itself a fine-tuning of [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) (wav2vec 2.0, Baevski et al., Facebook AI; Apache License 2.0, text in `LICENSE-Apache-2.0.txt`). Changes: all layers after the convolutional feature encoder were trained further for sung lyrics, the output layer was resized to one set of characters for all languages, and the model was exported to ONNX with its weights stored in 16 bits. The training used the separated vocals of the training songs of ultrastar_pitch and the lyrics of their UltraStar note files, written by members of the UltraStar community. The model file contains no audio, lyrics or note data. Details: `THIRD_PARTY_NOTICES.md` in the repository.
* **htdemucs_vocals_nostft_2026_12_15.onnx**: ONNX export of the vocals model of the pretrained `htdemucs_ft` ([Demucs](https://github.com/facebookresearch/demucs), Défossez et al., Meta AI), like `htdemucs_vocals.onnx` in `models-v1` but with the STFT and inverse STFT left out of the graph. The weights are not modified.

### Disclaimer
The model files are provided **as is and without any warranty**. The base models of the lyrics model remain under their own licenses (MIT, Apache License 2.0).

There is **no license that allows every use of the pretrained Demucs weights**. The author of Demucs states that they "[are not covered by the MIT license, and are provided only for scientific purposes](https://github.com/facebookresearch/demucs/issues/327#issuecomment-1134828611)" and that no clearer license can be granted ([README of Demucs](https://github.com/adefossez/demucs/blob/829d21890023800713e5dd231c67e43ecc06069b/README.md#license)). `htdemucs_vocals_nostft_2026_12_15.onnx` is a format conversion of these weights and is uploaded at the maintainer's own responsibility. All rights remain with the respective rights holders. If you are a rights holder and object to the distribution of a file, please open an issue; the file will be removed promptly.

Whether and how you may use the files (in particular commercially) is your own responsibility.
