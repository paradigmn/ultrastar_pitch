## Optional models for ultrastar_pitch 2.0.0 and later

This pre-release only hosts two optional ONNX models (the vocal separation model in two formats). **It is not a program release**; the application itself is published separately (see the latest regular release).

ultrastar_pitch works without these files. If they are installed, the pitch detection improves:

| File | Size | Purpose | Effect (197 songs, share of correct pitch classes) |
|---|---|---|---|
| `rmvpe.onnx` | 186 MB | vocal pitch model, combined with the built-in classifier | 68.8 % → 73.6 % |
| `htdemucs_vocals_fp16.onnx` | 154 MB | vocal separation (option `-s` / GUI checkbox), both models then also run on the isolated vocals; weights stored in 16 bit. No released version downloads this file; 2.1.0 and later use a smaller one from [models-v3](https://github.com/paradigmn/ultrastar_pitch/releases/tag/models-v3) | 73.6 % → 75.5 % |
| `htdemucs_vocals.onnx` | 304 MB | the same model in 32 bit, downloaded by version 2.0.0 | |
| `models-v1.sha256` | | SHA-256 checksums of the files | |

### Installation
Copy the files into the user data folder of ultrastar_pitch (only one of the two vocal models; save `htdemucs_vocals_fp16.onnx` as `htdemucs_vocals.onnx`):

* Windows: `%LOCALAPPDATA%\ultrastar_pitch\`
* Linux: `~/.local/share/ultrastar_pitch/`

Alternatively, place them next to the executable, or point the environment variables `ULTRASTAR_PITCH_RMVPE_MODEL` / `ULTRASTAR_PITCH_VOCAL_MODEL` (or the options `--rmvpe-model` / `--vocal-model`) to the files. Check the download with:

    sha256sum -c models-v1.sha256

The vocal separation is slow on a CPU (about 20 s per minute of audio); the result is saved as `vocals.wav` next to the note file and reused on the next run.

### Sources and licenses
* **rmvpe.onnx**: ONNX conversion of RMVPE ("RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music", Wei et al., 2023), taken unchanged from Hugging Face [Scicom-intl/rmvpe-onnx](https://huggingface.co/Scicom-intl/rmvpe-onnx), published there under the MIT license (Copyright (c) 2023 liujing04, 源文雨, Ftps). The original [RMVPE](https://github.com/Dream-High/RMVPE) is under the Apache License 2.0. The license text is in [THIRD_PARTY_NOTICES.md](https://github.com/paradigmn/ultrastar_pitch/blob/master/THIRD_PARTY_NOTICES.md).
* **htdemucs_vocals.onnx**: ONNX export of the vocals model of the pretrained `htdemucs_ft` ([Demucs](https://github.com/facebookresearch/demucs), Défossez et al., Meta AI), created with `dev/export_demucs_vocals.py` (vocals stem only). The weights are not modified.
* **htdemucs_vocals_fp16.onnx**: the same file with its weights and the STFT bases of the export stored in 16 bit (`dev/onnx_fp16_storage.py --constants`; the network still computes in 32 bit). The pretrained weights are exactly representable in 16 bit, so their values do not change; the STFT bases are rounded. Measured on 249 songs, the separated vocals differ from those of `htdemucs_vocals.onnx` by about 75 dB (signal to difference ratio); this changes 2 of 100,914 detected pitches and leaves the lyrics timing practically unchanged.

### Disclaimer
The model files are provided for convenience only, **as is and without any warranty**. They are not part of the ultrastar_pitch source code and are not covered by its license.

There is **no license that allows every use of the pretrained Demucs weights**. The author of Demucs states that they "[are not covered by the MIT license, and are provided only for scientific purposes](https://github.com/facebookresearch/demucs/issues/327#issuecomment-1134828611)" and that no clearer license can be granted ([README of Demucs](https://github.com/adefossez/demucs/blob/829d21890023800713e5dd231c67e43ecc06069b/README.md#license)). The files `htdemucs_vocals.onnx` and `htdemucs_vocals_fp16.onnx` are format conversions of these weights and are uploaded at the maintainer's own responsibility. All rights remain with the respective rights holders. Whether and how you may use the files (in particular commercially) is your own responsibility; check the terms of the original projects before use.

If you are a rights holder and object to the distribution of a file, please open an issue; the file will be removed promptly.
