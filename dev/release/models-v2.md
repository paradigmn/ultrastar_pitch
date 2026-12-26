## Optional model for ultrastar_pitch: lyrics alignment (CTC)

This pre-release only hosts one optional ONNX model. **It is not a program release**; the application itself is published separately (see the latest regular release). The pitch models `rmvpe.onnx` and `htdemucs_vocals.onnx` stay in the pre-release `models-v1`.

The model finds the time of every character of the lyrics in the sung vocals. It was made for the automatic timing (lyrics + audio → note file). **The application does not use this file:** ultrastar_pitch 2.1.0 and later use the second version of the model from [models-v3](https://github.com/paradigmn/ultrastar_pitch/releases/tag/models-v3). This first version stays here for comparisons with the development scripts of the repository.

| File | Size | Purpose |
|---|---|---|
| `ctc_lyrics.onnx` | 189 MB | character model (CTC) for the alignment of sung lyrics: English, German and other languages written in Latin letters |
| `ctc_lyrics.onnx.json` | 1 KB | characters and settings of the model, needed next to the ONNX file |
| `LICENSE-Apache-2.0.txt` | 11 KB | license text of the base model facebook/wav2vec2-base |
| `models-v2.sha256` | | SHA-256 checksums of these files |

Effect in the automatic timing (197 test songs, against the pretrained speech models used before):

| | words within 50 ms | words more than 0.5 s off | line starts within 100 ms |
|---|---|---|---|
| all songs | 53.1 % → 58.1 % | 10.5 % → 5.3 % | 68.3 % → 77.8 % |
| English (139) | 56.1 % → 61.6 % | 9.9 % → 5.2 % | 68.9 % → 79.8 % |
| German (39) | 49.5 % → 52.5 % | 6.8 % → 2.6 % | 69.5 % → 75.5 % |

The model computes about 19 s per 4 minutes of audio on a CPU (8 threads, Xeon Silver 4110).

### Use
Keep `ctc_lyrics.onnx` and `ctc_lyrics.onnx.json` in the same folder and pass the model to the development scripts, e.g.:

    python dev/timing_baseline_ctc.py --model onnx:/path/to/ctc_lyrics.onnx ...

Check the download with:

    sha256sum -c models-v2.sha256

Interface: input `audio` [1, samples], float32, 16 kHz mono vocals, normalised to zero mean and unit variance (`"normalize": true` in the JSON file; the scripts feed chunks of 30 s with 2 s of context on each side and normalise every chunk); output `logits` [1, frames, 34], one frame per 20 ms. The JSON file lists the 34 outputs: blank (index 0), word separator `|` (index 1), apostrophe, a-z, ä ö ü ß and `<unk>`.

### Sources and licenses
* **ctc_lyrics.onnx**: own model of ultrastar_pitch, published under the MIT license of ultrastar_pitch (see `LICENSE` in the repository). It is a fine-tuning of [oliverguhr/wav2vec2-base-german-cv9](https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9) (MIT license as declared on its model page), which is itself a fine-tuning of [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) (wav2vec 2.0, Baevski et al., Facebook AI; Apache License 2.0, text in `LICENSE-Apache-2.0.txt`). Changes: all layers after the convolutional feature encoder were trained further for sung lyrics, the output layer was resized to one set of characters for all languages, and the model was exported to ONNX with its weights stored in 16 bits. The training used the separated vocals of the training songs of ultrastar_pitch and the lyrics of their UltraStar note files, written by members of the UltraStar community. The model file contains no audio, lyrics or note data. Details: `THIRD_PARTY_NOTICES.md` in the repository.

### Disclaimer
The model file is provided **as is and without any warranty**. The base models remain under their own licenses (MIT, Apache License 2.0). Whether and how you may use the file (in particular commercially) is your own responsibility.

If you are a rights holder and object to the distribution of the file, please open an issue; the file will be removed promptly.
