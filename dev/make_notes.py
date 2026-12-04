#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          make_notes.py
@brief         a complete UltraStar note file from an audio file and its lyrics (use case B, dev pipeline)
@author        paradigm

    python dev/make_notes.py SONG.mp3 LYRICS.txt --language en --artist A --title T --out FOLDER/notes.txt

The lyrics: plain text, one line per sung phrase, repetitions written out, no "[Chorus]" or "x2"; pre-hyphenated
words ("Lie-be") keep their split, the other words get the split of the syllable dictionary of the train note files
(dev/syllable_dict.py, default since 2026-11-29) or of pyphen for unknown words, digits become words. Steps (all defaults of
timing_baseline_ctc.py, as evaluated on val):
  1. a work folder with the audio (link), a note file with the header only and a one song split
  2. decode the mix, separate the vocals (htdemucs), cuenet timing run + note kinds run, RMVPE
  3. timing_baseline_ctc.py --syllables dict --refine rmvpe --cuenet combo_dual: CTC alignment of the lyrics with
     the cuenet onsets, melisma notes, pauses, #BPM / #GAP from the tempo, line breaks, golden / freestyle notes;
     the pitch of every note is the RMVPE median
  4. (default, --pitch tool) the pitches again with the pitch detection of ultrastar_pitch (pitchnet + RMVPE +
     context network, with the separated vocals; freestyle / rap notes get a pitch too); --pitch rmvpe keeps the
     RMVPE medians
The note file gets #TITLE, #ARTIST, #LANGUAGE, #MP3 (the name of the audio file, so it belongs next to it), #BPM and
#GAP. An existing output file is never overwritten (--force to allow it). Licences: the German CTC model (VoxPopuli)
and the MMS model are CC BY-NC 4.0 (non-commercial).
"""

import argparse
import csv
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = 16000
LANGUAGE_NAMES = {"en": "English", "de": "German"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="audio file of the song (mp3, ogg, ...)")
    ap.add_argument("lyrics", help="lyrics, one line per sung phrase")
    ap.add_argument("--language", required=True, choices=["en", "de"])
    ap.add_argument("--artist", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True, help="note file to write")
    ap.add_argument("--pitch", default="tool", choices=["tool", "rmvpe"],
                    help="tool: pitches from the ultrastar_pitch detection (default); rmvpe: RMVPE median per note")
    ap.add_argument("--syllables", default="dict", choices=["dict", "pyphen"],
                    help="dict (default): the syllable dictionary of the train note files (dev/syllable_dict.py), "
                         "pyphen for unknown words; pyphen: pyphen only")
    ap.add_argument("--ctc-args", default="", help="more options for timing_baseline_ctc.py, one string")
    ap.add_argument("--device", default="", help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--work", default="", help="keep the work files in this folder (default: a temporary folder)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out.exists() and not args.force:
        raise SystemExit("{0} exists, nothing written (--force to overwrite)".format(out))
    audio = Path(args.audio).resolve()
    if not audio.exists():
        raise SystemExit("audio file {0} not found".format(audio))
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "dev"))
    sys.path.insert(0, str(ROOT))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    tmp = None
    work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix="make_notes_"))
    if not args.work:
        tmp = work
    try:
        # 1. work folder: song folder with the audio and a header-only note file, a split with one song
        song_dir = work / "song"
        song_dir.mkdir(parents=True, exist_ok=True)
        link = song_dir / audio.name
        if not link.exists():
            os.symlink(audio, link)
        stub = song_dir / "stub.txt"
        stub.write_text("#TITLE:{0}\n#ARTIST:{1}\n#LANGUAGE:{2}\n#MP3:{3}\n#BPM:300\n#GAP:0\n: 0 1 0 x\nE\n".format(
            args.title, args.artist, LANGUAGE_NAMES[args.language], audio.name), encoding="utf-8")
        split = work / "split"
        cache = split / "cache"
        (cache / "audio").mkdir(parents=True, exist_ok=True)
        (split / "lyrics").mkdir(exist_ok=True)
        shutil.copyfile(args.lyrics, split / "lyrics" / "0000.txt")
        with (split / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "path", "audio", "language"])
            w.writeheader()
            w.writerow({"id": "0000", "path": str(stub), "audio": str(link), "language": args.language})

        # 2. audio, vocals, cuenet, RMVPE
        from ultrastar_pitch.project_parser import ProjectParser
        from ultrastar_pitch.vocal_separator import VocalSeparator
        from ultrastar_pitch import rmvpe
        import cuenet as C
        parser = ProjectParser()
        parser.load_note_file(str(stub))
        mix = np.asarray(parser.load_main_audio(SR), dtype=np.int16)
        np.save(cache / "audio" / "0000_mix.npy", mix)
        print("audio {0:.1f} s".format(len(mix) / SR), flush=True)
        t = time.time()
        sep = VocalSeparator(str(ROOT / "models" / "htdemucs_vocals.onnx"))
        voc = np.asarray(parser.load_audio(SR, separator=sep, use_vocals_file=False), dtype=np.int16)
        del sep
        np.save(cache / "audio" / "0000_vocals.npy", voc)
        print("vocals separated in {0:.0f} s".format(time.time() - t), flush=True)
        dev = torch.device(device)
        n = min(len(voc), len(mix))
        both = np.stack([voc[:n], mix[:n]])
        for run in ("combo", "kinds"):
            net, _ = C.load_net(run, dev)
            probs = C.song_probs(net, both, dev)
            (cache / "cuenet_{0}_dual".format(run)).mkdir(exist_ok=True)
            np.save(cache / "cuenet_{0}_dual".format(run) / "0000.npy", probs.astype(np.float16))
            del net
        rm = rmvpe.Rmvpe(gpu=device == "cuda")
        f0, conf = rmvpe.decode_salience(rm.salience(voc.astype(np.float32) / 32768.0), threshold=0.15)
        midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
        (cache / "rmvpe_vocals").mkdir(exist_ok=True)
        np.savez_compressed(cache / "rmvpe_vocals" / "0000.npz", midi=midi.astype(np.float32),
                            conf=conf.astype(np.float16))
        del rm
        print("cuenet and RMVPE done", flush=True)

        # 3. timing
        cmd = [sys.executable, str(ROOT / "dev" / "timing_baseline_ctc.py"), "--out", str(work), "--split", "split",
               "--syllables", args.syllables, "--refine", "rmvpe", "--cuenet", "combo_dual", "--device", device,
               "--name", "notes"] + shlex.split(args.ctc_args)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:], file=sys.stderr)
            raise SystemExit("timing_baseline_ctc.py failed")
        timed = split / "pred" / "notes" / "0000.txt"
        print("timing done", flush=True)

        # 4. pitches
        result = timed
        if args.pitch == "tool":
            from scipy.io import wavfile
            wavfile.write(str(song_dir / "vocals.wav"), SR, voc)       # reused by the tool instead of a separation
            shutil.copyfile(timed, song_dir / "timed.txt")
            env = dict(os.environ)
            if device != "cuda":
                env["CUDA_VISIBLE_DEVICES"] = ""
            r = subprocess.run([sys.executable, "-m", "ultrastar_pitch", str(song_dir / "timed.txt"), "-o",
                                str(song_dir / "pitched.txt"), "-s"], capture_output=True, text=True, cwd=str(ROOT),
                               env=env)
            if r.returncode or not (song_dir / "pitched.txt").exists():
                print(r.stdout[-2000:], r.stderr[-3000:], file=sys.stderr)
                raise SystemExit("ultrastar_pitch failed")
            result = song_dir / "pitched.txt"
            print("pitches done", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result, out)
        print("wrote {0} ({1:.0f} s)".format(out, time.time() - t_start))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
