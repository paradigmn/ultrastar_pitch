#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          musicyolo_baseline.py
@brief         note transcription baseline with MusicYOLO (musicyolo1.pth, trained on MIR-ST500) for the timing plan
@author        paradigm

MusicYOLO (Wang et al., TASLP 2023, code Apache-2.0, github.com/itec-hust/MusicYOLO) finds notes as boxes in
CQT images of separated vocals. The checkpoint musicyolo1.pth (MIR-ST500, epoch 292) comes from the fork in
.claude/repos/master-thesis-code; no licence is stated for the weights, so they are only used for this
internal comparison. The original repo cuts MIR-ST500 songs into pieces of 25 - 45 s at pauses of the
ground truth notes; here the pauses come from the RMVPE voicing of the vocals (no reference information).

  chunks   (project .venv) writes the vocals of every song as 16 kHz wav pieces + offsets.json
  predict  runs tools/predict.py of the fork in an isolated environment (needs librosa, opencv, ...):
           uv run --no-project --isolated --with torch --with librosa --with opencv-python-headless \
               --with matplotlib --with easydict --with loguru --with tabulate --with soundfile --with pycocotools --with tqdm --with ninja \
               python dev/musicyolo_baseline.py predict
  notes    (project .venv) joins the pieces and writes note files (one note per box, text "x", a fine
           grid of 5 ms, pitch = RMVPE median of the box) for the note level metrics of timing_eval.py (on50_f, on100_f, onoff_f, frame_iou)
"""

import argparse
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / ".claude" / "repos" / "master-thesis-code"
WORK = ROOT / "dev" / "results" / "timing_eval" / "val" / "musicyolo"


def cmd_chunks(args):
    sys.path.insert(0, str(ROOT / "dev"))
    from timing_eval import read_manifest
    from timing_baseline_ctc import load_audio, rmvpe_track
    split_dir = ROOT / "dev" / "results" / "timing_eval" / args.split
    wav_dir = WORK / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    offsets = {}
    for row in read_manifest(split_dir)[: args.limit or None]:
        audio = load_audio(row, "vocals", split_dir / "cache" / "audio", args.separator)
        midi, _ = rmvpe_track(row, "vocals", split_dir, args.separator)
        voiced = midi > 0
        dur = len(audio) / 16000.0
        # pause = unvoiced run; cut in the middle of pauses like split_mst.py (25 s / 1 s, 35 s / 0.5 s, 45 s)
        d = np.diff(np.concatenate([[0], (~voiced).astype(np.int8), [0]]))
        pauses = [(a * 0.01, b * 0.01) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
        splits, last = [0.0], 0.0
        for a, b in pauses:
            mid = (a + b) / 2
            length = mid - last
            if (length > 25 and b - a > 1.0) or (length > 35 and b - a > 0.5) or length > 45:
                splits.append(mid)
                last = mid
        if dur - splits[-1] < 10 and len(splits) > 1:
            splits.pop()
        splits.append(dur)
        names = []
        for k in range(len(splits) - 1):
            name = "s{0}k{1:02d}".format(row["id"], k)
            a, b = int(splits[k] * 16000), int(splits[k + 1] * 16000)
            with wave.open(str(wav_dir / (name + ".wav")), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes((audio[a:b] * 32767).astype(np.int16).tobytes())
            names.append([name, splits[k]])
        offsets[row["id"]] = names
    (WORK / "offsets.json").write_text(json.dumps(offsets, indent=1), encoding="utf-8")
    print("pieces:", sum(len(v) for v in offsets.values()), "songs:", len(offsets))


def cmd_predict(args):
    out = WORK / "out"
    cmd = [sys.executable, "tools/predict.py", "-f", "exps/example/custom/yolox_singing.py",
           "-c", "models/musicyolo1.pth", "--audiodir", str(WORK / "wav"), "--savedir", str(out),
           "--ext", ".wav", "--device", args.device]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO), check=True)


def cmd_notes(args):
    sys.path.insert(0, str(ROOT / "dev"))
    from timing_eval import Song, read_manifest, write_note_file
    split_dir = ROOT / "dev" / "results" / "timing_eval" / args.split
    offsets = json.loads((WORK / "offsets.json").read_text(encoding="utf-8"))
    res_dir = WORK / "out" / "res"
    dest = split_dir / "pred" / "musicyolo1"
    beat_ms = 5.0
    for row in read_manifest(split_dir):
        if row["id"] not in offsets:
            continue
        # the 3rd column of the fork's result files is a pixel row of the CQT image (img_height - y2), not a
        # pitch; the original repo estimates the pitch in a separate step, here it is the RMVPE median of the note
        midi = np.load(split_dir / "cache" / "rmvpe_vocals" / (row["id"] + ".npz"))["midi"]
        boxes = []
        for name, off in offsets[row["id"]]:
            p = res_dir / (name + ".txt")
            if not p.exists() or p.stat().st_size == 0:
                continue
            arr = np.loadtxt(p).reshape(-1, 3)
            for on, offs, _ in arr:
                seg = midi[int((on + off) * 100):int((offs + off) * 100) + 1]
                seg = seg[seg > 0]
                boxes.append((on + off, offs + off, float(np.median(seg)) if len(seg) else 0.0))
        boxes.sort()
        if not boxes:
            continue
        gap = float(round(boxes[0][0] * 1000.0))
        notes, prev = [], 0
        for on, offs, pitch in boxes:
            b0 = max(prev, int(round((on * 1000.0 - gap) / beat_ms)))
            b1 = max(b0 + 1, int(round((offs * 1000.0 - gap) / beat_ms)))
            notes.append({"kind": ":", "beat": b0, "length": b1 - b0, "pitch": int(round(pitch)) - 60 if pitch > 0 else 0,
                          "text": "x", "line": 0})
            prev = b1
        write_note_file(dest / (row["id"] + ".txt"), Song(row["path"]).header_lines, 15000.0 / beat_ms, gap, notes)
    print("wrote", dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("cmd", choices=["chunks", "predict", "notes"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--separator", default=str(ROOT / "models" / "htdemucs_vocals.onnx"))
    args = ap.parse_args()
    {"chunks": cmd_chunks, "predict": cmd_predict, "notes": cmd_notes}[args.cmd](args)


if __name__ == "__main__":
    main()
