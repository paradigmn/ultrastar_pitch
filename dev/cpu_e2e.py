#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          cpu_e2e.py
@brief         end-to-end CPU runtime and peak memory of the timing pipeline (use case B: lyrics + audio -> note file)
@author        paradigm

For every given song of a prepared split (dev/timing_eval.py prepare), nothing cached, no GPU:
  1. decode the mix
  2. separate the vocals with htdemucs (forced, also when the song has a vocals file: the user case "mix only")
  3. cuenet timing run and note kinds run (cuenet.py song_probs on vocals + mix)
  4. RMVPE track of the vocals
  5. timing_baseline_ctc.py with its defaults (CTC model load + emission + alignment + post-processing)
Every song runs in its own worker process, so the peak memory (resident set size of the worker and of the
timing_baseline_ctc.py child, as /usr/bin/time -v reports it) belongs to that song alone. The work files go to a
temporary folder (--work to keep them); the note file is compared with the one of the cached run of the split
(same_as_val_run: CPU / GPU numerics and the separation change a few lines).

    python dev/cpu_e2e.py 0072 0216 0172 [--split val] [--threads 8] [--json dev/results/cpu_e2e.jsonl]
    python dev/cpu_e2e.py 0072 --ctc-args="--align-onset 0"

Prints one line "RESULT {json}" per song: seconds per step, audio length, peak memory of the whole song in MB.
"""

import argparse
import csv
import json
import os
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = 16000


def worker(args) -> dict:
    """ one song in this process (started by main with --worker) """
    t_start = time.time()
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "dev"))
    sys.path.insert(0, str(ROOT))
    if args.threads:
        torch.set_num_threads(args.threads)
    sid = args.songs[0]
    src = Path(args.out) / args.split
    rows = list(csv.DictReader(open(src / "manifest.csv", encoding="utf-8")))
    match = [r for r in rows if r["id"] == sid]
    if not match:
        raise SystemExit("song {0} is not in {1}".format(sid, src / "manifest.csv"))
    row = match[0]
    work = Path(args.work)
    split = work / args.split
    if split.exists():
        shutil.rmtree(split)
    split.mkdir(parents=True)
    with open(split / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerow(row)
    for d in ("hyph", "lyrics"):
        os.symlink((src / d).resolve(), split / d)
    cache = split / "cache"
    (cache / "audio").mkdir(parents=True)
    st = {"song": sid, "import_s": time.time() - t_start}
    from ultrastar_pitch.project_parser import ProjectParser
    from ultrastar_pitch.vocal_separator import VocalSeparator
    from ultrastar_pitch import rmvpe
    import cuenet as C

    t = time.time()
    parser = ProjectParser()
    parser.load_note_file(row["path"])
    mix = np.asarray(parser.load_main_audio(SR), dtype=np.int16)
    st["decode_mix_s"] = time.time() - t
    st["audio_s"] = len(mix) / SR
    np.save(cache / "audio" / (sid + "_mix.npy"), mix)
    t = time.time()
    sep = VocalSeparator(args.separator)
    st["sep_load_s"] = time.time() - t
    t = time.time()
    voc = np.asarray(parser.load_audio(SR, separator=sep, use_vocals_file=False), dtype=np.int16)
    st["separation_s"] = time.time() - t
    np.save(cache / "audio" / (sid + "_vocals.npy"), voc)
    del sep
    dev = torch.device("cpu")
    n = min(len(voc), len(mix))
    both = np.stack([voc[:n], mix[:n]])
    for key, run in (("cuenet", args.cuenet), ("kinds", args.kinds)):
        t = time.time()
        net, _ = C.load_net(run, dev)
        st[key + "_load_s"] = time.time() - t
        t = time.time()
        probs = C.song_probs(net, both, dev)
        st[key + "_s"] = time.time() - t
        out = cache / "cuenet_{0}_dual".format(run)
        out.mkdir()
        np.save(out / (sid + ".npy"), probs.astype(np.float16))
        del net
    t = time.time()
    rm = rmvpe.Rmvpe(gpu=False)
    st["rmvpe_load_s"] = time.time() - t
    t = time.time()
    f0, conf = rmvpe.decode_salience(rm.salience(voc.astype(np.float32) / 32768.0), threshold=0.15)
    midi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
    st["rmvpe_s"] = time.time() - t
    (cache / "rmvpe_vocals").mkdir()
    np.savez_compressed(cache / "rmvpe_vocals" / (sid + ".npz"), midi=midi.astype(np.float32),
                        conf=conf.astype(np.float16))
    del rm
    st["torch_threads"] = torch.get_num_threads()
    cmd = [sys.executable, str(ROOT / "dev" / "timing_baseline_ctc.py"), "--out", str(work), "--split", args.split,
           "--refine", "rmvpe", "--cuenet", args.cuenet + "_dual", "--kinds-net", args.kinds + "_dual",
           "--device", "cpu", "--separator", args.separator] + shlex.split(args.ctc_args)
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    st["pipeline_s"] = time.time() - t
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("timing_baseline_ctc.py failed for song {0}".format(sid))
    run_json = list((split / "pred").glob("*/_run.json"))[0]
    song = json.load(open(run_json, encoding="utf-8"))["songs"][0]
    st["ctc_model"] = song["model"]
    st["emission_s"] = song["emission_s"]
    st["align_s"] = song["align_s"]
    st["total_s"] = time.time() - t_start
    ref = src / "pred" / run_json.parent.name / (sid + ".txt")
    mine = run_json.parent / (sid + ".txt")
    st["run"] = run_json.parent.name
    st["same_as_val_run"] = (ref.read_text(encoding="utf-8", errors="replace") ==
                             mine.read_text(encoding="utf-8", errors="replace")) if ref.exists() else None
    # ru_maxrss in kB on Linux; children: the largest waited-for child (timing_baseline_ctc.py). Linux carries the
    # high water mark of the worker into the child, so only the maximum of both is meaningful (no per-step peaks)
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    st["peak_mb"] = max(own, child) / 1024.0
    return st


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+", help="song ids of the split (manifest.csv)")
    ap.add_argument("--out", default=str(ROOT / "dev" / "results" / "timing_eval"),
                    help="folder of the prepared splits (timing_eval.py prepare)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--cuenet", default="combo", help="cuenet run for the timing (source dual)")
    ap.add_argument("--kinds", default="kinds", help="cuenet run for the note kinds (source dual)")
    ap.add_argument("--separator", default=str(ROOT / "models" / "htdemucs_vocals.onnx"))
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0: torch default)")
    ap.add_argument("--ctc-args", default="", help="extra arguments for timing_baseline_ctc.py, one string")
    ap.add_argument("--work", default="", help="keep the work files in this folder (default: a temporary folder)")
    ap.add_argument("--json", default="", help="append the results as JSON lines to this file")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        print("RESULT " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                                      for k, v in worker(args).items()}), flush=True)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if args.threads:
        env["OMP_NUM_THREADS"] = str(args.threads)
    failed = 0
    for sid in args.songs:
        tmp = None
        work = args.work
        if not work:
            tmp = tempfile.mkdtemp(prefix="cpu_e2e_")
            work = tmp
        work = str(Path(work) / sid)
        cmd = [sys.executable, str(Path(__file__).resolve()), sid, "--worker", "--out", args.out, "--split", args.split,
               "--cuenet", args.cuenet, "--kinds", args.kinds, "--separator", args.separator,
               "--threads", str(args.threads), "--ctc-args=" + args.ctc_args, "--work", work]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
        if r.returncode or not lines:
            failed += 1
            print("song {0} failed:\n{1}".format(sid, r.stderr[-3000:]), file=sys.stderr, flush=True)
            continue
        print(lines[-1], flush=True)
        if args.json:
            with open(args.json, "a", encoding="utf-8") as f:
                f.write(lines[-1][len("RESULT "):] + "\n")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
