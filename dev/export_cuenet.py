#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          export_cuenet.py
@brief         export a cuenet run (dev/cuenet.py) to ONNX for the automatic timing of ultrastar_pitch
@author        paradigm

    python dev/export_cuenet.py combo ultrastar_pitch/binaries/cuenet_combo_2026_11_28.onnx
    python dev/export_cuenet.py kinds ultrastar_pitch/binaries/cuenet_kinds_2026_11_28.onnx
    python dev/export_cuenet.py check combo ultrastar_pitch/binaries/cuenet_combo_2026_11_28.onnx [--songs 5]

The graph starts after the two STFTs: inputs `vocals_long` / `mix_long` [1, T, 536] (power of the first 536 bins of
a 2048-point STFT, periodic Hann window, hop 160, centred with reflect padding, 16 kHz) and `vocals_short` /
`mix_short` [1, T, 257] (the same with 512 points); output `probs` [1, C, T], the sigmoid of the logits (C = 3:
activity, onset, offset; with note kinds 6: + golden, freestyle, rap). The semitone and mel filterbanks, the log, the
batch norms, convolutions, GRU and head are inside, as in CueNet.forward. ultrastar_pitch/cuenet.py computes the
STFTs with numpy (no ONNX STFT operator) and runs a song in chunks of 60 s with 5 s of context on both sides, as
cuenet.song_probs. Only dual models (vocals + mix) without --pitch / --ctc inputs are supported (combo, kinds).
check: largest difference of the probabilities against cuenet.song_probs (torch, CPU) on the first val songs of
the timing_eval cache.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import cuenet as C  # noqa: E402


class Graph(nn.Module):
    """ CueNet.forward from the power spectra on (dual, stem2d, no pitch / ctc inputs) """

    def __init__(self, net: C.CueNet):
        super().__init__()
        if not net.dual or net.pitch or net.ctc:
            raise SystemExit("only dual cuenet models without --pitch / --ctc can be exported")
        self.net = net

    def features(self, long, short):
        n = self.net
        pl = long @ n.fb_long                                       # [1, T, 216]
        ps = short @ n.fb_short                                     # [1, T, 64]
        return torch.cat([torch.log(pl + 1e-8), torch.log(ps + 1e-8)], dim=2).transpose(1, 2)

    def forward(self, vocals_long, vocals_short, mix_long, mix_short):
        n = self.net
        f = n.norm(self.features(vocals_long, vocals_short))
        parts = [f, n.norm_mix(self.features(mix_long, mix_short))]
        if n.stem2d:
            parts.append(n.stem(f[:, None, :n.fb_long.shape[1]]).flatten(1, 2))
        h = n.conv(torch.cat(parts, dim=1))
        h, _ = n.rnn(h.transpose(1, 2))
        return torch.sigmoid(n.head(h).transpose(1, 2))


def export(run: str, out: Path) -> None:
    net, ck = C.load_net(run, torch.device("cpu"))
    graph = Graph(net).eval()
    T = 700
    dummy = (torch.rand(1, T, C.N_FFT_USED), torch.rand(1, T, 257), torch.rand(1, T, C.N_FFT_USED),
             torch.rand(1, T, 257))
    names = ["vocals_long", "vocals_short", "mix_long", "mix_short"]
    torch.onnx.export(graph, dummy, str(out), input_names=names, output_names=["probs"], opset_version=17,
                      dynamic_axes={**{k: {1: "frames"} for k in names}, "probs": {2: "frames"}}, dynamo=False)
    import onnx
    model = onnx.load(str(out))
    meta = {"run": run, "epoch": str(ck.get("epoch")), "onset_threshold": str(ck.get("thr")),
            "outputs": "activity, onset, offset" + (", golden, freestyle, rap" if net.n_out > 3 else ""),
            "source": "dev/cuenet.py run {0}, exported with dev/export_cuenet.py".format(run)}
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(model, str(out))
    print("wrote {0} ({1:.1f} MB), outputs {2}".format(out, out.stat().st_size / 1e6, net.n_out))


def check(run: str, path: Path, songs: int) -> None:
    from ultrastar_pitch.cuenet import CueNet as OnnxCueNet
    net, _ = C.load_net(run, torch.device("cpu"))
    onnx_net = OnnxCueNet(str(path), providers=["CPUExecutionProvider"])
    cache = ROOT / "dev" / "results" / "timing_eval" / "val" / "cache" / "audio"
    ids = sorted(p.name.split("_")[0] for p in cache.glob("*_vocals.npy"))[:songs]
    worst = 0.0
    for sid in ids:
        v, m = np.load(cache / (sid + "_vocals.npy")), np.load(cache / (sid + "_mix.npy"))
        n = min(len(v), len(m))
        both = np.stack([v[:n], m[:n]])
        ref = C.song_probs(net, both, torch.device("cpu"))
        got = onnx_net.probs(v[:n], m[:n], round_float16=False)
        d = float(np.abs(ref - got).max())
        f16 = int(np.sum(ref.astype(np.float16) != got.astype(np.float16)))
        worst = max(worst, d)
        print("{0}: {1} frames, largest difference {2:.2e}, {3} of {4} values differ after float16 rounding".format(
            sid, ref.shape[1], d, f16, ref.size), flush=True)
    print("largest difference over {0} songs: {1:.2e}".format(len(ids), worst))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="+", help="RUN OUT.onnx, or check RUN FILE.onnx")
    ap.add_argument("--songs", type=int, default=5)
    a = ap.parse_args()
    if a.args[0] == "check":
        check(a.args[1], Path(a.args[2]), a.songs)
    else:
        export(a.args[0], Path(a.args[1]))


if __name__ == "__main__":
    main()
