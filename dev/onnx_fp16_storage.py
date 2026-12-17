#!/usr/bin/env python3
"""
onnx_fp16_storage.py – float16 storage of the large constants of an ONNX model, float32 compute
=================================================================================================

Every float32 initializer with at least --min-size elements is stored as float16, and a Cast node to float32 takes
its old name; with --constants also every float32 Constant node of at least --min-size elements whose values stay
finite in float16 (the others are kept as float32 and listed). onnxruntime folds the Casts when the session is
created, so the graph computes in float32 as before and only the file gets smaller.

    python dev/onnx_fp16_storage.py models/htdemucs_vocals.onnx htdemucs_vocals_fp16.onnx --constants
    python dev/onnx_fp16_storage.py htdemucs_vocals_nostft.onnx htdemucs_vocals_nostft_2026_12_15.onnx --exact

--exact (2026-12-16, package 7): only the initializers whose values float16 represents exactly are stored as float16,
the others stay float32, so the output is bit-identical to the float32 file. Used for the export without STFT
(export_demucs_vocals.py --no-stft): there the export folds one frequency embedding (1 x 48 x 512 x 1) into an
initializer that float16 would round (error up to 0.003); with --exact it stays float32 (90.7 MB instead of 87.8 MB,
release file htdemucs_vocals_nostft_2026_12_15.onnx of models-v3).

htdemucs_vocals.onnx (export_demucs_vocals.py --vocals-only, 304 MB): the pretrained Demucs weights are exactly
representable in float16, so storing the initializers alone (221 MB) is lossless (bit-identical output on the CPU);
--constants also rounds the STFT / iSTFT bases of the export (154 MB, the file `htdemucs_vocals_fp16.onnx` of the
release models-v1; 249 validation songs: separated vocals 74.6 dB SNR (median) against float32, 2 of 100,914 notes
of the pitch pipeline with vocals and the timing pipeline within 0.01 points, see dev/README.md). rmvpe.onnx already
stores its weights in float16.
"""

import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def fp16_storage(src: str, out: str, constants: bool = False, min_size: int = 1024, exact: bool = False) -> None:
    m = onnx.load(src)
    g = m.graph
    casts, kept, inexact = [], 0, []
    for init in g.initializer:
        if init.data_type != TensorProto.FLOAT or int(np.prod(init.dims)) < min_size:
            kept += 1
            continue
        w = numpy_helper.to_array(init)
        h = w.astype(np.float16)
        if exact and not np.array_equal(h.astype(np.float32), w):
            kept += 1
            inexact.append((init.name, list(init.dims)))
            continue
        name = init.name
        init.CopyFrom(numpy_helper.from_array(h, name + "_fp16"))
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT, name=name + "_cast"))
    n_const, const_kept = 0, []
    if constants:
        nodes = []
        for node in g.node:
            nodes.append(node)
            if node.op_type != "Constant":
                continue
            attr = next((a for a in node.attribute if a.name == "value"), None)
            if attr is None or attr.t.data_type != TensorProto.FLOAT or int(np.prod(attr.t.dims)) < min_size:
                continue
            x = numpy_helper.to_array(attr.t)
            with np.errstate(over="ignore"):
                h = x.astype(np.float16)
            if not np.all(np.isfinite(h)):
                const_kept.append((node.output[0], list(attr.t.dims), float(np.abs(x).max())))
                continue
            name = node.output[0]
            attr.t.CopyFrom(numpy_helper.from_array(h, attr.t.name))
            node.output[0] = name + "_fp16"
            nodes.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT, name=name + "_cast"))
            n_const += 1
        del g.node[:]
        g.node.extend(nodes)
    for cast in reversed(casts):
        g.node.insert(0, cast)
    onnx.checker.check_model(m)
    onnx.save(m, out)
    print("wrote {0} ({1:.1f} MB): {2} initializers float16, {3} kept; {4} constants float16, kept (not finite in "
          "float16): {5}".format(out, os.path.getsize(out) / 1e6, len(casts), kept, n_const, const_kept))
    if exact:
        print("kept float32 because float16 would round them: {0}".format(inexact))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--constants", action="store_true", help="also the float32 Constant nodes (values finite in float16)")
    ap.add_argument("--min-size", type=int, default=1024, help="smallest tensor converted (elements, default 1024)")
    ap.add_argument("--exact", action="store_true",
                    help="only the initializers float16 represents exactly (bit-identical output)")
    args = ap.parse_args()
    if args.exact and args.constants:
        ap.error("--exact and --constants can't be combined")
    fp16_storage(args.src, args.out, args.constants, args.min_size, args.exact)


if __name__ == "__main__":
    main()
