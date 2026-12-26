#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          export_scformer_vocals.py
@brief         export the vocal stem of SC-Former Small to ONNX for ultrastar_pitch
@author        paradigm

    python dev/export_scformer_vocals.py SOURCE CHECKPOINT.ckpt CONFIG.yaml vocals_f32.onnx
    python dev/onnx_fp16_storage.py vocals_f32.onnx scformer_vocals_2026_12_25.onnx --exact

SC-Former Small comes from the release v1.0.24 of
https://github.com/ZFTurbo/Music-Source-Separation-Training (code and weights: MIT License, Copyright (c) 2024
Roman Solovyev (ZFTurbo); trained on MUSDB18-HQ and MoisesDB, whose audio is not free, see THIRD_PARTY_NOTICES.md).
SOURCE is the folder that holds its package `sc_former`, CHECKPOINT and CONFIG are the files
`scformer_fp16_musdb_moises_sdr_9.3759.ckpt` and `.yaml` of the release. This script needs torch and PyYAML, the tool
itself only numpy and onnxruntime.

The graph
  - starts after the STFT and ends with the complex mask, both transforms are computed by
    ultrastar_pitch/vocal_separator.py (mask_stft / mask_istft): input `spec` and output `mask` (1, 4, 2048, 348), the
    real and imaginary part of the left, then of the right channel, 348 frames = one chunk of 352,800 samples (8 s);
  - has the vocals decoder only (the four decoders are independent of each other);
  - holds the Fourier transforms along time inside the network as products with constant cosine and sine tables,
    because the number of frames is fixed and the ONNX exporter can't write complex numbers;
  - reverses a sequence with Gather instead of Slice with step -1, which onnxruntime runs element by element on one
    thread (a quarter of the CPU time);
  - names the samples of a chunk in its metadata (key "segment").
The script compares the graph with the original network (torch, CPU) on a test signal and prints the differences.
onnx_fp16_storage.py then halves the file: the weights of the release are stored in float16 already, so nothing is
lost, the computation stays in float32. Measurements: dev/README.md.
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
import yaml
from onnx import helper, numpy_helper

N_FFT, HOP, BINS = 4096, 1024, 2048


class TableTransform(torch.nn.Module):
    """ FeatureConversion of SC-Former for a fixed length: rfft / irfft (norm "ortho") along time as products with
        constant tables; the channels hold the real parts, then the imaginary parts """

    def __init__(self, channels: int, inverse: bool, n: int):
        super().__init__()
        self.channels, self.inverse = channels, inverse
        if inverse:
            eye = np.eye(n // 2 + 1)
            re, im = (np.fft.irfft(eye * unit, n=n, axis=-1, norm="ortho") for unit in (1, 1j))
        else:
            z = np.fft.rfft(np.eye(n), axis=-1, norm="ortho")
            re, im = z.real, z.imag
        self.register_buffer("re", torch.from_numpy(re.astype(np.float32)))
        self.register_buffer("im", torch.from_numpy(im.astype(np.float32)))

    def forward(self, x):
        if self.inverse:
            half = self.channels // 2
            return x[:, :half] @ self.re + x[:, half:] @ self.im
        return torch.cat([x @ self.re, x @ self.im], 1)


class VocalsCore(torch.nn.Module):
    """ SCFormer.forward between the STFT and the complex product, for the vocals only """

    def __init__(self, net, n_frames: int):
        super().__init__()
        self.net = net
        conversions = net.separation_net.feature_conversion
        for k, module in enumerate(conversions):
            conversions[k] = TableTransform(module.channels, module.inverse, n_frames)
        net.decoders = torch.nn.ModuleDict({"vocals": net.decoders["vocals"]})

    def forward(self, spec):
        net = self.net
        x = net.first_conv(spec)
        skips, lengths, originals = [], [], []
        for layer in net.encoder:
            x, skip, length, original = layer(x)
            skips.append(skip)
            lengths.append(length)
            originals.append(original)
        y = net.separation_net(x)
        for level, (fusion, up) in enumerate(net.decoders["vocals"]):
            k = len(skips) - 1 - level
            y = up(fusion(y, skips[k]), lengths[k], originals[k])
        return torch.nn.functional.glu(y, dim=1)


class ConfigLoader(yaml.SafeLoader):
    """ the configuration files hold python tuples """


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                             lambda loader, node: tuple(loader.construct_sequence(node)))


def load_network(source: Path, checkpoint: Path, model_config: dict):
    sys.path.insert(0, str(source))
    from sc_former.sc_former import SCFormer
    net = SCFormer(**model_config)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return net.eval()


def cpu_session(model) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def test_signal(n: int) -> np.ndarray:
    """ (2, n) something like a voice (a gliding tone with vibrato and 20 harmonics) over noise, 44.1 kHz """
    t = np.arange(n) / 44100
    f0 = 220 * 2 ** (np.sin(2 * np.pi * 0.2 * t) / 2 + 0.03 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / 44100
    voice = sum(np.sin(k * phase) / k for k in range(1, 21)) * (np.sin(2 * np.pi * 0.5 * t) > -0.7)
    noise = np.random.default_rng(0).normal(0, 0.02, (2, n))
    return (0.15 * voice + noise).astype(np.float32)


def n_frames(segment: int) -> int:
    """ frames of a chunk (SCFormer pads to an even number) """
    n = math.ceil(segment / HOP) + N_FFT // HOP - 1
    return n + n % 2


def fast_reversals(model: onnx.ModelProto) -> int:
    """ replaces every Slice that reverses the last axis by a Gather with constant indices; returns their number """
    graph = model.graph
    constants = {node.output[0]: node.attribute[0].t for node in graph.node if node.op_type == "Constant"}
    constants.update({tensor.name: tensor for tensor in graph.initializer})

    def value(name):
        return numpy_helper.to_array(constants[name]).tolist() if name in constants else None
    slices = [node for node in graph.node if node.op_type == "Slice" and len(node.input) == 5
              and value(node.input[3]) == [-1] and value(node.input[4]) == [-1]]
    # the lengths of the sequences, from one run
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.output[:]
    probe.graph.output.extend(helper.make_empty_tensor_value_info(node.input[0]) for node in slices)
    session = cpu_session(probe.SerializeToString())
    feeds = {i.name: np.zeros(i.shape, np.float32) for i in session.get_inputs()}
    lengths = [out.shape[-1] for out in session.run(None, feeds)]
    for n in sorted(set(lengths)):
        graph.initializer.append(numpy_helper.from_array(np.arange(n - 1, -1, -1, dtype=np.int64), "reversed_%d" % n))
    for node, n in zip(slices, lengths):
        at = list(graph.node).index(node)
        gather = helper.make_node("Gather", [node.input[0], "reversed_%d" % n], list(node.output),
                                  name=node.name + "_gather", axis=-1)
        graph.node.remove(node)
        graph.node.insert(at, gather)
    return len(slices)


def main() -> int:
    parser = argparse.ArgumentParser(description="export the vocals of SC-Former Small to ONNX",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder with the package sc_former")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="the float32 file, see onnx_fp16_storage.py for the release file")
    args = parser.parse_args()
    config = yaml.load(args.config.read_text(encoding="utf-8"), Loader=ConfigLoader)
    segment = config["audio"]["chunk_size"]
    frames = n_frames(segment)
    original = load_network(args.source, args.checkpoint, config["model"])
    core = VocalsCore(load_network(args.source, args.checkpoint, config["model"]), frames).eval()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ultrastar_pitch.vocal_separator import VocalSeparator, mask_stft
    wave = test_signal(segment)
    z = mask_stft(wave, frames)
    spec = torch.from_numpy(np.stack([z.real, z.imag], 1).reshape(1, 4, BINS, frames).astype(np.float32))
    with torch.no_grad():
        mask = core(spec)
        reference = original(torch.from_numpy(wave)[None], active_stem_ids=[0])[0, 0].numpy()
    print("chunk of {0} samples, {1} frames, {2:.2f} million parameters (with all stems {3:.2f})".format(
        segment, frames, *(sum(p.numel() for p in net.parameters()) / 1e6 for net in (core, original))))
    torch.onnx.export(core, (spec,), str(args.output), dynamo=False, opset_version=17, do_constant_folding=True,
                      input_names=["spec"], output_names=["mask"])
    model = onnx.load(str(args.output))
    reversals = fast_reversals(model)
    shape = [1, 4, BINS, frames]
    for port in list(model.graph.input) + list(model.graph.output):
        port.type.tensor_type.shape.CopyFrom(helper.make_tensor_type_proto(1, shape).tensor_type.shape)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    helper.set_model_props(model, {
        "segment": str(segment), "sample_rate": "44100", "vocals_index": "0",
        "source": "SC-Former Small, https://github.com/ZFTurbo/Music-Source-Separation-Training release v1.0.24, "
                  "{0} (sha256 {1}), exported with dev/export_scformer_vocals.py of ultrastar_pitch".format(
                      args.checkpoint.name, digest),
        "licence": "MIT License, Copyright (c) 2024 Roman Solovyev (ZFTurbo)"})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(args.output))
    out = cpu_session(str(args.output)).run(None, {"spec": spec.numpy()})[0]
    print("{0} reversals written as Gather; mask: largest difference to torch {1:.1e} (peak {2:.2f})".format(
        reversals, np.abs(out - mask.numpy()).max(), np.abs(out).max()))
    # one chunk, without the overlap with the next one
    vocals = VocalSeparator(str(args.output), providers=["CPUExecutionProvider"])._vocals(wave)
    error = ((vocals - reference) ** 2).sum()
    print("vocals through ultrastar_pitch against the original network: {0:.0f} dB, largest difference {1:.1e} "
          "(peak {2:.2f})".format(10 * np.log10((reference ** 2).sum() / max(error, 1e-20)),
                                  np.abs(vocals - reference).max(), np.abs(reference).max()))
    print("wrote {0}, {1:.1f} MB".format(args.output, args.output.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
