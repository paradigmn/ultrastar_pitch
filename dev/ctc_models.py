#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          ctc_models.py
@brief         CTC acoustic models for the lyrics alignment: one interface for torchaudio bundles, Hugging Face CTC
               models (hub or local folder) and ONNX exports
@author        paradigm

Package 4 of the timing plan (own CTC aligner), step 4.1. timing_baseline_ctc.py aligns the lyrics with the
character posteriors ("emission") of a CTC model. This module hides where the model comes from:

  name or spec                 backend
  w2v_en / vox_de / mms        torchaudio bundles (the models of packages 1-5, unchanged)
  cv9_de, xlsr_de, omni300,    Hugging Face models with a pinned revision (REGISTRY)
  w2vbert_lyr, hf_w2v_en
  hf:<repo>[@<revision>]       any Hugging Face CTC model (AutoModelForCTC + its feature extractor), also a local
  hf:<folder>                  folder written by save_pretrained (e.g. a fine-tuned model of step 4.3)
  onnx:<file.onnx>             an ONNX export with its sidecar <file.onnx>.json (labels, blank, hop, licence, ...);
                               written by "ctc_models.py export" (its emission cache is tied to the file name only:
                               delete the cache after a new export under the same name)

Every model is described by a ModelInfo, available without loading the weights: the emission columns (labels), the
blank and word separator columns, the MMS star token, the frame hop in samples at 16 kHz (no fixed 20 ms any more),
the letter case and the character normalisation (normalise: the characters of a syllable the model knows). Models
with a large vocabulary (Omnilingual: 10,288 tokens) keep only the columns of the blank, the separator and the
Latin letters / apostrophe in the emission (the log-softmax is taken over the full vocabulary first), so the cache
stays small.

    python dev/ctc_models.py info cv9_de                     # labels, blank, separator, hop, licence
    python dev/ctc_models.py export cv9_de models/ctc/cv9_de.onnx [--device cuda] [--normalize auto|on|off]
                                     [--licence TEXT]          # licence for the sidecar (default: the source model's)
    python dev/ctc_models.py quantize models/ctc/cv9_de.onnx models/ctc/cv9_de.int8.onnx     # int8 MatMul weights
    python dev/ctc_models.py fp16 models/ctc/cv9_de.onnx models/ctc/cv9_de.fp16s.onnx  # float16 storage, float32 compute
    <name>+fp16w                 any model with its weights rounded to float16 (half the download), run in float32
    mix:<a>+<b>                  log-linear mixture of the emissions of two models (mix_emission; timing_baseline_ctc.py
                                 computes the parts from their own caches)
    python dev/ctc_models.py compare A B --audio <id> --split val    # emission difference of two models / backends

Licences (models only used for evaluation unless stated): see REGISTRY; facebook/wav2vec2-base-960h Apache-2.0
(torchaudio bundle: MIT), oliverguhr/wav2vec2-base-german-cv9 MIT, jonatasgrosman/wav2vec2-large-xlsr-53-german
Apache-2.0, hf-audio/omniasr-ctc-300m-v2 Apache-2.0, mrfakename/w2v-bert-2.0-music-lyrics-ctc MIT (training data
not disclosed, reference only); VoxPopuli and MMS_FA CC BY-NC 4.0 (not shippable).
"""

import argparse
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

SR = 16000
CHUNK_S = 30.0                  # emissions in chunks (attention is quadratic in time)
PAD_S = 2.0                     # context on both sides of a chunk
SUBSET_ABOVE = 256              # vocabularies larger than this keep only blank, separator and Latin letters

REGISTRY: Dict[str, dict] = {
    # the models of packages 1-5 (torchaudio bundles)
    "w2v_en": {"spec": "torchaudio:WAV2VEC2_ASR_BASE_960H", "licence": "MIT (torchaudio / fairseq)"},
    "vox_de": {"spec": "torchaudio:VOXPOPULI_ASR_BASE_10K_DE", "licence": "CC BY-NC 4.0",
               "fold": False},             # as before 2026-12-01: letters outside the vocabulary are dropped
    "mms": {"spec": "torchaudio:MMS_FA", "licence": "CC BY-NC 4.0", "star": True},
    # Hugging Face candidates of step 4.2 (revisions of 2026-12-01)
    "hf_w2v_en": {"spec": "hf:facebook/wav2vec2-base-960h@22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
                  "licence": "Apache-2.0"},
    "cv9_de": {"spec": "hf:oliverguhr/wav2vec2-base-german-cv9@e3c2cb317c771e7fbbdfbf20be6017b8e65b232d",
               "licence": "MIT"},
    "xlsr_de": {"spec": "hf:jonatasgrosman/wav2vec2-large-xlsr-53-german@4b8a02957378d0f2da2ef74091156b032c485a89",
                "licence": "Apache-2.0"},
    "omni300": {"spec": "hf:hf-audio/omniasr-ctc-300m-v2@fb9c4942543c9f3dbfa09df7d448618dd47cd1b5",
                "licence": "Apache-2.0", "case": "lower"},
    "w2vbert_lyr": {"spec": "hf:mrfakename/w2v-bert-2.0-music-lyrics-ctc@1be91455793f86de803ac0707303a0998e423ce1",
                    "licence": "MIT (training data not disclosed; reference only)"},
    # the same model in 20 s chunks: on the 34 s inputs of the default chunks (30 s + 2 x 2 s context) it emits only
    # blanks in 19 % of the sung 30 s chunks of val (2026-12-04); on <= 25 s inputs it transcribes them
    "w2vbert_lyr_c20": {"spec": "hf:mrfakename/w2v-bert-2.0-music-lyrics-ctc@1be91455793f86de803ac0707303a0998e423ce1",
                        "licence": "MIT (training data not disclosed; reference only)", "chunk_s": 20.0},
}


# ------------------------------------------------------------------------------------------------ model info
@dataclass
class ModelInfo:
    """ what the alignment needs to know about a CTC model, without its weights """
    name: str                   # CLI name, also the emission cache name (cache_name)
    spec: str                   # torchaudio:<bundle>, hf:<repo>[@rev] / hf:<folder>, onnx:<file>
    labels: List[str]           # one per emission column
    blank: int                  # emission column of the CTC blank
    sep: Optional[int]          # word separator column (None: no separator token)
    star: Optional[int]         # star token between the lines (MMS "*", own models "<star>"), None for the others
    hop: int                    # samples per emission frame at 16 kHz (320 = 20 ms)
    case: str                   # "upper" / "lower": the case of the letters the model emits
    fold: bool = True           # letters outside the vocabulary fall back to their base letter (é -> e, ß -> ss)
    licence: str = ""
    columns: Optional[List[int]] = None     # model outputs kept in the emission (None: all)
    _letters: Optional[frozenset] = field(default=None, repr=False)

    @property
    def frame_s(self) -> float:
        return self.hop / SR

    @property
    def index(self) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.labels)}

    @property
    def cache_name(self) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.name)

    @property
    def letters(self) -> frozenset:
        """ the alignable characters: single letters and the apostrophe, neither blank nor separator nor star """
        if self._letters is None:
            special = {self.blank, self.sep, self.star}
            self._letters = frozenset(c for i, c in enumerate(self.labels)
                                      if i not in special and len(c) == 1 and (c.isalpha() or c == "'"))
        return self._letters

    def normalise(self, text: str) -> str:
        """ the characters of a syllable the model knows: apostrophe variants -> ', the case of the model, letters
            outside the vocabulary -> their base letter (NFKD without combining marks; ß -> ss) if fold, else dropped """
        vocab = self.letters
        t = text.replace("’", "'").replace("`", "'")
        t = t.upper() if self.case == "upper" else t.lower()
        out = []
        for c in unicodedata.normalize("NFC", t):
            if c in vocab:
                out.append(c)
            elif self.fold:
                if c in "ßẞ":
                    c = "SS" if self.case == "upper" else "ss"
                out.extend(b for b in unicodedata.normalize("NFKD", c) if b in vocab)
        return "".join(out)

    def to_json(self) -> dict:
        return {"name": self.name, "spec": self.spec, "labels": self.labels, "blank": self.blank, "sep": self.sep,
                "star": self.star, "hop": self.hop, "case": self.case, "fold": self.fold, "licence": self.licence,
                "columns": self.columns}


FP16W = "+fp16w"                 # suffix: the weights rounded to float16 (download size), computed in float32


def _entry(name: str) -> dict:
    if name.endswith(FP16W):
        e = _entry(name[: -len(FP16W)])
        e["fp16w"] = True
        return e
    if name in REGISTRY:
        return dict(REGISTRY[name])
    if name.startswith(("hf:", "onnx:")):
        return {"spec": name}
    raise ValueError("unknown CTC model {0!r}: one of {1}, hf:<repo>[@rev], hf:<folder> or onnx:<file>".format(
        name, ", ".join(sorted(REGISTRY))))


def _hf_source(spec: str):
    """ (repo or folder, revision or None) of hf:<repo>[@rev] """
    src = spec[3:]
    if "@" in src and not Path(src).exists():
        src, rev = src.rsplit("@", 1)
        return src, rev
    return src, None


def _case_of(labels: List[str]) -> str:
    lower = sum(len(c) == 1 and c.isalpha() and c.islower() for c in labels)
    upper = sum(len(c) == 1 and c.isalpha() and c.isupper() for c in labels)
    return "upper" if upper > lower else "lower"


def _keep_column(c: str, case: str) -> bool:
    """ Latin letters of the model case and the apostrophe (for vocabularies larger than SUBSET_ABOVE) """
    if c == "'":
        return True
    if len(c) != 1 or not c.isalpha() or "LATIN" not in unicodedata.name(c, ""):
        return False
    return c == (c.upper() if case == "upper" else c.lower())


def _subset(info: ModelInfo) -> ModelInfo:
    """ keep only blank, separator, star and the Latin letters of a large vocabulary """
    if len(info.labels) <= SUBSET_ABOVE:
        return info
    keep = [i for i, c in enumerate(info.labels)
            if i in (info.blank, info.sep, info.star) or _keep_column(c, info.case)]
    pos = {i: k for k, i in enumerate(keep)}
    return ModelInfo(info.name, info.spec, [info.labels[i] for i in keep], pos[info.blank],
                     pos.get(info.sep) if info.sep is not None else None,
                     pos.get(info.star) if info.star is not None else None, info.hop, info.case, info.fold,
                     info.licence, keep)


def _hf_hop(config, fe) -> int:
    """ samples per output frame of a Hugging Face CTC model (checked again at run time, CTCModel.emission) """
    stride = getattr(config, "conv_stride", None)
    if stride is None and getattr(config, "audio_config", None) is not None:
        stride = getattr(config.audio_config, "conv_stride", None)
    if stride is not None:
        hop = int(np.prod(stride))
    else:                                               # filterbank front end (w2v-BERT 2.0): 10 ms frames, stacked
        hop = int(round(SR * 0.01)) * int(getattr(fe, "stride", 1))
    if getattr(config, "add_adapter", False):
        hop *= int(getattr(config, "adapter_stride", 1)) ** int(getattr(config, "num_adapter_layers", 0))
    return hop


_INFO: Dict[str, ModelInfo] = {}


def model_info(name: str) -> ModelInfo:
    """ ModelInfo of a registry name or spec, without the weights (cached per process) """
    if isinstance(name, ModelInfo):
        return name
    if name in _INFO:
        return _INFO[name]
    if name.startswith("mix:"):                         # the labels of the first component
        import dataclasses
        info = dataclasses.replace(model_info(mix_parts(name)[0]), name=name, _letters=None)
        _INFO[name] = info
        return info
    if name.endswith(FP16W):                            # same vocabulary as the model itself
        import dataclasses
        info = dataclasses.replace(model_info(name[: -len(FP16W)]), name=name, _letters=None)
        _INFO[name] = info
        return info
    e = _entry(name)
    spec = e["spec"]
    if spec.startswith("torchaudio:"):
        import torchaudio
        bundle = getattr(torchaudio.pipelines, spec.split(":", 1)[1])
        labels = list(bundle.get_dict(star="*").keys()) if e.get("star") else list(bundle.get_labels())
        index = {c: i for i, c in enumerate(labels)}
        info = ModelInfo(name, spec, labels, 0, index.get("|"), index.get("*") if e.get("star") else None, 320,
                         e.get("case", _case_of(labels)), e.get("fold", True), e.get("licence", ""))
    elif spec.startswith("hf:"):
        from transformers import AutoConfig, AutoFeatureExtractor, AutoTokenizer
        src, rev = _hf_source(spec)
        config = AutoConfig.from_pretrained(src, revision=rev)
        tok = AutoTokenizer.from_pretrained(src, revision=rev)
        fe = AutoFeatureExtractor.from_pretrained(src, revision=rev)
        vocab = tok.get_vocab()
        n = int(config.vocab_size)
        labels = ["<unused{0}>".format(i) for i in range(n)]
        for tokn, i in vocab.items():
            if 0 <= i < n:
                labels[i] = tokn
        blank = getattr(config, "blank_token_id", None)
        if blank is None:
            blank = config.pad_token_id
        index = {c: i for i, c in enumerate(labels)}
        delim = getattr(tok, "word_delimiter_token", None)
        sep = index.get(delim) if delim else (index.get(" ") if " " in index else index.get("▁"))
        info = ModelInfo(name, spec, labels, int(blank), sep, index.get("<star>"), _hf_hop(config, fe),
                         e.get("case", _case_of(labels)), e.get("fold", True), e.get("licence", ""))
        info = _subset(info)
    elif spec.startswith("onnx:"):
        meta = json.loads(Path(spec[5:] + ".json").read_text(encoding="utf-8"))
        info = ModelInfo(name, spec, meta["labels"], meta["blank"], meta.get("sep"), meta.get("star"), meta["hop"],
                         meta["case"], meta.get("fold", True), meta.get("licence", ""), meta.get("columns"))
    else:
        raise ValueError("unknown backend in {0!r}".format(spec))
    _INFO[name] = info
    return info


# ------------------------------------------------------------------------------------------------ models
class CTCModel:
    """ emission(audio) -> log posteriors [frames, len(info.labels)] of a whole song (16 kHz float32 mono), computed in
        chunks of CHUNK_S with PAD_S context on both sides; frame k covers the audio from k * hop samples """

    def __init__(self, name: str, device: str = "cpu", fp16: bool = False, threads: int = 0):
        import torch
        self.torch = torch
        self.info = model_info(name)
        self.name = name
        self.chunk_s = float(REGISTRY.get(name, {}).get("chunk_s", CHUNK_S)) if isinstance(name, str) else CHUNK_S
        self.device = device
        self.fp16 = fp16 and device != "cpu"
        spec = self.info.spec
        if spec.startswith("torchaudio:"):
            import torchaudio
            bundle = getattr(torchaudio.pipelines, spec.split(":", 1)[1])
            self.model = bundle.get_model(with_star=True) if self.info.star is not None else bundle.get_model()
            self.model = self.model.to(device).eval()
            if self.fp16:
                self.model = self.model.half()
            self._forward = self._forward_torchaudio
        elif spec.startswith("hf:"):
            from transformers import AutoFeatureExtractor, AutoModelForCTC
            src, rev = _hf_source(spec)
            self.fe = AutoFeatureExtractor.from_pretrained(src, revision=rev)
            self.model = AutoModelForCTC.from_pretrained(src, revision=rev).to(device).eval()
            if self.fp16:
                self.model = self.model.half()
            self._forward = self._forward_hf
        elif spec.startswith("onnx:"):
            import onnxruntime as ort
            meta = json.loads(Path(spec[5:] + ".json").read_text(encoding="utf-8"))
            self.normalize = bool(meta.get("normalize", False))
            self.input_rank = int(meta.get("input_rank", 2))
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
            opts = ort.SessionOptions()
            if threads:
                opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(spec[5:], opts, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self._forward = self._forward_onnx
        else:
            raise ValueError(spec)
        if _entry(name).get("fp16w") and hasattr(self, "model"):
            with torch.no_grad():
                for prm in self.model.parameters():
                    prm.copy_(prm.half().float())
        self.labels = self.info.labels                  # as before (cuenet.py uses .labels)
        self.index = self.info.index

    # one padded chunk of audio -> log posteriors over the full model vocabulary [frames, V] (torch, float32, cpu)
    def _forward_torchaudio(self, x: np.ndarray):
        torch = self.torch
        t = torch.from_numpy(x).to(self.device)[None]
        if self.fp16:
            t = t.half()
        em, _ = self.model(t)
        return torch.log_softmax(em[0].float(), dim=-1)

    def _forward_hf(self, x: np.ndarray):
        torch = self.torch
        feats = self.fe(x, sampling_rate=SR, return_tensors="pt")
        inputs = {}
        for k, v in feats.items():
            v = v.to(self.device)
            if self.fp16 and v.is_floating_point():
                v = v.half()
            inputs[k] = v
        logits = self.model(**inputs).logits
        return torch.log_softmax(logits[0].float(), dim=-1)

    def _forward_onnx(self, x: np.ndarray):
        torch = self.torch
        if self.normalize:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        x = x.reshape((1,) * (self.input_rank - 1) + (-1,)).astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0]
        return torch.log_softmax(torch.from_numpy(logits[0]).float(), dim=-1)

    def emission(self, audio: np.ndarray) -> np.ndarray:
        """ log posteriors [frames, labels] of the whole song, computed in padded chunks """
        torch = self.torch
        hop = self.info.hop
        cols = self.info.columns
        n_frames = len(audio) // hop
        out = np.zeros((n_frames, len(self.info.labels)), dtype=np.float32)
        chunk, pad = int(self.chunk_s * SR), int(PAD_S * SR)
        with torch.inference_mode():
            for start in range(0, len(audio), chunk):
                a = max(0, start - pad)
                b = min(len(audio), start + chunk + pad)
                em = self._forward(np.ascontiguousarray(audio[a:b], dtype=np.float32))
                if abs(em.shape[0] - (b - a) // hop) > 2:  # the frame hop of the model is not info.hop
                    raise RuntimeError("{0}: {1} frames for {2} samples, hop {3} expects {4}".format(
                        self.name, em.shape[0], b - a, hop, (b - a) // hop))
                if cols is not None:
                    em = em[:, cols]
                em = em.cpu().numpy()
                f0 = (start - a) // hop                    # first frame of the chunk itself
                n = min(chunk // hop, n_frames - start // hop, em.shape[0] - f0)
                if n > 0:
                    out[start // hop: start // hop + n] = em[f0: f0 + n]
        return out


# ------------------------------------------------------------------------------------------------ emission cache
def _local_weights(spec: str) -> str:
    """ size and modification time of the weight files of a local hf:<folder> model ("" for other models) """
    if not spec.startswith("hf:"):
        return ""
    folder = Path(_hf_source(spec)[0])
    if not folder.is_dir():
        return ""
    files = sorted(folder.glob("*.safetensors")) + sorted(folder.glob("*.bin"))
    return ";".join("{0}:{1}:{2}".format(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files)


def cached_emission(info: ModelInfo, cache_dir: Path, sid: str, compute: Callable[[], np.ndarray]) -> np.ndarray:
    """ emission of one song from <cache_dir>/<id>.npy (float16), computed with compute() and saved if missing;
        <cache_dir>/meta.json records the model (written once, checked on every read). A freshly computed emission is
        returned rounded to float16 as well, so the first run aligns with the same values as every later run from the
        cache and as the package (ultrastar_pitch.ctc_aligner.CtcModel.emission rounds the same way); until
        2026-12-17 the first run used the float32 values (2 of 249 val note files differed, pkg7/plan.md) """
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    meta = {"spec": info.spec, "labels": info.labels, "blank": info.blank, "hop": info.hop}
    weights = _local_weights(info.spec)
    if weights:                                         # a local folder may get new weights under the same path
        meta["weights"] = weights
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in meta.items()):
            raise RuntimeError("{0} belongs to another model ({1}); use another model name".format(cache_dir, old["spec"]))
    path = cache_dir / (sid + ".npy")
    if path.exists():
        em = np.load(path).astype(np.float32)
    else:
        em16 = compute().astype(np.float16)
        np.save(path, em16)
        em = em16.astype(np.float32)
    if em.shape[1] != len(info.labels):
        raise RuntimeError("{0}: {1} columns, model {2} has {3}".format(path, em.shape[1], info.name, len(info.labels)))
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return em


# ------------------------------------------------------------------------------------------------ model mixtures
def mix_parts(name: str) -> List[str]:
    """ the component models of mix:<a>+<b>[+...] (the first one gives the labels) """
    if not name.startswith("mix:"):
        return [name]
    parts: List[str] = []
    for part in name[4:].split("+"):
        if part == FP16W[1:] and parts:                  # "w2v_en+fp16w" is one model
            parts[-1] += FP16W
        else:
            parts.append(part)
    return parts


def mix_columns(target: ModelInfo, other: ModelInfo) -> List[Optional[int]]:
    """ for every emission column of target the column of other with the same meaning: blank -> blank, separator ->
        separator, a letter -> the letter other.normalise makes of it (first character: ä -> A for an English
        model, ß -> s), None if other has none """
    out: List[Optional[int]] = []
    oi = other.index
    for j, c in enumerate(target.labels):
        if j == target.blank:
            out.append(other.blank)
        elif j == target.sep:
            out.append(other.sep)
        elif c in target.letters:
            n = other.normalise(c)
            out.append(oi[n[0]] if n and n[0] in oi else None)
        else:
            out.append(None)
    return out


def mix_emission(target: ModelInfo, parts: List[tuple]) -> np.ndarray:
    """ log-linear mixture (mean of the log posteriors, equal weights) of the emissions of several models on the
        columns of target; parts = [(ModelInfo, emission), ...] with the target first; a column that a model lacks
        takes the mean of the models that have it """
    n = min(em.shape[0] for _i, em in parts)
    acc = np.zeros((n, len(target.labels)), dtype=np.float64)
    cnt = np.zeros(len(target.labels))
    for info, em in parts:
        cols = list(range(len(target.labels))) if info is target else mix_columns(target, info)
        for j, k in enumerate(cols):
            if k is not None:
                acc[:, j] += em[:n, k]
                cnt[j] += 1
    return (acc / np.maximum(cnt, 1)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ ONNX export
def export_onnx(name: str, out: Path, device: str = "cpu", opset: int = 17, normalize: str = "auto",
                licence: str = "") -> None:
    """ ONNX export of a Hugging Face CTC model with a raw waveform input (wav2vec2 / HuBERT / Omnilingual): input
        'audio' [1, samples] float32, output 'logits' [1, frames, V]; the sidecar <out>.json holds the ModelInfo and
        whether the input is normalised to zero mean and unit variance (the feature extractor's do_normalize);
        licence replaces the licence of the source model in the sidecar (a local folder has none) """
    import torch
    info = model_info(name)
    if not info.spec.startswith("hf:"):
        raise SystemExit("export: only Hugging Face models (hf:...), not {0}".format(info.spec))
    m = CTCModel(name, device)
    if getattr(m.fe, "model_input_names", ["input_values"])[0] != "input_values":
        raise SystemExit("export: {0} does not take the raw waveform".format(name))

    class Wrap(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, audio):
            return self.model(input_values=audio).logits

    out.parent.mkdir(parents=True, exist_ok=True)
    rank = m.fe(np.zeros(SR, dtype=np.float32), sampling_rate=SR, return_tensors="pt")["input_values"].dim()
    x = torch.zeros((1,) * (rank - 1) + (10 * SR,), device=device)      # [1, T] or [1, 1, T] (Omnilingual)
    torch.onnx.export(Wrap(m.model).eval(), (x,), str(out), input_names=["audio"], output_names=["logits"],
                      dynamic_axes={"audio": {rank - 1: "samples"}, "logits": {1: "frames"}}, opset_version=opset,
                      dynamo=False)
    full = model_info(name)
    meta = full.to_json()
    meta["name"] = out.stem
    meta["spec"] = "onnx:" + str(out)
    meta["normalize"] = (bool(getattr(m.fe, "do_normalize", False)) if normalize == "auto" else normalize == "on")
    meta["source"] = full.spec
    meta["input_rank"] = rank
    if licence:
        meta["licence"] = licence
    Path(str(out) + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, "({0:.0f} MB)".format(out.stat().st_size / 1e6))


def quantize_onnx(src: Path, out: Path, per_channel: bool = False) -> None:
    """ dynamic int8 quantisation of the MatMul / Gemm weights of an ONNX export (onnxruntime quantize_dynamic; the
        convolutions of the feature encoder stay float32); the sidecar json is copied with the new spec """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(src), str(out), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                     per_channel=per_channel)
    meta = json.loads(Path(str(src) + ".json").read_text(encoding="utf-8"))
    meta["spec"] = "onnx:" + str(out)
    meta["name"] = out.stem
    meta["quantized"] = {"from": str(src), "weights": "int8 dynamic, MatMul/Gemm", "per_channel": per_channel}
    Path(str(out) + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, "({0:.0f} MB)".format(out.stat().st_size / 1e6))


def fp16_storage_onnx(src: Path, out: Path, min_size: int = 1024) -> None:
    """ an ONNX export with float16 storage of its large weights (half the download) and float32 compute: every float32
        initializer with at least min_size elements is stored as float16 and a Cast to float32 takes its old name
        (onnxruntime folds the Casts of constants when the session is created); the sidecar json is copied with the
        new spec """
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    out.parent.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(src))
    casts, n_kept = [], 0
    for init in m.graph.initializer:
        if init.data_type != TensorProto.FLOAT or int(np.prod(init.dims)) < min_size:
            n_kept += 1
            continue
        name = init.name
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), name + "_fp16"))
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT, name=name + "_cast"))
    for c in reversed(casts):
        m.graph.node.insert(0, c)
    onnx.checker.check_model(m)
    onnx.save(m, str(out))
    meta = json.loads(Path(str(src) + ".json").read_text(encoding="utf-8"))
    meta["spec"] = "onnx:" + str(out)
    meta["name"] = out.stem
    meta["storage"] = {"from": str(src), "weights": "float16 storage, float32 compute", "converted": len(casts),
                       "kept": n_kept}
    Path(str(out) + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, "({0:.0f} MB; {1} initializers float16, {2} kept)".format(
        out.stat().st_size / 1e6, len(casts), n_kept))


# ------------------------------------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info", help="labels, blank, separator, hop and licence of a model")
    p.add_argument("name")
    p = sub.add_parser("export", help="ONNX export of a Hugging Face CTC model with a raw waveform input")
    p.add_argument("name")
    p.add_argument("out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--normalize", default="auto", choices=["auto", "on", "off"],
                   help="input normalisation of the export: auto = the feature extractor's do_normalize")
    p.add_argument("--licence", default="", help="licence for the sidecar (default: the source model's)")
    p = sub.add_parser("quantize", help="dynamic int8 quantisation of an ONNX export")
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--per-channel", action="store_true",
                   help="per output channel (broken for the wav2vec2-base exports with onnxruntime 1.31: same argmax "
                        "as fp32 on 0.4-3 %% of the frames)")
    p = sub.add_parser("fp16", help="float16 storage of the weights of an ONNX export, float32 compute")
    p.add_argument("src")
    p.add_argument("out")
    p = sub.add_parser("compare", help="emission difference of two models with the same labels on one cached song")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--split", default="val")
    p.add_argument("--audio", required=True, help="song id of the split (its cached vocals)")
    p.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "info":
        info = model_info(args.name)
        show = info.labels if len(info.labels) <= 64 else info.labels[:64] + ["..."]
        print(json.dumps({k: v for k, v in info.to_json().items() if k not in ("labels", "columns")}, ensure_ascii=False))
        print("labels ({0}):".format(len(info.labels)), " ".join(repr(c) for c in show))
        print("letters:", "".join(sorted(info.letters)))
    elif args.cmd == "export":
        export_onnx(args.name, Path(args.out), args.device, args.opset, args.normalize, args.licence)
    elif args.cmd == "quantize":
        quantize_onnx(Path(args.src), Path(args.out), args.per_channel)
    elif args.cmd == "fp16":
        fp16_storage_onnx(Path(args.src), Path(args.out))
    elif args.cmd == "compare":
        root = Path(__file__).resolve().parent.parent
        path = root / "dev" / "results" / "timing_eval" / args.split / "cache" / "audio" / (args.audio + "_vocals.npy")
        audio = np.load(path).astype(np.float32) / 32768.0
        ems = []
        for name in (args.a, args.b):
            m = CTCModel(name, args.device)
            ems.append((m.info, m.emission(audio)))
        (ia, ea), (ib, eb) = ems
        key = lambda info: {("<blank>" if i == info.blank else c): i for i, c in enumerate(info.labels)}
        ka, kb = key(ia), key(ib)
        common = [c for c in ka if c in kb]
        xa = ea[:, [ka[c] for c in common]]
        xb = eb[:, [kb[c] for c in common]]
        n = min(len(xa), len(xb))
        d = np.abs(np.exp(xa[:n]) - np.exp(xb[:n]))
        same = float((xa[:n].argmax(1) == xb[:n].argmax(1)).mean())
        print("frames {0} / {1}, common labels {2}; |p_a - p_b| max {3:.4f} mean {4:.6f}; same argmax {5:.4f}".format(
            len(xa), len(xb), len(common), d.max(), d.mean(), same))


if __name__ == "__main__":
    sys.exit(main())
