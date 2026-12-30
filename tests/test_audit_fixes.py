"""Regression tests for the 2026-12-29 production model upgrades and verified pipeline bug fixes."""

import json
import numpy as np
import onnxruntime
import pytest
import synth
from conftest import FakeSession, write

from ultrastar_pitch import (
    context_model,
    ctc_aligner,
    note_hygiene,
    note_timing,
    onset_reranker,
    pitch_classifier,
    repetition_pooling,
    rmvpe,
    timing_check,
    vocal_separator,
)
from ultrastar_pitch.project_parser import ProjectParser
from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor


def test_multiscale_pitchnet_and_context_v2_loaded_and_equivariant():
    clf = pitch_classifier.PitchClassifier()
    ctx = context_model.ContextModel()
    assert clf.multiscale and clf.frame_based and ctx.is_v2

    rng = np.random.default_rng(0)
    n = 30
    circ = rng.normal(0, 1, (n, 72)).astype(np.float32)
    other = rng.normal(0, 0.3, (n, 22)).astype(np.float32)
    base = rng.normal(0, 1, (n, 12)).astype(np.float32)
    out0 = ctx.correct_v2(circ, other, base)
    # 5-semitone shift test: circular channels and base roll cleanly
    k = 5
    circ_r = np.concatenate([np.roll(circ[:, 12 * b:12 * b + 12], k, axis=1) for b in range(6)], axis=1)
    base_r = np.roll(base, k, axis=1)
    out_r = ctx.correct_v2(circ_r, other, base_r)
    assert out0.shape == (n, 12) and np.isfinite(out0).all()
    assert out_r.shape == (n, 12) and np.isfinite(out_r).all()


def test_key_table_is_circularly_equivariant():
    kt = StochasticPostprocessor.KEY_TABLE
    assert kt.shape == (12, 12)
    assert np.allclose(kt.sum(axis=1), 1.0)
    for k in range(12):
        assert np.allclose(kt[k], np.roll(kt[0], k))


def test_rmvpe_soft_fold_matrix_properties():
    for cents in (0.0, 10.0, -23.5, 49.0):
        fold = rmvpe.soft_fold_matrix(cents)
        assert fold.shape == (rmvpe.N_CLASS, 12)
        assert np.allclose(fold.sum(axis=1), 1.0)
        assert (fold >= 0).all() and (fold <= 1.0).all()
    # Boundary bin gets split smoothly rather than hard-assigned
    f0 = rmvpe.soft_fold_matrix(0.0)
    assert np.any((f0 > 0.01) & (f0 < 0.99))


def test_repetition_pooling_normalizes_scale_and_prefers_zero_shift():
    # Identical repeated phrase should keep exact same log-score scale (not 2x)
    scores = np.full((8, 12), -3.0)
    scores[np.arange(4), [0, 4, 7, 5]] = 0.0
    scores[np.arange(4, 8), [0, 4, 7, 5]] = 0.0
    ctx = dict(phrases=[0] * 4 + [1] * 4, texts=["a", "b", "c", "d"] * 2,
               beats=[0, 2, 4, 6, 20, 22, 24, 26], lengths=[2] * 8)
    pooled, cnt = repetition_pooling.pool_repetitions_with_counts(scores, **ctx)
    assert np.allclose(pooled, scores) and np.all(cnt == 1.0)


def test_timing_check_ratio_guard_prevents_ambiguous_jumps():
    # Periodic on/off signal gives two identical peaks > 0.5 s apart (ratio ~ 1.0) -> must NOT apply jump
    v = np.zeros(4000, dtype=np.float64)
    segs = []
    for k in range(20):
        t0 = 1.0 + k * 1.0
        v[int(round((t0 + 2.0) * 100)):int(round((t0 + 2.5) * 100))] = 1.0
        segs.append((t0, t0 + 0.5))
    check = timing_check.check_timing(v, segs)
    assert check.ratio < timing_check.MIN_RATIO and check.applied_s == 0.0


def test_viterbi_enforces_monotonicity_and_unique_peaks_across_keep_ctc():
    # Syllable 0 picks peak 1 at t=1.0; syllable 1 only has keep-CTC (-1) at t=0.95 (would go backwards!)
    # and peak 1 at t=1.0 (duplicate peak!); syllable 2 has peak 1 at t=1.0 and peak 2 at t=1.2
    cands = [
        [(0.90, -1), (1.00, 1)],
        [(0.95, -1), (1.00, 1), (1.05, 2)],
        [(1.10, -1), (1.00, 1), (1.20, 3)],
    ]
    scores = [
        np.array([-5.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([-5.0, 0.0, -1.0]),
    ]
    starts = onset_reranker.viterbi(cands, scores)
    assert starts[0] < starts[1] < starts[2]
    assert starts[1] - starts[0] >= 0.03 - 1e-9 and starts[2] - starts[1] >= 0.03 - 1e-9


def test_reranker_v2_onnx_loads_and_scores():
    rr = onset_reranker.Reranker()
    assert rr.is_v2
    probs = np.zeros((3, 400), dtype=np.float32)
    probs[0, 100:200] = 0.9
    probs[1, [100, 150]] = 0.85
    midi = np.zeros(400, dtype=np.float32)
    midi[100:200] = 60.0
    sylls = [{"text": "hel", "word_start": True, "line": 0}, {"text": "lo", "word_start": False, "line": 0}]
    starts = onset_reranker.joint_starts([(1.02, 1.40), (1.48, 1.90)], probs, midi=midi, sylls=sylls, reranker=rr)
    assert len(starts) == 2 and starts[0] < starts[1] and np.isfinite(starts).all()


def test_note_hygiene_two_number_linebreak_never_corrupts_hide_gt_show():
    lines = [
        "#TITLE:T\n", "#ARTIST:A\n", "#BPM:200\n",
        ": 0 4 0 a\n",
        "- 4 10\n",
        ": 20 4 0 b\n",
        "E\n",
    ]
    fixed, done = note_hygiene.fix_lines(lines, body_start=3, ms_per_beat=75.0, fixes=("linebreaks",))
    brk_line = [l.strip() for l in fixed if l.strip().startswith("-")][0]
    nums = [int(x) for x in brk_line.split()[1:]]
    assert len(nums) == 1 or nums[0] <= nums[1], f"Corrupted two-number linebreak: {brk_line!r}"
    assert done


def test_ctc_emission_unfilled_tail_frame_is_blank_not_zeros():
    model = ctc_aligner.CtcModel.__new__(ctc_aligner.CtcModel)
    model.hop = 320
    model.labels = ["-", "|", "a", "b"]
    model.blank = 0
    model.columns = None
    # Return 2 fewer frames than len(audio) // hop to trigger the trailing-frame bug
    model._forward = lambda x: np.tile(np.array([-3.0, -3.0, -0.1, -3.0], dtype=np.float32), (max(1, len(x) // 320 - 2), 1))
    em = model.emission(np.zeros(320 * 10, dtype=np.float32), round_float16=False)
    assert em.shape == (10, 4)
    # Tail frames must be blank (0.0 at blank, -20.0 elsewhere), never all zeros
    assert not np.any(np.all(em == 0.0, axis=1))
    assert em[-1, 0] == 0.0 and np.all(em[-1, 1:] == -20.0)


def test_note_kinds_rap_song_gets_golden_rap_and_freestyle_excluded_from_denominator():
    # 100% rap song with high golden probabilities -> must produce 'G' notes!
    segs = [[(k * 0.5, k * 0.5 + 0.4, 0)] for k in range(10)]
    probs = np.zeros((6, 600), dtype=np.float32)
    probs[4, :] = 0.9   # freestyle/rap
    probs[3, 50:150] = 0.8  # golden on notes 1..2
    kinds = note_timing.note_kinds(segs, probs)
    flat = [k for s in kinds for k in s]
    assert "G" in flat and "R" in flat and "F" not in flat

    # 60% freestyle song: golden share must stay within GOLD_BAND[1] (10%) of SCORED notes only
    probs2 = np.zeros((6, 600), dtype=np.float32)
    probs2[4, :300] = 0.9   # 6 of 10 notes are freestyle (60% < 70% rap_share)
    probs2[3, 300:] = 0.8   # all 4 sung notes have high golden prob
    kinds2 = note_timing.note_kinds(segs, probs2)
    flat2 = [k for s in kinds2 for k in s]
    assert flat2[:6] == ["F"] * 6
    # 10% of 4 sung notes (1.6 s) => at most 1 golden note (0.4 s) rather than 2 (0.8 s = 50% of sung!)
    assert flat2[6:].count("*") == 1


def test_scformer_quiet_chunk_rms_floor_rescues_nonlinear_collapse(monkeypatch, tmp_path):
    seg = 8 * vocal_separator.STFT_HOP + 300
    frames = 12

    def nonlinear_mask(_names, feeds):
        # Simulate SC-Former collapse: output zero mask when input spectrum is very quiet, unity mask when rms >= 0.02
        x = feeds["spec"]
        mag = float(np.sqrt(np.mean(x ** 2)))
        out = np.zeros_like(x)
        if mag > 0.1:
            out[:, 0::2] = 1.0
        return [out]

    sess = FakeSession([("spec", [1, 4, 2048, frames])], [("mask", [1, 4, 2048, frames])], nonlinear_mask,
                       {"segment": str(seg)})
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *_a, **_k: sess)
    p = tmp_path / "scformer.onnx"
    p.write_bytes(b"")
    sep = vocal_separator.VocalSeparator(str(p))
    t = np.arange(seg) / 44100.0
    quiet = (1e-3 * np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)])).astype(np.float32)
    out = sep.separate(quiet)
    inner = slice(4 * vocal_separator.STFT_HOP, seg - 4 * vocal_separator.STFT_HOP)
    assert np.abs(out - quiet)[:, inner].max() < 1e-5


def test_project_parser_rejects_stale_onnx_separator_vocals(tmp_path):
    (tmp_path / "song.mp3").write_bytes(b"12345")
    write(tmp_path / "notes.txt", "#TITLE:T\n#ARTIST:A\n#BPM:120\n#MP3:song.mp3\n: 0 4 0 a\nE\n")
    (tmp_path / "vocals.wav").write_bytes(b"old")
    (tmp_path / "vocals.wav.json").write_text(
        json.dumps({"audio": "song.mp3", "size": 5, "separator": "htdemucs_vocals_nostft_2026_12_15.onnx"}),
        encoding="utf-8",
    )
    parser = ProjectParser()
    parser.load_note_file(str(tmp_path / "notes.txt"))
    assert parser.find_vocals_file(expected_separator="scformer_vocals_2026_12_25.onnx") is None
    assert parser.find_vocals_file(expected_separator="htdemucs_vocals_nostft_2026_12_15.onnx") == str(tmp_path / "vocals.wav")


def test_detection_pipeline_no_rmvpe_passes_uniform_rmvpe_to_context_v2(tmp_path):
    """Under --no-rmvpe, ContextNetV2 must receive flat uniform -log(12) on RMVPE inputs, not a copy of PitchNet."""
    import numpy as np
    from ultrastar_pitch.audio_preprocessor import AudioPreprocessor
    from ultrastar_pitch.detection_pipeline import DetectionPipeline
    from ultrastar_pitch.stochastic_postprocessor import StochasticPostprocessor

    write(tmp_path / "notes.txt", "#TITLE:T\n#ARTIST:A\n#BPM:120\n#MP3:song.mp3\n: 0 4 0 a\n: 4 4 2 b\nE\n")

    class _FakeMultiPC:
        multiscale = True
        frame_based = True
        model_name = "pitchnet_2026_12_29.onnx"

        def predict_frames_rich(self, samples, tuning_cents=0.0):
            t = len(samples) // 160 + 1
            lp = np.full((t, 12), -3.0, dtype=np.float32)
            lp[:, 0] = -0.1
            return lp, np.ones(t, dtype=np.float32), np.full(t, 24.0, dtype=np.float32), np.ones(t, dtype=np.float32)

        def frame_scores_per_note(self, lp, segs):
            return np.tile(lp[0], (len(segs), 1))

        def pool_rich_notes(self, lp, v, rm, rv, segs):
            n = len(segs)
            return (
                np.tile(lp[0], (n, 1)).astype(np.float32),
                np.ones(n, dtype=np.float32),
                np.full(n, 0.2, dtype=np.float32),
                np.full(n, 0.9, dtype=np.float32),
                np.full(n, 24.0, dtype=np.float32),
                np.ones(n, dtype=np.float32),
            )

    seen = {}

    class _FakeCtxV2:
        is_v2 = True

        def correct_v2(self, circ, other, base):
            seen["circ"] = circ.copy()
            seen["other"] = other.copy()
            return base

    det = DetectionPipeline(
        ProjectParser(), AudioPreprocessor(stride=128), _FakeMultiPC(), StochasticPostprocessor(),
        use_rmvpe=False,
    )
    det._context_model = _FakeCtxV2()
    det._get_context_model = lambda: det._context_model
    audio = np.zeros(16000 * 3, dtype=np.int16)
    det.transform(str(tmp_path / "notes.txt"), str(tmp_path / "out.txt"), True, audio=(audio, None))
    assert det.last_models == "pitchnet+context"
    # circ[:, 24:48] holds norm12(rm_m) and norm12(rm_v): must be identically 0.0 (flat uniform), NOT PitchNet scores!
    assert "circ" in seen
    assert np.allclose(seen["circ"][:, 24:48], 0.0, atol=1e-6)
    # PitchNet mix block circ[:, 0:12] is peaked (non-zero range)
    assert float(np.ptp(seen["circ"][:, 0:12])) > 1.0
    # Also verify mix+vocals under use_rmvpe=False
    seen.clear()
    det.transform(str(tmp_path / "notes.txt"), str(tmp_path / "out2.txt"), True, use_vocals=True, audio=(audio, audio))
    assert det.last_models == "pitchnet+context"
    assert np.allclose(seen["circ"][:, 24:48], 0.0, atol=1e-6)
