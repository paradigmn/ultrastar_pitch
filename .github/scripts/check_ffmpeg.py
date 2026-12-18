#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@file          check_ffmpeg.py
@brief         check the audio-only ffmpeg of the binaries against a complete reference ffmpeg
@author        paradigm

    python .github/scripts/check_ffmpeg.py --ffmpeg ffmpeg/bin/ffmpeg.exe --reference-zip ffmpeg-9.0.2.zip --work check
    python .github/scripts/check_ffmpeg.py --ffmpeg ffmpeg/bin/ffmpeg --reference-outputs check --work check-linux

1. The ffmpeg contains the muxers, encoders, filters, demuxers and decoders ultrastar_pitch uses.
2. The reference ffmpeg (a complete build with encoders, given as program or as a release zip of gyan.dev) writes short
   synthetic test files in the formats of the songs: mp3, ogg, opus, m4a, aac, flac, wav, webm, 48 kHz mono and video
   files with an audio track. Both programs decode every file with the three ffmpeg calls of ultrastar_pitch
   (project_parser.py); every output must have the length of the reference output and may differ from it only at
   the rounding level (identical, or the difference at least 60 dB below the signal).
   On a system without a reference ffmpeg (the gyan.dev build is for Windows), --reference-outputs takes the --work
   folder of an earlier check instead: its test files and reference outputs are reused, only the ffmpeg is run.

Exit code 1 on any failure. Needs numpy.
"""

import argparse
import math
import os
import subprocess
import sys
import wave
import zipfile

import numpy as np

REQUIRED = {
    "muxers": ("wav", "f32le"),
    "encoders": ("pcm_s16le", "pcm_f32le"),
    "filters": ("aresample",),
    "demuxers": ("f32le", "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm", "ogg", "mp3", "flac", "wav", "aac", "avi"),
    "decoders": ("mp3float", "aac", "vorbis", "opus", "flac", "pcm_s16le", "pcm_f32le"),
}
PREFIX = ["-nostdin", "-v", "error", "-y"]
MIN_SNR_DB = 60.0
STEREO = ("aevalsrc=exprs=0.4*sin(2*PI*440*t)+0.05*sin(2*PI*(200+400*t)*t)"
          "|0.4*sin(2*PI*660*t)+0.05*(random(0)-0.5):s=44100:d=6")
MONO_48K = "aevalsrc=exprs=0.4*sin(2*PI*523.25*t)+0.05*(random(0)-0.5):s=48000:d=6"
VIDEO = "color=c=black:s=64x64:r=25:d=6"
TEST_FILES = {      # name -> (lavfi sources, encoding arguments)
    "tone.mp3": ((STEREO,), ["-c:a", "libmp3lame", "-b:a", "192k"]),
    "tone.ogg": ((STEREO,), ["-c:a", "libvorbis", "-q:a", "5"]),
    "tone.opus": ((STEREO,), ["-c:a", "libopus", "-b:a", "128k"]),
    "tone.m4a": ((STEREO,), ["-c:a", "aac", "-b:a", "192k"]),
    "tone.aac": ((STEREO,), ["-c:a", "aac", "-b:a", "160k", "-f", "adts"]),
    "tone.flac": ((STEREO,), ["-c:a", "flac"]),
    "tone.wav": ((STEREO,), ["-c:a", "pcm_s16le"]),
    "tone.webm": ((STEREO,), ["-c:a", "libopus", "-b:a", "96k"]),
    "mono48k.flac": ((MONO_48K,), ["-c:a", "flac"]),
    "video.mp4": ((VIDEO, STEREO), ["-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                    "-c:a", "aac", "-b:a", "160k", "-shortest"]),
    "video.mkv": ((VIDEO, STEREO), ["-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                    "-c:a", "libmp3lame", "-b:a", "160k", "-shortest"]),
}


def run(program, args):
    """ run ffmpeg like ultrastar_pitch does; returns (exit code, last part of stderr) """
    proc = subprocess.run([program] + PREFIX + args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, timeout=600, check=False)
    return proc.returncode, proc.stderr.decode("utf-8", "replace").strip()[-300:]


def components(program, kind):
    """ the names ffmpeg lists for -muxers, -encoders, ... (second column) """
    out = subprocess.run([program, "-hide_banner", "-" + kind], stdin=subprocess.DEVNULL, capture_output=True,
                         timeout=60, check=False).stdout.decode("utf-8", "replace")
    return {parts[1] for parts in (line.split() for line in out.splitlines()) if len(parts) > 1}


def read(path):
    """ samples of a 16-bit mono WAV file or of raw 32-bit float samples """
    if path.endswith(".wav"):
        with wave.open(path, "rb") as wav_file:
            if wav_file.getsampwidth() != 2 or wav_file.getnchannels() != 1:
                raise ValueError("unexpected WAV format")
            return np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    return np.fromfile(path, dtype="<f4")


def compare(ref, new):
    """ (same length, SNR in dB; infinite if identical) """
    if ref.size != new.size:
        return False, float("nan")
    diff = new.astype(np.float64) - ref.astype(np.float64)
    noise = float(np.dot(diff, diff))
    signal = float(np.dot(ref.astype(np.float64), ref.astype(np.float64)))
    if noise == 0.0:
        return True, math.inf
    return True, (10.0 * math.log10(signal / noise) if signal > 0.0 else -math.inf)


def reference_from_zip(zip_path, work):
    """ unpack bin/ffmpeg.exe of a gyan.dev release zip """
    with zipfile.ZipFile(zip_path) as archive:
        member = [name for name in archive.namelist() if name.endswith("/bin/ffmpeg.exe")][0]
        target = os.path.join(work, "reference_ffmpeg.exe")
        with open(target, "wb") as handle:
            handle.write(archive.read(member))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ffmpeg", required=True, help="the audio-only ffmpeg to check")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--reference", help="a complete ffmpeg with the encoders libmp3lame, libvorbis, libopus, libx264")
    group.add_argument("--reference-zip", help="a gyan.dev release zip that contains bin/ffmpeg.exe")
    group.add_argument("--reference-outputs", help="the --work folder of an earlier check with a reference ffmpeg")
    parser.add_argument("--work", required=True, help="folder for the test files and outputs")
    args = parser.parse_args()
    os.makedirs(args.work, exist_ok=True)
    if args.reference_outputs:
        reference, ref_dir = None, args.reference_outputs
    else:
        reference, ref_dir = args.reference or reference_from_zip(args.reference_zip, args.work), args.work
    failures = []

    for program in [args.ffmpeg] + ([reference] if reference else []):
        version = subprocess.run([program, "-hide_banner", "-version"], stdin=subprocess.DEVNULL, capture_output=True,
                                 timeout=60, check=False).stdout.decode("utf-8", "replace").splitlines()
        print("{0}: {1}".format(os.path.basename(program), version[0] if version else "no version output"))
    for kind, names in REQUIRED.items():
        missing = sorted(set(names) - components(args.ffmpeg, kind))
        print("{0}: {1}".format(kind, "all present" if not missing else "MISSING " + ", ".join(missing)))
        failures += ["{0} missing: {1}".format(kind, name) for name in missing]

    for name, (sources, encoding) in TEST_FILES.items():
        source = os.path.join(ref_dir, name)
        if reference:
            inputs = [arg for lavfi in sources for arg in ("-f", "lavfi", "-i", lavfi)]
            code, err = run(reference, inputs + encoding + [source])
            if code != 0:
                failures.append("{0}: the reference could not write the test file: {1}".format(name, err))
                print("{0:14s} test file FAILED: {1}".format(name, err))
                continue
        elif not os.path.isfile(source):
            failures.append("{0}: no test file in {1}".format(name, ref_dir))
            print("{0:14s} test file MISSING in {1}".format(name, ref_dir))
            continue
        base = os.path.splitext(name)[0] + "_" + os.path.splitext(name)[1][1:]
        stems = {"ref": os.path.join(ref_dir, base), "new": os.path.join(args.work, base)}
        calls = (
            ("c1", ["-i", source, "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le"], ".wav"),
            ("c2", ["-i", source, "-vn", "-f", "f32le", "-ac", "2", "-ar", "44100"], ".f32"),
            ("c3", ["-f", "f32le", "-ac", "2", "-ar", "44100", "-i", stems["ref"] + "_c2_ref.f32", "-vn", "-ac", "1",
                    "-ar", "16000", "-acodec", "pcm_s16le"], ".wav"),
        )
        results = []
        for call, call_args, ext in calls:
            outputs = {}
            for who, program in (("ref", reference), ("new", args.ffmpeg)):
                target = "{0}_{1}_{2}{3}".format(stems[who], call, who, ext)
                if program is None:     # --reference-outputs: the reference output of the earlier check
                    outputs[who] = read(target) if os.path.isfile(target) else None
                    if outputs[who] is None:
                        failures.append("{0} {1}: no reference output {2}".format(name, call, target))
                    continue
                code, err = run(program, call_args + [target])
                outputs[who] = read(target) if code == 0 and os.path.isfile(target) else None
                if outputs[who] is None:
                    failures.append("{0} {1}: {2} failed: {3}".format(name, call, who, err or "exit {0}".format(code)))
            if outputs["ref"] is None or outputs["new"] is None:
                results.append("{0} FAILED".format(call))
                continue
            same_length, snr = compare(outputs["ref"], outputs["new"])
            if not same_length:
                failures.append("{0} {1}: length {2} vs {3}".format(name, call, outputs["ref"].size, outputs["new"].size))
                results.append("{0} LENGTH".format(call))
            elif snr < MIN_SNR_DB:
                failures.append("{0} {1}: SNR {2:.1f} dB".format(name, call, snr))
                results.append("{0} {1:.1f} dB".format(call, snr))
            else:
                results.append("{0} {1}".format(call, "identical" if math.isinf(snr) else "{0:.0f} dB".format(snr)))
        print("{0:14s} {1}".format(name, ", ".join(results)))

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("ffmpeg check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
