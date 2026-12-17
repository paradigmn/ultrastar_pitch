#!/usr/bin/env bash
#
# build_ffmpeg_audio.sh - build the small, audio-only FFmpeg of the Windows binary of ultrastar_pitch
#
# Usage: build_ffmpeg_audio.sh windows|native OUTPUT_DIR
#   windows  cross-compile a static ffmpeg.exe for 64-bit Windows with mingw-w64
#            (Debian/Ubuntu packages: mingw-w64 gcc nasm make curl xz-utils; configure also needs a native C compiler)
#   native   build ffmpeg for the machine it runs on (local tests)
#
# The program contains exactly what ultrastar_pitch uses: the demuxers, decoders and parsers of the common audio
# formats (also the audio of mp4, mkv, webm and avi files), resampling and channel mixing (aresample), and writing
# 16-bit WAV files or raw 32-bit float samples. It contains no GPL or nonfree parts and no external libraries, so it is
# licensed under the GNU LGPL v2.1 or later. OUTPUT_DIR receives ffmpeg (ffmpeg.exe), the license files of FFmpeg,
# BUILDINFO.txt (source, checksum, configure flags, compiler) and, for the LGPL, the corresponding source code: the
# FFmpeg tarball and a copy of this script.
#
# FFMPEG_TARBALL=path uses an already downloaded ffmpeg-$FFMPEG_VERSION.tar.xz (its checksum is still checked).
#
# The lists of demuxers, decoders and parsers below are taken from common.sh of acoustid/ffmpeg-build, release v8.1.2-1
# (https://github.com/acoustid/ffmpeg-build); changes: no image2 demuxer (not audio), no pcm_zork decoder (removed in
# FFmpeg 9). acoustid/ffmpeg-build is licensed under the MIT License:
#
#   Copyright (c) 2020 Lukas Lalinsky
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

set -euo pipefail
SCRIPT_PATH=$(realpath "${BASH_SOURCE[0]}")

# 9.0.x and not 9.1: from 9.1 on, FFmpeg applies the iTunes gapless tag (iTunSMPB) of mp3 files, which moves their audio
# by 12 ms against all earlier versions, and the version after 9.1 changes this again
FFMPEG_VERSION=9.0.3
# sha256 of ffmpeg-9.0.3.tar.xz; its signature (ffmpeg-9.0.3.tar.xz.asc) was checked against the FFmpeg release signing
# key FCF986EA15E6E293A5644F10B4322F04D67658D8 before the checksum was written here
FFMPEG_SHA256=ca9648b3add91f598ae8fecdddc18d8e58adc210efff22fd14a3ed39664aa7da
FFMPEG_URL=https://ffmpeg.org/releases/ffmpeg-$FFMPEG_VERSION.tar.xz

TARGET=${1:-}
OUTPUT_DIR=${2:-}
if [[ "$TARGET" != windows && "$TARGET" != native ]] || [[ -z "$OUTPUT_DIR" ]]; then
    echo "usage: $0 windows|native OUTPUT_DIR" >&2
    exit 2
fi
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd)

WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT

TARBALL=${FFMPEG_TARBALL:-$WORK_DIR/ffmpeg-$FFMPEG_VERSION.tar.xz}
if [[ ! -f "$TARBALL" ]]; then
    curl -fsSL --retry 3 -o "$TARBALL" "$FFMPEG_URL"
fi
echo "$FFMPEG_SHA256  $TARBALL" | sha256sum -c -
mkdir "$WORK_DIR/src"
tar -xJf "$TARBALL" -C "$WORK_DIR/src" --strip-components=1

FLAGS=(
    --disable-everything        # no component unless it is enabled below
    --disable-autodetect        # no system libraries: the same program on every build machine
    --disable-shared
    --enable-static
    --disable-programs
    --enable-ffmpeg
    --disable-doc
    --disable-debug
    --disable-network
    --disable-iconv             # on by default even without autodetect; only used for subtitles
    --disable-avdevice
    --disable-swscale
    --extra-version=audio

    --enable-protocol=file
    --enable-protocol=pipe

    # resampling and channel mixing (-ar, -ac) and the filters the ffmpeg program inserts itself
    --enable-filter=aresample
    --enable-filter=aformat
    --enable-filter=anull
    --enable-filter=atrim
    --enable-filter=format
    --enable-filter=null
    --enable-filter=setpts
    --enable-filter=trim

    # output of ultrastar_pitch: 16-bit WAV files and raw 32-bit float samples (-f f32le)
    --enable-encoder=pcm_s16le
    --enable-encoder=pcm_f32le
    --enable-muxer=wav
    --enable-muxer=pcm_f32le

    # input (from acoustid/ffmpeg-build)
    --enable-demuxer=aac
    --enable-demuxer=ac3
    --enable-demuxer=aiff
    --enable-demuxer=ape
    --enable-demuxer=asf
    --enable-demuxer=au
    --enable-demuxer=avi
    --enable-demuxer=flac
    --enable-demuxer=flv
    --enable-demuxer=matroska
    --enable-demuxer=mov
    --enable-demuxer=m4v
    --enable-demuxer=mp3
    --enable-demuxer=mpc
    --enable-demuxer=mpc8
    --enable-demuxer=ogg
    --enable-demuxer=pcm_alaw
    --enable-demuxer=pcm_mulaw
    --enable-demuxer=pcm_f64be
    --enable-demuxer=pcm_f64le
    --enable-demuxer=pcm_f32be
    --enable-demuxer=pcm_f32le
    --enable-demuxer=pcm_s32be
    --enable-demuxer=pcm_s32le
    --enable-demuxer=pcm_s24be
    --enable-demuxer=pcm_s24le
    --enable-demuxer=pcm_s16be
    --enable-demuxer=pcm_s16le
    --enable-demuxer=pcm_s8
    --enable-demuxer=pcm_u32be
    --enable-demuxer=pcm_u32le
    --enable-demuxer=pcm_u24be
    --enable-demuxer=pcm_u24le
    --enable-demuxer=pcm_u16be
    --enable-demuxer=pcm_u16le
    --enable-demuxer=pcm_u8
    --enable-demuxer=rm
    --enable-demuxer=shorten
    --enable-demuxer=tak
    --enable-demuxer=tta
    --enable-demuxer=wav
    --enable-demuxer=wv
    --enable-demuxer=xwma
    --enable-demuxer=dsf

    --enable-decoder=aac
    --enable-decoder=aac_latm
    --enable-decoder=ac3
    --enable-decoder=alac
    --enable-decoder=als
    --enable-decoder=ape
    --enable-decoder=atrac1
    --enable-decoder=atrac3
    --enable-decoder=eac3
    --enable-decoder=flac
    --enable-decoder=gsm
    --enable-decoder=gsm_ms
    --enable-decoder=mp1
    --enable-decoder=mp1float
    --enable-decoder=mp2
    --enable-decoder=mp2float
    --enable-decoder=mp3
    --enable-decoder=mp3adu
    --enable-decoder=mp3adufloat
    --enable-decoder=mp3float
    --enable-decoder=mp3on4
    --enable-decoder=mp3on4float
    --enable-decoder=mpc7
    --enable-decoder=mpc8
    --enable-decoder=opus
    --enable-decoder=ra_144
    --enable-decoder=ra_288
    --enable-decoder=ralf
    --enable-decoder=shorten
    --enable-decoder=tak
    --enable-decoder=tta
    --enable-decoder=vorbis
    --enable-decoder=wavpack
    --enable-decoder=wmalossless
    --enable-decoder=wmapro
    --enable-decoder=wmav1
    --enable-decoder=wmav2
    --enable-decoder=wmavoice

    --enable-decoder=pcm_alaw
    --enable-decoder=pcm_bluray
    --enable-decoder=pcm_dvd
    --enable-decoder=pcm_f32be
    --enable-decoder=pcm_f32le
    --enable-decoder=pcm_f64be
    --enable-decoder=pcm_f64le
    --enable-decoder=pcm_lxf
    --enable-decoder=pcm_mulaw
    --enable-decoder=pcm_s8
    --enable-decoder=pcm_s8_planar
    --enable-decoder=pcm_s16be
    --enable-decoder=pcm_s16be_planar
    --enable-decoder=pcm_s16le
    --enable-decoder=pcm_s16le_planar
    --enable-decoder=pcm_s24be
    --enable-decoder=pcm_s24daud
    --enable-decoder=pcm_s24le
    --enable-decoder=pcm_s24le_planar
    --enable-decoder=pcm_s32be
    --enable-decoder=pcm_s32le
    --enable-decoder=pcm_s32le_planar
    --enable-decoder=pcm_u8
    --enable-decoder=pcm_u16be
    --enable-decoder=pcm_u16le
    --enable-decoder=pcm_u24be
    --enable-decoder=pcm_u24le
    --enable-decoder=pcm_u32be
    --enable-decoder=pcm_u32le
    --enable-decoder=dsd_lsbf
    --enable-decoder=dsd_msbf
    --enable-decoder=dsd_lsbf_planar
    --enable-decoder=dsd_msbf_planar

    --enable-parser=aac
    --enable-parser=aac_latm
    --enable-parser=ac3
    --enable-parser=cook
    --enable-parser=dca
    --enable-parser=flac
    --enable-parser=gsm
    --enable-parser=mpegaudio
    --enable-parser=tak
    --enable-parser=vorbis
)

case $TARGET in
    windows)
        CC=x86_64-w64-mingw32-gcc
        EXE=.exe
        FLAGS+=(
            --target-os=mingw32
            --arch=x86_64
            --cross-prefix=x86_64-w64-mingw32-
            --enable-w32threads             # the ffmpeg program needs threads; native Windows threads, no extra DLL
            --extra-ldflags=-static         # no libgcc / libwinpthread DLLs
        )
        ;;
    native)
        CC=${CC:-cc}
        EXE=
        FLAGS+=(--enable-pthreads)
        ;;
esac

cd "$WORK_DIR/src"
./configure --cc="$CC" "${FLAGS[@]}" || { tail -n 30 ffbuild/config.log; exit 1; }
make -j"$(nproc)"

install -m 755 "ffmpeg$EXE" "$OUTPUT_DIR/ffmpeg$EXE"
cp COPYING.LGPLv2.1 LICENSE.md "$OUTPUT_DIR/"
# the corresponding source code of the binary (LGPL): the unmodified FFmpeg release and this build script
SOURCE_COPY="$OUTPUT_DIR/ffmpeg-$FFMPEG_VERSION.tar.xz"
if [[ "$(realpath "$TARBALL")" != "$(realpath -m "$SOURCE_COPY")" ]]; then
    cp "$TARBALL" "$SOURCE_COPY"
fi
cp "$SCRIPT_PATH" "$OUTPUT_DIR/build_ffmpeg_audio.sh"
{
    echo "FFmpeg $FFMPEG_VERSION, audio-only build of ultrastar_pitch ($TARGET)"
    echo "source: $FFMPEG_URL"
    echo "sha256: $FFMPEG_SHA256"
    echo "compiler: $("$CC" --version | head -n 1)"
    echo "configure flags:"
    printf '  %s\n' "${FLAGS[@]}"
} > "$OUTPUT_DIR/BUILDINFO.txt"
ls -l "$OUTPUT_DIR/ffmpeg$EXE"
