#!/usr/bin/env bash
# Pack the Linux build of PyInstaller (setup.spec, onedir) into an AppImage for x86_64.
#
#   .github/scripts/build_appimage.sh dist/ultrastar_pitch ultrastar_pitch-x86_64.AppImage
#
# The AppImage mounts the folder read-only and starts dist/ultrastar_pitch/ultrastar_pitch in it; nothing is unpacked.
# appimagetool and the AppImage runtime are pinned releases, checked by sha256. Set APPIMAGE_TOOLS to a folder to keep
# them between builds (default: a temporary folder). appimagetool is itself an AppImage; it runs without FUSE (in
# containers) because APPIMAGE_EXTRACT_AND_RUN is set.
#
# The build machine decides the oldest system the AppImage runs on: PyInstaller copies libstdc++ and other libraries of
# the build machine into the folder, so build on an old glibc (the workflow uses AlmaLinux 8, glibc 2.28, the floor of
# the onnxruntime wheel anyway).

set -euo pipefail

APPIMAGETOOL_URL=https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage
APPIMAGETOOL_SHA256=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
RUNTIME_URL=https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
RUNTIME_SHA256=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d

NAME=ultrastar_pitch
ROOT=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../.." && pwd)

if [[ $# -ne 2 ]]; then
    echo "usage: $0 DIST_FOLDER OUTPUT.AppImage" >&2
    exit 2
fi
DIST=$(realpath "$1")
OUTPUT=$(realpath -m "$2")
if [[ ! -x "$DIST/$NAME" || ! -d "$DIST/_internal" ]]; then
    echo "error: $DIST is not the onedir build of setup.spec (no $NAME and _internal in it)" >&2
    exit 1
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
TOOLS=${APPIMAGE_TOOLS:-$WORK/tools}
mkdir -p "$TOOLS"

fetch() {   # URL SHA256 FILE: download unless a file with that checksum is there
    if [[ -f "$3" ]] && echo "$2  $3" | sha256sum -c --status -; then
        return
    fi
    curl -fsSL --retry 3 -o "$3.part" "$1"
    echo "$2  $3.part" | sha256sum -c -
    mv "$3.part" "$3"
}
fetch "$APPIMAGETOOL_URL" "$APPIMAGETOOL_SHA256" "$TOOLS/appimagetool-x86_64.AppImage"
fetch "$RUNTIME_URL" "$RUNTIME_SHA256" "$TOOLS/runtime-x86_64"
chmod +x "$TOOLS/appimagetool-x86_64.AppImage"

APPDIR=$WORK/$NAME.AppDir
mkdir -p "$APPDIR/usr/bin"
cp -a "$DIST" "$APPDIR/usr/bin/$NAME"
ln -s "usr/bin/$NAME/$NAME" "$APPDIR/AppRun"
install -m 644 "$ROOT/ultrastar_pitch/binaries/icon.png" "$APPDIR/$NAME.png"
ln -s "$NAME.png" "$APPDIR/.DirIcon"
cat > "$APPDIR/$NAME.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=ultrastar_pitch
Comment=Pitch detection and automatic timing for UltraStar note files
Exec=$NAME
Icon=$NAME
Categories=AudioVideo;Audio;
Terminal=false
EOF

ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$TOOLS/appimagetool-x86_64.AppImage" --no-appstream \
    --runtime-file "$TOOLS/runtime-x86_64" "$APPDIR" "$OUTPUT"
echo "built $OUTPUT ($(du -h "$OUTPUT" | cut -f1))"
