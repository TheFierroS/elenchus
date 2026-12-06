#!/usr/bin/env bash
# Build Elenchus's measuring kit (measure.c) for both widths, and copy the
# programs to a folder Windows can open (default: the Windows user's
# Downloads, from WSL). Run them as measure.c's comment says, then send
# measure-results.txt from that folder.
#
# Usage: experiments/measure_windows/build.sh [destination]
set -euo pipefail
cd "$(dirname "$0")"
DEST="${1:-}"
if [ -z "$DEST" ]; then
    WINUSER="$(cmd.exe /c 'echo %USERNAME%' 2>/dev/null | tr -d '\r' || true)"
    if [ -z "$WINUSER" ]; then
        echo "The Windows user name could not be found from WSL; give the" >&2
        echo "folder: $0 /mnt/c/Users/<you>/Downloads/elenchus-measure" >&2
        exit 2
    fi
    DEST="/mnt/c/Users/${WINUSER}/Downloads/elenchus-measure"
fi
mkdir -p "$DEST"
x86_64-w64-mingw32-gcc -O1 -o "$DEST/measure64.exe" measure.c
i686-w64-mingw32-gcc -O1 -o "$DEST/measure32.exe" measure.c
echo "built in $DEST: measure64.exe, measure32.exe"
