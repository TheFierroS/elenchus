"""Which Windows imports do real programs use? (C9, docs/roadmap.md)

Counts, over every PE file under the folders given, how many binaries import
each function, by DLL - the measurement that decides which Windows API
functions get a stub first (docs/verifier.md: widening is measured, not
guessed). Only import tables are read; nothing is run, copied or kept but the
counts.

    python experiments/import_census.py /mnt/c/Windows/System32 \\
        "/mnt/c/Program Files" "/mnt/c/Program Files (x86)" --out imports.json

The JSON holds, per architecture (64 and 32), the number of binaries read and
each import's count of binaries, most used first; the top 40 are printed.
"""

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

SUFFIXES = (".exe", ".dll")
# An API set (api-ms-win-core-heap-l1-1-0.dll) is a contract a real DLL
# implements; it is counted as kernel32's, where its functions live.
API_SET_PREFIXES = ("api-ms-win-core-", "ext-ms-win-")


def _dll(name: str) -> str:
    name = name.lower()
    return "kernel32.dll" if name.startswith(API_SET_PREFIXES) else name


def imports_of(path):
    """(bits, {"dll!name", ...}) of one binary, or None if it is not a PE."""
    import pefile
    try:
        pe = pefile.PE(path, fast_load=True)
        pe.parse_data_directories(directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    except Exception:            # noqa: BLE001 - not a PE, unreadable, locked
        return None
    bits = {0x8664: 64, 0x14C: 32}.get(pe.FILE_HEADER.Machine)
    if bits is None:
        return None
    names = set()
    for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
        dll = _dll(entry.dll.decode(errors="replace"))
        for imp in entry.imports:
            if imp.name:
                names.add(f"{dll}!{imp.name.decode(errors='replace')}")
    return bits, names


def files(folders):
    for folder in folders:
        for root, _dirs, found in os.walk(folder):
            for name in found:
                if name.lower().endswith(SUFFIXES):
                    yield os.path.join(root, name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", default="imports.json")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args(argv)

    counts = {64: Counter(), 32: Counter()}
    read = {64: 0, 32: 0}
    paths = list(files(args.folders))
    print(f"{len(paths)} files", file=sys.stderr)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(imports_of, paths, chunksize=32)):
            if result is not None:
                bits, names = result
                read[bits] += 1
                counts[bits].update(names)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(paths)}", file=sys.stderr)
    report = {str(bits): {"binaries": read[bits],
                          "imports": dict(counts[bits].most_common())}
              for bits in (64, 32)}
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for bits in (64, 32):
        print(f"\n{bits}-bit: {read[bits]} binaries")
        for name, n in counts[bits].most_common(40):
            print(f"  {n:6}  {100 * n / max(1, read[bits]):5.1f}%  {name}")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
