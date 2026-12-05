"""Write the export names of the system DLLs the world loads, from
MinGW-w64's import libraries (docs/verifier.md, the world).

A DLL's export table holds every name it exports, and code that walks it
to find a function by a hash of its name (M2) has to find what the real
table holds - a table that lacked a name would make the walk fail where on
Windows it succeeds. Each name is read from the import library's
.idata$6 entry, the hint/name the linker writes into an import table:
the name exactly as the DLL exports it.

    python experiments/export_names.py

writes elenchus/emulation/exports/{x64,x86}/<dll>.txt, one name a line,
sorted as a PE export table is (by byte value), with a header naming the
MinGW-w64 release they came from.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

LIBS = {
    "x64": ("/usr/x86_64-w64-mingw32/lib", "x86_64-w64-mingw32-objdump"),
    "x86": ("/usr/i686-w64-mingw32/lib", "i686-w64-mingw32-objdump"),
}
DLLS = ("kernel32", "ntdll", "user32", "advapi32", "oleaut32", "ole32",
        "msvcrt", "ws2_32", "shell32", "shlwapi", "gdi32", "crypt32",
        "bcrypt", "wininet", "winhttp", "version", "winmm")
OUT = Path(__file__).resolve().parent.parent / "elenchus/emulation/exports"


def names(objdump: str, library: Path) -> list[str]:
    text = subprocess.run([objdump, "-s", "-j", ".idata$6", str(library)],
                          capture_output=True, text=True, check=True).stdout
    found = set()
    for block in re.split(r"Contents of section \.idata\$6:\n", text)[1:]:
        data = bytearray()
        for line in block.splitlines():
            m = re.match(r"^ [0-9a-f]{4} ((?:[0-9a-f]{2,8} ?){1,4})", line)
            if not m:
                break
            data += bytes.fromhex(m.group(1).replace(" ", ""))
        name = bytes(data[2:]).split(b"\0", 1)[0]
        if name:
            found.add(name.decode("ascii"))
    return sorted(found, key=lambda n: n.encode())


def release() -> str:
    try:
        out = subprocess.run(["dpkg-query", "-W", "-f=${Version}",
                              "mingw-w64-common"], capture_output=True,
                             text=True).stdout
        return f"mingw-w64 {out}" if out else "mingw-w64"
    except OSError:
        return "mingw-w64"


def main() -> int:
    source = release()
    for arch, (directory, objdump) in LIBS.items():
        (OUT / arch).mkdir(parents=True, exist_ok=True)
        for dll in DLLS:
            library = Path(directory) / f"lib{dll}.a"
            exported = names(objdump, library)
            (OUT / arch / f"{dll}.dll.txt").write_text(
                f"# {dll}.dll's exports, from {source}'s import library\n"
                + "\n".join(exported) + "\n")
            print(f"{arch} {dll}.dll {len(exported)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
