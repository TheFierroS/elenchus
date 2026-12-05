"""Write the export names of the system DLLs the world loads, from
MinGW-w64's import libraries (docs/verifier.md, the world).

A DLL's export table holds every name it exports, and code that walks it
to find a function by a hash of its name (M2) has to find what the real
table holds - a table that lacked a name would make the walk fail where on
Windows it succeeds. Each name is read from the import library's
.idata$6 entry, the hint/name the linker writes into an import table:
the name exactly as the DLL exports it.

    python experiments/export_names.py
    python experiments/export_names.py --windows /mnt/c/Windows

writes elenchus/emulation/exports/{x64,x86}/<dll>.txt, one name a line,
sorted as a PE export table is (by byte value), with a header naming
where they came from. With --windows, from a Windows installation's own
DLLs instead (System32 for x64, SysWOW64 for x86): every name, KERNELBASE
and ntdll's C runtime functions included, each forwarder as
"Name<TAB>TARGET.Function", and exports/version.txt with ntdll's version,
which the world's PEB then reports (world.OS_*), so the version a program
reads and the functions it finds are one Windows's. MinGW-w64 knows
neither KERNELBASE's names nor ntdll's C runtime, and no forwarders.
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
        "bcrypt", "wininet", "winhttp", "version", "winmm", "iphlpapi")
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


WINDOWS_DIRS = {"x64": "System32", "x86": "SysWOW64"}


def windows_exports(path: Path) -> list[str]:
    """A DLL's exported names, forwarders as 'Name\tTARGET.Function'."""
    import pefile
    pe = pefile.PE(str(path), fast_load=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
    lines = {}
    for symbol in getattr(pe, "DIRECTORY_ENTRY_EXPORT", None).symbols \
            if hasattr(pe, "DIRECTORY_ENTRY_EXPORT") else ():
        if not symbol.name:
            continue                         # exported by ordinal only
        name = symbol.name.decode("ascii")
        lines[name] = (f"{name}\t{symbol.forwarder.decode('ascii')}"
                       if symbol.forwarder else name)
    pe.close()
    return [lines[n] for n in sorted(lines, key=str.encode)]


def windows_version(path: Path) -> str:
    """ntdll's file version: major minor build."""
    import pefile
    pe = pefile.PE(str(path))
    info = pe.VS_FIXEDFILEINFO[0]
    pe.close()
    return (f"{info.FileVersionMS >> 16} {info.FileVersionMS & 0xFFFF} "
            f"{info.FileVersionLS >> 16}")


def write_apisets(path: Path) -> None:
    """exports/apisets.txt: where each API set is hosted, from the schema."""
    import pefile

    from elenchus.emulation.modules import parse_apiset_schema
    pe = pefile.PE(str(path))
    section = next(s for s in pe.sections
                   if s.Name.rstrip(b"\0") == b".apiset")
    hosts = parse_apiset_schema(section.get_data())
    pe.close()
    (OUT / "apisets.txt").write_text(
        f"# API sets and their hosts, from {path.name}\n"
        + "".join(f"{name}\t{host}\n" for name, host in sorted(hosts.items())))
    print(f"{len(hosts)} API sets")


def from_windows(root: Path) -> int:
    version = windows_version(root / "System32" / "ntdll.dll")
    for arch, folder in WINDOWS_DIRS.items():
        (OUT / arch).mkdir(parents=True, exist_ok=True)
        for dll in DLLS + ("kernelbase",):
            path = root / folder / f"{dll}.dll"
            if not path.is_file():
                print(f"{arch} {dll}.dll: not found in {root / folder}")
                continue
            exported = windows_exports(path)
            (OUT / arch / f"{dll}.dll.txt").write_text(
                f"# {dll}.dll's exports, from Windows {version.replace(' ', '.')}"
                f" ({folder})\n" + "\n".join(exported) + "\n")
            forwarded = sum("\t" in line for line in exported)
            print(f"{arch} {dll}.dll {len(exported)} ({forwarded} forwarded)")
    (OUT / "version.txt").write_text(version + "\n")
    write_apisets(root / "System32" / "apisetschema.dll")
    print(f"Windows {version}")
    return 0


def main() -> int:
    if "--windows" in sys.argv:
        return from_windows(Path(sys.argv[sys.argv.index("--windows") + 1]))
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
