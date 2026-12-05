r"""Write the export names of the system DLLs the world loads, from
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

With --windows each export also carries its ordinal ("Name<TAB>@N", and
"<TAB>@N" for one exported by ordinal alone), so the image's export
table numbers its functions as Windows does and GetProcAddress by
ordinal finds the same function. And three more lists (M5.1):

  exports/{x64,x86}/syscalls.txt - each ntdll system-call stub's number,
      read from the stub's own bytes (mov r10, rcx; mov eax, N on x64;
      mov eax, N ... ret M on 32-bit, with M), so a direct or indirect
      system call is the function it is on that Windows;
  exports/{x64,x86}/files.txt - what C:\Windows holds as a process of
      that width sees it: its top level and System, and its system folder
      as system32\ (System32 for x64, SysWOW64 for x86, which WOW64
      redirects it to) with drivers and the folders on PATH. Microsoft's
      files only, by their version resource's CompanyName, so the list is
      a stock Windows's, not this machine's software.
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
    """A DLL's exports, each "Name<TAB>@ordinal", a forwarder's target
    after one more tab; one exported by ordinal alone has no name."""
    import pefile
    pe = pefile.PE(str(path), fast_load=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
    lines = {}
    for symbol in getattr(pe, "DIRECTORY_ENTRY_EXPORT", None).symbols \
            if hasattr(pe, "DIRECTORY_ENTRY_EXPORT") else ():
        if not symbol.name and not symbol.address and not symbol.forwarder:
            continue                         # a hole in the ordinals
        name = symbol.name.decode("ascii") if symbol.name else ""
        line = f"{name}\t@{symbol.ordinal}"
        if symbol.forwarder:
            line += f"\t{symbol.forwarder.decode('ascii')}"
        lines[(name.encode(), symbol.ordinal)] = line
    pe.close()
    return [lines[key] for key in sorted(lines)]


def syscall_stub(code: bytes, bits: int) -> tuple | None:
    """(number, bytes the stub's ret pops) if `code` is an ntdll system-
    call stub as that Windows writes it, else None.

    x64: mov r10, rcx; mov eax, N - then test, jne, syscall, ret.
    32-bit (WOW64): mov eax, N; then mov edx, Wow64SystemServiceCall;
    call edx (Windows 10 and 11), or call dword fs:[0xC0] (8.1); then
    ret M, or ret."""
    if bits == 64:
        if code[:4] == b"\x4c\x8b\xd1\xb8" and b"\x0f\x05" in code[8:24]:
            return int.from_bytes(code[4:8], "little"), 0
        return None
    if code[:1] != b"\xb8":
        return None
    number = int.from_bytes(code[1:5], "little")
    if code[5:6] == b"\xba" and code[10:12] == b"\xff\xd2":
        rest = code[12:]
    elif code[5:12] == b"\x64\xff\x15\xc0\x00\x00\x00":
        rest = code[12:]
    else:
        return None
    if rest[:1] == b"\xc3":
        return number, 0
    if rest[:1] == b"\xc2":
        return number, int.from_bytes(rest[1:3], "little")
    return None


def windows_syscalls(path: Path, bits: int) -> list[str]:
    """ntdll's system calls: "Name<TAB>0xN" (and "<TAB>M" on 32-bit), Nt
    and Zw both, from each exported stub's bytes."""
    import pefile
    pe = pefile.PE(str(path), fast_load=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
    lines = []
    for symbol in pe.DIRECTORY_ENTRY_EXPORT.symbols:
        if not symbol.name or symbol.forwarder:
            continue
        name = symbol.name.decode("ascii")
        if not name.startswith(("Nt", "Zw")):
            continue
        found = syscall_stub(pe.get_data(symbol.address, 32), bits)
        if found is None:
            continue
        number, popped = found
        lines.append(f"{name}\t{number:#x}" + (f"\t{popped}" if bits == 32
                                                 else ""))
    pe.close()
    return sorted(lines, key=str.encode)


PE_SUFFIXES = (".dll", ".exe", ".sys", ".drv", ".cpl", ".ocx", ".efi",
               ".scr", ".ax", ".acm", ".tsp", ".mui", ".tlb", ".com")


def microsofts(path: Path) -> bool:
    """Whether a PE file's version resource names Microsoft as its
    maker. A file with none, or not a PE, is not counted as Microsoft's."""
    import pefile
    try:
        pe = pefile.PE(str(path), fast_load=True)
        pe.parse_data_directories(directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
        for info in getattr(pe, "FileInfo", None) or ():
            for entry in info:
                for table in getattr(entry, "StringTable", ()):
                    company = table.entries.get(b"CompanyName", b"")
                    if b"Microsoft" in company:
                        pe.close()
                        return True
        pe.close()
    except (pefile.PEFormatError, OSError):
        pass
    return False


# Under the system folder: the drivers, and the folders on a fresh
# account's PATH, where LoadLibrary looks for a bare name.
SUBFOLDERS = ("drivers", "wbem", "windowspowershell\\v1.0", "openssh")
# Under C:\Windows: the 16-bit system folder, also searched.
ROOT_SUBFOLDERS = ("system",)


def _listing(directory: Path, prefix: str) -> list[str]:
    found = []
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return found
    for entry in entries:
        name = prefix + entry.name.lower()
        try:
            if entry.is_dir():
                found.append(name + "\\")
                continue
            if not entry.is_file():
                continue
        except OSError:
            continue
        if entry.suffix.lower() in PE_SUFFIXES and not microsofts(entry):
            continue
        found.append(name)
    return found


def windows_files(root: Path, folder: str) -> list[str]:
    r"""What C:\Windows holds as a process sees it, relative to it and
    lowercased, a directory with a trailing backslash: its top level, its
    system folder (`folder`, seen as system32\) with SUBFOLDERS, and
    ROOT_SUBFOLDERS. A PE file only if Microsoft's."""
    found = _listing(root, "")
    for sub in ROOT_SUBFOLDERS:
        found += _listing(root / sub, sub + "\\")
    found += _listing(root / folder, "system32\\")
    for sub in SUBFOLDERS:
        found += _listing(root / folder / sub.replace("\\", "/"),
                          "system32\\" + sub + "\\")
    return sorted(set(found))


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
    shown = version.replace(" ", ".")
    for arch, folder in WINDOWS_DIRS.items():
        (OUT / arch).mkdir(parents=True, exist_ok=True)
        for dll in DLLS + ("kernelbase",):
            path = root / folder / f"{dll}.dll"
            if not path.is_file():
                print(f"{arch} {dll}.dll: not found in {root / folder}")
                continue
            exported = windows_exports(path)
            (OUT / arch / f"{dll}.dll.txt").write_text(
                f"# {dll}.dll's exports, from Windows {shown}"
                f" ({folder})\n" + "\n".join(exported) + "\n")
            forwarded = sum(line.count("\t") == 2 for line in exported)
            print(f"{arch} {dll}.dll {len(exported)} ({forwarded} forwarded)")
        bits = 64 if arch == "x64" else 32
        calls = windows_syscalls(root / folder / "ntdll.dll", bits)
        (OUT / arch / "syscalls.txt").write_text(
            f"# ntdll.dll's system calls, from Windows {shown} ({folder})\n"
            + "\n".join(calls) + "\n")
        print(f"{arch} {len(calls)} system calls")
        files = windows_files(root, folder)
        (OUT / arch / "files.txt").write_text(
            f"# C:\\Windows as a {bits}-bit process sees it, from "
            f"Windows {shown} ({folder}; Microsoft's files)\n"
            + "\n".join(files) + "\n")
        print(f"{arch} {len(files)} files")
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
