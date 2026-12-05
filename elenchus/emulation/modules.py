"""The system DLLs as code that walks them sees them (docs/roadmap.md, M2).

A program that hides which Windows functions it uses does not import them:
it finds them at run time, by walking the loader's module list from the PEB
to a DLL's base, then the DLL's export table to a name whose hash matches
one it carries. API hashing, in Lazarus', Kimsuky's and Latrodectus' code
and in nearly every piece of shellcode. Before M2 a run had no module list
(PEB.Ldr read 0) and no DLL in memory, so such a walk faulted at its first
step.

Here each system DLL the world has loaded (winapi.MODULES) is an image at
its base - DOS and NT headers, one section, an export directory - built
from its export names (elenchus/emulation/exports, from MinGW-w64's import
libraries; experiments/export_names.py). Every export's address is a trap of
its own inside the DLL: called, it runs the stub of that name, or ends the
run naming the function, as an import without a stub does. GetProcAddress
hands out the same addresses, so a function found either way is one
function.

The loader's module list holds the program and the DLLs in the order
Windows 10 loads them - the program, ntdll.dll, KERNEL32.DLL,
KERNELBASE.dll, then the rest; initialisation order ntdll, KERNELBASE,
KERNEL32 - with their published base-name casing, which a hash of the
name depends on. The program is called C:\\Users\\Public\\program.exe in
both versions of a claim, so a hash of its name is the same in both.

What the walk looked at is an observation (world.Observation): the module
list, a DLL's headers, its export names, and - when the code reads the
address of one export, as it does when its hash matched - which function
it found. The malware is its own hash oracle.

KERNELBASE.dll's export names are not in MinGW-w64's libraries: it is in
the module list, where code counting entries expects it, but reading its
image ends the run, named, rather than showing a table that lacks
everything it exports.
"""

from __future__ import annotations

import struct
from functools import cache, lru_cache
from pathlib import Path

from elenchus.emulation import world
from elenchus.emulation.arch import X64, X86, Arch
from elenchus.emulation.winapi import EXPORTS, MODULE_STRIDE, MODULES

PAGE = 0x1000
EXPORTS_DIR = Path(__file__).resolve().parent / "exports"

HEADERS_SIZE = 0x1000
EXPORT_RVA = 0x1000          # the export directory, then its arrays and names
THUNK_SIZE = 16
# A thunk's bytes: what code reading a function's first bytes finds. Not
# a breakpoint (0xCC) and not a jump a hook would plant (0xE9): a run of
# nops, then ret.
THUNK_BYTES = b"\x90" * (THUNK_SIZE - 1) + b"\xC3"

PROGRAM_NAME = "program.exe"
PROGRAM_PATH = "C:\\Users\\Public\\program.exe"
SYSTEM32 = "C:\\Windows\\System32\\"
# The base names as Windows 10's loader records them.
BASE_NAMES = {"ntdll.dll": "ntdll.dll", "kernel32.dll": "KERNEL32.DLL",
              "kernelbase.dll": "KERNELBASE.dll"}
LOAD_ORDER = ("ntdll.dll", "kernel32.dll", "kernelbase.dll") + tuple(
    m for m in MODULES if m not in ("ntdll.dll", "kernel32.dll",
                                    "kernelbase.dll"))
INIT_ORDER = ("ntdll.dll", "kernelbase.dll", "kernel32.dll") + LOAD_ORDER[3:]


def _arch_dir(arch: Arch) -> str:
    return "x64" if arch.bits == 64 else "x86"


@cache
def _listed(bits: int, module: str) -> tuple | None:
    """(names, {name: forwarder}) as the export list has them, or None."""
    path = EXPORTS_DIR / ("x64" if bits == 64 else "x86") / f"{module}.txt"
    if not path.is_file():
        return None
    names, forwarders = set(), {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, target = line.partition("\t")
        names.add(name.strip())
        if target.strip():
            forwarders[name.strip()] = target.strip()
    # And every function a stub serves that this module is known to export.
    names |= {name for name, dlls in EXPORTS.items() if module in dlls}
    return tuple(sorted(names, key=lambda n: n.encode())), forwarders


@cache
def export_names(arch_name: str, bits: int, module: str) -> tuple | None:
    """The names `module` exports, sorted as a PE export table is (by byte
    value), or None if they are not known here."""
    listed = _listed(bits, module)
    return None if listed is None else listed[0]


def forwarders(arch: Arch, module: str) -> dict:
    """{name: 'TARGET.Function'} for the exports `module` forwards: on
    Windows the export table's entry is that text, and the loader and
    GetProcAddress follow it to the function it names."""
    listed = _listed(arch.bits, module)
    return {} if listed is None else listed[1]


def names_of(arch: Arch, module: str) -> tuple | None:
    return export_names(arch.name, arch.bits, module)


def base_of(arch: Arch, module: str) -> int:
    return arch.module_base + MODULES.index(module) * MODULE_STRIDE[arch.bits]


def region(arch: Arch) -> tuple:
    """Where every system DLL's image may lie, as (start, end)."""
    return (arch.module_base,
            arch.module_base + len(MODULES) * MODULE_STRIDE[arch.bits])


def module_at(arch: Arch, address: int) -> str | None:
    start, end = region(arch)
    if not start <= address < end:
        return None
    return MODULES[(address - start) // MODULE_STRIDE[arch.bits]]


class Layout:
    """Where each part of one DLL's image sits, as RVAs."""

    def __init__(self, module: str, names: tuple, forwarded: dict = None):
        self.module = module
        self.names = names
        self.forwarded = forwarded or {}
        count = len(names)
        self.directory = EXPORT_RVA
        self.functions = self.directory + 40
        self.name_pointers = self.functions + 4 * count
        self.ordinals = self.name_pointers + 4 * count
        self.strings = self.ordinals + 2 * count
        at = self.strings
        self.name_rva = []
        for name in names:
            self.name_rva.append(at)
            at += len(name) + 1
        self.dll_name = at
        at += len(BASE_NAMES.get(module, module)) + 1
        # A forwarded export's entry is the text naming where it goes,
        # inside the export directory's range - how a loader tells one.
        self.forwarder_rva = {}
        for name in names:
            if name in self.forwarded:
                self.forwarder_rva[name] = at
                at += len(self.forwarded[name]) + 1
        self.thunks = (at + PAGE - 1) & ~(PAGE - 1)
        self.size = (self.thunks + THUNK_SIZE * count + PAGE - 1) & ~(PAGE - 1)

    def thunk(self, index: int) -> int:
        return self.thunks + THUNK_SIZE * index


@cache
def _layout(arch_name: str, bits: int, module: str) -> Layout | None:
    listed = _listed(bits, module)
    return None if listed is None else Layout(module, *listed)


def layout(arch: Arch, module: str) -> Layout | None:
    return _layout(arch.name, arch.bits, module)


@cache
def _image(arch: Arch, module: str) -> bytes:
    lay = layout(arch, module)
    base = base_of(arch, module)
    block = bytearray(lay.size)
    # DOS header: the magic and where the NT headers are.
    block[0:2] = b"MZ"
    nt = 0x80
    struct.pack_into("<I", block, 0x3C, nt)
    block[nt:nt + 4] = b"PE\0\0"
    wide = arch.bits == 64
    optional_size = 0xF0 if wide else 0xE0
    # IMAGE_FILE_HEADER: machine, one section, the optional header's size,
    # DLL | executable (| large address aware on x64; | 32-bit on x86).
    struct.pack_into("<HHIIIHH", block, nt + 4,
                     0x8664 if wide else 0x14C, 1, 0, 0, 0, optional_size,
                     0x2022 if wide else 0x2102)
    opt = nt + 24
    struct.pack_into("<H", block, opt, 0x20B if wide else 0x10B)
    if wide:
        struct.pack_into("<Q", block, opt + 0x18, base)
        directories = opt + 0x70
        struct.pack_into("<I", block, opt + 0x6C, 16)
    else:
        struct.pack_into("<I", block, opt + 0x1C, base)
        directories = opt + 0x60
        struct.pack_into("<I", block, opt + 0x5C, 16)
    struct.pack_into("<II", block, opt + 0x20, PAGE, 0x200)   # alignments
    struct.pack_into("<HH", block, opt + 0x28, 10, 0)         # OS 10.0
    struct.pack_into("<II", block, opt + 0x38, lay.size, HEADERS_SIZE)
    struct.pack_into("<H", block, opt + 0x44, 3)              # console
    export_size = lay.thunks - lay.directory
    struct.pack_into("<II", block, directories, lay.directory, export_size)
    # One section over everything past the headers: code, read, execute.
    section = opt + optional_size
    block[section:section + 8] = b".text\0\0\0"
    struct.pack_into("<IIII", block, section + 8, lay.size - HEADERS_SIZE,
                     HEADERS_SIZE, lay.size - HEADERS_SIZE, HEADERS_SIZE)
    struct.pack_into("<I", block, section + 36, 0x6000_0020)
    # IMAGE_EXPORT_DIRECTORY.
    count = len(lay.names)
    struct.pack_into("<IIHHIIIIIII", block, lay.directory, 0, 0, 0, 0,
                     lay.dll_name, 1, count, count, lay.functions,
                     lay.name_pointers, lay.ordinals)
    for index, name in enumerate(lay.names):
        forwarder = lay.forwarder_rva.get(name)
        struct.pack_into("<I", block, lay.functions + 4 * index,
                         forwarder if forwarder is not None else
                         lay.thunk(index))
        if forwarder is not None:
            text = lay.forwarded[name].encode("ascii")
            block[forwarder:forwarder + len(text)] = text
        struct.pack_into("<I", block, lay.name_pointers + 4 * index,
                         lay.name_rva[index])
        struct.pack_into("<H", block, lay.ordinals + 2 * index, index)
        encoded = name.encode("ascii")
        block[lay.name_rva[index]:lay.name_rva[index] + len(encoded)] = encoded
        thunk = lay.thunk(index)
        block[thunk:thunk + THUNK_SIZE] = THUNK_BYTES
    dll = BASE_NAMES.get(module, module).encode("ascii")
    block[lay.dll_name:lay.dll_name + len(dll)] = dll
    return bytes(block)


def image(arch: Arch, module: str) -> bytes | None:
    """The DLL's image, or None if its exports are not known here."""
    if layout(arch, module) is None:
        return None
    return _image(arch, module)


def export_address(arch: Arch, module: str, name: str,
                   depth: int = 0) -> int | None:
    """Where `name` is - what GetProcAddress returns: its trap in
    `module`'s image, or, for a forwarded export, where the forwarder leads
    - or None if that is not known here (a module or name not known to be
    exported, a forwarder to a DLL not loaded, or to an ordinal)."""
    lay = layout(arch, module)
    if lay is None or depth > 4:
        return None
    index = _index(arch.name, arch.bits, module).get(name)
    if index is None:
        return None
    target = lay.forwarded.get(name)
    if target is not None:
        follow = forwarded_to(target)
        return None if follow is None else export_address(arch, *follow,
                                                           depth + 1)
    return base_of(arch, module) + lay.thunk(index)


def forwarded_to(target: str) -> tuple | None:
    """('ntdll.dll', 'RtlAllocateHeap') for 'NTDLL.RtlAllocateHeap', if the
    DLL is one the world has loaded and the function is named. An API set
    ('api-ms-win-core-synch-l1-2-0.InitOnceExecuteOnce') is the DLL the
    schema hosts it in (apiset_host)."""
    dll, _, function = target.rpartition(".")
    module = dll.lower()
    if module.startswith(("api-", "ext-")):
        module = apiset_host(module)
        if module is None:
            return None
    else:
        module += ".dll"
    if module not in MODULES or not function or function.startswith("#"):
        return None
    return module, function


# --- API sets -------------------------------------------------------------------
#
# Since Windows 7 a DLL may forward to a virtual name - api-ms-win-core-
# synch-l1-2-0 - which the loader resolves through the API set schema,
# apisetschema.dll's .apiset section, to the DLL that hosts it (mostly
# KERNELBASE.dll). experiments/export_names.py --windows reads that Windows's
# schema into exports/apisets.txt; without it, no API set resolves.

@cache
def _apisets() -> dict:
    try:
        text = (EXPORTS_DIR / "apisets.txt").read_text()
    except OSError:
        return {}
    hosts = {}
    for line in text.splitlines():
        name, _, host = line.partition("\t")
        if name and host and not name.startswith("#"):
            hosts[name.strip()] = host.strip()
    return hosts


def apiset_host(name: str) -> str | None:
    """The DLL hosting API set `name`, as the loader finds it: the name
    lowercased, without '.dll' and without its last '-N', looked up in the
    schema (ntdll's ApiSetpSearchForApiSet compares that much)."""
    name = name.lower().removesuffix(".dll")
    key = name.rpartition("-")[0]
    return _apisets().get(key)


def parse_apiset_schema(data: bytes) -> dict:
    """{hashed name: default host} from an API set schema of version 6
    (Windows 10 and later): API_SET_NAMESPACE, then its entries
    (API_SET_NAMESPACE_ENTRY: flags, name offset, name length, hashed
    length, value offset, value count), each with its values
    (API_SET_VALUE_ENTRY: flags, name offset, name length, value offset,
    value length); the default host is the value with no importing-module
    name. Offsets are from the namespace's start, names UTF-16."""
    version, _size, _flags, count, entries = struct.unpack_from("<IIIII", data)
    if version != 6:
        raise ValueError(f"API set schema version {version}, not 6")

    def text(offset, length):
        return data[offset:offset + length].decode("utf-16-le")

    hosts = {}
    for index in range(count):
        (_f, name_at, _name_length, hashed, values,
         value_count) = struct.unpack_from("<IIIIII", data, entries + 24 * index)
        name = text(name_at, hashed).lower()
        default = None
        for v in range(value_count):
            (_vf, v_name_at, v_name_length, value_at,
             value_length) = struct.unpack_from("<IIIII", data, values + 20 * v)
            if v_name_length == 0 and value_length:
                default = text(value_at, value_length).lower()
        if default:
            hosts[name] = default
    return hosts


@cache
def _served_as(bits: int) -> dict:
    """{function: name} where a forwarded export reaches `function` and a
    stub serves the export by `name`: forwarding makes them one function
    (kernel32!HeapAlloc is ntdll!RtlAllocateHeap), so the stub serves both."""
    from elenchus.emulation.stubs import STUBS
    arch = X64 if bits == 64 else X86
    served = {}
    for module in MODULES:
        for name, target in forwarders(arch, module).items():
            follow = forwarded_to(target)
            if follow and name in STUBS and follow[1] not in STUBS:
                served.setdefault(follow[1], name)
    return served


def stub_name(arch: Arch, name: str) -> str:
    """The name to find a stub by, for a function reached by `name`."""
    return _served_as(arch.bits).get(name, name)


@cache
def _index(arch_name: str, bits: int, module: str) -> dict:
    lay = _layout(arch_name, bits, module)
    return {} if lay is None else {n: i for i, n in enumerate(lay.names)}


def name_at(arch: Arch, address: int) -> tuple | None:
    """(module, name) if `address` is an export's own address."""
    module = module_at(arch, address)
    if module is None:
        return None
    lay = layout(arch, module)
    if lay is None:
        return None
    offset = address - base_of(arch, module) - lay.thunks
    if offset < 0 or offset % THUNK_SIZE or offset // THUNK_SIZE >= len(lay.names):
        return None
    return module, lay.names[offset // THUNK_SIZE]


def part_at(arch: Arch, address: int) -> tuple | None:
    """What in a DLL's image `address` is, for an observation:
    (module, what), what being 'header', 'directory', 'names', 'ordinals',
    ('function', name) or ('code', name)."""
    module = module_at(arch, address)
    if module is None:
        return None
    lay = layout(arch, module)
    if lay is None:
        return module, "unknown"
    rva = address - base_of(arch, module)
    if rva < HEADERS_SIZE:
        return module, "header"
    if rva < lay.functions:
        return module, "directory"
    if rva < lay.name_pointers:
        return module, ("function", lay.names[(rva - lay.functions) // 4])
    if rva < lay.ordinals or lay.strings <= rva < lay.thunks:
        return module, "names"
    if rva < lay.strings:
        return module, "ordinals"
    index = (rva - lay.thunks) // THUNK_SIZE
    if index < len(lay.names):
        return module, ("code", lay.names[index])
    return module, "beyond"


def observation(arch: Arch, address: int) -> tuple | None:
    """(kind, what) for a read of a DLL's image, or None to say nothing."""
    part = part_at(arch, address)
    if part is None:
        return None
    module, what = part
    shown = BASE_NAMES.get(module, module)
    if what == "header":
        return world.IMPORT, f"reads {shown}'s PE header"
    if what == "directory":
        return world.IMPORT, f"reads {shown}'s export directory"
    if what in ("names", "ordinals"):
        return world.IMPORT, f"walks {shown}'s export names"
    if isinstance(what, tuple) and what[0] == "function":
        return world.IMPORT, f"finds {shown}!{what[1]} in the export table"
    if isinstance(what, tuple) and what[0] == "code":
        return world.HOOK_CHECK, f"reads the code of {shown}!{what[1]}"
    return None


# --- the loader's module list (PEB.Ldr) -----------------------------------------

# LDR_DATA_TABLE_ENTRY and PEB_LDR_DATA, as their published layouts give
# them: (InLoadOrderLinks, InMemoryOrderLinks, InInitializationOrderLinks,
# DllBase, EntryPoint, SizeOfImage, FullDllName, BaseDllName) per entry;
# (InLoadOrderModuleList, InMemoryOrderModuleList,
# InInitializationOrderModuleList) in the list head.
ENTRY = {64: dict(load=0x00, memory=0x10, init=0x20, base=0x30, entry=0x38,
                  size=0x40, full=0x48, name=0x58, length=0x100),
         32: dict(load=0x00, memory=0x08, init=0x10, base=0x18, entry=0x1C,
                  size=0x20, full=0x24, name=0x2C, length=0x80)}
HEAD = {64: dict(length=0x58, load=0x10, memory=0x20, init=0x30),
        32: dict(length=0x30, load=0x0C, memory=0x14, init=0x1C)}
LDR_OFFSET = 0x6000          # in the world region
ENTRIES_OFFSET = 0x6100
STRINGS_OFFSET = 0xA000


@lru_cache(maxsize=64)
def ldr(arch: Arch, image_base: int, image_size: int) -> tuple:
    """The module list's bytes, to lie at world base + LDR_OFFSET, and what
    each of its bytes belongs to, for observations:
    (bytes, {address: (module, field)})."""
    bits, w = arch.bits, arch.word
    world_base = arch.world_base
    head_at = world_base + LDR_OFFSET
    e, h = ENTRY[bits], HEAD[bits]
    block = bytearray(world.WORLD_SIZE - LDR_OFFSET)
    fields: dict = {}
    widths = {"load": 2 * w, "memory": 2 * w, "init": 2 * w, "base": w,
              "entry": w, "size": 4, "full": 2 * w, "name": 2 * w}

    def put(address, value, size=None):
        size = size or w
        struct.pack_into({2: "<H", 4: "<I", 8: "<Q"}[size], block,
                         address - head_at, value)

    def owns(address, width, what):
        for a in range(address, address + width):
            fields[a] = what

    entries = ["program"] + list(LOAD_ORDER)
    entry_at = {m: world_base + ENTRIES_OFFSET + i * e["length"]
                for i, m in enumerate(entries)}
    strings = world_base + STRINGS_OFFSET

    def string(text, module):
        nonlocal strings
        data = text.encode("utf-16-le") + b"\0\0"
        offset = strings - head_at
        block[offset:offset + len(data)] = data
        owns(strings, len(data), (module, "name text"))
        at = strings
        strings += (len(data) + 7) & ~7
        return at, len(data) - 2

    for module in entries:
        at = entry_at[module]
        if module == "program":
            base, size, full, short = (image_base, image_size, PROGRAM_PATH,
                                       PROGRAM_NAME)
        else:
            lay = layout(arch, module)
            base = base_of(arch, module)
            size = lay.size if lay is not None else PAGE
            short = BASE_NAMES.get(module, module)
            full = SYSTEM32 + short
        put(at + e["base"], base)
        put(at + e["size"], size, 4)
        for field, text in (("full", full), ("name", short)):
            buffer, length = string(text, module)
            put(at + e[field], length, 2)                 # Length, in bytes
            put(at + e[field] + 2, length + 2, 2)         # MaximumLength
            put(at + e[field] + w, buffer)                # Buffer
        for field, width in widths.items():
            owns(at + e[field], width, (module, field))

    put(head_at, h["length"], 4)                          # Length
    put(head_at + 4, 1, 4)                                # Initialized
    for which, order in (("load", entries), ("memory", entries),
                         ("init", list(INIT_ORDER))):
        links = [head_at + h[which]] + [entry_at[m] + e[which] for m in order]
        for i, link in enumerate(links):
            put(link, links[(i + 1) % len(links)])         # Flink
            put(link + w, links[i - 1])                    # Blink
        owns(head_at + h[which], 2 * w, ("list", which))
    return bytes(block), fields


# Fields of the program's own entry whose value is where it was loaded:
# the same in both versions' runs when K's run is the binary's process too
# (WithCallees.program); weak when it cannot be (harness, F32).
PLACED = {"base", "entry", "size"}
