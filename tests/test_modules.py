"""Tests for the system DLLs and the loader's module list (M2,
elenchus/emulation/modules.py).

The images first, read back by pefile as any PE parser would; the module
list, walked in Python through its three orders; then code doing what API
hashing does - the PEB to the module list to KERNEL32.DLL, its export
table to a name whose hash matches - compiled for both targets: it must
find the function, call it, and say which one it found.
"""

import shutil
import struct

import pefile
import pytest

from elenchus.emulation import modules, world
from elenchus.emulation.arch import X64, X86

ARCHES = [X64, X86]


# ------------------------------------------------------- the images


@pytest.mark.parametrize("arch", ARCHES)
def test_a_dlls_image_reads_as_a_pe_with_its_exports(arch):
    image = modules.image(arch, "kernel32.dll")
    pe = pefile.PE(data=image)
    assert pe.FILE_HEADER.Machine == (0x8664 if arch.bits == 64 else 0x14C)
    assert pe.OPTIONAL_HEADER.ImageBase == modules.base_of(arch, "kernel32.dll")
    assert pe.OPTIONAL_HEADER.SizeOfImage == len(image)
    exports = pe.DIRECTORY_ENTRY_EXPORT
    assert pe.get_string_at_rva(exports.struct.Name) == b"KERNEL32.DLL"
    names = [s.name.decode() for s in exports.symbols]
    assert names == sorted(names, key=str.encode)      # binary-searchable
    assert {"GetProcAddress", "LoadLibraryA", "CreateRemoteThread",
            "VirtualAlloc"} <= set(names)
    base = modules.base_of(arch, "kernel32.dll")
    plain = [s for s in exports.symbols if s.forwarder is None]
    for symbol in plain[:50]:
        address = base + symbol.address
        assert modules.name_at(arch, address) == ("kernel32.dll",
                                                  symbol.name.decode())
        assert modules.export_address(arch, "kernel32.dll",
                                      symbol.name.decode()) == address
        assert image[symbol.address:symbol.address + modules.THUNK_SIZE] == \
            modules.THUNK_BYTES


@pytest.mark.parametrize("arch", ARCHES)
def test_every_dll_fits_its_place_and_the_stubs_exports_are_in_it(arch):
    from elenchus.emulation.winapi import EXPORTS, MODULE_STRIDE, MODULES
    for module in MODULES:
        image = modules.image(arch, module)
        listed = (modules.EXPORTS_DIR / ("x64" if arch.bits == 64 else "x86")
                  / f"{module}.txt").is_file()
        if not listed:                    # kernelbase.dll from MinGW-w64
            assert image is None
            continue
        assert image is not None and len(image) <= MODULE_STRIDE[arch.bits]
    through_apisets = any(target.lower().startswith(("api-", "ext-"))
                          for module in MODULES
                          for target in modules.forwarders(arch, module).values())
    if through_apisets and not (modules.EXPORTS_DIR / "apisets.txt").is_file():
        pytest.skip("the export lists forward through API sets, but the "
                    "schema is missing: run experiments/export_names.py "
                    "--windows again")
    for name, dlls in EXPORTS.items():
        for dll in dlls:
            if modules.complete(arch, dll) and \
                    name not in modules.names_of(arch, dll):
                continue          # a Windows's own list: not on this width
            assert modules.export_address(arch, dll, name) is not None, name
    # A stub's name a Windows's own list lacks is not made an export.
    if modules.complete(X86, "ntdll.dll"):
        assert modules.export_address(X86, "ntdll.dll",
                                      "RtlLookupFunctionEntry") is None


def test_unknown_names_and_places_are_not_exports():
    assert modules.export_address(X64, "kernel32.dll", "NoSuchFunction") is None
    if modules.names_of(X64, "kernelbase.dll") is None:    # from MinGW-w64
        assert modules.export_address(X64, "kernelbase.dll",
                                      "VirtualAlloc") is None
    base = modules.base_of(X64, "kernel32.dll")
    assert modules.name_at(X64, base) is None
    assert modules.name_at(X64, 0x1000) is None


@pytest.mark.parametrize("arch", ARCHES)
def test_reads_of_an_image_are_named(arch):
    base = modules.base_of(arch, "ntdll.dll")
    lay = modules.layout(arch, "ntdll.dll")
    entry = lay.functions + 4 * (lay.ordinals["RtlAllocateHeap"] - lay.base)
    assert modules.observation(arch, base + 0x3C)[1] == "reads ntdll.dll's PE header"
    assert "export names" in modules.observation(arch, base + lay.name_rva[5])[1]
    assert modules.observation(arch, base + entry)[1] == \
        "finds ntdll.dll!RtlAllocateHeap in the export table"
    kind, what = modules.observation(arch, base + lay.rva_of("RtlAllocateHeap") + 3)
    assert kind == world.HOOK_CHECK and \
        what == "reads the code of ntdll.dll!RtlAllocateHeap"


# ------------------------------------------------------- forwarders


@pytest.fixture
def windows_lists(tmp_path, monkeypatch):
    """Export lists as experiments/export_names.py --windows writes them."""
    for arch in ("x64", "x86"):
        (tmp_path / arch).mkdir()
        (tmp_path / arch / "kernel32.dll.txt").write_text(
            "# test\nGetCurrentProcessId\nHeapAlloc\tNTDLL.RtlAllocateHeap\n"
            "Odd\tapi-ms-win-core-odd-l1-1-0.Odd\nByNumber\tNTDLL.#12\n"
            "InitOnceExecuteOnce\t"
            "api-ms-win-core-synch-l1-2-0.InitOnceExecuteOnce\n")
        (tmp_path / arch / "ntdll.dll.txt").write_text(
            "# test\nRtlAllocateHeap\nmemcpy\n")
        (tmp_path / arch / "kernelbase.dll.txt").write_text(
            "# test\nInitOnceExecuteOnce\n")
    (tmp_path / "apisets.txt").write_text(
        "# test\napi-ms-win-core-synch-l1-2\tkernelbase.dll\n")
    monkeypatch.setattr(modules, "EXPORTS_DIR", tmp_path)
    caches = (modules._listed, modules.export_names, modules._layout,
              modules._image, modules._index, modules._served_as,
              modules._apisets, modules.syscalls, modules.syscall_names)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize("arch", ARCHES)
def test_a_forwarded_export_leads_where_windows_says(arch, windows_lists):
    target = modules.export_address(arch, "ntdll.dll", "RtlAllocateHeap")
    assert target is not None
    assert modules.export_address(arch, "kernel32.dll", "HeapAlloc") == target
    # Through an API set, to the DLL the schema hosts it in.
    assert modules.export_address(arch, "kernel32.dll", "InitOnceExecuteOnce") \
        == modules.export_address(arch, "kernelbase.dll", "InitOnceExecuteOnce")
    assert modules.export_address(arch, "kernel32.dll",
                                  "InitOnceExecuteOnce") is not None
    # A forwarder to an API set the schema lacks, or to an ordinal: not known.
    assert modules.export_address(arch, "kernel32.dll", "Odd") is None
    assert modules.export_address(arch, "kernel32.dll", "ByNumber") is None
    # In the image, the entry is the forwarder's text, inside the export
    # directory, as a loader tells a forwarder by.
    pe = pefile.PE(data=modules.image(arch, "kernel32.dll"))
    by_name = {s.name: s for s in pe.DIRECTORY_ENTRY_EXPORT.symbols}
    assert by_name[b"HeapAlloc"].forwarder == b"NTDLL.RtlAllocateHeap"
    assert by_name[b"GetCurrentProcessId"].forwarder is None


@pytest.mark.parametrize("arch", ARCHES)
def test_the_stub_of_a_forwarded_export_serves_its_target(arch, windows_lists):
    assert modules.stub_name(arch, "RtlAllocateHeap") == "HeapAlloc"
    assert modules.stub_name(arch, "GetCurrentProcessId") == "GetCurrentProcessId"


def _schema(entries):
    """An API set schema, version 6, as apisetschema.dll's .apiset holds."""
    head, entry_size, value_size = 28, 24, 20
    blob = bytearray(head + entry_size * len(entries)
                     + value_size * sum(len(v) for _, v in entries))
    strings = bytearray()

    def put(text):
        at = len(blob) + len(strings)
        strings.extend(text.encode("utf-16-le"))
        return at, len(text) * 2

    values_at = head + entry_size * len(entries)
    struct.pack_into("<IIIIIII", blob, 0, 6, 0, 0, len(entries), head, 0, 0)
    for i, (name, values) in enumerate(entries):
        name_at, name_length = put(name)
        hashed = len(name.rpartition("-")[0]) * 2
        struct.pack_into("<IIIIII", blob, head + entry_size * i, 0, name_at,
                         name_length, hashed, values_at, len(values))
        for importer, host in values:
            i_at, i_length = put(importer) if importer else (0, 0)
            h_at, h_length = put(host)
            struct.pack_into("<IIIII", blob, values_at, 0, i_at, i_length,
                             h_at, h_length)
            values_at += value_size
    return bytes(blob + strings)


def test_an_api_set_schema_is_read_as_the_loader_reads_it():
    data = _schema([
        ("api-ms-win-core-synch-l1-2-0", [("", "kernelbase.dll")]),
        ("api-ms-win-core-com-l1-1-1",
         [("", "combase.dll"), ("ole32.dll", "other.dll")]),
    ])
    assert modules.parse_apiset_schema(data) == {
        "api-ms-win-core-synch-l1-2": "kernelbase.dll",
        "api-ms-win-core-com-l1-1": "combase.dll"}
    with pytest.raises(ValueError):
        modules.parse_apiset_schema(struct.pack("<IIIII", 4, 0, 0, 0, 0))


def test_the_worlds_version_is_the_export_lists_windows(tmp_path, monkeypatch):
    from elenchus.emulation import world as w
    # _os_version reads exports/version.txt beside world.py.
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports" / "version.txt").write_text("10 0 26100\n")
    monkeypatch.setattr(w, "__file__", str(tmp_path / "world.py"))
    assert w._os_version() == (10, 0, 26100)
    (tmp_path / "exports" / "version.txt").unlink()
    assert w._os_version() == (10, 0, 19045)


# ------------------------------------------------------- the module list


def _walk(arch, which):
    """The base names along one of the three lists, as code walks them."""
    block, _ = modules.ldr(arch, 0x40_0000, 0x5000)
    head = arch.world_base + modules.LDR_OFFSET
    e, h, w = modules.ENTRY[arch.bits], modules.HEAD[arch.bits], arch.word
    fmt = "<Q" if w == 8 else "<I"

    def word(address):
        return struct.unpack_from(fmt, block, address - head)[0]

    names, link = [], word(head + h[which])
    while link != head + h[which]:
        entry = link - e[which]
        length = struct.unpack_from("<H", block, entry + e["name"] - head)[0]
        buffer = word(entry + e["name"] + w)
        names.append(block[buffer - head:buffer - head + length]
                     .decode("utf-16-le"))
        assert word(word(link) + w) == link                 # Blink agrees
        link = word(link)
    return names


@pytest.mark.parametrize("arch", ARCHES)
def test_the_module_list_is_in_windows_orders(arch):
    load = _walk(arch, "load")
    assert load[:4] == ["program.exe", "ntdll.dll", "KERNEL32.DLL",
                        "KERNELBASE.dll"]
    assert _walk(arch, "memory") == load
    assert _walk(arch, "init")[:3] == ["ntdll.dll", "KERNELBASE.dll",
                                       "KERNEL32.DLL"]


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
#include <intrin.h>
#define W sizeof(void *)

static unsigned djb2(const char *s)
{
    unsigned h = 5381;
    while (*s) h = h * 33 + (unsigned char)*s++;
    return h;
}
static unsigned char *module(const WCHAR *want)
{
#ifdef _WIN64
    unsigned char *peb = (unsigned char *)__readgsqword(0x60);
#else
    unsigned char *peb = (unsigned char *)__readfsdword(0x30);
#endif
    unsigned char *ldr = *(unsigned char **)(peb + (W == 8 ? 0x18 : 0x0C));
    unsigned char *head = ldr + (W == 8 ? 0x20 : 0x14);
    for (unsigned char *link = *(unsigned char **)head; link != head;
         link = *(unsigned char **)link) {
        unsigned char *entry = link - (W == 8 ? 0x10 : 0x08);
        unsigned char *name = entry + (W == 8 ? 0x58 : 0x2C);
        USHORT length = *(USHORT *)name / 2;
        WCHAR *text = *(WCHAR **)(name + W);
        USHORT i = 0;
        while (want[i] && i < length
               && (text[i] | 0x20) == (want[i] | 0x20)) i++;
        if (i == length && !want[i])
            return *(unsigned char **)(entry + (W == 8 ? 0x30 : 0x18));
    }
    return 0;
}
static void *by_hash(unsigned char *base, unsigned hash)
{
    IMAGE_NT_HEADERS *nt = (IMAGE_NT_HEADERS *)
        (base + ((IMAGE_DOS_HEADER *)base)->e_lfanew);
    IMAGE_EXPORT_DIRECTORY *ex = (IMAGE_EXPORT_DIRECTORY *)(base +
        nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT].VirtualAddress);
    DWORD *names = (DWORD *)(base + ex->AddressOfNames);
    WORD *ordinals = (WORD *)(base + ex->AddressOfNameOrdinals);
    DWORD *functions = (DWORD *)(base + ex->AddressOfFunctions);
    for (DWORD i = 0; i < ex->NumberOfNames; i++)
        if (djb2((char *)(base + names[i])) == hash)
            return base + functions[ordinals[i]];
    return 0;
}
int own_header(int n)
{
    unsigned char *base = (unsigned char *)GetModuleHandleA(0);
    IMAGE_NT_HEADERS *nt = (IMAGE_NT_HEADERS *)
        (base + ((IMAGE_DOS_HEADER *)base)->e_lfanew);
    return nt->FileHeader.NumberOfSections * 10 + n;
}
int own_base(int n)
{
#ifdef _WIN64
    unsigned char *peb = (unsigned char *)__readgsqword(0x60);
    ULONG_PTR base = *(ULONG_PTR *)(peb + 0x10);
#else
    unsigned char *peb = (unsigned char *)__readfsdword(0x30);
    ULONG_PTR base = *(ULONG_PTR *)(peb + 0x08);
#endif
    return (int)((base >> 16) & 0xFFFF) + (base == (ULONG_PTR)GetModuleHandleA(0)) + n;
}
typedef DWORD (WINAPI *Get)(void);
int resolved(int n)
{
    unsigned char *k = module(L"kernel32.dll");
    if (!k) return -1;
    Get f = (Get)by_hash(k, HASH_PID);
    return f ? (int)f() + n : -2;
}
int unserved(int n)
{
    unsigned char *k = module(L"kernel32.dll");
    Get f = k ? (Get)by_hash(k, HASH_REMOTE) : 0;
    return f ? (int)f() + n : -3;
}
/* One piece at every level: -O3 on x86 splits it hot and cold otherwise,
   and the debug information then gives it no single address. */
__attribute__((optimize("no-reorder-blocks-and-partition")))
int hooked(int n)
{
    unsigned char *f = (unsigned char *)GetProcAddress(
        GetModuleHandleA("kernel32.dll"), "GetCurrentProcessId");
    unsigned char *g = (unsigned char *)by_hash(module(L"kernel32.dll"), HASH_PID);
    return (f == g) * 100 + (*f == 0xE9 || *f == 0xCC) * 10 + n;
}
"""


def djb2(name):
    h = 5381
    for c in name.encode():
        h = (h * 33 + c) & 0xFFFF_FFFF
    return h


def source():
    return (f"#define HASH_PID {djb2('GetCurrentProcessId'):#x}u\n"
            f"#define HASH_REMOTE {djb2('CreateRemoteThread'):#x}u\n" + SOURCE)


TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _built(tmp_path, target, compiler, function):
    pytest.importorskip("unicorn")
    from elenchus.targets import get
    arch = get(target).arch
    for name in ("GetCurrentProcessId", "CreateRemoteThread"):
        if name in modules.forwarders(arch, "kernel32.dll"):
            # Export lists from a Windows that forwards it: the walk here
            # does not follow forwarders, as on that Windows it would not.
            pytest.skip(f"kernel32.dll forwards {name} in these lists")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(source(), function, tmp_path, target)["O2"]
    return path, address


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_api_hashing_finds_the_function_and_says_which(tmp_path, target,
                                                       compiler):
    from elenchus.emulation.harness import Status
    from elenchus.explore import run_function
    path, address = _built(tmp_path, target, compiler, "resolved")
    for outcome in run_function(path, address, ["3"], target=target).runs:
        assert outcome.status is Status.COMPLETED, outcome.detail
        assert outcome.ret_int & 0xFFFF_FFFF == world.PROCESS_ID + 3
        said = {o.what for o in outcome.observations}
        assert "takes KERNEL32.DLL's base from the module list" in said
        assert "walks KERNEL32.DLL's export names" in said
        assert "finds KERNEL32.DLL!GetCurrentProcessId in the export table" \
            in said
        # Found through the module list: nothing it read was invented.
        assert not outcome.read_invented


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_function_found_but_not_served_is_named(tmp_path, target, compiler):
    from elenchus.emulation.harness import Status
    from elenchus.explore import run_function
    path, address = _built(tmp_path, target, compiler, "unserved")
    outcome = run_function(path, address, ["3"], target=target).runs[0]
    assert outcome.status is Status.IMPORT_WITHOUT_STUB
    assert outcome.detail == "CreateRemoteThread"
    assert any(o.what == "finds KERNEL32.DLL!CreateRemoteThread in the "
               "export table" for o in outcome.observations)


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_get_proc_address_and_the_walk_agree_and_a_hook_check_is_seen(
        tmp_path, target, compiler):
    from elenchus.explore import run_function
    path, address = _built(tmp_path, target, compiler, "hooked")
    outcome = run_function(path, address, ["3"], target=target).runs[0]
    assert outcome.ret_int & 0xFFFF_FFFF == 103, outcome.detail
    assert any(o.kind == world.HOOK_CHECK
               and "GetCurrentProcessId" in o.what
               for o in outcome.observations)


WRONG = {"resolved": ("(int)f() + n", "(int)f() - n"),
         "hooked": ("(f == g) * 100", "(f != g) * 100"),
         # M2.1: K's run is the binary's process, so what a function reads
         # of where it was loaded, and of its own headers, is compared: a
         # wrong claim on it falls instead of surviving as invented.
         "own_header": ("NumberOfSections * 10", "NumberOfSections * 11"),
         # Not a mask of the base: whether two masks differ depends on
         # where the image was based, which the build's path decides.
         "own_base": ("(base == (ULONG_PTR)", "(base != (ULONG_PTR)")}


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("function", sorted(WRONG))
def test_a_claim_on_a_hash_resolver_is_judged(tmp_path, target, compiler,
                                              function):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address = _built(tmp_path, target, compiler, function)

    def verify(text):
        return verify_equivalence(path, address, text, function, cache=tmp_path,
                                  target=target,
                                  variables=variables_by_name(path, target))
    true = verify(source())
    assert true["verdict"] == "survived", true["reason"]
    assert true["survival"].get("inputs"), true["survival"]   # not excused
    if function in ("resolved", "hooked"):
        assert "observations" in true
    old, new = WRONG[function]
    assert verify(source().replace(old, new))["verdict"] == "refuted"


# ------------------------------------------------------- ordinals, system calls


@pytest.fixture
def numbered_lists(tmp_path, monkeypatch):
    """Lists with ordinals and system calls, as export_names.py --windows
    writes them now."""
    for arch in ("x64", "x86"):
        (tmp_path / arch).mkdir()
        (tmp_path / arch / "kernel32.dll.txt").write_text(
            "# kernel32.dll's exports, from Windows 10.0.26100 (System32)\n"
            "GetCurrentProcessId\t@5\nHeapAlloc\t@7\tNTDLL.RtlAllocateHeap\n"
            "\t@9\n\t@11\tNTDLL.NtClose\n")
        (tmp_path / arch / "ntdll.dll.txt").write_text(
            "# ntdll.dll's exports, from Windows 10.0.26100 (System32)\n"
            "NtClose\t@20\nNtDelayExecution\t@21\nRtlAllocateHeap\t@30\n"
            "ZwClose\t@40\nZwDelayExecution\t@41\n")
        pops = "\t4" if arch == "x86" else ""
        (tmp_path / arch / "syscalls.txt").write_text(
            "# test\n"
            f"NtClose\t0xf{pops}\nNtDelayExecution\t0x34{pops.replace('4', '8')}\n"
            f"ZwClose\t0xf{pops}\nZwDelayExecution\t0x34{pops.replace('4', '8')}\n")
    monkeypatch.setattr(modules, "EXPORTS_DIR", tmp_path)
    caches = (modules._listed, modules.export_names, modules._layout,
              modules._image, modules._index, modules._served_as,
              modules._apisets, modules.syscalls, modules.syscall_names)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize("arch", ARCHES)
def test_the_export_table_numbers_functions_as_windows_does(arch, numbered_lists):
    pe = pefile.PE(data=modules.image(arch, "kernel32.dll"))
    exports = pe.DIRECTORY_ENTRY_EXPORT
    # A Windows's own list: the stubs' names it lacks are not added.
    assert exports.struct.Base == 5 and exports.struct.NumberOfFunctions == 7
    by_ordinal = {s.ordinal: s for s in exports.symbols}
    assert by_ordinal[5].name == b"GetCurrentProcessId"
    assert by_ordinal[7].forwarder == b"NTDLL.RtlAllocateHeap"
    assert by_ordinal[9].name is None and by_ordinal[9].address
    assert 6 not in by_ordinal or not by_ordinal[6].address     # a hole
    base = modules.base_of(arch, "kernel32.dll")
    assert modules.export_address(arch, "kernel32.dll", "#5") == \
        modules.export_address(arch, "kernel32.dll", "GetCurrentProcessId") == \
        base + by_ordinal[5].address
    assert modules.name_at(arch, base + by_ordinal[9].address) == (
        "kernel32.dll", "#9")
    # Forwarded by ordinal alone, and by name to ntdll.
    assert modules.export_address(arch, "kernel32.dll", "#11") == \
        modules.export_address(arch, "ntdll.dll", "NtClose")
    assert modules.exports_ordinal(arch, "kernel32.dll", 9) is True
    assert modules.exports_ordinal(arch, "kernel32.dll", 6) is False
    assert modules.complete(arch, "kernel32.dll")


@pytest.mark.parametrize("arch", ARCHES)
def test_a_system_calls_stub_is_ntdlls_own(arch, numbered_lists):
    lay = modules.layout(arch, "ntdll.dll")
    image = modules.image(arch, "ntdll.dll")
    close = lay.rva_of("NtClose")
    # Nt and Zw are one function, as on Windows; system calls first, in
    # number order, where code sorting the Zw functions expects them.
    assert lay.rva_of("ZwClose") == close
    assert close < lay.rva_of("NtDelayExecution") < lay.rva_of("RtlAllocateHeap")
    code = image[close:close + modules.THUNK_SIZE]
    if arch.bits == 64:
        assert code[:8] == b"\x4c\x8b\xd1\xb8\x0f\x00\x00\x00"
        assert code[modules.X64_SYSCALL_OFFSET:][:2] == b"\x0f\x05"
    else:
        assert code[:5] == b"\xb8\x0f\x00\x00\x00"
        assert code[5] == 0xBA and int.from_bytes(code[6:10], "little") == \
            world.wow64_transition(arch)
        assert code[10:15] == b"\xff\xd2\xc2\x04\x00"
    base = modules.base_of(arch, "ntdll.dll")
    assert modules.name_at(arch, base + close) == ("ntdll.dll", "NtClose")
    kind, what = modules.observation(arch, base + close + 4)
    assert kind == world.SYSCALL and "NtClose" in what
    assert modules.syscall_name(arch.bits, 0xF) == "NtClose"
    assert modules.syscall_name(arch.bits, 0x99) is None


def test_export_lists_are_read_in_every_shape():
    old = modules.parse_list("# from mingw-w64\nB\nA\tNTDLL.X\n")
    assert old.names == ("A", "B") and old.ordinals == {"A": 1, "B": 2}
    assert not old.complete and not old.numbered and old.forwarders == {"A": "NTDLL.X"}
    new = modules.parse_list("# x, from Windows 10.0.1 (System32)\n"
                             "B\t@3\nA\t@8\tNTDLL.X\n\t@4\n", {"C"})
    assert new.complete and new.numbered
    assert new.ordinals == {"A": 8, "B": 3} and new.unnamed == {4: ""}
    # Not a Windows's own: a stub's name it lacks is added, numbered after.
    other = modules.parse_list("# x\nB\t@3\nA\t@8\n", {"C"})
    assert other.ordinals == {"A": 8, "B": 3, "C": 9}
