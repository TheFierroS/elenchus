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
    for symbol in exports.symbols[:50]:
        address = base + symbol.address
        assert modules.name_at(arch, address) == ("kernel32.dll",
                                                  symbol.name.decode())
        assert modules.export_address(arch, "kernel32.dll",
                                      symbol.name.decode()) == address
        assert image[symbol.address:symbol.address + 16] == modules.THUNK_BYTES


@pytest.mark.parametrize("arch", ARCHES)
def test_every_dll_fits_its_place_and_the_stubs_exports_are_in_it(arch):
    from elenchus.emulation.winapi import EXPORTS, MODULE_STRIDE, MODULES
    for module in MODULES:
        image = modules.image(arch, module)
        if module == "kernelbase.dll":
            assert image is None          # its names are not known here
            continue
        assert image is not None and len(image) <= MODULE_STRIDE[arch.bits]
    for name, dlls in EXPORTS.items():
        for dll in dlls:
            assert modules.export_address(arch, dll, name) is not None


def test_unknown_names_and_places_are_not_exports():
    assert modules.export_address(X64, "kernel32.dll", "NoSuchFunction") is None
    assert modules.export_address(X64, "kernelbase.dll", "VirtualAlloc") is None
    base = modules.base_of(X64, "kernel32.dll")
    assert modules.name_at(X64, base) is None
    assert modules.name_at(X64, 0x1000) is None


@pytest.mark.parametrize("arch", ARCHES)
def test_reads_of_an_image_are_named(arch):
    base = modules.base_of(arch, "ntdll.dll")
    lay = modules.layout(arch, "ntdll.dll")
    index = lay.names.index("NtClose")
    assert modules.observation(arch, base + 0x3C)[1] == "reads ntdll.dll's PE header"
    assert "export names" in modules.observation(arch, base + lay.name_rva[5])[1]
    assert modules.observation(arch, base + lay.functions + 4 * index)[1] == \
        "finds ntdll.dll!NtClose in the export table"
    kind, what = modules.observation(arch, base + lay.thunk(index) + 3)
    assert kind == world.HOOK_CHECK and what == "reads the code of ntdll.dll!NtClose"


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
    IMAGE_NT_HEADERS *nt = (IMAGE_NT_HEADERS *)(base + ((IMAGE_DOS_HEADER *)base)->e_lfanew);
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
         "hooked": ("(f == g) * 100", "(f != g) * 100")}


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
    assert "observations" in true
    old, new = WRONG[function]
    assert verify(source().replace(old, new))["verdict"] == "refuted"
