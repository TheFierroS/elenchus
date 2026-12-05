"""Tests for the Windows API stubs of C9.2 (elenchus/emulation/winapi.py).

Each family against Microsoft's documented behaviour, on a machine with no
emulator; then claims calling them, compiled with <windows.h> for both
targets, which need MinGW and unicorn.
"""

import shutil

import pytest

from elenchus.emulation.arch import X64, X86
from elenchus.emulation.harness import Arena, StubDeclined
from elenchus.emulation.stubs import STUBS
from elenchus.emulation.winapi import (
    ERROR_FILE_NOT_FOUND,
    ERROR_INSUFFICIENT_BUFFER,
    ERROR_MOD_NOT_FOUND,
    module_handle,
    process_heap,
)


class Machine:
    def __init__(self, args=(), arch=X64):
        self._args = list(args)
        self.arch = arch
        self.word = arch.word
        self.arena = Arena(arch)
        self.byte = {}
        self.returned = None

    def arg(self, index):
        return self._args[index]

    def read(self, address, size):
        return bytes(self.byte.get(address + i, 0) for i in range(size))

    def write(self, address, data):
        for i, value in enumerate(data):
            self.byte[address + i] = value

    def bound(self, size):
        if size > 1 << 24:
            raise StubDeclined("past the bound")
        return size

    def set_return(self, value):
        self.returned = value & self.arch.word_mask

    def put(self, address, data):
        self.write(address, data)
        return address

    def call(self, name, *args):
        self._args = list(args)
        STUBS[name](self)
        return self.returned


def last_error(m):
    return m.call("GetLastError")


S, D = 0x20000, 0x28000      # names above 0x10000: below is an ordinal


# ------------------------------------------------------- the process


def test_last_error_starts_at_zero_and_keeps_what_is_set():
    m = Machine()
    assert last_error(m) == 0
    m.call("SetLastError", 1234)
    assert last_error(m) == 1234


@pytest.mark.parametrize("arch", [X64, X86])
def test_pseudo_handles_are_minus_one_and_minus_two(arch):
    m = Machine(arch=arch)
    assert m.call("GetCurrentProcess") == arch.word_mask
    assert m.call("GetCurrentThread") == arch.word_mask - 1
    assert m.call("CloseHandle", arch.word_mask) == 1
    assert m.call("CloseHandle", 0) == 0 and last_error(m) == 6
    with pytest.raises(StubDeclined):
        m.call("CloseHandle", 0x1234)


def test_not_being_debugged_and_ids_fixed():
    m = Machine()
    assert m.call("IsDebuggerPresent") == 0
    assert m.call("GetCurrentProcessId") == m.call("GetCurrentProcessId")


# ------------------------------------------------------- memory


def test_heap_alloc_zeroes_on_request_and_frees_and_resizes():
    m = Machine()
    heap = m.call("GetProcessHeap")
    assert heap == process_heap(X64)
    p = m.call("HeapAlloc", heap, 0x8, 12)
    assert m.read(p, 12) == bytes(12) and m.call("HeapSize", heap, 0, p) == 12
    m.write(p, b"abc")
    q = m.call("HeapReAlloc", heap, 0, p, 40)
    assert q != p and m.read(q, 3) == b"abc" and m.call("HeapSize", heap, 0, q) == 40
    assert m.call("HeapFree", heap, 0, q) == 1
    with pytest.raises(StubDeclined):
        m.call("HeapFree", heap, 0, q)               # twice
    with pytest.raises(StubDeclined):
        m.call("HeapAlloc", 0x1234, 0, 8)            # not the process heap


def test_virtual_alloc_gives_zeroed_pages_at_64_kib():
    m = Machine()
    p = m.call("VirtualAlloc", 0, 100, 0x3000, 4)
    assert p % 0x10000 == 0 and m.read(p, 4096) == bytes(4096)
    assert m.call("VirtualProtect", p, 100, 0x40, D) == 1
    assert int.from_bytes(m.read(D, 4), "little") == 4
    assert m.call("VirtualFree", p, 0, 0x8000) == 1
    with pytest.raises(StubDeclined):
        m.call("VirtualAlloc", 0x10000, 100, 0x3000, 4)   # a chosen address


def test_local_alloc_fixed_only():
    m = Machine()
    p = m.call("LocalAlloc", 0x40, 8)
    assert m.read(p, 8) == bytes(8) and m.call("LocalFree", p) == 0
    with pytest.raises(StubDeclined):
        m.call("LocalAlloc", 0x2, 8)


# ------------------------------------------------------- strings


def test_lstrlen_and_null():
    m = Machine()
    m.put(S, b"abc\0")
    m.put(D, "héllo".encode("utf-16-le") + b"\0\0")
    assert m.call("lstrlenA", S) == 3 and m.call("lstrlenW", D) == 5
    assert m.call("lstrlenA", 0) == 0


def test_utf8_to_wide_with_size_query_and_a_short_buffer():
    m = Machine()
    m.put(S, "aé€\0".encode())
    assert m.call("MultiByteToWideChar", 65001, 0, S, -1, 0, 0) == 4
    assert m.call("MultiByteToWideChar", 65001, 0, S, -1, D, 4) == 4
    assert m.read(D, 8) == "aé€\0".encode("utf-16-le")
    assert m.call("MultiByteToWideChar", 65001, 0, S, -1, D, 2) == 0
    assert last_error(m) == ERROR_INSUFFICIENT_BUFFER
    assert m.call("MultiByteToWideChar", 65001, 0, S, 1, D, 8) == 1   # no NUL


def test_wide_to_utf8_and_the_ansi_code_page_only_for_ascii():
    m = Machine()
    m.put(S, "x€\0".encode("utf-16-le"))
    assert m.call("WideCharToMultiByte", 65001, 0, S, -1, D, 16, 0, 0) == 5
    assert m.read(D, 5) == "x€\0".encode()
    with pytest.raises(StubDeclined, match="ASCII"):
        m.call("WideCharToMultiByte", 0, 0, S, -1, D, 16, 0, 0)
    assert m.call("WideCharToMultiByte", 65001, 0, S, -1, D, 16, D, 0) == 0
    m.put(S, b"\xff\xfe\0")                          # not UTF-8
    with pytest.raises(StubDeclined):
        m.call("MultiByteToWideChar", 65001, 0, S, -1, D, 16)


# ------------------------------------------------------- modules


def test_a_system_dll_has_a_handle_and_any_other_is_not_found():
    m = Machine()
    m.put(S, b"KERNEL32\0")
    k = m.call("GetModuleHandleA", S)
    assert k == module_handle(m, "kernel32.dll") and k >= X64.module_base
    m.put(S, "C:\\Windows\\System32\\Kernel32.DLL\0".encode("utf-16-le"))
    assert m.call("LoadLibraryW", S) == k
    m.put(S, b"evil.dll\0")
    assert m.call("GetModuleHandleA", S) == 0
    assert last_error(m) == ERROR_MOD_NOT_FOUND
    with pytest.raises(StubDeclined):
        m.call("GetModuleHandleA", 0)               # the program's own


@pytest.mark.parametrize("arch", [X64, X86])
def test_get_proc_address_hands_out_the_export_tables_address(arch):
    from elenchus.emulation import modules
    from elenchus.emulation.modules import export_address, name_at
    m = Machine(arch=arch)
    kernel32 = module_handle(m, "kernel32.dll")
    m.put(S, b"HeapAlloc\0")
    trap = m.call("GetProcAddress", kernel32, S)
    assert trap == export_address(arch, "kernel32.dll", "HeapAlloc")
    # Its own trap, or - where the lists come from a Windows that forwards
    # it - ntdll's RtlAllocateHeap, which HeapAlloc's stub serves.
    _module, name = name_at(arch, trap)
    assert modules.stub_name(arch, name) == "HeapAlloc"
    again = Machine(arch=arch)
    again.put(S, b"HeapAlloc\0")
    assert again.call("GetProcAddress", kernel32, S) == trap    # every run


def test_get_proc_address_answers_only_when_certain():
    from elenchus.emulation import modules
    m = Machine()
    for module, name in (("user32.dll", b"HeapAlloc"),
                         ("kernel32.dll", b"NoSuchFunction")):
        m.put(S, name + b"\0")
        if modules.complete(X64, module):
            # The list is that Windows's own: the DLL does not export it.
            assert m.call("GetProcAddress", module_handle(m, module), S) == 0
            assert last_error(m) == 127
        else:
            with pytest.raises(StubDeclined, match="not known"):
                m.call("GetProcAddress", module_handle(m, module), S)
    if not modules.layout(X64, "kernel32.dll").numbered:
        with pytest.raises(StubDeclined, match="ordinal"):
            m.call("GetProcAddress", module_handle(m, "kernel32.dll"), 42)


# ------------------------------------------------------- registry, BSTR


def test_no_registry_key_exists():
    m = Machine()
    hkcu = 0xFFFFFFFF80000001
    assert m.call("RegOpenKeyExW", hkcu, S, 0, 0x20019, D) == ERROR_FILE_NOT_FOUND
    assert m.call("RegQueryValueExA", hkcu, S, 0, 0, 0, 0) == ERROR_FILE_NOT_FOUND
    assert m.call("RegCloseKey", hkcu) == 0
    with pytest.raises(StubDeclined):
        m.call("RegOpenKeyExW", 0x1234, S, 0, 0x20019, D)


def test_a_bstr_is_counted_text_after_its_length():
    m = Machine()
    m.put(S, "hey\0".encode("utf-16-le"))
    b = m.call("SysAllocString", S)
    assert m.read(b - 4, 4) == (6).to_bytes(4, "little")
    assert m.read(b, 8) == "hey\0".encode("utf-16-le")
    assert m.call("SysStringLen", b) == 3 and m.call("SysStringByteLen", b) == 6
    m.call("SysFreeString", b)
    assert m.call("SysAllocString", 0) == 0 and m.call("SysStringLen", 0) == 0


def test_every_windows_stub_pops_its_arguments_on_32_bit():
    from elenchus.emulation.winapi import WINDOWS
    assert all(hasattr(stub, "stdcall_slots") for stub in WINDOWS.values())
    assert STUBS["WideCharToMultiByte"].stdcall_slots == 8
    assert STUBS["GetLastError"].stdcall_slots == 0


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
int heapsum(int n)
{
    HANDLE h = GetProcessHeap();
    int *p = HeapAlloc(h, HEAP_ZERO_MEMORY, 16 * sizeof(int)), s = 0, i;
    if (!p) return -1;
    for (i = 0; i < 16; i++) p[i] = i * n;
    for (i = 0; i < 16; i++) s += p[i];
    HeapFree(h, 0, p);
    return s;
}
DWORD error_of(DWORD x) { SetLastError(x * 2); return GetLastError() + 1; }
int widen(int n)
{
    char s[8] = "abcdefg"; WCHAR w[16];
    s[n & 7] = 0;
    int r = MultiByteToWideChar(CP_UTF8, 0, s, -1, w, 16);
    return r * 100 + w[0];
}
int dynamic(int n)
{
    typedef DWORD (WINAPI *F)(void);
    HMODULE k = GetModuleHandleA("kernel32.dll");
    F f = (F)GetProcAddress(k, "GetCurrentProcessId");
    return f ? (int)f() + n : -1;
}
int registry(int n)
{
    HKEY key;
    LONG r = RegOpenKeyExA(HKEY_CURRENT_USER, "Software\\Nothing", 0, KEY_READ, &key);
    return r == ERROR_SUCCESS ? 1000 : r + n;
}
"""

WRONG = {
    "heapsum": ("s += p[i]", "s += p[i] + 1"),
    "error_of": ("GetLastError() + 1", "GetLastError() + 2"),
    "widen": ("r * 100 + w[0]", "r * 100 + w[1]"),
    "dynamic": ("(int)f() + n", "(int)f() - n"),
    "registry": ("r + n", "r - n"),
}


@pytest.mark.parametrize("target, compiler", [
    ("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
    ("pe-x86-win32", "i686-w64-mingw32-gcc"),
])
@pytest.mark.parametrize("function", sorted(WRONG))
def test_a_claim_on_the_windows_api_is_judged(tmp_path, target, compiler, function):
    """On 32-bit every one of these is stdcall: a stub that did not pop its
    arguments would leave the caller's stack out, and nothing would agree."""
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address, _, _ = build_q(SOURCE, function, tmp_path, target)["O2"]

    def verify(source):
        return verify_equivalence(path, address, source, function, cache=tmp_path,
                                  target=target,
                                  variables=variables_by_name(path, target))
    true = verify(SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    old, new = WRONG[function]
    assert verify(SOURCE.replace(old, new))["verdict"] == "refuted"
