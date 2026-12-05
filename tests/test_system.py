"""Tests for the machine's other traces, per world (M3.1,
elenchus/emulation/system.py): processes, windows, a VM's key and files,
the network card.
"""

import shutil

import pytest
from test_winapi import Machine, last_error

from elenchus.emulation import system, world
from elenchus.emulation.arch import X64, X86
from elenchus.emulation.harness import StubDeclined

ARCHES = [X64, X86]
E, S = 0x30000, 0x20000


def _in(variant, arch=X64):
    m = Machine(arch=arch)
    m.arena.state["world"] = variant
    return m


def _listed(m, wide=False):
    size_a, size_w, pid, parent, _, exe = system.ENTRY_LAYOUT[m.arch.bits]
    size = size_w if wide else size_a
    snapshot = m.call("CreateToolhelp32Snapshot", system.TH32CS_SNAPPROCESS, 0)
    found = []
    m.put(E, size.to_bytes(4, "little"))
    step = "Process32FirstW" if wide else "Process32First"
    while m.call(step, snapshot, E):
        raw = m.read(E + exe, 520 if wide else 260)
        name = (raw.decode("utf-16-le") if wide else raw.decode()).split("\0")[0]
        found.append((int.from_bytes(m.read(E + pid, 4), "little"),
                      int.from_bytes(m.read(E + parent, 4), "little"), name))
        step = "Process32NextW" if wide else "Process32Next"
    assert last_error(m) == system.ERROR_NO_MORE_FILES
    assert m.call("CloseHandle", snapshot) == 1
    return found


# ------------------------------------------------------- processes


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("wide", [False, True])
def test_the_process_list_is_the_worlds(arch, wide):
    clean = _listed(_in(world.CLEAN, arch), wide)
    names = [n for _, _, n in clean]
    assert names[:2] == ["[System Process]", "System"]
    assert "explorer.exe" in names and names[-1] == "program.exe"
    assert not {"vmtoolsd.exe", "x64dbg.exe", "x32dbg.exe"} & set(names)
    by_name = {n: (pid, parent) for pid, parent, n in clean}
    assert by_name["program.exe"] == (world.PROCESS_ID, system.EXPLORER_ID)

    debugged = {n: (pid, parent)
                for pid, parent, n in _listed(_in(world.DEBUGGED, arch), wide)}
    debugger = "x64dbg.exe" if arch.bits == 64 else "x32dbg.exe"
    assert debugged[debugger][0] == debugged["program.exe"][1]

    virtual = [n for _, _, n in _listed(_in(world.VIRTUAL, arch), wide)]
    assert {"vmtoolsd.exe", "VGAuthService.exe"} <= set(virtual)


def test_a_wrong_dwsize_and_other_snapshots_are_declined():
    m = _in(world.CLEAN)
    snapshot = m.call("CreateToolhelp32Snapshot", system.TH32CS_SNAPPROCESS, 0)
    m.put(E, (100).to_bytes(4, "little"))
    with pytest.raises(StubDeclined):
        m.call("Process32First", snapshot, E)
    with pytest.raises(StubDeclined):
        m.call("CreateToolhelp32Snapshot", 0x8, 0)       # modules


@pytest.mark.parametrize("variant, parent", [
    (world.CLEAN, system.EXPLORER_ID), (world.DEBUGGED, system.DEBUGGER_ID)])
def test_the_parent_ntquery_gives_is_the_worlds(variant, parent):
    m = _in(variant)
    size = 6 * 8
    assert m.call("NtQueryInformationProcess", X64.word_mask, 0, E, size, 0) == 0
    assert int.from_bytes(m.read(E + 40, 8), "little") == parent


# ------------------------------------------------------- windows


def test_a_window_is_looked_for_as_the_world_allows():
    for variant in (world.CLEAN, world.SLOW_CLOCK):
        m = _in(variant)
        m.put(S, b"x64dbg\0")
        assert m.call("FindWindowA", S, 0) == 0
    m = _in(world.DEBUGGED)
    m.put(S, b"OLLYDBG\0")
    assert m.call("FindWindowA", S, 0) == 0         # not the debugger open
    m.put(S, b"Qt5QWindowIcon\0")
    with pytest.raises(StubDeclined):
        m.call("FindWindowA", S, 0)                  # not known: declined


# ------------------------------------------------------- the registry and files

KEY = "SOFTWARE\\VMware, Inc.\\VMware Tools"


def test_the_vms_key_exists_only_on_a_virtual_machine():
    out = 0x40000
    for variant, expected in ((world.CLEAN, 2), (world.DEBUGGED, 2),
                              (world.VIRTUAL, 0)):
        m = _in(variant)
        m.put(S, KEY.encode() + b"\0")
        assert m.call("RegOpenKeyExA", system.HKEY_LOCAL_MACHINE, S, 0,
                      0x20019, out) == expected
    handle = int.from_bytes(m.read(out, 8), "little")
    assert handle == system.VM_KEY_HANDLE
    assert m.call("RegCloseKey", handle) == 0
    with pytest.raises(StubDeclined):
        m.call("RegQueryValueExA", handle, S, 0, 0, 0, 0)
    m = _in(world.VIRTUAL, X86)
    m.put(S, KEY.encode() + b"\0")
    with pytest.raises(StubDeclined):                # WOW64 redirects it
        m.call("RegOpenKeyExA", system.HKEY_LOCAL_MACHINE, S, 0, 0x20019, out)
    assert m.call("RegOpenKeyExA", system.HKEY_LOCAL_MACHINE, S, 0,
                  0x20019 | system.KEY_WOW64_64KEY, out) == 0


# A stock Windows's C:\\Windows, as export_names.py --windows lists it.
LISTING = {
    64: frozenset({"explorer.exe", "fonts\\", "system\\","system32\\", "syswow64\\",
                   "system32\\kernel32.dll", "system32\\dbghelp.dll",
                   "system32\\drivers\\", "system32\\drivers\\ntfs.sys",
                   "system32\\drivers\\etc\\", "system32\\wbem\\",
                   "system32\\wbem\\wbemprox.dll", "system32\\openssh\\"}),
    32: frozenset({"explorer.exe", "fonts\\", "system\\","system32\\", "syswow64\\",
                   "system32\\kernel32.dll", "system32\\dbghelp.dll",
                   "system32\\drivers\\", "system32\\wbem\\",
                   "system32\\wbem\\wbemprox.dll"}),
}


@pytest.fixture
def stock_windows(monkeypatch):
    monkeypatch.setattr(system, "_listing", LISTING.get)


def test_the_vms_driver_files_exist_only_on_a_virtual_machine(stock_windows):
    path = "C:\\Windows\\System32\\drivers\\vmmouse.sys\0".encode("utf-16-le")
    m = _in(world.VIRTUAL)
    m.put(S, path)
    assert m.call("GetFileAttributesW", S) == system.FILE_ATTRIBUTE_ARCHIVE
    m = _in(world.CLEAN)
    m.put(S, path)
    assert m.call("GetFileAttributesW", S) == system.INVALID_FILE_ATTRIBUTES
    assert last_error(m) == 2
    # A 32-bit program's System32 is SysWOW64, where they are not, on a
    # virtual machine too; through Sysnative it reaches the real one.
    m = _in(world.VIRTUAL, X86)
    m.put(S, path)
    assert m.call("GetFileAttributesW", S) == system.INVALID_FILE_ATTRIBUTES
    m.put(S, "C:\\Windows\\Sysnative\\drivers\\vmmouse.sys\0".encode("utf-16-le"))
    assert m.call("GetFileAttributesW", S) == system.FILE_ATTRIBUTE_ARCHIVE
    # Outside C:\\Windows: not known.
    m.put(S, "C:\\Program Files\\VMware\\x.dll\0".encode("utf-16-le"))
    with pytest.raises(StubDeclined):
        m.call("GetFileAttributesW", S)


@pytest.mark.parametrize("arch", ARCHES)
def test_what_is_on_disk_is_a_stock_windowss(arch, stock_windows):
    bits = arch.bits
    on = system.on_disk
    assert on(bits, "C:\\Windows\\System32\\kernel32.dll") == system.FILE
    assert on(bits, "c:/windows/system32/KERNEL32.DLL") == system.FILE
    assert on(bits, "\\\\?\\C:\\Windows\\explorer.exe") == system.FILE
    assert on(bits, "C:\\Windows\\System32\\drivers") == system.DIRECTORY
    assert on(bits, "C:\\Windows\\System32\\sbiedll.dll") == system.ABSENT
    assert on(bits, "C:\\Windows\\nothere\\x.dll") == system.NO_PATH
    assert on(bits, "C:\\Windows\\System32\\wbem\\none.dll") == system.ABSENT
    assert on(bits, "C:\\Windows\\System32\\wbem\\x\\y.dll") == system.NO_PATH
    # A folder the listing names but does not open: not known.
    assert on(bits, "C:\\Windows\\System32\\drivers\\etc\\hosts") is None
    assert on(bits, "C:\\Windows\\Fonts\\arial.ttf") is None
    assert on(bits, "D:\\x.dll") is None
    # Drivers: x64 sees System32's, a 32-bit program SysWOW64's - except
    # drivers\\etc, which WOW64 leaves alone.
    assert on(bits, "C:\\Windows\\System32\\drivers\\ntfs.sys") == (
        system.FILE if bits == 64 else system.ABSENT)
    assert on(bits, "C:\\Windows\\System32\\drivers\\etc") == system.DIRECTORY
    assert on(bits, "C:\\Windows\\SysWOW64\\drivers\\ntfs.sys") == system.ABSENT
    assert on(bits, "C:\\Windows\\System32\\OpenSSH") == (
        system.DIRECTORY if bits == 64 else system.ABSENT)
    m = Machine(arch=arch)
    m.put(S, b"C:\\Windows\\System32\\drivers\0")
    assert m.call("GetFileAttributesA", S) == system.FILE_ATTRIBUTE_DIRECTORY
    m.put(S, b"C:\\Windows\\nothere\\x.dll\0")
    assert m.call("GetFileAttributesA", S) == system.INVALID_FILE_ATTRIBUTES
    assert last_error(m) == system.ERROR_PATH_NOT_FOUND


@pytest.mark.parametrize("arch", ARCHES)
def test_load_library_finds_what_is_on_disk(arch, stock_windows):
    m = Machine(arch=arch)
    # Not there: NULL, as for a sandbox's DLL a program looks for.
    for name in (b"SbieDll.dll", b"C:\\Windows\\System32\\vmGuestLib.dll"):
        m.put(S, name + b"\0")
        assert m.call("LoadLibraryA", S) == 0
        assert last_error(m) == 126
    # There but not modelled - by name, on PATH, or by path: declined.
    for name in (b"dbghelp.dll", b"wbemprox.dll",
                 b"C:\\Windows\\System32\\dbghelp.dll"):
        m.put(S, name + b"\0")
        with pytest.raises(StubDeclined):
            m.call("LoadLibraryA", S)
    # Elsewhere than C:\\Windows: not known.
    m.put(S, b"C:\\Users\\x\\a.dll\0")
    with pytest.raises(StubDeclined):
        m.call("LoadLibraryA", S)
    # GetModuleHandle asks what is loaded, not what is on disk.
    m.put(S, b"dbghelp.dll\0")
    assert m.call("GetModuleHandleA", S) == 0


def test_load_library_of_an_api_set_is_its_host():
    from elenchus.emulation import modules
    from elenchus.emulation.winapi import module_handle
    m = Machine()
    host = modules.apiset_host("api-ms-win-core-synch-l1-2-0")
    if host is None:
        pytest.skip("no API set schema here")
    m.put(S, b"api-ms-win-core-synch-l1-2-0.dll\0")
    assert m.call("LoadLibraryA", S) == module_handle(m, host)


# ------------------------------------------------------- the network card


@pytest.mark.parametrize("arch", ARCHES)
def test_the_network_card_is_the_worlds(arch):
    size, _, description, length, address, *_ = system.ADAPTER_LAYOUT[arch.bits]
    m = _in(world.CLEAN, arch)
    m.put(S, (10).to_bytes(4, "little"))
    assert m.call("GetAdaptersInfo", E, S) == system.ERROR_BUFFER_OVERFLOW
    assert int.from_bytes(m.read(S, 4), "little") == size
    for variant, prefix in ((world.CLEAN, b"\x00\x1b\x21"),
                            (world.VIRTUAL, b"\x00\x0c\x29")):
        m = _in(variant, arch)
        m.put(S, size.to_bytes(4, "little"))
        assert m.call("GetAdaptersInfo", E, S) == 0
        assert int.from_bytes(m.read(E + length, 4), "little") == 6
        assert m.read(E + address, 3) == prefix
        assert m.read(E + description, 5) == b"Intel"


def test_the_traces_make_their_worlds_worth_running():
    def seen(kind):
        return [world.Observation(0x10, kind, "x")]
    assert world.worth(seen(world.PROCESS_CHECK)) == (world.DEBUGGED,
                                                      world.VIRTUAL)
    assert world.worth(seen(world.ADAPTER_CHECK)) == (world.VIRTUAL,)
    assert world.worth(seen(world.REGISTRY_CHECK)) == (world.VIRTUAL,)


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
#include <tlhelp32.h>
#include <iphlpapi.h>
#ifdef _WIN64
#define DEBUGGER "x64dbg.exe"
#else
#define DEBUGGER "x32dbg.exe"
#endif

static int same(const char *a, const char *b)
{
    while (*a && *b && (*a | 0x20) == (*b | 0x20)) a++, b++;
    return *a == *b;
}
typedef DWORD (WINAPI *Adapters)(PIP_ADAPTER_INFO, PULONG);

int traces(int n)
{
    int r = 0;
    DWORD parent = 0;
    HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    PROCESSENTRY32 e;
    e.dwSize = sizeof e;
    if (Process32First(s, &e)) do {
        if (same(e.szExeFile, "vmtoolsd.exe")) r |= 1;
        if (same(e.szExeFile, DEBUGGER)) r |= 2;
        if (e.th32ProcessID == GetCurrentProcessId())
            parent = e.th32ParentProcessID;
    } while (Process32Next(s, &e));
    CloseHandle(s);
    s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    e.dwSize = sizeof e;
    if (Process32First(s, &e)) do {
        if (e.th32ProcessID == parent && !same(e.szExeFile, "explorer.exe"))
            r |= 4;
    } while (Process32Next(s, &e));
    CloseHandle(s);
    Adapters adapters = (Adapters)GetProcAddress(LoadLibraryA("iphlpapi.dll"),
                                                 "GetAdaptersInfo");
    IP_ADAPTER_INFO info[2];
    ULONG length = sizeof info;
    if (adapters && adapters(info, &length) == 0 && info[0].Address[0] == 0
        && info[0].Address[1] == 0x0C && info[0].Address[2] == 0x29)
        r |= 8;
    if (FindWindowA("OLLYDBG", 0)) r |= 16;
    HKEY key;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\VMware, Inc.\\VMware Tools",
                      0, KEY_READ | KEY_WOW64_64KEY, &key) == 0) {
        r |= 32;
        RegCloseKey(key);
    }
    return r * 100 + n;
}
"""

ANSWER = {world.CLEAN: 3, world.DEBUGGED: 603, world.VIRTUAL: 4103}
DROPPED = {
    world.DEBUGGED: ('if (same(e.szExeFile, DEBUGGER)) r |= 2;', ""),
    world.VIRTUAL: ('if (same(e.szExeFile, "vmtoolsd.exe")) r |= 1;', ""),
}
TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _built(tmp_path, target, compiler):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(SOURCE, "traces", tmp_path, target)["O2"]
    return path, address


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_each_world_shows_its_traces(tmp_path, target, compiler):
    from elenchus.explore import run_function
    path, address = _built(tmp_path, target, compiler)
    report = run_function(path, address, ["3"], target=target)
    first = report.runs[0]
    assert first.ret_int & 0xFFFF_FFFF == ANSWER[world.CLEAN], first.detail
    kinds = {o.kind for o in first.observations}
    assert {world.PROCESS_CHECK, world.ADAPTER_CHECK, world.WINDOW_CHECK,
            world.REGISTRY_CHECK} <= kinds
    got = {name: outcome.ret_int & 0xFFFF_FFFF
           for name, outcome, _ in report.worlds}
    assert got == {name: value for name, value in ANSWER.items()
                   if name != world.CLEAN}


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("dropped", sorted(DROPPED))
def test_a_claim_that_drops_a_trace_check_falls_on_that_machine(
        tmp_path, target, compiler, dropped):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address = _built(tmp_path, target, compiler)

    def verify(source):
        return verify_equivalence(path, address, source, "traces",
                                  cache=tmp_path, target=target,
                                  variables=variables_by_name(path, target))
    true = verify(SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    old, new = DROPPED[dropped]
    wrong = verify(SOURCE.replace(old, new))
    assert wrong["verdict"] == "refuted", wrong["reason"]
    assert wrong["world"] == dropped
