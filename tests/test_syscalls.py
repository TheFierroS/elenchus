"""Tests for system calls and KUSER_SHARED_DATA (M5.1).

A system call is the function its number names on the Windows the lists
came from: made by the program's own syscall (direct), by a jump into
ntdll's stub after reading the number from its bytes (Hell's Gate, an
indirect call), or on 32-bit through WOW64's transition. It is served by
that function's stub, or ends the run naming it. KUSER_SHARED_DATA is
there, read-only, its clock the run's one clock.
"""

import shutil

import pytest

from elenchus.emulation import modules, world
from elenchus.emulation.arch import KUSER_SHARED_DATA, X64, X86

ARCHES = [X64, X86]
TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


# ------------------------------------------------------- KUSER_SHARED_DATA


@pytest.mark.parametrize("arch", ARCHES)
def test_kuser_shared_data_is_the_worlds_machine(arch):
    page = world.kuser_image(arch)
    assert len(page) == 0x1000
    assert int.from_bytes(page[0x26C:0x270], "little") == world.OS_MAJOR
    assert int.from_bytes(page[0x260:0x264], "little") == world.OS_BUILD
    root = world.SYSTEM_ROOT.encode("utf-16-le")
    assert page[0x30:0x30 + len(root)] == root
    assert page[0x2D4] == 0                              # no kernel debugger
    assert int.from_bytes(page[0x308:0x30C], "little") == 0   # syscall
    assert int.from_bytes(page[0x3C0:0x3C4], "little") == world.PROCESSORS
    assert not arch.clashes(KUSER_SHARED_DATA, 0x1000) or \
        (KUSER_SHARED_DATA, KUSER_SHARED_DATA + 0x1000) in arch.regions()


def test_kusers_clock_is_the_runs_clock():
    clock = world.Clock(1)
    now = clock.read()
    fields = dict(world.kuser_times(now))
    low, high, high2 = (int.from_bytes(fields[8][i:i + 4], "little")
                        for i in (0, 4, 8))
    assert high == high2 and (high << 32 | low) == now
    system = fields[0x14]
    assert int.from_bytes(system[:4], "little") | \
        int.from_bytes(system[4:8], "little") << 32 == world.BOOT_FILETIME + now
    # GetTickCount's arithmetic on TickCount gives the milliseconds, to
    # the 15.625 ms tick.
    ticks = int.from_bytes(fields[0x320][:4], "little")
    ms = (ticks * world.TICK_COUNT_MULTIPLIER) >> 24
    assert 0 <= now // 10_000 - ms < 16
    assert world.kuser_field_at(KUSER_SHARED_DATA + 0x324) == "TickCount"
    assert world.kuser_kind("TickCount") == world.TIMING
    assert world.kuser_kind("KdDebuggerEnabled") == world.DEBUGGER


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
#define KUSER ((volatile unsigned char *)0x7FFE0000)

int shared(int n)
{
    if (*(volatile UCHAR *)(KUSER + 0x2D4))
        return -1;
    ULONG major = *(volatile ULONG *)(KUSER + 0x26C);
    ULONGLONG a = *(volatile ULONGLONG *)(KUSER + 0x8);
    ULONGLONG b = *(volatile ULONGLONG *)(KUSER + 0x8);
    if (b - a > 5000000)
        return -3;
    return (int)major * 100 + n;
}

#ifdef _WIN64
LONG direct_close(HANDLE h);
LONG indirect(HANDLE h, ULONG number, void *gate);
LONG unknown_call(void);
__asm__(".globl direct_close\n"
        "direct_close: mov %rcx, %r10\n mov $0xF, %eax\n syscall\n ret\n"
        ".globl indirect\n"
        "indirect: mov %rcx, %r10\n mov %edx, %eax\n jmp *%r8\n"
        ".globl unknown_call\n"
        "unknown_call: mov $0x999, %eax\n mov %rcx, %r10\n syscall\n ret\n");
#else
LONG direct_close(HANDLE h);
LONG __stdcall indirect(HANDLE h);
LONG unknown_call(void);
ULONG number;
void *gate;
__asm__(".globl _direct_close\n"
        "_direct_close: mov $0xF, %eax\n call *%fs:0xC0\n ret\n"
        ".globl _indirect@4\n"
        "_indirect@4: mov _number, %eax\n jmp *_gate\n"
        ".globl _unknown_call\n"
        "_unknown_call: mov $0x999, %eax\n call *%fs:0xC0\n ret\n");
#endif

int closing(int n)
{
    LONG status = direct_close((HANDLE)(ULONG_PTR)0x12345678);
    return status == (LONG)0xC0000008 ? n : -1;
}

int hells_gate(int n)
{
    unsigned char *f = (unsigned char *)GetProcAddress(
        GetModuleHandleA("ntdll.dll"), "NtClose");
#ifdef _WIN64
    if (f[0] != 0x4C || f[3] != 0xB8)
        return -2;
    ULONG found = *(ULONG *)(f + 4);
    LONG status = indirect((HANDLE)(ULONG_PTR)0x12345678, found, f + 0x12);
#else
    if (f[0] != 0xB8)
        return -2;
    ULONG found = number = *(ULONG *)(f + 1);
    gate = f + 5;
    LONG status = indirect((HANDLE)(ULONG_PTR)0x12345678);
#endif
    return status == (LONG)0xC0000008 ? n + (int)found : -1;
}

int unknown(int n)
{
    return (int)unknown_call() + n;
}

typedef LONG (NTAPI *SetInformation)(HANDLE, ULONG, PVOID, ULONG);

int hidden(int n)
{
    SetInformation set = (SetInformation)GetProcAddress(
        GetModuleHandleA("ntdll.dll"), "NtSetInformationThread");
    LONG wrong = set((HANDLE)(LONG_PTR)-2, 0x11, &n, 4);
    LONG hid = set((HANDLE)(LONG_PTR)-2, 0x11, 0, 0);
    if (n == 7)
        __debugbreak();
    return (hid == 0) + (wrong == (LONG)0xC0000004) * 10 + n * 100;
}
"""


@pytest.fixture
def windows_calls(tmp_path, monkeypatch):
    """Export lists and system-call numbers as export_names.py --windows
    writes them, kept to what these functions use."""
    for arch in ("x64", "x86"):
        (tmp_path / arch).mkdir()
        (tmp_path / arch / "kernel32.dll.txt").write_text(
            "# kernel32.dll's exports, from Windows 10.0.26100 (System32)\n"
            "GetModuleHandleA\t@1\nGetProcAddress\t@2\n")
        (tmp_path / arch / "ntdll.dll.txt").write_text(
            "# ntdll.dll's exports, from Windows 10.0.26100 (System32)\n"
            "NtClose\t@20\nNtSetInformationThread\t@21\n"
            "NtTerminateProcess\t@22\nZwClose\t@40\n")
        pops = ("\t4", "\t16", "\t8") if arch == "x86" else ("", "", "")
        (tmp_path / arch / "syscalls.txt").write_text(
            f"# test\nNtClose\t0xf{pops[0]}\nNtSetInformationThread\t0xd{pops[1]}\n"
            f"NtTerminateProcess\t0x2c{pops[2]}\nZwClose\t0xf{pops[0]}\n")
    monkeypatch.setattr(modules, "EXPORTS_DIR", tmp_path)
    caches = (modules._listed, modules.export_names, modules._layout,
              modules._image, modules._index, modules._served_as,
              modules._apisets, modules.syscalls, modules.syscall_names)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


def _built(tmp_path, target, compiler, function):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(SOURCE, function, tmp_path, target)["O2"]
    return path, address


def _run(tmp_path, target, compiler, function, argument="3"):
    from elenchus.explore import run_function
    path, address = _built(tmp_path, target, compiler, function)
    return run_function(path, address, [argument], target=target)


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_kuser_shared_data_is_read_as_windows_has_it(tmp_path, target,
                                                     compiler):
    from elenchus.emulation.harness import Status
    report = _run(tmp_path, target, compiler, "shared")
    outcome = report.runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == world.OS_MAJOR * 100 + 3
    said = {(o.kind, o.what) for o in outcome.observations}
    assert (world.TIMING, "reads KUSER_SHARED_DATA.InterruptTime") in said
    assert (world.DEBUGGER, "reads KUSER_SHARED_DATA.KdDebuggerEnabled") in said
    # It read the clock: on a slow one, a second between its two reads.
    got = {name: o.ret_int & 0xFFFF_FFFF for name, o, _ in report.worlds}
    assert got[world.SLOW_CLOCK] == (-3) & 0xFFFF_FFFF


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_direct_system_call_is_the_function_its_number_names(
        tmp_path, target, compiler, windows_calls):
    from elenchus.emulation.harness import Status
    report = _run(tmp_path, target, compiler, "closing")
    outcome = report.runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == 3
    assert any(o.kind == world.SYSCALL and o.what == "direct system call NtClose"
               for o in outcome.observations)
    assert "NtClose" in outcome.calls
    # Closing a handle that is none: under a debugger, an exception - and
    # nothing here handles it.
    worlds = {name: o for name, o, _ in report.worlds}
    assert worlds[world.DEBUGGED].status is Status.EXCEPTION, \
        worlds[world.DEBUGGED].detail


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_hells_gate_reads_the_number_and_calls_through_ntdll(
        tmp_path, target, compiler, windows_calls):
    from elenchus.emulation.harness import Status
    outcome = _run(tmp_path, target, compiler, "hells_gate").runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == 3 + 0xF
    said = {(o.kind, o.what) for o in outcome.observations}
    assert (world.SYSCALL, "reads the system-call number of ntdll.dll!NtClose") \
        in said
    assert (world.SYSCALL, "indirect system call NtClose") in said


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_number_no_function_has_ends_the_run_naming_it(
        tmp_path, target, compiler, windows_calls):
    from elenchus.emulation.harness import Status
    outcome = _run(tmp_path, target, compiler, "unknown").runs[0]
    assert outcome.status is Status.SYSTEM_CALL
    assert "0x999" in outcome.detail


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_hiding_from_the_debugger_hides_its_exceptions(
        tmp_path, target, compiler, windows_calls):
    from elenchus.emulation.harness import Status
    report = _run(tmp_path, target, compiler, "hidden")
    outcome = report.runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == 311
    assert any(o.kind == world.DEBUGGER and "ThreadHideFromDebugger" in o.what
               for o in outcome.observations)
    # A breakpoint after it: a debugger would have taken it and gone on;
    # hidden, it reaches the program, which has no handler.
    report = _run(tmp_path, target, compiler, "hidden", "7")
    worlds = {name: o for name, o, _ in report.worlds}
    assert worlds[world.DEBUGGED].status is Status.EXCEPTION
