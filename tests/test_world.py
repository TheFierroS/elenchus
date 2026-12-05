"""Tests for the world a run's process lives in, and what M1 observes
(elenchus/emulation/world.py, docs/roadmap.md, M1).

The structures first, on no emulator; then functions doing what protected
code and anti-analysis checks do - read the PEB, time themselves, ask cpuid,
raise exceptions, find imports by name, rewrite their own code - compiled
for both targets, which needs MinGW and unicorn: each must run to the answer
an undebugged bare-metal machine gives, or stop naming why, and say where
it looked.
"""

import shutil

import pytest

from elenchus.emulation import world
from elenchus.emulation.arch import X64, X86
from elenchus.emulation.harness import Arena

ARCHES = [X64, X86]


# ------------------------------------------------------- the structures


@pytest.mark.parametrize("arch", ARCHES)
def test_the_world_sits_apart_from_everything_a_run_maps(arch):
    from elenchus.emulation.winapi import MODULE_STRIDE, MODULES
    lay = world.layout(arch)
    assert lay.end <= arch.user_space_end
    others = [r for r in arch.regions() if r != (lay.base, lay.end)]
    others.append((arch.module_base,
                   arch.module_base + len(MODULES) * MODULE_STRIDE[arch.bits]))
    for start, end in others:
        assert not (start < lay.end and lay.base < end), (hex(start), hex(end))
    assert arch.clashes(lay.base, 0x1000)


def _field(arch, block, base_offset, fields, name):
    offset, (_, size) = next((o, f) for o, f in fields[arch.bits].items()
                             if f[0] == name)
    start = base_offset + offset
    return int.from_bytes(block[start:start + size], "little")


@pytest.mark.parametrize("arch", ARCHES)
def test_the_process_block_reads_as_an_undebugged_process(arch):
    block = world.image(arch, 0x40_0000)
    lay = world.layout(arch)

    def teb(name):
        return _field(arch, block, world.TEB_OFFSET, world.TEB_FIELDS, name)

    def peb(name):
        return _field(arch, block, world.PEB_OFFSET, world.PEB_FIELDS, name)

    def heap(name):
        return _field(arch, block, world.HEAP_OFFSET, world.HEAP_FIELDS, name)

    assert teb("Self") == lay.teb
    assert teb("ProcessEnvironmentBlock") == lay.peb
    assert teb("ClientId.UniqueProcess") == world.PROCESS_ID
    assert teb("StackBase") == arch.stack_top
    assert peb("BeingDebugged") == 0
    assert peb("NtGlobalFlag") == 0
    assert peb("ProcessHeap") == lay.heap
    assert peb("ImageBaseAddress") == 0x40_0000
    assert peb("OSBuildNumber") == world.OS_BUILD
    assert heap("Flags") == world.HEAP_GROWABLE
    assert heap("ForceFlags") == 0


@pytest.mark.parametrize("arch", ARCHES)
def test_a_field_is_named_by_any_byte_of_it(arch):
    lay = world.layout(arch)
    flag = 0xBC if arch.bits == 64 else 0x68
    assert world.field_at(arch, lay.peb + 2) == "PEB.BeingDebugged"
    assert world.field_at(arch, lay.peb + flag + 3) == "PEB.NtGlobalFlag"
    assert world.field_at(arch, lay.peb + 0x300) == "PEB+0x300"
    assert world.field_at(arch, lay.base) is None          # the GDT
    assert world.field_kind("PEB.BeingDebugged") == world.DEBUGGER
    assert world.field_kind("TEB.Self") == world.PROCESS_BLOCK


def test_cpuid_is_bare_metal():
    defaults = (0x306C4, 0x800, 0xCED8_2203, 0x78B_FBFD)
    eax, ebx, ecx, edx = world.cpuid_override(1, defaults)
    assert not ecx & world.HYPERVISOR_BIT and not ecx & world.RDRAND_BIT
    assert (eax, ebx, edx) == defaults[:2] + defaults[3:]
    assert world.cpuid_override(0x4000_0000, defaults) == (0, 0, 0, 0)
    assert world.cpuid_override(0, defaults) is None        # Unicorn's own


def test_the_clock_moves_when_read_and_when_slept_through():
    clock = world.Clock(seed=1)
    a, b = clock.read(), clock.read()
    assert b - a == world.TICK
    before = clock.milliseconds()
    clock.sleep(1500)
    assert clock.milliseconds() - before == 1500
    # The same input reads the same times; another input, another start.
    assert world.Clock(1).read() == world.Clock(1).read()
    assert world.Clock(1).read() != world.Clock(2).read()
    assert world.Clock(1, 0).read() != world.Clock(1, 1).read()


def test_one_clock_serves_every_view():
    clock = world.Clock(seed=3)
    t = clock.now
    assert clock.tsc() == (t + world.TICK) * world.TSC_PER_100NS
    assert clock.filetime() == world.BOOT_FILETIME + t + 2 * world.TICK


def test_observations_are_counted_once_per_place():
    seen = world.Observations()
    for _ in range(3):
        seen.add(0x401000, world.TIMING, "rdtsc")
    seen.add(0x401010, world.TIMING, "rdtsc")
    result = seen.result()
    assert [(o.address, o.count) for o in result] == [(0x401000, 3),
                                                     (0x401010, 1)]
    assert result[0].line() == "0x401000  timing: rdtsc (x3)"
    for i in range(world.OBSERVATION_LIMIT + 5):
        seen.add(i, world.CPU, f"x{i}")
    assert seen.overflow and len(seen.result()) == world.OBSERVATION_LIMIT


@pytest.mark.parametrize("code, back", [
    (b"\xE8\0\0\0\0", 5),                 # call rel32
    (b"\xFF\x15\0\0\0\0", 6),             # call [rip+disp32]
    (b"\xFF\xD0", 2),                     # call rax
    (b"\x41\xFF\xD3", 3),                 # call r11
    (b"\xFF\x53\x08", 3),                 # call [rbx+8]
])
def test_the_call_site_is_found_before_the_return_address(code, back):
    memory = {0x1000 + i: byte for i, byte in enumerate(b"\x90" * 8 + code)}
    ret = 0x1000 + 8 + len(code)

    def read(address, size):
        return bytes(memory.get(address + i, 0x90) for i in range(size))
    assert world.call_site(read, ret) == ret - back


def test_a_world_clock_lives_in_the_arena():
    arena = Arena(X64)
    assert world.clock(arena, 1) is world.clock(arena, 99)


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
#include <intrin.h>

static unsigned char *peb(void)
{
#ifdef _WIN64
    return (unsigned char *)__readgsqword(0x60);
#else
    return (unsigned char *)__readfsdword(0x30);
#endif
}
#ifdef _WIN64
#define GLOBAL_FLAG 0xBC
#define HEAP_AT 0x30
#define FLAGS_AT 0x70
#define LAST_ERROR (__readgsdword(0x68))
#else
#define GLOBAL_FLAG 0x68
#define HEAP_AT 0x18
#define FLAGS_AT 0x40
#define LAST_ERROR (__readfsdword(0x34))
#endif

int being_debugged(int n) { return peb()[2] * 100 + n; }
int global_flag(int n) { return (*(volatile DWORD *)(peb() + GLOBAL_FLAG) & 0x70) + n; }
int heap_flags(int n)
{
    unsigned char *heap = *(unsigned char **)(peb() + HEAP_AT);
    DWORD flags = *(volatile DWORD *)(heap + FLAGS_AT);
    DWORD force = *(volatile DWORD *)(heap + FLAGS_AT + 4);
    return (int)((flags & ~HEAP_GROWABLE) | force) + n
        + (heap == (unsigned char *)GetProcessHeap()) * 1000;
}
int api_checks(int n)
{
    BOOL remote = 7;
    CheckRemoteDebuggerPresent(GetCurrentProcess(), &remote);
    return IsDebuggerPresent() * 10 + remote + n;
}
int timed(int n)
{
    unsigned long long a = __rdtsc();
    volatile int x = 0;
    for (int i = 0; i < 100; i++) x += i;
    unsigned long long b = __rdtsc();
    return (b - a > 1000000 ? 1 : b > a ? 2 : 3) + n;
}
int slept(int n)
{
    DWORD a = GetTickCount();
    Sleep(1500);
    return (GetTickCount() - a >= 1500) + n;
}
int frequency(int n)
{
    LARGE_INTEGER f, c1, c2;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c1);
    QueryPerformanceCounter(&c2);
    return (int)(f.QuadPart / 1000) + (c2.QuadPart > c1.QuadPart) + n;
}
int hypervisor(int n)
{
    int r[4];
    __cpuid(r, 1);
    int bit = (r[2] >> 31) & 1;
    __cpuid(r, 0);
    return bit * 10 + (r[1] == 0x756e6547) + n;
}
int teb_error(int n) { SetLastError(1234); return (int)LAST_ERROR + n; }
int debug_port(int n)
{
    typedef LONG (WINAPI *Q)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    Q q = (Q)GetProcAddress(GetModuleHandleA("ntdll.dll"),
                            "NtQueryInformationProcess");
    ULONG_PTR port = 5;
    ULONG len = 0;
    if (!q) return -1;
    LONG status = q(GetCurrentProcess(), 7, &port, sizeof port, &len);
    return (int)port * 100 + (status == 0) * 10 + (len == sizeof port) + n;
}
int breakpoint(int n) { __debugbreak(); return n; }
unsigned char patch_me[4] = {0x90, 0x90, 0x90, 0xC3};
int rewrite(int n)
{
    unsigned char *code = (unsigned char *)rewrite;
    volatile unsigned char keep = code[0];
    code[0] = keep;
    return n;
}
"""

# What each function returns on an undebugged bare-metal machine, given 3.
EXPECTED = {
    "being_debugged": 3,
    "global_flag": 3,
    "heap_flags": 1003,
    "api_checks": 3,
    "timed": 5,
    "slept": 4,
    "frequency": 10_000 + 1 + 3,
    "hypervisor": 4,
    "teb_error": 1237,
    "debug_port": 14,
    "rewrite": 3,
}

# What each must have been seen doing, as (kind, a word of what).
SEEN = {
    "being_debugged": (world.DEBUGGER, "PEB.BeingDebugged"),
    "global_flag": (world.DEBUGGER, "PEB.NtGlobalFlag"),
    "heap_flags": (world.DEBUGGER, "heap.Flags"),
    "api_checks": (world.DEBUGGER, "IsDebuggerPresent"),
    "timed": (world.TIMING, "rdtsc"),
    "slept": (world.TIMING, "Sleep"),
    "frequency": (world.TIMING, "QueryPerformanceCounter"),
    "hypervisor": (world.CPU, "cpuid leaf 0x1"),
    "teb_error": (world.PROCESS_BLOCK, "TEB.LastErrorValue"),
    "debug_port": (world.DEBUGGER, "ProcessDebugPort"),
    "rewrite": (world.SELF_MODIFYING, "own code"),
    "breakpoint": (world.EXCEPTION, "int3"),
}

TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _built(tmp_path, target, compiler, function):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(SOURCE, function, tmp_path, target)["O2"]
    return path, address


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("function", sorted(SEEN))
def test_a_protected_function_runs_and_says_where_it_looked(
        tmp_path, target, compiler, function):
    from elenchus.emulation.harness import Status
    from elenchus.explore import run_function
    path, address = _built(tmp_path, target, compiler, function)
    report = run_function(path, address, ["3"], target=target)
    for outcome in report.runs:
        if function == "breakpoint":
            assert outcome.status is Status.EXCEPTION, outcome.detail
            assert "int3" in outcome.detail
        else:
            assert outcome.status is Status.COMPLETED, outcome.detail
            value = outcome.ret_int & 0xFFFF_FFFF
            assert value == EXPECTED[function] & 0xFFFF_FFFF, (function, value)
        kind, word = SEEN[function]
        lines = [o.line() for o in outcome.observations]
        assert any(o.kind == kind and word in o.what
                   for o in outcome.observations), lines
        # Every observation is placed inside the binary (or at a call).
        for o in outcome.observations:
            assert o.address, lines


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_direct_system_call_is_named(tmp_path, target, compiler):
    from elenchus.emulation.harness import Status
    from elenchus.explore import run_function
    # A number no function has on any Windows (M5.1 serves the ones that
    # do, by the name the export lists' Windows gives them).
    source = (r"int direct(int n) { int r; __asm__ volatile "
              r'("mov $0x7ff, %%eax; syscall" : "=a"(r) :: "rcx", "r11", "memory");'
              r" return r + n; }"
              if "64" in target else
              r"int direct(int n) { int r; __asm__ volatile "
              r'("mov $0x7ff, %%eax; int $0x2e" : "=a"(r) :: "memory");'
              r" return r + n; }")
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(source, "direct", tmp_path, target)["O2"]
    outcome = run_function(path, address, ["3"], target=target).runs[0]
    assert outcome.status is Status.SYSTEM_CALL, outcome.detail
    assert "0x7ff" in outcome.detail
    assert any(o.kind == world.SYSCALL for o in outcome.observations)


# Claims on them: right ones survive, wrong ones fall.
WRONG = {
    "being_debugged": ("peb()[2] * 100 + n", "peb()[2] * 100 + n + 1"),
    "heap_flags": ("force) + n", "force) + n + 1"),
    "slept": ("Sleep(1500);", "Sleep(1000);"),
    "timed": ("b > a ? 2 : 3", "b > a ? 3 : 2"),
    "hypervisor": ("bit * 10", "(bit ^ 1) * 10"),
    "debug_port": ("(status == 0) * 10", "(status == 0) * 20"),
}


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("function", sorted(WRONG))
def test_a_claim_on_a_protected_function_is_judged(tmp_path, target, compiler,
                                                   function):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address = _built(tmp_path, target, compiler, function)

    def verify(source):
        return verify_equivalence(path, address, source, function, cache=tmp_path,
                                  target=target,
                                  variables=variables_by_name(path, target))
    true = verify(SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    old, new = WRONG[function]
    assert old in SOURCE
    assert verify(SOURCE.replace(old, new))["verdict"] == "refuted"


def test_the_summary_says_each_thing_once_with_its_places():
    from elenchus.explore import _seen
    observations = [
        {"address": "0x10", "kind": world.MODULE_LIST, "what": "walks", "count": 3},
        {"address": "0x20", "kind": world.MODULE_LIST, "what": "walks", "count": 2},
        {"address": "0x30", "kind": world.IMPORT, "what": "finds X", "count": 1},
    ]
    lines = _seen(observations)
    assert "    0x10  walks (x5, at 2 places)" in lines
    assert "    0x30  finds X" in lines
    assert _seen(()) == []
