"""Tests for the other worlds (M3, elenchus/emulation/world.py).

A function that looked for a debugger, at the clock or at the CPU is run
again on a machine where the answer differs: elenchus run says what it
did there and where its path left the clean one; verify judges the claim
there too, so a decompilation that dropped a check is refuted, naming
the machine.
"""

import shutil

import pytest

from elenchus.emulation import world
from elenchus.emulation.arch import X64, X86

ARCHES = [X64, X86]


# ------------------------------------------------------- the worlds


def _peb_heap(arch, variant):
    block = world.image(arch, 0x40_0000, variant=variant)
    flag = 0xBC if arch.bits == 64 else 0x68
    heap = 0x70 if arch.bits == 64 else 0x40
    return (block[world.PEB_OFFSET + 2],
            int.from_bytes(block[world.PEB_OFFSET + flag:][:4], "little"),
            int.from_bytes(block[world.HEAP_OFFSET + heap:][:4], "little"),
            int.from_bytes(block[world.HEAP_OFFSET + heap + 4:][:4], "little"))


@pytest.mark.parametrize("arch", ARCHES)
def test_a_debugged_process_block_reads_as_under_a_debugger(arch):
    assert _peb_heap(arch, world.CLEAN) == (0, 0, world.HEAP_GROWABLE, 0)
    assert _peb_heap(arch, world.DEBUGGED) == (
        1, 0x70, 0x4000_0062, 0x4000_0060)
    # The other worlds change nothing of it.
    for variant in (world.SLOW_CLOCK, world.VIRTUAL):
        assert _peb_heap(arch, variant) == _peb_heap(arch, world.CLEAN)


def test_a_virtual_machines_cpu_says_so():
    defaults = (0x306C4, 0x800, 0xCED8_2203, 0x78B_FBFD)
    ecx = world.cpuid_override(1, defaults, world.VIRTUAL)[2]
    assert ecx & world.HYPERVISOR_BIT and not ecx & world.RDRAND_BIT
    eax, ebx, ecx, edx = world.cpuid_override(0x4000_0000, defaults,
                                              world.VIRTUAL)
    assert eax == world.HYPERVISOR_MAX_LEAF
    vendor = b"".join(v.to_bytes(4, "little") for v in (ebx, ecx, edx))
    assert vendor == b"VMwareVMware"
    assert not world.cpuid_override(1, defaults, world.CLEAN)[2] \
        & world.HYPERVISOR_BIT


def test_a_slow_clock_takes_a_second_between_reads():
    clock = world.Clock(1, tick=world.SLOW_TICK)
    first = clock.milliseconds()
    assert clock.milliseconds() - first == 1000


def test_only_the_worlds_a_function_looked_for_are_worth_running():
    def seen(*items):
        return [world.Observation(0x10, kind, what) for kind, what in items]
    assert world.worth(()) == ()
    assert world.worth(seen((world.PROCESS_BLOCK, "reads TEB.Self"))) == ()
    assert world.worth(seen((world.DEBUGGER, "calls IsDebuggerPresent"),
                            (world.TIMING, "rdtsc"))) == (world.DEBUGGED,
                                                          world.SLOW_CLOCK)
    assert world.worth(seen((world.CPU, "cpuid leaf 0x1 (features, and the "
                                        "hypervisor bit)"))) == (world.VIRTUAL,)
    assert world.worth(seen((world.CPU, "cpuid leaf 0x0 (the vendor)"))) == ()


@pytest.mark.parametrize("clean, other, expected", [
    ((1, 2, 3), (1, 2, 3), None),
    ((1, 2, 3), (1, 5, 6), (1, 2, 5)),
    ((1, 2, 3), (9,), (None, 1, 9)),
    ((1, 2, 3), (1, 2), (2, 3, None)),
])
def test_where_two_paths_part(clean, other, expected):
    assert world.parting(clean, other) == expected


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
#include <intrin.h>

int guarded(int key)
{
    if (IsDebuggerPresent())
        return -1;
    unsigned long long t = __rdtsc();
    int r[4];
    __cpuid(r, 1);
    if ((r[2] >> 31) & 1)
        return -2;
    if (__rdtsc() - t > 1000000)
        return -3;
    return key ^ 0x5A5A;
}
"""

# Each world's answer, and the check a decompilation could drop for it.
WORLD_ANSWER = {world.DEBUGGED: -1, world.VIRTUAL: -2, world.SLOW_CLOCK: -3}
DROPPED = {
    world.DEBUGGED: ("if (IsDebuggerPresent())\n        return -1;", ""),
    world.VIRTUAL: ("if ((r[2] >> 31) & 1)\n        return -2;", ""),
    world.SLOW_CLOCK: ("if (__rdtsc() - t > 1000000)\n        return -3;", ""),
}

TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _built(tmp_path, target, compiler):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(SOURCE, "guarded", tmp_path, target)["O2"]
    return path, address


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_run_says_what_each_world_gets_and_where_it_parts(tmp_path, target,
                                                          compiler):
    from elenchus.emulation.harness import WORLD
    from elenchus.explore import as_json, run_function, summary
    path, address = _built(tmp_path, target, compiler)
    report = run_function(path, address, ["3"], target=target)
    assert report.runs[0].ret_int & 0xFFFF_FFFF == 3 ^ 0x5A5A
    got = {name: outcome.ret_int & 0xFFFF_FFFF
           for name, outcome, _ in report.worlds}
    assert got == {name: value & 0xFFFF_FFFF
                   for name, value in WORLD_ANSWER.items()}
    # The debugger check is a branch: its world's path parts from the clean
    # one, and the summary says where.
    parts = {name: part for name, _, part in report.worlds}
    assert parts[world.DEBUGGED] is not None
    text = summary(as_json(report))
    assert "worlds" in text and "debugged" in text and "parts after" in text
    assert WORLD.get() == world.CLEAN             # nothing leaks


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("dropped", sorted(DROPPED))
def test_a_claim_that_drops_a_check_falls_on_that_machine(tmp_path, target,
                                                          compiler, dropped):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address = _built(tmp_path, target, compiler)

    def verify(source):
        return verify_equivalence(path, address, source, "guarded",
                                  cache=tmp_path, target=target,
                                  variables=variables_by_name(path, target))
    true = verify(SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    assert set(true["experiment"]["worlds"]) == set(DROPPED)
    old, new = DROPPED[dropped]
    assert old in SOURCE
    wrong = verify(SOURCE.replace(old, new))
    assert wrong["verdict"] == "refuted", wrong["reason"]
    assert wrong["world"] == dropped
    assert dropped in wrong["reason"]
