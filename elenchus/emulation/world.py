"""The machine a run's process lives on, and what the function did to see it.

A Windows program can ask about its own process and machine without calling
anything: the thread's TEB and the process's PEB sit at a segment register
(gs on x86-64, fs on x86), the CPU answers cpuid and rdtsc, and the heap's
header holds its flags. Protected code - and every anti-analysis check -
reads exactly these. Before M1 a run had none of them: a read through gs
landed near zero and faulted, cpuid answered with QEMU's own model (its
hypervisor bit set, so every VM check said "virtual machine"), and the
clock did not exist.

The world here is one machine, the same in every run and both versions of a
claim (docs/verifier.md, the world model):

  - a Windows 10 22H2 process (build 19045), not being debugged, 4 CPUs;
  - its TEB and PEB with the fields their documented and widely published
    layouts give, every one the value an undebugged process has - the
    offsets are those of the Windows SDK (winternl.h) and of the
    anti-debugging references (Check Point's, al-khaser) that list each
    check by them;
  - the process heap's header with an undebugged heap's flags;
  - a clock that advances when it is read (one microsecond a read) and when
    the program sleeps, and starts from a point the input decides - so a
    result that depends on what time it is differs between inputs, while two
    equivalent versions, reading it in the same order, read the same times;
  - Unicorn's CPU, minus the hypervisor: its hypervisor bit cleared and the
    hypervisor leaves empty, as on bare metal.

What the function does to see any of this is an Observation: a fact of the
run with its address, never a guess (docs/roadmap.md, M1). Observations are
reported; none of them changes a verdict.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from elenchus.emulation.arch import KUSER_SHARED_DATA, WORLD_SIZE, Arch

PAGE = 0x1000

# Where each structure sits in the world region (Arch.world_base).
GDT_OFFSET = 0x0000        # 32-bit only: the descriptor fs selects
TEB_OFFSET = 0x1000        # two pages: the x64 TEB is 0x1838 bytes
PEB_OFFSET = 0x4000
HEAP_OFFSET = 0x5000       # the process heap's header
PARAMS_OFFSET = 0x3000     # RTL_USER_PROCESS_PARAMETERS and its strings (M5.3)

# The program, as the world has it: where it is and how it was started -
# from Explorer, which quotes the path and adds nothing.
PROGRAM_PATH = "C:\\Users\\Public\\program.exe"
COMMAND_LINE = f'"{PROGRAM_PATH}"'
# RTL_USER_PROCESS_PARAMETERS: ImagePathName and CommandLine, each a
# UNICODE_STRING, measured from MinGW-w64's winternl.h (offsetof).
PARAMS_FIELDS = {64: {"ImagePathName": 0x60, "CommandLine": 0x70},
                 32: {"ImagePathName": 0x38, "CommandLine": 0x40}}
PARAMS_STRINGS = 0x200     # in the parameters' page: the strings, wide
ANSI_COMMAND_LINE = 0x800  # and GetCommandLineA's copy, ANSI


def params_address(arch: Arch) -> int:
    return arch.world_base + PARAMS_OFFSET


def command_line_address(arch: Arch, wide: bool) -> int:
    """Where GetCommandLineW's (the parameters' own) or GetCommandLineA's
    (kernelbase's ANSI copy) string is."""
    base = params_address(arch)
    if wide:
        return base + PARAMS_STRINGS + 2 * (len(PROGRAM_PATH) + 1)
    return base + ANSI_COMMAND_LINE
FS_INDEX = 7               # the GDT slot of the fs descriptor (selector 0x3B)
SS_INDEX = 2               # a flat 32-bit stack segment (selector 0x10)

PROCESS_ID = 0x1000        # winapi's GetCurrentProcessId
THREAD_ID = 0x1004
PARENT_PROCESS_ID = 0x0F00
PROCESSORS = 4


def _os_version() -> tuple:
    """The Windows the system DLLs' export lists came from
    (exports/version.txt, experiments/export_names.py --windows), so the
    version a program reads and the functions it finds are one Windows's;
    Windows 10 22H2 when they came from MinGW-w64."""
    from pathlib import Path
    path = Path(__file__).resolve().parent / "exports" / "version.txt"
    try:
        major, minor, build = (int(v) for v in path.read_text().split()[:3])
        return major, minor, build
    except (OSError, ValueError):
        return 10, 0, 19045


def measured() -> dict:
    """What the measuring kit found on a real Windows (M5.3,
    experiments/measure_windows, digested into exports/measured.json):
    where no document settles what Windows or the debugger does, the
    worlds answer as that machine did. Empty if it is not here."""
    global _MEASURED
    if _MEASURED is None:
        import json
        from pathlib import Path
        path = Path(__file__).resolve().parent / "exports" / "measured.json"
        try:
            _MEASURED = json.loads(path.read_text())
        except (OSError, ValueError):
            _MEASURED = {}
    return _MEASURED


_MEASURED = None
OS_MAJOR, OS_MINOR, OS_BUILD = _os_version()
# The build the kernel reports (KUSER_SHARED_DATA.NtBuildNumber, measured),
# which a Windows update can set past ntdll's own file version.
OS_BUILD = measured().get("windows_build", OS_BUILD)
OS_PLATFORM = 2
HEAP_GROWABLE = 0x2        # an undebugged process heap's Flags

# --- the other worlds (M3) ------------------------------------------------------
#
# A function that looked - at a debugger, at the clock, at the CPU - is run
# again on a machine where the answer differs, and where its two runs part
# is reported: the check, its place and its effect. Each world changes only
# what its name says, to what the references give for it:
#
#   debugged          started under a user-mode debugger: PEB.BeingDebugged
#                     1, NtGlobalFlag 0x70 (heap tail, free and parameter
#                     checking), the heap's Flags 0x40000062 and ForceFlags
#                     0x40000060, IsDebuggerPresent and
#                     CheckRemoteDebuggerPresent TRUE, ProcessDebugPort -1;
#   slow clock        a second between two reads of the clock, as a
#                     breakpoint or single-stepping between them makes it;
#   virtual machine   cpuid's hypervisor bit set and its hypervisor leaf
#                     answering VMware's "VMwareVMware".
#
# Their other artefacts - a debugger's window, a VM's registry keys, files
# and MAC address - are not modelled: the world has none of those in any
# version, so a check on them reads the same everywhere.

CLEAN, DEBUGGED, SLOW_CLOCK, VIRTUAL = (
    "clean", "debugged", "slow clock", "virtual machine")
WORLDS = (CLEAN, DEBUGGED, SLOW_CLOCK, VIRTUAL)
DEBUG_GLOBAL_FLAG = 0x70
DEBUG_HEAP_FLAGS = 0x4000_0062
DEBUG_HEAP_FORCE_FLAGS = 0x4000_0060
SLOW_TICK = 10_000_000     # a second, in 100 ns units
HYPERVISOR_VENDOR = b"VMwareVMware"
HYPERVISOR_MAX_LEAF = 0x4000_0010

# TEB and PEB fields by offset, (name, size), for each pointer width. Those
# marked as a debugger check are the ones the references list as one.
TEB_FIELDS = {
    64: {0x00: ("ExceptionList", 8), 0x08: ("StackBase", 8),
         0x10: ("StackLimit", 8), 0x30: ("Self", 8),
         0x40: ("ClientId.UniqueProcess", 8), 0x48: ("ClientId.UniqueThread", 8),
         0x60: ("ProcessEnvironmentBlock", 8), 0x68: ("LastErrorValue", 4)},
    32: {0x00: ("ExceptionList", 4), 0x04: ("StackBase", 4),
         0x08: ("StackLimit", 4), 0x18: ("Self", 4),
         0x20: ("ClientId.UniqueProcess", 4), 0x24: ("ClientId.UniqueThread", 4),
         0x30: ("ProcessEnvironmentBlock", 4), 0x34: ("LastErrorValue", 4),
         0xC0: ("WOW32Reserved", 4)},
}
PEB_FIELDS = {
    64: {0x02: ("BeingDebugged", 1), 0x10: ("ImageBaseAddress", 8),
         0x18: ("Ldr", 8), 0x20: ("ProcessParameters", 8),
         0x30: ("ProcessHeap", 8), 0xB8: ("NumberOfProcessors", 4),
         0xBC: ("NtGlobalFlag", 4), 0x118: ("OSMajorVersion", 4),
         0x11C: ("OSMinorVersion", 4), 0x120: ("OSBuildNumber", 2),
         0x124: ("OSPlatformId", 4)},
    32: {0x02: ("BeingDebugged", 1), 0x08: ("ImageBaseAddress", 4),
         0x0C: ("Ldr", 4), 0x10: ("ProcessParameters", 4),
         0x18: ("ProcessHeap", 4), 0x64: ("NumberOfProcessors", 4),
         0x68: ("NtGlobalFlag", 4), 0xA4: ("OSMajorVersion", 4),
         0xA8: ("OSMinorVersion", 4), 0xAC: ("OSBuildNumber", 2),
         0xB0: ("OSPlatformId", 4)},
}
HEAP_FIELDS = {
    64: {0x70: ("Flags", 4), 0x74: ("ForceFlags", 4)},
    32: {0x40: ("Flags", 4), 0x44: ("ForceFlags", 4)},
}
DEBUGGER_FIELDS = {"PEB.BeingDebugged", "PEB.NtGlobalFlag",
                   "heap.Flags", "heap.ForceFlags"}


@dataclass(frozen=True)
class Layout:
    base: int
    gdt: int
    teb: int
    peb: int
    heap: int

    @property
    def end(self) -> int:
        return self.base + WORLD_SIZE


def layout(arch: Arch) -> Layout:
    base = arch.world_base
    return Layout(base, base + GDT_OFFSET, base + TEB_OFFSET,
                  base + PEB_OFFSET, base + HEAP_OFFSET)


def process_heap(arch: Arch) -> int:
    """The process heap's handle: its header's address, as on Windows."""
    return layout(arch).heap


def wow64_transition(arch: Arch) -> int:
    """Where a 32-bit process's system calls go: ntdll's stubs call it
    (mov edx, it; call edx), and TEB.WOW32Reserved holds it. A trap on
    the sentinel's page (harness): the call is served by the stub of the
    function its number names (modules.syscall_name)."""
    return arch.sentinel + 0x80


def last_error_address(arch: Arch) -> int:
    offset = 0x68 if arch.bits == 64 else 0x34
    return layout(arch).teb + offset


def _put(block: bytearray, offset: int, value: int, size: int) -> None:
    block[offset:offset + size] = (value & ((1 << 8 * size) - 1)).to_bytes(
        size, "little")


def _descriptor(base: int, limit: int, access: int, flags: int) -> bytes:
    """A GDT segment descriptor (Intel SDM vol. 3, 3.4.5)."""
    d = limit & 0xFFFF
    d |= (base & 0xFF_FFFF) << 16
    d |= access << 40
    d |= ((limit >> 16) & 0xF) << 48
    d |= flags << 52
    d |= ((base >> 24) & 0xFF) << 56
    return struct.pack("<Q", d)


def image(arch: Arch, image_base: int, ldr: int = 0,
          ldr_bytes: bytes = b"", ldr_offset: int = 0,
          variant: str = CLEAN) -> bytes:
    """The world region's bytes: GDT, TEB, PEB, heap header, and the
    loader's module list (modules.ldr) where it is given."""
    lay = layout(arch)
    bits = arch.bits
    block = bytearray(WORLD_SIZE)
    def teb(name, value):
        offset = next(o for o, (n, _) in TEB_FIELDS[bits].items() if n == name)
        _put(block, TEB_OFFSET + offset, value, TEB_FIELDS[bits][offset][1])

    def peb(name, value):
        offset = next(o for o, (n, _) in PEB_FIELDS[bits].items() if n == name)
        _put(block, PEB_OFFSET + offset, value, PEB_FIELDS[bits][offset][1])

    # The end of the SEH chain on x86; unused (0) on x64.
    teb("ExceptionList", 0xFFFF_FFFF if bits == 32 else 0)
    teb("StackBase", arch.stack_top)
    teb("StackLimit", arch.stack_top - arch.stack_size)
    teb("Self", lay.teb)
    teb("ClientId.UniqueProcess", PROCESS_ID)
    teb("ClientId.UniqueThread", THREAD_ID)
    teb("ProcessEnvironmentBlock", lay.peb)
    teb("LastErrorValue", 0)
    if bits == 32:
        # Where a 32-bit process enters WOW64 to make a system call: the
        # run's trap (wow64_transition).
        teb("WOW32Reserved", wow64_transition(arch))
    debugged = variant == DEBUGGED
    peb("BeingDebugged", 1 if debugged else 0)
    peb("ImageBaseAddress", image_base)
    # The loader's module list (modules.ldr), when the run has one.
    peb("Ldr", ldr)
    if ldr_bytes:
        block[ldr_offset:ldr_offset + len(ldr_bytes)] = ldr_bytes
    # The process parameters: the image's path and the command line.
    params = PARAMS_OFFSET
    at = params + PARAMS_STRINGS
    for name, text in (("ImagePathName", PROGRAM_PATH),
                       ("CommandLine", COMMAND_LINE)):
        data = text.encode("utf-16-le")
        block[at:at + len(data)] = data
        field = params + PARAMS_FIELDS[bits][name]
        _put(block, field, len(data), 2)                  # Length
        _put(block, field + 2, len(data) + 2, 2)          # MaximumLength
        _put(block, field + (8 if bits == 64 else 4), lay.base + at,
             8 if bits == 64 else 4)                      # Buffer
        at += len(data) + 2
    ansi = COMMAND_LINE.encode("latin-1")
    block[params + ANSI_COMMAND_LINE:params + ANSI_COMMAND_LINE + len(ansi)] = ansi
    peb("ProcessParameters", lay.base + params)
    peb("ProcessHeap", lay.heap)
    peb("NumberOfProcessors", PROCESSORS)
    peb("NtGlobalFlag", DEBUG_GLOBAL_FLAG if debugged else 0)
    peb("OSMajorVersion", OS_MAJOR)
    peb("OSMinorVersion", OS_MINOR)
    peb("OSBuildNumber", OS_BUILD)
    peb("OSPlatformId", OS_PLATFORM)
    for offset, (name, size) in HEAP_FIELDS[bits].items():
        if debugged:
            value = DEBUG_HEAP_FLAGS if name == "Flags" else \
                DEBUG_HEAP_FORCE_FLAGS
        else:
            value = HEAP_GROWABLE if name == "Flags" else 0
        _put(block, HEAP_OFFSET + offset, value, size)
    if bits == 32:
        # fs selects a data segment based at the TEB, as Windows sets it.
        # Present, DPL 3, read/write, accessed; 32-bit, byte granular.
        block[GDT_OFFSET + 8 * FS_INDEX:GDT_OFFSET + 8 * FS_INDEX + 8] = \
            _descriptor(lay.teb, 0xFFF, 0xF3, 0x4)
        # And ss a flat 4 GiB data segment whose B flag says 32-bit: once
        # a GDT is loaded, Unicorn takes the stack's width from ss's
        # descriptor, and without one a push wrote through sp, 16 bits.
        # Ring 0, as Unicorn runs the code.
        block[GDT_OFFSET + 8 * SS_INDEX:GDT_OFFSET + 8 * SS_INDEX + 8] = \
            _descriptor(0, 0xF_FFFF, 0x93, 0xC)
    return bytes(block)


def install(uc, arch: Arch) -> None:
    """Point the thread's segment register at its TEB."""
    from unicorn.x86_const import (
        UC_X86_REG_FS,
        UC_X86_REG_GDTR,
        UC_X86_REG_GS_BASE,
        UC_X86_REG_SS,
    )
    lay = layout(arch)
    if arch.bits == 64:
        uc.reg_write(UC_X86_REG_GS_BASE, lay.teb)
    else:
        uc.reg_write(UC_X86_REG_GDTR, (0, lay.gdt, 8 * (FS_INDEX + 1) - 1, 0))
        uc.reg_write(UC_X86_REG_SS, SS_INDEX << 3)
        uc.reg_write(UC_X86_REG_FS, (FS_INDEX << 3) | 3)


def field_at(arch: Arch, address: int) -> str | None:
    """The TEB, PEB or heap-header field `address` falls in, or None."""
    lay = layout(arch)
    for start, prefix, fields in ((lay.teb, "TEB", TEB_FIELDS),
                                  (lay.peb, "PEB", PEB_FIELDS),
                                  (lay.heap, "heap", HEAP_FIELDS)):
        for offset, (name, size) in fields[arch.bits].items():
            if start + offset <= address < start + offset + size:
                return f"{prefix}.{name}"
    for start, prefix, length in ((lay.teb, "TEB", 2 * PAGE),
                                  (lay.peb, "PEB", PAGE),
                                  (lay.heap, "heap", PAGE)):
        if start <= address < start + length:
            return f"{prefix}+{address - start:#x}"
    return None


# --- the clock -------------------------------------------------------------

TICK = 10                 # one read: a microsecond, in 100 ns units
TSC_PER_100NS = 300       # a 3 GHz time-stamp counter
QPC_FREQUENCY = 10_000_000
# 1 January 2026, 00:00 UTC, as a FILETIME: when the machine was booted.
BOOT_FILETIME = (1_767_225_600 + 11_644_473_600) * 10_000_000


def _clock_start(seed: int, input_variant: int) -> int:
    """Uptime at the first read, in 100 ns units: between one and about
    nine hours, decided by the input (see the module's note)."""
    mixed = (seed * 0x9E37_79B9 + input_variant * 0x85EB_CA6B + 1) & 0xFFFF_FFFF
    return (36_000_000_000 + (mixed % 0x10000) * 4_400_000) & ~0xFFFF


class Clock:
    """One clock for every way of reading time, kept in Arena.state."""

    def __init__(self, seed: int, input_variant: int = 0, tick: int = TICK):
        self.now = _clock_start(seed, input_variant)
        self.tick = tick

    def read(self) -> int:
        """Uptime in 100 ns units; reading takes a microsecond (a second,
        in the slow-clock world)."""
        self.now += self.tick
        return self.now

    def sleep(self, milliseconds: int) -> None:
        self.now += milliseconds * 10_000

    def advance(self, units: int) -> None:
        """On by `units` of 100 ns (NtDelayExecution's interval)."""
        self.now += units

    # Views of one reading.
    def tsc(self) -> int:
        return self.read() * TSC_PER_100NS

    def milliseconds(self) -> int:
        return self.read() // 10_000

    def performance_counter(self) -> int:
        return self.read()           # QPC_FREQUENCY is 10 MHz: 100 ns units

    def filetime(self) -> int:
        return BOOT_FILETIME + self.read()


# --- KUSER_SHARED_DATA (M5.1) ------------------------------------------------
#
# The page the kernel shares with every process, read-only at 0x7FFE0000:
# the clock (GetTickCount and the time functions read it there, and code
# that avoids them reads it itself), the version, whether a kernel
# debugger is attached, the processor count. Offsets as Windows 10 and 11
# lay it out: the fields up to TickCount measured from MinGW-w64's
# ntddk.h (KUSER_SHARED_DATA, offsetof); NtBuildNumber (0x260),
# NativeProcessorArchitecture (0x26A), QpcFrequency (0x300) and
# SystemCall (0x308), which that header predates, from Windows 10's own
# symbols as WinDbg's `dt _KUSER_SHARED_DATA` shows them - SystemCall's
# also from ntdll's stubs, which test it there (modules.X64_SYSCALL_TAIL).
# The time fields are filled from the run's one clock at each read.

KUSER_FIELDS = {
    0x000: ("TickCountLowDeprecated", 4), 0x004: ("TickCountMultiplier", 4),
    0x008: ("InterruptTime", 12), 0x014: ("SystemTime", 12),
    0x020: ("TimeZoneBias", 12), 0x02C: ("ImageNumberLow", 2),
    0x02E: ("ImageNumberHigh", 2), 0x030: ("NtSystemRoot", 520),
    0x260: ("NtBuildNumber", 4), 0x264: ("NtProductType", 4),
    0x268: ("ProductTypeIsValid", 1), 0x26A: ("NativeProcessorArchitecture", 2),
    0x26C: ("NtMajorVersion", 4), 0x270: ("NtMinorVersion", 4),
    0x274: ("ProcessorFeatures", 64), 0x2D4: ("KdDebuggerEnabled", 1),
    0x2E8: ("NumberOfPhysicalPages", 4), 0x2EC: ("SafeBootMode", 1),
    0x300: ("QpcFrequency", 8), 0x308: ("SystemCall", 4),
    0x320: ("TickCount", 12), 0x3C0: ("ActiveProcessorCount", 4),
}
KUSER_TIME_FIELDS = {"TickCountLowDeprecated", "InterruptTime", "SystemTime",
                     "TickCount"}
# GetTickCount is TickCount * TickCountMultiplier >> 24: this multiplier
# is the 15.625 ms tick (15.625 * 2**24).
TICK_COUNT_MULTIPLIER = 0x0FA0_0000
# As the loader's paths show it (measured: kernel32's is under it).
SYSTEM_ROOT = measured().get("system32", "C:\\Windows\\System32\\").rsplit(
    "\\", 2)[0]
PHYSICAL_PAGES = 16 << 18               # 16 GiB of 4 KiB pages
# IsProcessorFeaturePresent's indices that this machine's CPU has, as its
# cpuid answers them (cpuid_override: no rdrand, no hypervisor):
# compare-exchange 8 and 16, MMX, SSE, rdtsc, PAE, SSE2, NX, SSE3, xsave,
# fs/gs base, fast fail.
PROCESSOR_FEATURES = (2, 3, 6, 8, 9, 10, 12, 13, 14, 17, 22, 23)


def kuser_image(arch: Arch) -> bytes:
    """KUSER_SHARED_DATA's page, its time fields still empty (kuser_times
    fills them as they are read). The machine is 64-bit in both widths -
    a 32-bit program runs under WOW64 - so its image numbers are x64's."""
    block = bytearray(PAGE)

    def put(name, value):
        offset = next(o for o, (n, _) in KUSER_FIELDS.items() if n == name)
        _put(block, offset, value, KUSER_FIELDS[offset][1])

    put("TickCountMultiplier", TICK_COUNT_MULTIPLIER)
    put("ImageNumberLow", 0x8664)
    put("ImageNumberHigh", 0x8664)
    root = SYSTEM_ROOT.encode("utf-16-le")
    block[0x30:0x30 + len(root)] = root
    put("NtBuildNumber", OS_BUILD)
    put("NtProductType", 1)                    # NtProductWinNt: a workstation
    put("ProductTypeIsValid", 1)
    put("NativeProcessorArchitecture", 9)      # PROCESSOR_ARCHITECTURE_AMD64
    put("NtMajorVersion", OS_MAJOR)
    put("NtMinorVersion", OS_MINOR)
    for index in PROCESSOR_FEATURES:
        block[0x274 + index] = 1
    put("KdDebuggerEnabled", 0)                # no kernel debugger, any world
    put("NumberOfPhysicalPages", PHYSICAL_PAGES)
    put("QpcFrequency", QPC_FREQUENCY)
    put("SystemCall", 0)                       # syscall, not int 2e
    put("ActiveProcessorCount", PROCESSORS)
    return bytes(block)


def kuser_times(now: int) -> tuple:
    """((offset, bytes), ...) for the time fields at uptime `now` (100 ns
    units): InterruptTime and SystemTime as KSYSTEM_TIME (low part, high
    part, the high part again), TickCount the same in 15.625 ms ticks."""
    def system_time(value):
        return struct.pack("<III", value & 0xFFFF_FFFF, value >> 32,
                           value >> 32)
    ticks = ((now // 10_000) << 24) // TICK_COUNT_MULTIPLIER
    return ((0x000, (ticks & 0xFFFF_FFFF).to_bytes(4, "little")),
            (0x008, system_time(now)),
            (0x014, system_time(BOOT_FILETIME + now)),
            (0x320, system_time(ticks)))


def kuser_field_at(address: int) -> str | None:
    offset = address - KUSER_SHARED_DATA
    for start, (name, size) in KUSER_FIELDS.items():
        if start <= offset < start + size:
            return name
    return None if not 0 <= offset < PAGE else f"+{offset:#x}"


def kuser_kind(name: str) -> str:
    if name in KUSER_TIME_FIELDS:
        return TIMING
    if name == "KdDebuggerEnabled":
        return DEBUGGER
    return PROCESS_BLOCK


def clock(arena, seed: int = 1, input_variant: int = 0,
          variant: str = CLEAN) -> Clock:
    """The run's clock, made at its first read."""
    existing = arena.state.get("clock")
    if existing is None:
        existing = arena.state["clock"] = Clock(
            seed, input_variant, SLOW_TICK if variant == SLOW_CLOCK else TICK)
    return existing


def variant_of(arena) -> str:
    """The world the run is in (harness.WORLD)."""
    return arena.state.get("world", CLEAN)


# --- the CPU ---------------------------------------------------------------

HYPERVISOR_BIT = 1 << 31   # cpuid leaf 1, ECX: set only under a hypervisor
RDRAND_BIT = 1 << 30       # leaf 1, ECX: rdrand would be the host's entropy


def cpuid_override(leaf: int, defaults: tuple,
                   variant: str = CLEAN) -> tuple | None:
    """What cpuid answers in this world, if not Unicorn's own answer.

    Leaf 1's ECX loses the hypervisor bit, and rdrand's: Unicorn draws
    rdrand from the host, so two runs of one function would read different
    numbers; a program that checks before using it uses something else. The
    hypervisor leaves 0x40000000-0x400000FF answer zeros, as bare metal does.
    """
    virtual = variant == VIRTUAL
    if leaf == 1:
        eax, ebx, ecx, edx = defaults
        ecx &= ~(HYPERVISOR_BIT | RDRAND_BIT)
        return eax, ebx, ecx | (HYPERVISOR_BIT if virtual else 0), edx
    if 0x4000_0000 <= leaf <= 0x4000_00FF:
        if virtual and leaf == 0x4000_0000:
            ebx, ecx, edx = struct.unpack("<III", HYPERVISOR_VENDOR)
            return HYPERVISOR_MAX_LEAF, ebx, ecx, edx
        return (0, 0, 0, 0)
    return None


def worth(observations) -> tuple:
    """The worlds where a function that made these observations may act
    otherwise: those whose differences it looked at."""
    kinds = {o.kind for o in observations}
    whats = {o.what for o in observations}
    worlds = []
    # An exception raised on purpose is a debugger check too: under a
    # debugger, the debugger takes it first (exceptions.py).
    if kinds & {DEBUGGER, PROCESS_CHECK, WINDOW_CHECK, EXCEPTION}:
        worlds.append(DEBUGGED)
    if TIMING in kinds:
        worlds.append(SLOW_CLOCK)
    if kinds & {VM, PROCESS_CHECK, WINDOW_CHECK, REGISTRY_CHECK, FILE_CHECK,
                ADAPTER_CHECK} or any(w.startswith("cpuid leaf 0x1 ")
                                      for w in whats):
        worlds.append(VIRTUAL)
    return tuple(worlds)


def parting(clean: tuple, other: tuple) -> tuple | None:
    """Where two runs' paths part, from their block traces: (the last block
    both ran, where the clean run went next, where the other went next),
    None for the same path. A next of None: that run ended there."""
    for index, (a, b) in enumerate(zip(clean, other)):
        if a != b:
            return (clean[index - 1] if index else None, a, b)
    if len(clean) == len(other):
        return None
    shorter = min(len(clean), len(other))
    last = clean[shorter - 1] if shorter else None
    return (last, clean[shorter] if len(clean) > shorter else None,
            other[shorter] if len(other) > shorter else None)


# --- observations ------------------------------------------------------------

DEBUGGER = "debugger check"
TIMING = "timing"
CPU = "cpu probe"
VM = "virtual machine check"
EXCEPTION = "exception trick"
SYSCALL = "system call"
IMPORT = "dynamic import"
SELF_MODIFYING = "self-modifying code"
# Reading a function's own bytes: a check for a hook or a breakpoint at its
# start, or the system-call number in an ntdll stub.
HOOK_CHECK = "code read"
MODULE_LIST = "module list"
# The machine's other traces (system.py, M3.1).
PROCESS_CHECK = "process list"
WINDOW_CHECK = "window check"
REGISTRY_CHECK = "registry check"
FILE_CHECK = "file check"
ADAPTER_CHECK = "network card"
PROCESS_BLOCK = "process block"

# Imports that are themselves an observation, by name.
API_KINDS = {
    "IsDebuggerPresent": DEBUGGER,
    "CheckRemoteDebuggerPresent": DEBUGGER,
    "NtQueryInformationProcess": DEBUGGER,
    "ZwQueryInformationProcess": DEBUGGER,
    "NtSetInformationThread": DEBUGGER,
    "NtQuerySystemInformation": DEBUGGER,
    "OutputDebugStringA": DEBUGGER,
    "OutputDebugStringW": DEBUGGER,
    "GetThreadContext": DEBUGGER,
    "NtGetContextThread": DEBUGGER,
    "SetThreadContext": EXCEPTION,
    "NtSetContextThread": EXCEPTION,
    "GetTickCount": TIMING,
    "GetTickCount64": TIMING,
    "QueryPerformanceCounter": TIMING,
    "QueryPerformanceFrequency": TIMING,
    "GetSystemTimeAsFileTime": TIMING,
    "GetSystemTimePreciseAsFileTime": TIMING,
    "timeGetTime": TIMING,
    "NtQuerySystemTime": TIMING,
    "Sleep": TIMING,
    "SleepEx": TIMING,
    "NtDelayExecution": TIMING,
    "GetProcAddress": IMPORT,
    "EnumWindows": WINDOW_CHECK,
    "EnumProcesses": PROCESS_CHECK,
    "GetAdaptersAddresses": ADAPTER_CHECK,
    "LdrGetProcedureAddress": IMPORT,
    "LoadLibraryA": IMPORT,
    "LoadLibraryW": IMPORT,
    "LoadLibraryExA": IMPORT,
    "LoadLibraryExW": IMPORT,
    "LdrLoadDll": IMPORT,
    "VirtualProtect": SELF_MODIFYING,
    "NtProtectVirtualMemory": SELF_MODIFYING,
    "SetUnhandledExceptionFilter": EXCEPTION,
    "AddVectoredExceptionHandler": EXCEPTION,
    "RaiseException": EXCEPTION,
}

# What a cpuid leaf tells, for an analyst reading the observation.
CPUID_LEAVES = {
    0: "the vendor",
    1: "features, and the hypervisor bit",
    7: "extended features",
    0x4000_0000: "the hypervisor's name",
    0x8000_0002: "the brand string",
    0x8000_0003: "the brand string",
    0x8000_0004: "the brand string",
}


def cpuid_what(leaf: int) -> str:
    told = CPUID_LEAVES.get(leaf)
    return f"cpuid leaf {leaf:#x}" + (f" ({told})" if told else "")


# The interrupts code raises on purpose, by vector.
INTERRUPTS = {
    1: ("icebp (int1)", EXCEPTION),
    3: ("int3: a breakpoint exception", EXCEPTION),
    0x2D: ("int 2d: the kernel debugger service", EXCEPTION),
    0x2E: ("int 2e: a system call, the old way", SYSCALL),
    0x29: ("int 29: __fastfail", EXCEPTION),
}


@dataclass(frozen=True)
class Observation:
    """One thing the function did to look at its world: where, what kind,
    what exactly, and how many times it did it there."""
    address: int
    kind: str
    what: str
    count: int = 1

    def line(self) -> str:
        times = f" (x{self.count})" if self.count > 1 else ""
        return f"{self.address:#x}  {self.kind}: {self.what}{times}"


OBSERVATION_LIMIT = 256


class Observations:
    """The run's observations, one per (address, what), counted."""

    def __init__(self):
        self._seen: dict = {}
        self.overflow = False

    def add(self, address: int, kind: str, what: str) -> None:
        key = (address, what)
        entry = self._seen.get(key)
        if entry is not None:
            entry[2] += 1
        elif len(self._seen) < OBSERVATION_LIMIT:
            self._seen[key] = [address, kind, 1]
        else:
            self.overflow = True

    def result(self) -> tuple:
        return tuple(Observation(address, kind, what, count)
                     for (_, what), (address, kind, count)
                     in self._seen.items())


def observations(arena) -> Observations:
    existing = arena.state.get("observations")
    if existing is None:
        existing = arena.state["observations"] = Observations()
    return existing


def field_kind(field: str) -> str:
    if field == "TEB.WOW32Reserved":
        return SYSCALL                 # where a 32-bit system call goes
    return DEBUGGER if field in DEBUGGER_FIELDS else PROCESS_BLOCK


def call_site(read, return_address: int) -> int:
    """The call instruction before `return_address`, by the encodings a
    compiler emits for one; the return address itself if none fits."""
    def at(offset, length):
        try:
            return read(return_address - offset, length)
        except Exception:                       # noqa: BLE001 - unmapped
            return b""
    if at(5, 1) == b"\xE8":                     # call rel32
        return return_address - 5
    if at(6, 2) == b"\xFF\x15":                 # call [rip+disp32] / [abs32]
        return return_address - 6
    two = at(2, 2)
    if len(two) == 2 and two[0] == 0xFF and 0xD0 <= two[1] <= 0xD7:
        if at(3, 1) == b"\x41":                 # call r8-r15
            return return_address - 3
        return return_address - 2               # call reg
    three = at(3, 2)
    if len(three) == 2 and three[0] == 0xFF and 0x50 <= three[1] <= 0x57:
        return return_address - 3               # call [reg+disp8]
    return return_address
