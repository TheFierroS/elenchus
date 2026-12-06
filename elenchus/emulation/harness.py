"""Run one function of a binary in isolation and observe what it did.

This is the harness of docs/verifier.md: it maps a binary's own sections at
its image base, places arguments by the Win64 convention (abi.py), runs the
function under Unicorn until it returns to a sentinel or the instruction
budget is spent, and reports the masked return value and the memory it wrote
outside its own stack. It follows calls within the binary into their real
code (tier 1); a call that leaves the binary stops at a hook the caller
resolves - a stub, or inconclusive.

Nothing here decides a verdict. It runs a function and records what
happened; comparing two runs is the caller's job. The one rule it keeps is
determinism: the same binary, function, arguments and seed give the same
Outcome every time, so a verdict can be replayed.

Two kinds of memory are filled differently, which is the correction the
first smoke test forced (docs/verifier.md, risk 2):

- Memory reached through an argument pointer is *input*. It is filled from
  its address alone, the same in both runs, so a function that reads its
  argument sees the same bytes each time.
- The stack, and whatever an allocator stub hands out, is *uninitialised*.
  It is filled from the address and a seed, so running twice with two seeds
  reveals a result that depends on garbage.
"""

from __future__ import annotations

import contextvars
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pefile

from elenchus.emulation.abi import FLOAT_REGISTERS, Placement
from elenchus.emulation.arch import BY_MACHINE, X64, Arch
from elenchus.emulation.branches import PredicateInstance, selectivity

PAGE = 0x1000
GOLDEN = 0x9E3779B97F4A7C15          # an odd constant, for a spread-out fill
# Fill words are kept below the end of user space (USER_SPACE_END, 2**47), so
# a word read as a pointer leads somewhere a real process could map, and the
# run goes on there - on invented data, so it can support a claim, weakly
# (`survived (invented)`), and never refute one (F32). Spread over all 64
# bits, as until 3 December, nearly every such pointer faulted above user
# space (F48): 339 of 381 faulting runs in a sample of V0-E's silent claims
# (docs/equivalence.md, EQ5). GOLDEN is odd, so a word still gives back its
# offset, now modulo 2**47.
FILL_BITS = X64.fill_bits
FILL_MASK = (1 << FILL_BITS) - 1

# A private address range for the call frame and for memory the harness hands
# out, chosen far from any image base so it never overlaps a mapped binary.
STACK_TOP = X64.stack_top
STACK_SIZE = X64.stack_size           # 1 MiB
SENTINEL = X64.sentinel              # return address; not a real code page
CHUNK = 16 * 4096                    # 64 KiB mapped per first touch: one
#                                      region instead of 16, which is where
#                                      Unicorn's cost actually lies.
#
# The budget is in pages, but what it bounds is the number of *distinct
# touches* a lost walk makes, and a touch maps a whole CHUNK. The first
# chunked version kept the budget at 4096 pages, which with a 64-page chunk
# allowed only 64 touches and cost 2.2 points of coverage (F27). Then
# measured: 128 and 512 touches judge exactly the same pairs, and 128 runs in
# 134 s where 512 takes 368 s (F28). A walk that has reached 128 separate
# places has already lost its way, and stopping it sooner is faster and no
# less accurate, since its verdict is inconclusive either way (F16). Since
# F39 a stub's touches count against it too.
UNMAPPED_FILL_LIMIT = 128 * 16       # pages: 128 touches of a 16-page CHUNK

# Imports are given trap addresses in a page of their own. A call to an
# import compiles to `call [thunk]`, an indirect call through the import
# address table; the real loader fills each slot with the function's address,
# and here each slot is filled with a distinct trap address in this page. A
# call then lands on the trap, which the code hook catches - a stub, or
# IMPORT_WITHOUT_STUB - instead of jumping into unresolved bytes.
TRAP_BASE = X64.trap_base            # first trap; one import every 16 bytes
TRAP_STRIDE = 0x10

# The lowest page is left unmapped on purpose, so a null dereference faults
# rather than being filled like any other first-touched address.
NULL_GUARD = X64.null_guard

# The end of user space on 64-bit Windows, 128 TiB. Every region the harness
# maps lies below it - the stack is the highest. Above it are the kernel's
# half and the non-canonical hole, where a user-mode access faults on a real
# machine; mapping a page there for a wild pointer left libunicorn's memory
# map in a state that crashed it in one process in five (F48).
USER_SPACE_END = X64.user_space_end

# Where input buffers live. inputs.input_vectors hands a pointer argument an
# address in this region, and memory here is the function's *input*: it is
# filled from its address alone, identical in both runs and both versions, so
# a function that reads its argument gets the same bytes every time. Memory
# outside it that a run touches - a wild pointer, the stack - is
# uninitialised, and takes the seed-dependent fill so the two-seed check can
# tell a garbage-dependent result from a real one (F22).
INPUT_REGION_BASE = X64.input_base
INPUT_REGION_END = X64.input_end      # 256 MiB of buffer space

# A wall-clock ceiling per run, the last safety net. The instruction budget
# and the page limit catch the patterns we know; this catches whatever they
# do not, so no single function can ever hang the verifier. A run past it is
# TIMED_OUT - inconclusive, like the budget, never a refutation.
#
# It is checked from the code hook, every TIMEOUT_CHECK instructions, and not
# by Unicorn's own timeout. Unicorn's starts a thread per emu_start that calls
# emu_stop when it fires, while the hooks call emu_stop from the emulation's
# own thread; two threads stopping one emulator segfaulted inside libunicorn,
# twice in four runs once F42 made runs fast enough to meet it (F44). Here the
# stop comes from one place, on the emulating thread.
DEFAULT_TIMEOUT_US = 2_000_000       # 2 seconds
TIMEOUT_CHECK = 256                  # instructions between looks at the clock

# Unicorn 2 gives every emulator a 1 GiB buffer for translated code, and a
# run here makes a fresh emulator to execute at most a few thousand
# instructions. Workers held one to two gigabytes each, eight of them pushed
# WSL deep into swap, and under that pressure libunicorn segfaulted at the
# same instruction four times (F45). The buffer only holds translated code,
# and Unicorn flushes it when full, so what a run computes cannot depend on
# its size. 32 MiB was hundreds of times what a run translates; 1 MiB is
# still several times it, and an emulator with it is made in half the time
# (0.2 ms against 0.4 ms, measured 4 December) - 5% of V0-E, which makes a
# fresh emulator for every one of its runs.
TCG_BUFFER = 1 * 1024 * 1024

# The largest single read or write a stub may perform. A stub takes a size or
# length from the function's arguments, and V0 feeds functions garbage, so
# that size can be nonsense - forty billion, a pointer reinterpreted as a
# count. A real memset of that size would exhaust memory; the stub must not.
# Anything past this makes the input inconclusive (StubDeclined), never a
# crash and never a wrong result. 16 MiB is far more than any real buffer a
# function touches in one call, and well past the page-map limit above.
MAX_TRANSFER = 16 * 1024 * 1024

# How many served imports a run records for the census, in order. A run that
# calls more says so with calls_overflow, rather than keeping a cut list that
# would read as a complete one.
CALL_LIMIT = 256


class Status(Enum):
    """Why a run ended. Only COMPLETED yields a return value to compare."""
    COMPLETED = "completed"
    UNSUPPORTED_INSTRUCTION = "unsupported instruction"
    IMPORT_WITHOUT_STUB = "import without a stub"
    STUB_DECLINED = "stub declined the call"
    CHAIN_FAILED = "the initialiser did not complete"
    BUDGET_EXHAUSTED = "budget exhausted"
    TIMED_OUT = "timed out"
    TOO_MUCH_MEMORY = "mapped too much memory"
    FAULT = "fault"
    # The function raised a CPU exception on purpose - int3, int 2d, icebp
    # - and a handler would have to catch it; exception handling is not
    # modelled yet (docs/roadmap.md, M). Named, so a silence says why.
    EXCEPTION = "raised an exception for a handler"
    # A system call made directly, past the API (syscall, sysenter, int 2e,
    # a far jump into 64-bit code from 32-bit): the kernel is not modelled.
    SYSTEM_CALL = "direct system call"


# The world a run's process lives in (world.WORLDS), and whether to keep
# the run's path as the blocks it ran (M3). Context variables, so that a
# caller sets them around compare() and every run inside it - there are
# many - is in that world, without each taking another argument.
WORLD = contextvars.ContextVar("elenchus_world", default="clean")
TRACE_BLOCKS = contextvars.ContextVar("elenchus_trace_blocks", default=False)
BLOCK_TRACE_LIMIT = 1_000_000


@dataclass
class Outcome:
    """What one run of one function produced."""
    status: Status
    # The address space the run laid out, for whoever reads its addresses.
    arch: Arch = X64
    ret_int: int = 0                 # RAX, unmasked; mask with the placement
    ret_float_bits: int = 0          # XMM0's low 64 bits, for a float return
    writes: dict = field(default_factory=dict)   # page base -> bytes it holds
    detail: str = ""                 # the import name, the faulting address...
    instructions: int = 0
    # The conditional jumps this run took, when recording was asked for: what
    # the second tier ranks to choose a branch to force (docs/verifier.md).
    predicates: tuple = ()
    # Every write the run made, as (address, size, value), when asked for.
    # Off by default and only used to work out why two versions differ: the
    # pages alone say what ended up in memory, not who put it there.
    write_log: tuple = ()
    # Which bytes each store covered, as (address, size), always. A page says
    # what memory holds; this says which of it the function put there, and
    # which store put it - both of which the comparison needs (F31).
    write_ranges: tuple = ()
    # Stores that reached outside comparable memory, so only part of the
    # value they wrote is visible - and part of a value is not one.
    partial_writes: tuple = ()
    # Whether the run touched memory outside everything the harness handed
    # out - which it can only have reached through an address it computed
    # from data we invented (F32).
    read_invented: bool = False
    # What the census records (docs/verifier.md, the census). None of it is
    # compared, and none of it can change a verdict: the imports a stub
    # served, in order; whether there were more than CALL_LIMIT; the first
    # touch outside what the harness handed out, as (kind, address) with kind
    # read, write, fetch or null; and the size of each block the allocation
    # stubs handed out.
    calls: tuple = ()
    calls_overflow: bool = False
    first_wild: tuple | None = None
    allocations: tuple = ()
    # The first address the run read inside the ranges it was asked to
    # watch (run's watch_reads), or None. Recorded, never compared.
    read_watched: int | None = None
    # The bytes of each variable run was asked to report (globals_out), in
    # that order, as they stood when the function returned.
    globals: tuple = ()
    # When asked (read_return), the bytes a returned pointer into the
    # image's read-only data points at, up to and including the first NUL
    # within the limit; None if it points elsewhere (EQ8).
    ret_pointee: bytes | None = None
    # Whether the run stored anything outside its stack - its image, a
    # buffer, the arena, anywhere - compared or not (EQ8).
    stored: bool = False
    # What the function did to look at its process and machine - the PEB,
    # the clock, cpuid, exceptions, system calls, imports found by name,
    # writes into its own code - with where it did it (world.Observation).
    # Reported, never compared.
    observations: tuple = ()
    # The world it ran in (world.WORLDS), and, when asked for
    # (TRACE_BLOCKS), the start of every basic block it ran, in order.
    world: str = "clean"
    blocks: tuple = ()
    # The strings the function built (strings.Built): text it wrote that
    # the run did not give it. Reported, never compared (M4).
    strings: tuple = ()


# The content a page gets is a window into one bounded random block, indexed
# by the page's address modulo the block's size, after PEM's probabilistic
# memory model (docs/related-work.md). A memory model used this way has to
# hold two properties, and naming them is worth more than the code:
#
#   equivalence-preserving - two equivalent runs must see the same bytes at
#     the same addresses, or two builds of one function would diverge for a
#     reason that is ours, not theirs;
#   difference-revealing - two different addresses must see different bytes,
#     or two genuinely different functions could read the same thing
#     everywhere and look alike.
#
# A constant fill holds the first and fails the second. Generating bytes from
# the address held both but cost a Python loop per page, which was most of the
# time a lost walk spent (F16). A cached block holds both and costs a slice.
#
# GAMMA must not share a factor with the stride between input buffers, or two
# different pointer arguments would land on the same window and read identical
# bytes. 1021 is prime and 1021 pages is ~4 MiB, so buffers a megabyte apart
# (256 pages) stay distinct for the first 1021 of them.
GAMMA_PAGES = 1021
GAMMA = GAMMA_PAGES * PAGE

_FILL_BLOCKS: dict[int, bytes] = {}


def _fill_block(seed: int, mask: int = FILL_MASK, word: int = 8) -> bytes:
    """The block a fill draws from, one per seed, generated once.

    The words are arithmetic in the offset rather than random. PEM uses random
    bytes; measured on this corpus over 150 pairs, the arithmetic pattern
    judges 57.3% of pairs against 54.7% for random - 2.6 points, and the same
    zero false refutations either way (F28). A borrowed idea is worth having;
    a borrowed parameter has to be measured here.

    Why it would be better is a guess: a function that reads a length or an
    index from its own input gets a value related to where it read it, so
    walking one step forward gives a related value rather than an unrelated
    one, and the walk stays in the arena rather than scattering.
    """
    block = _FILL_BLOCKS.get((seed, mask, word))
    if block is None:
        # A word as wide as a pointer, so one read as a pointer reads one
        # whole fill word - on 32-bit, never a word's zero high half.
        form = "<Q" if word == 8 else "<I"
        out = bytearray()
        for offset in range(0, GAMMA, word):
            out += struct.pack(form, (offset * GOLDEN + seed) & mask)
        block = bytes(out)
        _FILL_BLOCKS[(seed, mask, word)] = block
    return block


def _fill(page_base: int, seed: int, mask: int = FILL_MASK,
          word: int = 8) -> bytes:
    """The bytes a freshly mapped page holds: a window into the seed's block
    chosen by the page's address (seed 0 means input memory)."""
    offset = page_base % GAMMA
    return _fill_block(seed, mask, word)[offset:offset + PAGE]


class Loader:
    """A binary mapped at its image base, read once and reused across runs.

    Parsing a PE and copying its sections is the same for every call into it,
    so it is done once. The import table is read here too: each thunk's
    address is mapped to the name it imports, so a call through it can be
    recognised as leaving the binary.
    """

    # The address space a run lays out (elenchus/emulation/arch.py); a
    # 32-bit image sets its own.
    arch = X64

    def __init__(self, path: str | Path):
        # Only the headers and the import table are parsed. A full parse also
        # walks the exception directory, the relocations and the resources,
        # and counts every byte of the file, none of which a run reads:
        # profiled on 100 R0 pairs it was 17.7 s of 37, 12 s of it the
        # exception directory. On all 543 stripped corpus binaries this gives
        # the same base, size, import slots and traps, header and section
        # bytes as a full parse, in 3.0 s against 20.6 s (F47).
        # Read from bytes, not from the file: pefile maps a file it opens and
        # closing it runs a full garbage collection, every time - 9.5 s of
        # 270 in a profile of 600 V0-E files, for nothing a run reads.
        pe = pefile.PE(data=Path(path).read_bytes(), fast_load=True)
        pe.parse_data_directories(
            directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        self.base = pe.OPTIONAL_HEADER.ImageBase
        self.size = (pe.OPTIONAL_HEADER.SizeOfImage + PAGE - 1) & ~(PAGE - 1)
        machine = pe.FILE_HEADER.Machine
        if machine not in BY_MACHINE:
            raise ValueError(f"unsupported machine {machine:#x}")
        self.arch = BY_MACHINE[machine]
        self.slots, self.traps = self._import_traps(pe)

        # Keep only what mapping needs - the header and each section's bytes at
        # its virtual address - as plain bytes, and drop the pefile object.
        # A parsed PE holds the whole file and its parsed structures, 100+ MB
        # for a large binary when fully parsed; over V0's ~100 distinct
        # binaries, retaining every pefile object leaked gigabytes (F20). The
        # raw bytes are a few MB and are all write_sections ever reads.
        self._header = bytes(pe.header)
        self._image = None
        self._sections = [
            (section.VirtualAddress, section.get_data())
            for section in pe.sections
            if section.get_data()
        ]
        # Where the image's own variables live: .data and .bss. Its other
        # writable sections - the import table, .CRT, .tls - are the
        # runtime's machinery, read on every import call. Read only by runs
        # asked to watch them (docs/equivalence.md, E2).
        self.data_ranges = tuple(
            (self.base + section.VirtualAddress,
             self.base + section.VirtualAddress + section.Misc_VirtualSize)
            for section in pe.sections
            if section.Name.rstrip(b"\0") in (b".data", b".bss")
            and section.Misc_VirtualSize)
        # Its read-only data: string literals and const tables, what a
        # returned pointer into the image most often points at (EQ8).
        self.rdata_ranges = tuple(
            (self.base + section.VirtualAddress,
             self.base + section.VirtualAddress + section.Misc_VirtualSize)
            for section in pe.sections
            if section.Name.rstrip(b"\0") == b".rdata"
            and section.Misc_VirtualSize)
        # Its headers, the same bytes wherever they are read.
        self.headers_end = self.base + pe.OPTIONAL_HEADER.SizeOfHeaders
        # Its executable sections: a store into one is code rewriting
        # itself (world.SELF_MODIFYING).
        self.code_ranges = tuple(
            (self.base + section.VirtualAddress,
             self.base + section.VirtualAddress + section.Misc_VirtualSize)
            for section in pe.sections
            if section.Characteristics & 0x2000_0000
            and section.Misc_VirtualSize)
        del pe

    def _import_traps(self, pe) -> tuple[dict, dict]:
        """Assign each named import a trap address and record both directions.

        slots maps the import-address-table slot to (dll, name); the slot is
        overwritten with the trap address at load time, so `call [slot]` lands
        on the trap. traps maps the trap address back to the import name, so
        the code hook can name what was called.
        """
        slots, traps = {}, {}
        if not hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            return slots, traps
        index = 0
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            dll = entry.dll.decode(errors="replace")
            for imp in entry.imports:
                if not imp.name:
                    continue
                name = imp.name.decode(errors="replace")
                trap = self.arch.trap_base + index * TRAP_STRIDE
                slots[imp.address] = (dll, name, trap)
                traps[trap] = name
                index += 1
        return slots, traps

    def image(self) -> bytes:
        """The mapped image as write_sections leaves it: header, sections and
        import slots, zeros elsewhere. Built once per loader, so each run
        maps a copy rather than writing every section again."""
        if self._image is None:
            image = bytearray(self.size)
            image[0:len(self._header)] = self._header
            for virtual_address, data in self._sections:
                image[virtual_address:virtual_address + len(data)] = data
            for slot, (_dll, _name, trap) in self.slots.items():
                offset = slot - self.base
                image[offset:offset + self.arch.word] = _word(self.arch, trap)
            self._image = bytes(image[:self.size])
        return self._image

    def write_sections(self, uc) -> None:
        """Copy the headers and every section into an emulator's memory, then
        point every import slot at its trap.

        Uses the raw bytes kept at construction, not a pefile object. A
        section's raw data can be shorter than its virtual size (.bss holds
        zeros with no file bytes); the mapping is already zero, so copying the
        raw bytes over it leaves the rest zero. After the sections are in, the
        import slots are overwritten with trap addresses (see _import_traps).
        """
        uc.mem_write(self.base, self._header)
        for virtual_address, data in self._sections:
            uc.mem_write(self.base + virtual_address, data)
        for slot, (_dll, _name, trap) in self.slots.items():
            uc.mem_write(slot, _word(self.arch, trap))


def _registers(arch: Arch):
    """The stack pointer, instruction pointer and return registers by
    architecture, as Unicorn constants: (sp, ip, ax, dx)."""
    from unicorn import x86_const as x
    if arch.bits == 64:
        return (x.UC_X86_REG_RSP, x.UC_X86_REG_RIP, x.UC_X86_REG_RAX,
                x.UC_X86_REG_RDX)
    return (x.UC_X86_REG_ESP, x.UC_X86_REG_EIP, x.UC_X86_REG_EAX,
            x.UC_X86_REG_EDX)


def _arch_of(uc) -> Arch:
    """The architecture an emulator was made for (set by run)."""
    return getattr(uc, "_elenchus_arch", X64)


def _word(arch: Arch, value: int) -> bytes:
    """value as a pointer-wide little-endian word."""
    return (value & arch.word_mask).to_bytes(arch.word, "little")


class WithCallees:
    """K's loader with the binary's image mapped beside its own (EQ18).

    A decompiler's C calls the binary's other functions by their address
    (FUN_140001450); the claim does not define them, and has no reason to:
    what it claims is this function, calling those as they are. So K's
    runs map the binary's image too, at its own base, and K calls into it
    as the binary does. The binary's imports get trap addresses after K's,
    so a stub serves a call from either image.

    What the binary's code reads or writes of the binary's own data, in a
    K run, is not what it reads in a Q run - there a shared variable was
    set, or an earlier call wrote it; here the image is as loaded. So any
    such touch makes the run's evidence weak (read_invented, F32): it may
    agree, never refute. Its code and read-only data are the same in both.
    """

    def __init__(self, own, binary):
        if own.arch is not binary.arch:
            raise ValueError("the claim's build is for another architecture")
        if (own.base < binary.base + binary.size
                and binary.base < own.base + own.size):
            raise ValueError("the claim's build and the binary overlap")
        self._own = own
        self.traps = dict(own.traps)
        image = bytearray(binary.image())
        after = max(own.traps, default=own.arch.trap_base - TRAP_STRIDE) \
            + TRAP_STRIDE
        for index, (slot, (_dll, name, _trap)) in enumerate(
                sorted(binary.slots.items())):
            trap = after + index * TRAP_STRIDE
            self.traps[trap] = name
            image[slot - binary.base:slot - binary.base + binary.arch.word] = \
                _word(binary.arch, trap)
        slots = sorted(binary.slots)
        self.extras = ((binary.base, bytes(image)),)
        # The program this run's process is: the binary, as in its own runs
        # - its base in the PEB and the module list, its handle from
        # GetModuleHandle(NULL) - so a function that looks at where it was
        # loaded, or reads its own headers, sees in K's run what it sees in
        # Q's (M2.1).
        self.program = (binary.base, binary.size)
        # The binary's data, as ranges: its image less its headers, its
        # code and read-only data, and its import slots - bytes the same in
        # both versions' runs unless the function writes them, which both
        # versions' runs then do alike.
        self.guarded = _less(((binary.base, binary.base + binary.size),),
                             tuple(binary.rdata_ranges)
                             + ((binary.base, getattr(binary, "headers_end",
                                                      binary.base)),)
                             + tuple(getattr(binary, "code_ranges", ()))
                             + tuple((s, s + binary.arch.word) for s in slots))

    def __getattr__(self, name):
        return getattr(self._own, name)


class Elsewhere:
    """A claim's build whose run cannot be the binary's process (their
    images overlap): what a function reads of where it was loaded differs
    from the binary's run for a reason that is ours, and is weak (M2.1).
    A wrapper, not an attribute: loaders are shared (verify.loader)."""

    program_elsewhere = True

    def __init__(self, own):
        self._own = own

    def __getattr__(self, name):
        return getattr(self._own, name)


def _less(ranges, holes) -> tuple:
    """ranges with every hole cut out, as (start, end) pairs."""
    out = list(ranges)
    for low, high in sorted(holes):
        cut = []
        for start, end in out:
            if high <= start or end <= low:
                cut.append((start, end))
                continue
            if start < low:
                cut.append((start, low))
            if high < end:
                cut.append((high, end))
        out = cut
    return tuple(out)


def _load_arguments(uc, placement: Placement, args, rsp: int,
                    arch: Arch = X64) -> None:
    """Place arguments in registers and the stack per the Win64 placement.

    Integer and pointer values go in RCX/RDX/R8/R9 or into stack slots above
    the shadow space; float and double values go in XMM0-3 or the same stack
    slots. args is a sequence of ints: an integer value, a pointer's address,
    or the bit pattern of a float already packed to its width.
    """
    from unicorn.x86_const import (
        UC_X86_REG_R8,
        UC_X86_REG_R9,
        UC_X86_REG_RCX,
        UC_X86_REG_RDX,
    )

    if arch.bits == 32:
        # cdecl: every argument on the stack above the return address, in
        # 4-byte slots, an 8-byte one (long long, double) in two.
        for arg, value in zip(placement.args, args):
            slot = 8 if arg.size == 8 else 4
            uc.mem_write(rsp + 4 + arg.stack_offset,
                         (value & ((1 << (8 * slot)) - 1)).to_bytes(slot, "little"))
        return

    int_regs = {"rcx": UC_X86_REG_RCX, "rdx": UC_X86_REG_RDX,
                "r8": UC_X86_REG_R8, "r9": UC_X86_REG_R9}

    for arg, value in zip(placement.args, args):
        if arg.register in int_regs:
            uc.reg_write(int_regs[arg.register], value & 0xFFFFFFFFFFFFFFFF)
        elif arg.register in FLOAT_REGISTERS:
            _write_xmm(uc, arg.register, value)
        else:
            # A spilled argument sits above the 32-byte shadow space.
            uc.mem_write(rsp + 8 + 32 + arg.stack_offset,
                         struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF))


def _write_xmm(uc, name: str, low_bits: int) -> None:
    from unicorn.x86_const import (
        UC_X86_REG_XMM0,
        UC_X86_REG_XMM1,
        UC_X86_REG_XMM2,
        UC_X86_REG_XMM3,
    )
    regs = {"xmm0": UC_X86_REG_XMM0, "xmm1": UC_X86_REG_XMM1,
            "xmm2": UC_X86_REG_XMM2, "xmm3": UC_X86_REG_XMM3}
    uc.reg_write(regs[name], low_bits & ((1 << 128) - 1))


def _read_st0_bits(uc, size: int) -> int:
    """A 32-bit function's float return: x87's ST0, rounded to the declared
    width (a float's 32 bits, a double's 64) and given as those bits.

    Unicorn reads the physical registers FP0-FP7 as (mantissa, sign and
    exponent); ST0 is the one at the stack's TOP, in the status word."""
    import math

    from unicorn import x86_const as x

    top = (uc.reg_read(x.UC_X86_REG_FPSW) >> 11) & 7
    mantissa, sign_exponent = uc.reg_read(getattr(x, f"UC_X86_REG_FP{top}"))
    sign, exponent = sign_exponent >> 15, sign_exponent & 0x7FFF
    if exponent == 0x7FFF:
        value = math.nan if mantissa & ((1 << 63) - 1) else math.inf
    else:
        # Python's int to float rounds to nearest, ties to even, as the
        # FPU's store to a double does.
        value = math.ldexp(mantissa, exponent - 16383 - 63) if mantissa else 0.0
    if sign:
        value = -value
    if size == 4:
        try:
            return struct.unpack("<I", struct.pack("<f", value))[0]
        except OverflowError:
            return struct.unpack("<I", struct.pack("<f", math.copysign(
                math.inf, value)))[0]
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _read_xmm0_low(uc) -> int:
    from unicorn.x86_const import UC_X86_REG_XMM0
    return uc.reg_read(UC_X86_REG_XMM0) & ((1 << 64) - 1)


class RaiseRequested(Exception):
    """A stub raises an exception (RaiseException): the run dispatches it
    as Windows would (exceptions.py). Its arguments are those of
    Dispatcher.raise_: code, address, resume, parameters, flags, sp_after;
    or "unwind" and those of Dispatcher.unwind_seh (x86's RtlUnwind)."""


class StubDeclined(Exception):
    """A stub cannot serve this call faithfully, so the input is inconclusive.

    Raised by a stub when honouring the call exactly is beyond what it
    implements - a realloc that would have to move a block the arena cannot,
    an argument it will not assume. Never a refutation: the caller turns it
    into STUB_DECLINED, and the pair is inconclusive.
    """


class _TouchStopped(Exception):
    """A stub's touch met a rule that ends the run - near null, or past the
    walk budget. The run's status is already set when this is raised; it only
    has to get the stub out of the way (F39)."""


_STACK_BLOCKS: dict[int, bytes] = {}


def _stack_garbage(seed: int, size: int = STACK_SIZE) -> bytes:
    """The bytes a fresh stack holds, deterministic per seed.

    Generated with random.Random, which is reproducible across runs and
    platforms for a given seed, and kept per seed rather than made again for
    every run. The first version made it each time, on the grounds that it
    was fast enough; measured, it was 2.54 ms of a 6.5 ms run - 39% of the
    whole thing, to produce the same megabyte over and over. A comparison
    uses two seeds, so this holds two blocks and nothing grows.

    Same shape as _FILL_BLOCKS above, and for the same reason: a bounded
    block generated once, indexed by the seed that defines it.
    """
    import random
    block = _STACK_BLOCKS.get((seed, size))
    if block is None:
        block = random.Random(f"elenchus-stack-{seed}").randbytes(size)
        _STACK_BLOCKS[(seed, size)] = block
    return block


def _map_copy(uc, address: int, content: bytes) -> None:
    """Map a fresh, writable copy of content at address.

    The copy is the run's own memory: Unicorn reads and writes it in place,
    so it is kept on the emulator object and lives exactly as long."""
    import ctypes

    from unicorn import UC_PROT_ALL

    buffer = ctypes.create_string_buffer(content, len(content))
    uc.mem_map_ptr(address, len(content), UC_PROT_ALL, ctypes.addressof(buffer))
    keep = getattr(uc, "_elenchus_memory", None)
    if keep is None:
        keep = uc._elenchus_memory = []
    keep.append(buffer)


def _fill_seed_for(address: int, seed: int, input_variant: int = 0,
                   arch: Arch = X64) -> int:
    """The fill seed a page at `address` takes.

    Input buffers are the function's input and must look the same in every
    run of one comparison, so they are filled from the address and the
    *input variant* - not the run seed. Running a whole comparison twice with
    two variants is how a function whose behaviour turns on the invented
    input data is recognised (F24): if it writes different places depending
    on bytes we made up, the data is meaningless to it and the claim cannot
    be judged on it.

    Everything else a run touches is uninitialised - the stack, a wild
    pointer's page - and takes the run's seed, which is what makes the
    two-seed check able to spot a result that depends on garbage.
    """
    if arch.input_base <= address < arch.input_end:
        return input_variant
    return seed


def _chunk_fill(base: int, size: int, seed: int,
                mask: int = FILL_MASK, word: int = 8) -> bytes:
    """The bytes for a whole chunk, page by page from the seed's block.

    Built by concatenating each page's window so a page holds exactly what it
    would have held had it been mapped alone: whether a page arrives on its
    own or inside a chunk must not change what the function reads.
    """
    return b"".join(_fill(base + offset, seed, mask, word)
                    for offset in range(0, size, PAGE))


def _fill_page(uc, page_base: int, seed: int, input_variant: int = 0,
               arch: Arch = X64) -> int:
    """Map a chunk around a touched page and fill it. Returns pages mapped.

    Mapping one page per fault is what a lost walk does thousands of times,
    and Unicorn's cost grows faster than linearly in the number of separate
    regions: measured, 4096 single pages take 19 s where the same 16 MiB in
    64-page chunks takes 53 ms. A walk also tends to move forward, so the
    neighbours it maps are usually the ones it wants next.

    The chunk is clamped away from the null guard, and if it would overlap
    something already mapped - the image, the stack - the single page is
    mapped instead, which is rare and correct.
    """
    fill_seed = _fill_seed_for(page_base, seed, input_variant, arch)
    start = page_base & ~(CHUNK - 1)
    if start < arch.null_guard:
        start = page_base                      # keep the guard page unmapped
        size = PAGE
    else:
        size = CHUNK
    from unicorn import UcError
    try:
        uc.mem_map(start, size)
    except UcError:
        # Something in that range is already mapped; fall back to the page.
        start, size = page_base, PAGE
        uc.mem_map(start, size)
    uc.mem_write(start, _chunk_fill(start, size, fill_seed, arch.fill_mask,
                                    arch.word))
    return start, size // PAGE


def _ensure_mapped(uc, mapped: set, address: int, size: int, seed: int,
                   input_variant: int = 0, premapped=(),
                   arch: Arch = X64) -> None:
    """Map and fill every page a range [address, address+size) touches that is
    not mapped yet, so a read of it returns the same bytes a function's own
    read would. Used by a stub through the Machine.

    `premapped` is what the run mapped itself before the call - the image, the
    stack, the sentinel and trap pages. None of it is in `mapped`, which holds
    only first touches because it is what the walk budget counts. Without it a
    stub that read a string constant or wrote a local tried to map memory that
    was already there, Unicorn refused, and a run doing nothing wrong ended as
    a fault: 71% of the stubbed layer's faults met this in a 300-pair sample
    (F38). A function's own access never had the problem, since Unicorn calls
    the unmapped hook only for memory that is unmapped.
    """
    first = address & ~(PAGE - 1)
    last = (address + size - 1) & ~(PAGE - 1)
    for page in range(first, last + PAGE, PAGE):
        if page in mapped or any(low <= page < high
                                 for low, high in premapped):
            continue
        start, count = _fill_page(uc, page, seed, input_variant, arch)
        mapped.update(start + i * PAGE for i in range(count))


ARENA_BASE = X64.arena_base
ARENA_END = X64.arena_end            # 256 MiB, far more than it hands


def _is_handed_out(page: int, arch: Arch = X64) -> bool:
    """Whether a page is memory this harness gave the function.

    Only two regions are: the input buffers the generator pointed arguments
    at, and the arena an allocation stub hands out. Both sit at the same
    addresses in both versions, so what a function writes there can be
    matched between them.

    Everything else it may write to cannot. The stack is its own, and the
    image is its globals, which the two builds place differently (F15). And a
    function walking a pointer we invented writes wherever that pointer led -
    an address that differs between the versions for a reason that is ours,
    so a page there belongs to neither and comparing it refuted true claims
    (F30). A write just outside a buffer is the same thing: the function has
    left the space we gave it, on data we made up.
    """
    return (arch.input_base <= page < arch.input_end
            or arch.arena_base <= page < arch.arena_end)
ARENA_LIMIT = X64.arena_end           # 256 MiB of address space to hand out
ALIGN = 16                               # malloc returns 16-byte-aligned memory


class Arena:
    """A deterministic bump allocator shared across one function's run.

    Addresses are handed out in order from ARENA_BASE, 16-byte aligned, so
    the same sequence of allocations gives the same addresses every time and
    in both versions of a claim - which is why a pointer the allocator
    returned is never compared by value, only the memory it points at.

    Blocks are tracked here, out of emulated memory, so free can tell a live
    block from a bad pointer and realloc can find a block's size. free marks a
    block freed but does not reuse its address: reuse would let -O0 and -O3,
    which free at different points, diverge on later addresses. Address space
    is cheap; determinism is not.
    """

    def __init__(self, arch: Arch = X64):
        self.arch = arch
        self.next = arch.arena_base
        self.blocks = {}          # address -> {"size", "live"}
        # Per-name blocks for the C runtime's own state - errno, the stdio
        # table - so a function that reads one twice in a run sees the same
        # location, and one that stores into it reads back what it stored.
        self.runtime_state = {}
        # Other state a stub keeps for the run - rand's seed, the Windows
        # last-error value - that is not an address (C9).
        self.state = {}

    def allocate(self, size, align=ALIGN):
        if size == 0:
            size = 1              # malloc(0) returns a unique, freeable pointer
        # VirtualAlloc hands out whole pages at 64 KiB boundaries; everything
        # else, malloc's 16. Rounding up only skips address space.
        address = (self.next + align - 1) & ~(align - 1)
        self.next = address
        stride = (size + ALIGN - 1) & ~(ALIGN - 1)
        if address + stride > self.arch.arena_end:
            raise StubDeclined("arena exhausted")
        self.next += stride
        self.blocks[address] = {"size": size, "live": True}
        return address

    def free(self, address):
        if address == 0:
            return               # free(NULL) is a no-op
        block = self.blocks.get(address)
        if block is None or not block["live"]:
            raise StubDeclined("free of a bad or already-freed pointer")
        block["live"] = False

    def size_of(self, address):
        block = self.blocks.get(address)
        if block is None or not block["live"]:
            raise StubDeclined("realloc of a bad or already-freed pointer")
        return block["size"]


def _allocation_sizes(arena, start) -> tuple:
    """The size of each block the allocation stubs handed out from `start`,
    in order, leaving out the runtime's own state blocks (errno, the stdio
    table) - those are the harness's bookkeeping, not the function's
    allocations. For the census; never compared."""
    if arena is None:
        return ()
    runtime = set(arena.runtime_state.values())
    return tuple(block["size"]
                 for address, block in sorted(arena.blocks.items())
                 if address >= start and address not in runtime)


class Machine:
    """What a stub is handed: the emulator's memory and the call's registers.

    A stub reads its arguments from here by the Win64 convention (RCX, RDX,
    R8, R9 for the first four integers or pointers), works on emulated memory
    through read/write, and sets its return value. It never touches the
    emulator directly.

    read and write map memory on first touch with the same pattern the
    function's own accesses use, so a stub serving memcpy sees the buffer's
    address-derived bytes rather than inventing data or faulting on memory the
    function had not reached yet.
    """

    def __init__(self, uc, mapped, seed, arena, input_variant=0, record=None,
                 log=None, premapped=(), touch=None):
        self._uc = uc
        self._mapped = mapped
        self._premapped = premapped
        self._touch = touch
        self._seed = seed
        self._input_variant = input_variant
        self._record = record
        self._log = log
        self.arena = arena

    def arg(self, index: int) -> int:
        """The index-th integer or pointer argument (0-based), from its
        register. Stubs here take no more than four, so no stack reads."""
        from unicorn.x86_const import (
            UC_X86_REG_R8,
            UC_X86_REG_R9,
            UC_X86_REG_RCX,
            UC_X86_REG_RDX,
        )
        arch = _arch_of(self._uc)
        if arch.bits == 32:
            # cdecl: above the return address, a 4-byte slot each.
            sp = self._uc.reg_read(_registers(arch)[0])
            return int.from_bytes(self._uc.mem_read(sp + 4 + 4 * index, 4),
                                  "little")
        if index >= 4:
            # Win64: the fifth argument on is on the stack, above the return
            # address and the caller's 32 bytes of shadow space.
            from unicorn.x86_const import UC_X86_REG_RSP
            sp = self._uc.reg_read(UC_X86_REG_RSP)
            return int.from_bytes(self._uc.mem_read(sp + 40 + 8 * (index - 4), 8),
                                  "little")
        regs = (UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_R8, UC_X86_REG_R9)
        return self._uc.reg_read(regs[index]) & 0xFFFFFFFFFFFFFFFF

    @property
    def word(self) -> int:
        """Bytes in a pointer: 8 on x86-64, 4 on x86."""
        return _arch_of(self._uc).word

    @property
    def arch(self) -> Arch:
        return _arch_of(self._uc)

    def _reach(self, address: int, size: int, kind: str = "read") -> None:
        """Make [address, address+size) touchable, by the run's own rule.

        Inside a run that is the rule the function's own touches obey - the
        null guard, the walk budget, read_invented (F39). A Machine built
        without a run, as a test may build one, falls back to plain mapping.
        """
        if self._touch is not None:
            self._touch(address, size, kind)
        else:
            _ensure_mapped(self._uc, self._mapped, address, size, self._seed,
                           self._input_variant, self._premapped,
                           self.arena.arch if self.arena else X64)

    def read(self, address: int, size: int) -> bytes:
        if size > MAX_TRANSFER:
            raise StubDeclined(f"read of {size} bytes, past the sanity bound")
        if size:
            self._reach(address, size)
        return bytes(self._uc.mem_read(address, size))

    def write(self, address: int, data: bytes) -> None:
        if len(data) > MAX_TRANSFER:
            raise StubDeclined(f"write of {len(data)} bytes, past the sanity bound")
        if data:
            self._reach(address, len(data), "write")
        if data and self.arena is not None:
            # What a stub writes - sprintf's text - is the function's built
            # string as much as its own stores are, written at the call; and
            # told before it lands, so a string it erases (memset,
            # SecureZeroMemory) is caught as it was (strings.Written).
            from elenchus.emulation.strings import written
            try:
                site = self.call_site
            except Exception:                       # noqa: BLE001 - no frame
                site = 0
            written(self.arena).data(address, data, site)
        self._uc.mem_write(address, data)
        # A stub writes through the emulator's API, which does not fire the
        # write hook, so its effect would otherwise be invisible: a -O0 build
        # calling memcpy to fill the caller's buffer looked as if it wrote
        # nothing, while the -O3 build that inlined the copy looked as if it
        # wrote, and the pair was refuted (F25). Recording here makes a stub's
        # writes count exactly like the function's own.
        if self._record is not None and data:
            self._record(address, len(data))
        if self._log is not None and data:
            self._log.append((address, len(data), None))

    def system_read(self, address: int, size: int) -> bytes:
        """Read the process's own structures (the TEB, the PEB), mapped at
        the start of every run: the system's bookkeeping, not an input."""
        return bytes(self._uc.mem_read(address, size))

    def system_write(self, address: int, data: bytes) -> None:
        """Write the system's bookkeeping - the TEB's last error - which is
        not the function's effect and is not recorded as one."""
        self._uc.mem_write(address, data)

    @property
    def stack_pointer(self) -> int:
        """The stack pointer at the call: the return address is there."""
        return self._uc.reg_read(_registers(_arch_of(self._uc))[0])

    @property
    def call_site(self) -> int:
        """Where the call this stub serves was made."""
        from elenchus.emulation.world import call_site
        arch = _arch_of(self._uc)
        sp = self._uc.reg_read(_registers(arch)[0])
        ret = int.from_bytes(self._uc.mem_read(sp, arch.word), "little")
        return call_site(lambda a, n: bytes(self._uc.mem_read(a, n)), ret)

    def set_return(self, value: int) -> None:
        arch = _arch_of(self._uc)
        self._uc.reg_write(_registers(arch)[2], value & arch.word_mask)

    def set_return_high(self, value: int) -> None:
        """A 64-bit return's high half, in EDX, on 32-bit x86."""
        from unicorn.x86_const import UC_X86_REG_EDX
        if _arch_of(self._uc).bits == 32:
            self._uc.reg_write(UC_X86_REG_EDX, value & 0xFFFF_FFFF)

    def bound(self, size: int) -> int:
        """Return size if it is within the sanity bound, else decline.

        A stub calls this before building a buffer of `size` bytes, so a
        garbage size from the function's arguments declines the input rather
        than materialising forty billion bytes and crashing. read and write
        check the bound too, but a stub that constructs the buffer itself
        (memset building c*n) must check before constructing it.
        """
        if size > MAX_TRANSFER:
            raise StubDeclined(f"size {size} past the sanity bound")
        return size


def _run_stub(uc, stub, mapped, seed, arena, input_variant=0, record=None,
              log=None, premapped=(), touch=None) -> None:
    """Run a stub in place of the call, then return to the caller.

    The call pushed a return address and jumped to the trap; the stub does
    the function's work on the Machine, and then RIP is set to the pushed
    return address and RSP stepped past it, exactly as a `ret` would, so the
    caller continues as if the real function had run and returned.
    """
    stub(Machine(uc, mapped, seed, arena, input_variant, record, log,
                 premapped, touch))

    # The C runtime is cdecl on 32-bit too: the caller pops the arguments,
    # so the stub's `ret` pops only the return address. A Windows API stub
    # is stdcall there, and pops its own (stubs.windows).
    arch = _arch_of(uc)
    sp_reg, ip_reg, _, _ = _registers(arch)
    rsp = uc.reg_read(sp_reg)
    return_address = int.from_bytes(uc.mem_read(rsp, arch.word), "little")
    popped = 4 * getattr(stub, "stdcall_slots", 0) if arch.bits == 32 else 0
    uc.reg_write(sp_reg, rsp + arch.word + popped)
    uc.reg_write(ip_reg, return_address)


def _close(uc) -> None:
    """Free an emulator's memory now, through Unicorn's own finalizer.

    F19 closed every emulator with uc.release_handle() in a finally, under a
    bare except. Unicorn 2.1 made release_handle a static method that takes
    the raw handle, so the call raised TypeError on every run, the except
    swallowed it, and each emulator lived until the garbage collector broke
    the cycle its hooks make - about 10 MB a run, gigabytes a worker, and
    under that pressure libunicorn segfaulted (F46).

    The finalizer Unicorn registers is the one safe door: calling it closes
    the handle once and marks itself done, so the collector does not close it
    a second time. It is a private name, so if a Unicorn release renames it
    this raises rather than leaking again in silence.
    """
    finalizer = getattr(uc, "_Uc__finalizer", None)
    if finalizer is None:
        raise RuntimeError("this Unicorn has no finalizer to close an emulator "
                           "with; see harness._close")
    finalizer()



UD2 = b"\x0f\x0b"
UB_TRAP = "undefined-behaviour trap"


def _trap_detail(uc) -> str:
    """Say so when a fault is a ud2: code built to trap where C is undefined.

    A claim's reference is built with -fsanitize-trap (docs/equivalence.md,
    E6), which puts a ud2 where the claim's own code would commit undefined
    behaviour. Unicorn reports it as any invalid instruction; the status
    stays FAULT and nothing about the verdict changes - the detail only lets
    a certificate say why the input decided nothing.
    """
    from unicorn import UcError

    rip = uc.reg_read(_registers(_arch_of(uc))[1])
    try:
        if bytes(uc.mem_read(rip, len(UD2))) == UD2:
            return f"{UB_TRAP} at {rip:#x}"
    except UcError:
        pass
    return ""


def _pointee(uc, loader, address, limit):
    """The bytes at a returned pointer into read-only data, through the
    first NUL within limit, or None."""
    if not limit:
        return None
    for start, end in loader.rdata_ranges:
        if start <= address < end:
            content = bytes(uc.mem_read(address, min(limit, end - address)))
            nul = content.find(b"\0")
            return content[:nul + 1] if nul >= 0 else content
    return None


def run(loader: Loader, address: int, placement: Placement, args,
        seed: int = 1, budget: int = 5_000_000, stub_resolver=None,
        timeout_us: int = DEFAULT_TIMEOUT_US,
        input_variant: int = 0, prepare=None,
        record_predicates: bool = False, force=None,
        record_writes: bool = False, watch_reads: tuple = (),
        globals_in: tuple = (), globals_out: tuple = (),
        read_return: int = 0, memory_in: tuple = ()) -> Outcome:
    """Run one function and return what it produced.

    args are integers positioned by `placement`: an integer, a pointer's
    address, or a float's packed bits. Memory the function reaches that the
    harness did not map is mapped on first touch, filled by `_fill`; the
    stack takes the seed, argument-reachable memory does not (the caller maps
    argument buffers before the call so they are input, not touched-garbage).

    stub_resolver, if given, is called as resolver(name) when the function
    calls an import; it returns a stub or None. In this first version there
    are no stubs yet, so any import ends the run as IMPORT_WITHOUT_STUB.

    globals_in is ((address, bytes), ...): variables of the image set before
    the call, as an input is; globals_out is ((address, size), ...): the
    variables whose bytes the Outcome reports when the function returns
    (docs/equivalence.md, EQ7). read_return, if not 0, reads up to that many
    bytes where a returned pointer into the image's read-only data points
    (Outcome.ret_pointee, EQ8). memory_in is ((address, bytes), ...):
    memory outside the image the run starts with - `elenchus run`'s
    buffers - mapped as a first touch would map it, then written.
    """
    from unicorn import UC_ARCH_X86, Uc

    uc = Uc(UC_ARCH_X86, loader.arch.uc_mode)
    uc._elenchus_arch = loader.arch
    # Before anything is mapped: the buffer is sized when the engine starts.
    uc.ctl_set_tcg_buffer_size(TCG_BUFFER)
    # The run's mutable state lives here rather than inside the body, so what
    # a recorded run saw can be attached however the body exited - a run that
    # faulted still took branches on the way, and those are worth keeping.
    state = {"status": None, "detail": "", "count": 0,
             "predicates": [],     # PredicateInstance, in the order seen
             "pending": None,      # a branch whose outcome is not known yet
             "selectivity": None,  # the last compare's distance
             "resume_at": None,    # where a forced branch is being sent
             "deadline": None,     # monotonic time this segment must end by
             "write_log": [],      # (address, size, value) when asked for
             "write_ranges": [],   # (address, size) of every recorded store
             "partial_writes": [],  # stores reaching outside comparable memory
             "read_invented": False,  # touched memory only we could have made
             # Recorded for the census, never compared (docs/verifier.md).
             "calls": [],           # imports a stub served, in order
             "calls_overflow": False,
             "first_wild": None,    # (kind, address) of the first wild touch
             "arena": None,         # the run's arena, for its block sizes
             "arena_from": loader.arch.arena_base,  # setup's blocks before
             "read_watched": None,  # first read inside watch_reads
             "stored": False}       # any store outside the stack
    try:
        outcome = _run_in(uc, loader, address, placement, args, seed, budget,
                          stub_resolver, timeout_us, input_variant, prepare,
                          state, record_predicates, force, record_writes,
                          watch_reads, globals_in, globals_out, read_return,
                          memory_in)
        if record_predicates:
            outcome.predicates = tuple(state["predicates"])
        if record_writes:
            outcome.write_log = tuple(state["write_log"])
        outcome.write_ranges = tuple(state["write_ranges"])
        outcome.partial_writes = tuple(state["partial_writes"])
        outcome.read_invented = state["read_invented"]
        outcome.calls = tuple(state["calls"])
        outcome.calls_overflow = state["calls_overflow"]
        outcome.first_wild = state["first_wild"]
        outcome.allocations = _allocation_sizes(state["arena"],
                                                state["arena_from"])
        outcome.read_watched = state["read_watched"]
        outcome.stored = state["stored"]
        if state["arena"] is not None:
            from elenchus.emulation.world import observations
            outcome.observations = observations(state["arena"]).result()
            from elenchus.emulation import strings
            found = strings.written(state["arena"]).strings(uc.mem_read)
            if found:
                outcome.strings = strings.built(found, _supplied(state))
        outcome.world = WORLD.get()
        if state.get("blocks") is not None:
            outcome.blocks = tuple(state["blocks"])
        return outcome
    finally:
        # Unicorn holds C-side memory (every mapped page, the hooks) that is
        # not freed when the Python object is collected, and the hook closures
        # reference uc, a cycle the collector is slow to break. Over a long
        # run - V0's thousands of pairs - that leaks gigabytes and the process
        # is killed (F19). Releasing the handle here frees it at once, and the
        # emulator is one per run anyway, so nothing outlives the finally.
        _close(uc)


def _decoder_over(uc):
    """A Decoder reading code out of an emulator's memory."""
    from elenchus.emulation.branches import Decoder
    return Decoder(lambda address, size: bytes(uc.mem_read(address, size)),
                   bits=_arch_of(uc).bits)


def _register_reader(uc):
    """Read a register by capstone's name for it, or None if it has none."""
    from unicorn import x86_const

    def read(name):
        constant = getattr(x86_const, f"UC_X86_REG_{name.upper()}", None)
        return None if constant is None else uc.reg_read(constant)
    return read


def _safe_read(uc, address: int, width: int, seed: int = 0,
               input_variant: int = 0, arch: Arch = X64):
    """The bytes at `address`, whether or not they have been mapped yet.

    Selectivity is read in the code hook, before the instruction executes -
    which is while its operands still hold the values compared, but also
    before a first touch has mapped anything. A compare against memory the
    function has not read yet (`cmp [rcx], imm` as its first instruction, the
    -O3 shape of a context check) would otherwise have no selectivity at all.

    What an unmapped page will hold is already decided by its address, so it
    is computed rather than waited for. Reading does not map: the instruction
    itself will, a moment later, through the ordinary path.
    """
    try:
        return bytes(uc.mem_read(address, width))
    except Exception:                           # noqa: BLE001 - not yet mapped
        out = bytearray()
        offset = address
        while len(out) < width:
            page = offset & ~(PAGE - 1)
            within = offset - page
            chunk = _fill(page, _fill_seed_for(page, seed, input_variant, arch),
                          arch.fill_mask, arch.word)
            take = min(width - len(out), PAGE - within)
            out += chunk[within:within + take]
            offset += take
        return bytes(out)


def _watch_branch(uc, addr, size, state, decoder, force,
                  seed=0, input_variant=0) -> None:
    """Record the branch at `addr`, and force it if this instance was chosen.

    A conditional jump's outcome is not known until the next instruction
    runs, so the jump is held as pending and resolved when the next address
    arrives: it went to the target, or it fell through.

    Forcing is {instruction count: destination}, the destination taken from a
    recording run, so the caller names exactly which instance of a jump in a
    loop it means. Unicorn cannot be redirected from inside a hook reliably,
    so the run is stopped here and resumed at the destination by execute().
    """
    pending = state["pending"]
    if pending is not None:
        state["pending"] = None
        count, branch, distance = pending
        if addr in (branch.target, branch.fall_through):
            state["predicates"].append(
                PredicateInstance(count, branch, addr == branch.target,
                                  distance))

    if force and state["count"] in force:
        state["resume_at"] = force[state["count"]]
        return

    branch = decoder.branch_at(addr, size)
    if branch is not None:
        state["pending"] = (state["count"], branch, state["selectivity"])
        state["selectivity"] = None
        return

    compare = decoder.compare_at(addr, size)
    if compare is not None:
        # How close this comparison came to going the other way, read before
        # the instruction executes - which is while its operands still hold
        # the values being compared.
        state["selectivity"] = selectivity(
            compare, _register_reader(uc),
            lambda address, width: _safe_read(uc, address, width, seed,
                                              input_variant))


# How many input pages a run's built strings are checked against: more is
# a run that walked far into invented memory, where nothing it builds is
# reported anyway once the other seed disagrees (strings.agreed).
INPUT_FILL_LIMIT = 256

_CPUID_DEFAULTS: dict = {}


def _cpuid_default(bits: int, leaf: int, subleaf: int) -> tuple:
    """Unicorn's own answer to cpuid, asked once of a scratch emulator: the
    hook answers before the instruction runs, so it cannot read the answer
    and then edit it."""
    key = (bits, leaf, subleaf)
    if key not in _CPUID_DEFAULTS:
        from unicorn import UC_ARCH_X86, UC_MODE_32, UC_MODE_64, Uc
        from unicorn.x86_const import (
            UC_X86_REG_EAX,
            UC_X86_REG_EBX,
            UC_X86_REG_ECX,
            UC_X86_REG_EDX,
        )
        scratch = Uc(UC_ARCH_X86, UC_MODE_64 if bits == 64 else UC_MODE_32)
        try:
            scratch.mem_map(0x1_0000, PAGE)
            scratch.mem_write(0x1_0000, b"\x0f\xa2")
            scratch.reg_write(UC_X86_REG_EAX, leaf)
            scratch.reg_write(UC_X86_REG_ECX, subleaf)
            scratch.emu_start(0x1_0000, 0x1_0002)
            _CPUID_DEFAULTS[key] = tuple(
                scratch.reg_read(r) & 0xFFFF_FFFF
                for r in (UC_X86_REG_EAX, UC_X86_REG_EBX,
                          UC_X86_REG_ECX, UC_X86_REG_EDX))
        finally:
            _close(scratch)
    return _CPUID_DEFAULTS[key]


def _hook_value_instruction(uc, instruction, callback) -> bool:
    """Hook rdtsc or rdtscp. Unicorn's core hooks them with cpuid's
    callback (return 1: the hook answered); its Python binding only lacks
    the table entry, so the hook is added through the binding's own
    adder. False if this Unicorn cannot."""
    from unicorn import UC_HOOK_INSN
    try:
        from unicorn.unicorn_py3.arch import intel
        from unicorn.unicorn_py3.unicorn import uccallback

        @uccallback(uc, intel.HOOK_INSN_CPUID_CFUNC)
        def hook(handle, key):
            return callback(uc)
        uc._Uc__do_hook_add(UC_HOOK_INSN, hook, 1, 0, instruction)
        return True
    except Exception:                           # noqa: BLE001 - not supported
        return False


def _instruction_before(uc, pc: int, encodings) -> int:
    """The start of the instruction ending at pc, if one of `encodings`
    (byte strings, a trailing None matching any byte) ends there."""
    for encoding in encodings:
        start = pc - len(encoding)
        try:
            found = bytes(uc.mem_read(start, len(encoding)))
        except Exception:                       # noqa: BLE001 - unmapped
            continue
        if all(e is None or e == f for e, f in zip(encoding, found)):
            return start
    return pc


def _heavens_gate(uc, arch, pc: int) -> bool:
    """A 32-bit far transfer into the 64-bit code segment (0x33): a jmp
    or call far with that selector, or a retf with it on the stack."""
    if arch.bits != 32:
        return False
    try:
        code = bytes(uc.mem_read(pc, 7))
    except Exception:                           # noqa: BLE001 - unmapped
        return False
    if code[0] in (0xEA, 0x9A) and code[5:7] == b"\x33\x00":
        return True
    if code[0] == 0xCB:
        sp = uc.reg_read(_registers(arch)[0])
        try:
            return int.from_bytes(uc.mem_read(sp + 4, 4), "little") == 0x33
        except Exception:                       # noqa: BLE001 - unmapped
            return False
    return False


# CPU exceptions a fault raises, by vector, for a run's detail.
_VECTORS = {0: "divide error", 4: "overflow", 5: "bound range exceeded",
            6: "invalid opcode", 13: "general protection",
            14: "page fault", 16: "x87 floating-point error",
            17: "alignment check", 19: "SIMD floating-point exception"}


def _hook_world(uc, arch, lay, state, seen, clock, ldr_fields=None,
                arena=None, program_elsewhere=False,
                variant="clean", system_service=None) -> None:
    """What the function does to look at its world: reads of the process
    block and KUSER_SHARED_DATA, cpuid, rdtsc, exceptions and system calls
    (world.py). `system_service(number, pc)` serves a system call made
    with syscall, returning False if its number names no function known
    here."""
    from unicorn import UC_HOOK_INSN, UC_HOOK_INTR, UC_HOOK_MEM_READ
    from unicorn.x86_const import (
        UC_X86_INS_CPUID,
        UC_X86_INS_RDTSC,
        UC_X86_INS_RDTSCP,
        UC_X86_INS_SYSCALL,
        UC_X86_INS_SYSENTER,
        UC_X86_REG_EAX,
        UC_X86_REG_EBX,
        UC_X86_REG_ECX,
        UC_X86_REG_EDX,
        UC_X86_REG_RAX,
        UC_X86_REG_RBX,
        UC_X86_REG_RCX,
        UC_X86_REG_RDX,
    )

    from elenchus.emulation import world

    ip = _registers(arch)[1]
    wide = arch.bits == 64
    a, b, c, d = ((UC_X86_REG_RAX, UC_X86_REG_RBX, UC_X86_REG_RCX,
                   UC_X86_REG_RDX) if wide else
                  (UC_X86_REG_EAX, UC_X86_REG_EBX, UC_X86_REG_ECX,
                   UC_X86_REG_EDX))

    from elenchus.emulation import modules

    def world_read(uc_, access, address, size, value, _):
        field = world.field_at(arch, address)
        if field is not None:
            if field == "PEB.ImageBaseAddress" and program_elsewhere:
                # Where the binary was loaded: the claim's reference is
                # loaded elsewhere, so what follows is ours (F32).
                state["read_invented"] = True
            seen.add(uc.reg_read(ip), world.field_kind(field), f"reads {field}")
            return
        found = (ldr_fields or {}).get(address)
        if found is None:
            return
        module, part = found
        if module == "program" and part in modules.PLACED and \
                program_elsewhere:
            state["read_invented"] = True
        if part == "base" and module not in ("program", "list"):
            # The module list handed out this DLL's base.
            if arena is not None:
                arena.state.setdefault("modules_given", set()).add(module)
            seen.add(uc.reg_read(ip), world.MODULE_LIST,
                     f"takes {modules.BASE_NAMES.get(module, module)}'s base "
                     "from the module list")
        else:
            seen.add(uc.reg_read(ip), world.MODULE_LIST,
                     "walks the loaded-module list (PEB.Ldr)")

    uc.hook_add(UC_HOOK_MEM_READ, world_read, None, lay.teb, lay.end - 1)

    def module_read(uc_, access, address, size, value, _):
        said = modules.observation(arch, address)
        if said is not None:
            seen.add(uc.reg_read(ip), *said)

    low, high = modules.region(arch)
    uc.hook_add(UC_HOOK_MEM_READ, module_read, None, low, high - 1)

    from elenchus.emulation.arch import KUSER_SHARED_DATA

    def kuser_read(uc_, access, address, size, value, _):
        name = world.kuser_field_at(address)
        if name in world.KUSER_TIME_FIELDS:
            # The clock, as the kernel keeps it there: read now.
            for offset, data in world.kuser_times(clock.read()):
                uc.mem_write(KUSER_SHARED_DATA + offset, data)
        shown = f"KUSER_SHARED_DATA{name}" if name.startswith("+") else \
            f"KUSER_SHARED_DATA.{name}"
        seen.add(uc.reg_read(ip), world.kuser_kind(name), f"reads {shown}")

    uc.hook_add(UC_HOOK_MEM_READ, kuser_read, None, KUSER_SHARED_DATA,
                KUSER_SHARED_DATA + world.PAGE - 1)

    def cpuid(uc_):
        pc = uc.reg_read(ip)
        leaf = uc.reg_read(UC_X86_REG_EAX) & 0xFFFF_FFFF
        subleaf = uc.reg_read(UC_X86_REG_ECX) & 0xFFFF_FFFF
        seen.add(pc, world.VM if 0x4000_0000 <= leaf <= 0x4000_00FF
                 else world.CPU, world.cpuid_what(leaf))
        answer = world.cpuid_override(
            leaf, _cpuid_default(arch.bits, leaf, subleaf), variant)
        if answer is None:
            return 0
        for register, value in zip((a, b, c, d), answer):
            uc.reg_write(register, value)
        return 1

    def rdtsc(uc_):
        pc = uc.reg_read(ip)
        tsc = clock.tsc()
        seen.add(pc, world.TIMING, "rdtsc")
        uc.reg_write(a, tsc & 0xFFFF_FFFF)
        uc.reg_write(d, (tsc >> 32) & 0xFFFF_FFFF)
        return 1

    def rdtscp(uc_):
        pc = uc.reg_read(ip)
        tsc = clock.tsc()
        seen.add(pc, world.TIMING, "rdtscp")
        uc.reg_write(a, tsc & 0xFFFF_FFFF)
        uc.reg_write(d, (tsc >> 32) & 0xFFFF_FFFF)
        uc.reg_write(c, 0)                  # IA32_TSC_AUX: processor 0
        return 1

    uc.hook_add(UC_HOOK_INSN, lambda uc_, _: cpuid(uc_), None, 1, 0,
                UC_X86_INS_CPUID)
    _hook_value_instruction(uc, UC_X86_INS_RDTSC, rdtsc)
    _hook_value_instruction(uc, UC_X86_INS_RDTSCP, rdtscp)

    def stop(status, detail):
        if state["status"] is None:
            state["status"] = status
            state["detail"] = detail
        uc.emu_stop()

    def system_call(uc_, _):
        pc = _instruction_before(uc, uc.reg_read(ip),
                                 (b"\x0f\x05", b"\x0f\x34"))
        number = uc.reg_read(UC_X86_REG_EAX) & 0xFFFF_FFFF
        if wide and system_service is not None and \
                uc.mem_read(pc, 2) == b"\x0f\x05" and \
                system_service(number, pc):
            return
        seen.add(pc, world.SYSCALL, f"system call {number:#x}")
        stop(Status.SYSTEM_CALL, f"system call {number:#x} at {pc:#x}")

    uc.hook_add(UC_HOOK_INSN, system_call, None, 1, 0, UC_X86_INS_SYSCALL)
    uc.hook_add(UC_HOOK_INSN, system_call, None, 1, 0, UC_X86_INS_SYSENTER)

    from elenchus.emulation import exceptions as raising_codes
    dispatched = {3: raising_codes.BREAKPOINT, 1: raising_codes.SINGLE_STEP,
                  0: raising_codes.INTEGER_DIVIDE_BY_ZERO}

    def interrupt(uc_, vector, _):
        pc = uc.reg_read(ip)
        raising = arena.state.get("exceptions") if arena is not None else None
        int2d = world.measured().get("int2d") if vector == 0x2D else None
        if vector == 0x2D and (int2d is None or
                               uc.reg_read(UC_X86_REG_EAX) & 0xFFFF_FFFF):
            int2d = None                  # only eax 0 was measured
        if raising is not None and (vector in dispatched or int2d) and (
                raising.has_handlers(uc, pc) or (
                    raising.variant == world.DEBUGGED and vector in (1, 3))
                or (int2d and raising.variant == world.DEBUGGED)):
            # Raised to handlers (exceptions.py). Windows reports a
            # breakpoint at the int3, a single-step trap after the icebp, a
            # division fault at the division; int 2d as the kit measured
            # it, a breakpoint past the instruction.
            if vector == 3:
                address = resume = _instruction_before(uc, pc, (b"\xcc",
                                                                b"\xcd\x03"))
                raising.source = "int3"
            elif vector == 1:
                address, resume = _instruction_before(uc, pc, (b"\xf1",)), pc
                raising.source = "icebp"
            elif int2d:
                site = _instruction_before(uc, pc, (b"\xcd\x2d",))
                address = site + int2d["address_offset"]
                resume = site + int2d["ip_offset"]
                raising.source = "int2d"
                state["raise"] = (raising_codes.BREAKPOINT, address, resume,
                                  (), 0, None)
                uc.emu_stop()
                return
            else:
                address = resume = pc
            state["raise"] = (dispatched[vector], address, resume, (), 0, None)
            uc.emu_stop()
            return
        if vector in world.INTERRUPTS:
            what, kind = world.INTERRUPTS[vector]
            start = _instruction_before(
                uc, pc, (bytes((0xCD, vector)),) +
                ((b"\xcc",) if vector == 3 else ()) +
                ((b"\xf1",) if vector == 1 else ()))
            seen.add(start, kind, what)
            if kind == world.SYSCALL:
                number = uc.reg_read(UC_X86_REG_EAX) & 0xFFFF_FFFF
                stop(Status.SYSTEM_CALL,
                     f"{what} {number:#x} at {start:#x}")
            else:
                stop(Status.EXCEPTION, f"{what} at {start:#x}")
            return
        if vector == 13 and _heavens_gate(uc, arch, pc):
            seen.add(pc, world.SYSCALL,
                     "heaven's gate: a far jump into 64-bit code")
            stop(Status.SYSTEM_CALL,
                 f"heaven's gate at {pc:#x}: 64-bit code from 32-bit")
            return
        stop(Status.FAULT, f"{_VECTORS.get(vector, f'CPU exception {vector}')}"
                           f" at {pc:#x}")

    uc.hook_add(UC_HOOK_INTR, interrupt)


def _pointer_arguments(uc, arch, count: int = 4) -> list:
    """The first arguments of the call just made, as words: in rcx, rdx,
    r8 and r9 on x86-64, on the stack above the return address on x86."""
    from unicorn.x86_const import (
        UC_X86_REG_ESP,
        UC_X86_REG_R8,
        UC_X86_REG_R9,
        UC_X86_REG_RCX,
        UC_X86_REG_RDX,
    )
    if arch.bits == 64:
        return [uc.reg_read(r) for r in (UC_X86_REG_RCX, UC_X86_REG_RDX,
                                         UC_X86_REG_R8, UC_X86_REG_R9)][:count]
    sp = uc.reg_read(UC_X86_REG_ESP)
    try:
        raw = bytes(uc.mem_read(sp + 4, 4 * count))
    except Exception:                               # noqa: BLE001 - unmapped
        return []
    return [int.from_bytes(raw[4 * i:4 * i + 4], "little") for i in range(count)]


def _data_of(loader) -> bytes:
    """The image with its code blanked: text found only among the code's
    bytes - a string's letters as an instruction's immediate - is what a
    stack string is made of, and was built, not copied (strings.py)."""
    image = bytearray(loader.image())
    for low, high in getattr(loader, "code_ranges", ()):
        start, end = low - loader.base, high - loader.base
        image[start:end] = bytes(end - start)
    return bytes(image)


def _supplied(state) -> list:
    """What the run gave the function, as blobs a built string is searched
    in: the images, the world, the inputs, and the input buffers' invented
    bytes, made again from their seed (strings.py)."""
    blobs = list(state.get("supplied", ()))
    remake = state.get("input_fill")
    if remake is not None:
        blobs += remake()
    return blobs


def _run_in(uc, loader, address, placement, args, seed, budget, stub_resolver,
            timeout_us, input_variant=0, prepare=None, state=None,
            record_predicates=False, force=None, record_writes=False,
            watch_reads=(), globals_in=(), globals_out=(), read_return=0,
            memory_in=()):
    """The body of one run, on an already-created emulator; run() owns its
    lifetime and releases it. Split out so every return path is covered by
    run()'s finally without repeating the cleanup."""
    from unicorn import (
        UC_ERR_INSN_INVALID,
        UC_HOOK_BLOCK,
        UC_HOOK_CODE,
        UC_HOOK_INSN,
        UC_HOOK_MEM_FETCH_UNMAPPED,
        UC_HOOK_MEM_READ,
        UC_HOOK_MEM_READ_UNMAPPED,
        UC_HOOK_MEM_WRITE,
        UC_HOOK_MEM_WRITE_UNMAPPED,
        UC_MEM_FETCH_UNMAPPED,
        UC_MEM_WRITE_UNMAPPED,
        UcError,
    )
    from unicorn.x86_const import UC_X86_INS_IN, UC_X86_INS_OUT

    # The image and the stack are mapped over copies of bytes made once - the
    # loaded image, the seed's garbage - instead of mapped empty and written
    # into: the same bytes, without Unicorn zeroing a megabyte and then
    # copying another over it, for every run (19 s of 174 in a profile).
    _map_copy(uc, loader.base, loader.image())
    extras = getattr(loader, "extras", ())
    for extra_base, extra_image in extras:
        _map_copy(uc, extra_base, extra_image)
    for variable_address, content in globals_in:
        uc.mem_write(variable_address, bytes(content))

    arch = loader.arch
    UC_X86_REG_RSP, UC_X86_REG_RIP, UC_X86_REG_RAX, UC_X86_REG_RDX = \
        _registers(arch)
    _map_copy(uc, arch.stack_top - arch.stack_size,
              _stack_garbage(seed, arch.stack_size))
    # The stack is uninitialised memory: a function that reads a local it
    # never wrote reads whatever was there. Unicorn zero-fills a fresh
    # mapping, which is the same in both seeds, so the two-seed check could
    # not see such a read at all (F22). Filling it from the seed makes a
    # garbage-dependent result differ between the seeds, which is exactly
    # what the check excludes.
    uc.mem_map(arch.sentinel & ~(PAGE - 1), PAGE)
    # The trap page holds no code; a call to an import lands here and is caught
    # by the code hook before it can execute. Mapping it keeps that a caught
    # import rather than a fetch fault.
    trap_page = arch.trap_base & ~(PAGE - 1)
    trap_pages = ((max(loader.traps, default=arch.trap_base) - trap_page)
                  // PAGE + 1) * PAGE
    if trap_page + trap_pages > arch.null_guard:
        raise ValueError("more imports than the trap pages hold")
    uc.mem_map(trap_page, trap_pages)
    # The process's own structures - TEB, PEB, the heap's header, the
    # loader's module list - and the segment register that finds them
    # (elenchus/emulation/world.py, modules.py).
    from elenchus.emulation import modules, strings, world
    lay = world.layout(arch)
    # The program the process is (WithCallees.program: the binary, in K's
    # runs), and whether it is somewhere else than in the claim's reference
    # - then what a function reads of where it was loaded differs between
    # the versions for a reason that is ours, and is weak (F32).
    program_base, program_size = getattr(loader, "program", None) or (
        loader.base, loader.size)
    program_elsewhere = getattr(loader, "program_elsewhere", False)
    ldr_bytes, ldr_fields = modules.ldr(arch, program_base, program_size)
    variant = WORLD.get()
    world_bytes = world.image(
        arch, program_base, ldr=lay.base + modules.LDR_OFFSET,
        ldr_bytes=ldr_bytes, ldr_offset=modules.LDR_OFFSET, variant=variant)
    _map_copy(uc, lay.base, world_bytes)
    # KUSER_SHARED_DATA, read-only as Windows maps it (world.kuser_image).
    from unicorn import UC_PROT_READ

    from elenchus.emulation.arch import KUSER_SHARED_DATA
    kuser_bytes = world.kuser_image(arch)
    uc.mem_map(KUSER_SHARED_DATA, PAGE, UC_PROT_READ)
    uc.mem_write(KUSER_SHARED_DATA, kuser_bytes)
    state["supplied"] = [_data_of(loader), world_bytes, kuser_bytes] + [
        content for _, content in extras] + [
        bytes(content) for _, content in tuple(globals_in) + tuple(memory_in)
    ] + [
        # The integer arguments: spilled to the stack, their bytes are what
        # the run gave, whatever letters they happen to spell.
        (value & arch.word_mask).to_bytes(arch.word, "little")
        for value in args if isinstance(value, int)]
    state["input_fill"] = lambda: [
        _fill(page, _fill_seed_for(page, seed, input_variant, arch),
              arch.fill_mask, arch.word)
        for page in sorted(mapped)[:INPUT_FILL_LIMIT]
        if arch.input_base <= page < arch.input_end]
    world.install(uc, arch)
    # The system DLLs' images are mapped when first touched (admit).
    module_low, module_high = modules.region(arch)
    # Everything mapped above is the run's own, set up before the call. A
    # stub's reads and writes must not try to map it again (F38). A list:
    # a DLL's image joins it when mapped.
    premapped = [
        (lay.base, lay.end),
        (KUSER_SHARED_DATA, KUSER_SHARED_DATA + PAGE),
        (loader.base, loader.base + loader.size),
        (arch.stack_top - arch.stack_size, arch.stack_top),
        (arch.sentinel & ~(PAGE - 1), (arch.sentinel & ~(PAGE - 1)) + PAGE),
        (trap_page, trap_page + trap_pages),
    ] + [(extra_base, extra_base + len(extra_image))
         for extra_base, extra_image in extras]

    def frame(call_placement, call_args):
        """Lay a fresh call frame: a 16-byte-aligned stack with the sentinel
        return address on top and 32 bytes of shadow space, arguments placed.
        Used once per call, so a chained initialiser and the function under
        test each start from a clean frame."""
        rsp = (arch.stack_top - 0x2000) & ~0xF
        # The return address the call pushed: the stack was 16-byte aligned
        # before it, as either convention requires at a call.
        rsp -= arch.word
        uc.mem_write(rsp, _word(arch, arch.sentinel))
        uc.reg_write(UC_X86_REG_RSP, rsp)
        _load_arguments(uc, call_placement, call_args, rsp, arch)

    # Branch watching - recording predicate instances, and forcing one - is
    # off unless asked for, so an ordinary run never touches capstone.
    watching = record_predicates or bool(force)
    decoder = _decoder_over(uc) if watching else None
    mapped: set = set()          # pages the harness filled on first touch
    written: set = set()
    arena = Arena(arch)          # fresh per run: both versions allocate alike
    state["arena"] = arena       # the census reads its block sizes
    arena.state["world"] = variant
    clock = world.clock(arena, seed, input_variant, variant)
    arena.state["program"] = (program_base, program_elsewhere)
    seen = world.observations(arena)
    code_ranges = getattr(loader, "code_ranges", ())
    for start, content in memory_in:
        _ensure_mapped(uc, mapped, start, len(content), seed, input_variant,
                       premapped, arch)
        uc.mem_write(start, bytes(content))

    def admit(addr, kind="read"):
        """The one rule for a first touch, the function's own or a stub's.

        Returns False, with the run's status set, if the touch ends the run.
        The function's touches arrive through Unicorn's unmapped hook, a
        stub's through Machine (stub_touch below); before F39 a stub had a
        path of its own that skipped all three rules here.
        """
        page = addr & ~(PAGE - 1)
        if addr < arch.null_guard:
            # A null (or near-null) dereference. Left unmapped so it faults,
            # the way it would on a real machine, rather than being filled.
            state["status"] = Status.FAULT
            state["detail"] = f"null dereference at {addr:#x}"
            if state["first_wild"] is None:
                state["first_wild"] = ("null", addr)
            raising = arena.state.get("exceptions")
            if raising is not None and state.get("own_touch") \
                    and raising.has_handlers(uc, current[0]):
                # A handler would catch it: an access violation, raised to
                # it (exceptions.py); if none takes it, the fault stands.
                from elenchus.emulation.exceptions import ACCESS_VIOLATION
                operation = {"read": 0, "write": 1, "fetch": 8}[kind]
                state["raise"] = (ACCESS_VIOLATION, current[0], current[0],
                                  (operation, addr), 0, None)
            return False
        if addr >= arch.user_space_end:
            # A user-mode access here faults on Windows, and is not ours to
            # fill: it ends the run as the null guard does (F48).
            state["status"] = Status.FAULT
            state["detail"] = f"access above user space at {addr:#x}"
            if state["first_wild"] is None:
                state["first_wild"] = (kind, addr)
            return False
        if module_low <= addr < module_high:
            return admit_module(addr, kind)
        if len(mapped) >= UNMAPPED_FILL_LIMIT:
            state["status"] = Status.TOO_MUCH_MEMORY
            return False
        if not _is_handed_out(page, arch):
            # A page outside the buffers and the arena can only be at an
            # address the function computed from data we invented - a garbage
            # pointer, an index that underflowed. Whatever it reads there is
            # our fill pattern, not the function's own data, so a difference
            # that follows is ours and cannot refute (F32). An agreement
            # still counts: agreeing is agreeing.
            state["read_invented"] = True
            if state["first_wild"] is None:
                state["first_wild"] = (kind, addr)
        start, count = _fill_page(uc, page, seed, input_variant, arch)
        mapped.update(start + i * PAGE for i in range(count))
        return True

    def admit_module(addr, kind):
        """A first touch of a system DLL: its image, mapped whole (M2).

        A DLL's address reaches a function legitimately through the module
        list, GetModuleHandle, LoadLibrary or GetProcAddress, and each says
        so (modules_given). Reached any other way, the address came from
        data we invented: the touch is weak, as any wild one is (F32)."""
        module = modules.module_at(arch, addr)
        if module not in arena.state.get("modules_given", ()):
            state["read_invented"] = True
            if state["first_wild"] is None:
                state["first_wild"] = (kind, addr)
        content = modules.image(arch, module)
        base = modules.base_of(arch, module)
        if content is None:
            state["status"] = Status.FAULT
            state["detail"] = (f"reads {module} at {addr:#x}, whose exports "
                               "this world does not know")
            return False
        if addr >= base + len(content):
            state["status"] = Status.FAULT
            state["detail"] = f"access past {module}'s image at {addr:#x}"
            return False
        _map_copy(uc, base, content)
        premapped.append((base, base + len(content)))
        state["supplied"].append(content)
        return True

    def on_unmapped(uc, access, addr, size, value, _):
        kind = ("fetch" if access == UC_MEM_FETCH_UNMAPPED
                else "write" if access == UC_MEM_WRITE_UNMAPPED else "read")
        state["own_touch"] = True          # the function's, not a stub's
        try:
            if admit(addr, kind):
                return True
        finally:
            state["own_touch"] = False
        uc.emu_stop()
        return False

    def stub_touch(address, size, kind="read"):
        """A stub's reach into memory, through the same rule (F39).

        F25 made a stub's writes count like the function's own; this does the
        same for its touches. Before it, a stub dereferencing near null mapped
        the guard page instead of faulting - and left it mapped for the rest
        of the run; a stub reaching invented memory did not set
        read_invented, so F32 never saw it; and a stub's first touches were
        not counted against the walk budget. What the run mapped itself is
        left alone (F38).
        """
        first = address & ~(PAGE - 1)
        last = (address + size - 1) & ~(PAGE - 1)
        for page in range(first, last + PAGE, PAGE):
            if page in mapped or any(low <= page < high
                                     for low, high in premapped):
                continue
            if not admit(max(page, address), kind):
                raise _TouchStopped

    def record_write(addr, size):
        """Record the pages a write touches, if it is an observable effect.

        The stack is the function's own; the binary's own image is its global
        and static data, which -O0 and -O3 place at different addresses with
        different contents, so a write there cannot be matched between the
        twins (docs/verifier.md, risk 9). Only writes to memory the harness
        handed out - argument buffers and the arena, at the same address in
        both versions - are the function's observable effect.

        Both the emulator's write hook and a stub's Machine.write go through
        here, so a stub's effect counts exactly like the function's own (F25).
        """
        if not arch.stack_top - arch.stack_size <= addr < arch.stack_top:
            state["stored"] = True
        first = addr & ~(PAGE - 1)
        last = (addr + max(size, 1) - 1) & ~(PAGE - 1)
        pages = list(range(first, last + PAGE, PAGE))
        inside = [page for page in pages if _is_handed_out(page, arch)]
        for page in inside:
            written.add(page)
        if not inside:
            return
        state["write_ranges"].append((addr, max(size, 1)))
        if len(inside) != len(pages):
            # The store reaches into memory that is not ours, so part of the
            # value it wrote is somewhere we never look. Half of one value is
            # not a value: what we *can* see of it cannot be judged either,
            # and is recorded as such rather than compared (F31). dtoa does
            # exactly this, writing eight bytes four below a buffer.
            state["partial_writes"].append((addr, max(size, 1)))

    texts = strings.written(arena)
    texts.read = uc.mem_read
    # Exceptions raised on purpose and their handlers (exceptions.py): a
    # handler returns to this trap, on the sentinel's page, mapped.
    from elenchus.emulation import exceptions
    handler_return = arch.sentinel + 0x40
    # A 32-bit system call's way into WOW64, on the same page.
    wow64_trap = world.wow64_transition(arch) if arch.bits == 32 else None
    images = [(loader.base, loader.size)] + [
        (extra_base, len(extra_image)) for extra_base, extra_image in extras]
    raising = exceptions.Dispatcher(arch, images, handler_return, seen,
                                    variant, getattr(loader, "traps", {}))
    arena.state["exceptions"] = raising
    # The instruction running now, kept by on_code - which runs for every
    # instruction anyway - so a store's writer costs no call into Unicorn.
    current = [0]

    def pc():
        return current[0]

    def on_write(uc, access, addr, size, value, _):
        if record_writes:
            state["write_log"].append((addr, size, value))
        record_write(addr, size)
        texts.value(addr, size, value, pc)
        for low, high in code_ranges:
            if low <= addr < high:
                seen.add(uc.reg_read(UC_X86_REG_RIP), world.SELF_MODIFYING,
                         f"writes into its own code at {addr:#x}")
                break

    def on_code(uc, addr, size, _):
        # Runs once per instruction (the hook is already here for imports), so
        # it also counts them: how many a function took is what V0 reads to
        # set the real budget.
        if addr == handler_return:
            state["handler_returned"] = True
            uc.emu_stop()
            return
        current[0] = addr
        state["count"] += 1
        if (state["count"] % TIMEOUT_CHECK == 0
                and time.monotonic() > state["deadline"]):
            state["status"] = Status.TIMED_OUT
            uc.emu_stop()
            return
        if raising.armed and raising.breakpoint(addr) is not None:
            # A hardware breakpoint (Dr0-Dr7, exceptions.py): the
            # processor's single-step exception, before this instruction.
            from elenchus.emulation.exceptions import SINGLE_STEP
            state["raise"] = (SINGLE_STEP, addr, addr, (), 0, None)
            uc.emu_stop()
            return
        if watching:
            _watch_branch(uc, addr, size, state, decoder, force, seed,
                          input_variant)
            if state["resume_at"] is not None:
                uc.emu_stop()
                return
        # A call to an import lands on its trap address (see Loader). Catch it
        # here and either run a stub in the emulator's place, or end the run
        # naming the import.
        name = loader.traps.get(addr)
        served = name
        if name is None and module_low <= addr < module_high:
            # A system DLL's export, found by GetProcAddress or by walking
            # its export table (modules.py); a stub serves it by its own
            # name or by the export forwarded to it (modules.stub_name).
            found = modules.name_at(arch, addr)
            if found is not None:
                name = found[1]
                served = modules.stub_name(arch, name)
        if name is None:
            if addr == wow64_trap:
                wow64_system_call(uc)
            return
        serve(uc, name, served, lambda stub: _run_stub(
            uc, stub, mapped, seed, arena, input_variant, record_write,
            state["write_log"] if record_writes else None, premapped,
            stub_touch))

    def serve(uc, name, served, run):
        """Run the stub serving `name` (found by `served`) with `run`, or
        end the run naming it. One way for every call: an import, a DLL's
        export, a system call."""
        if texts.text:
            # A string the function built, handed to this call, is said with
            # it - even when the call has no stub and the run stops here.
            texts.passed(_pointer_arguments(uc, arch), name)
        kind = world.API_KINDS.get(name)
        if kind is not None:
            sp = uc.reg_read(UC_X86_REG_RSP)
            ret = int.from_bytes(uc.mem_read(sp, arch.word), "little")
            seen.add(world.call_site(lambda a, n: bytes(uc.mem_read(a, n)),
                                     ret), kind, f"calls {name}")
        stub = stub_resolver(served) if stub_resolver else None
        if stub is None:
            state["status"] = Status.IMPORT_WITHOUT_STUB
            state["detail"] = name
            uc.emu_stop()
            return
        try:
            run(stub)
        except RaiseRequested as raised:
            state["raise"] = raised.args
            uc.emu_stop()
        except _TouchStopped:
            # The stub's touch met the rule the function's own would have:
            # the status is set, and naming the stub says where (F39).
            state["detail"] = (f"{state['detail']} in {name}"
                               if state["detail"] else f"in {name}")
            uc.emu_stop()
        except StubDeclined as exc:
            # The stub exists but cannot serve this call faithfully - a free
            # of a pointer the arena never handed out, a size past the sanity
            # bound. Distinct from having no stub at all: one says write a
            # stub, the other says this call was beyond the one we have, and
            # mixing them made the histogram ask for stubs already written.
            state["status"] = Status.STUB_DECLINED
            state["detail"] = f"{name}: {exc}"
            uc.emu_stop()
        else:
            # Served: the census records it. A declined call, or one with no
            # stub, ends the run, so its pair is never compared anyway.
            if len(state["calls"]) < CALL_LIMIT:
                state["calls"].append(name)
            else:
                state["calls_overflow"] = True

    def machine_run(stub):
        """A stub on the Machine, with no return made for it: a system
        call's caller returns itself."""
        stub(Machine(uc, mapped, seed, arena, input_variant, record_write,
                     state["write_log"] if record_writes else None,
                     premapped, stub_touch))

    def system_call_named(number, pc, how):
        """The function system call `number` is on this Windows
        (modules.syscall_name), said; None, and the run stopped, if none."""
        name = modules.syscall_name(arch.bits, number)
        if name is None:
            return None
        seen.add(pc, world.SYSCALL, f"{how} system call {name}")
        return name

    def system_service(number, pc):
        """x64's syscall, from the program's own code (direct) or from
        inside ntdll's stub (indirect): the arguments are where the stub's
        caller put them - r10 for the first, as the stub moves it there -
        and after it rcx holds the return address, r11 the flags, as the
        CPU leaves them."""
        from unicorn.x86_const import (
            UC_X86_REG_EFLAGS,
            UC_X86_REG_R10,
            UC_X86_REG_R11,
            UC_X86_REG_RCX,
        )
        how = "indirect" if module_low <= pc < module_high else "direct"
        name = system_call_named(number, pc, how)
        if name is None:
            return False
        after = pc + 2
        uc.reg_write(UC_X86_REG_RCX, uc.reg_read(UC_X86_REG_R10))
        serve(uc, name, modules.stub_name(arch, name), machine_run)
        if state["status"] is Status.IMPORT_WITHOUT_STUB:
            state["status"] = Status.SYSTEM_CALL
            state["detail"] = f"{how} system call {name} ({number:#x}) at {pc:#x}"
        uc.reg_write(UC_X86_REG_RCX, after)
        uc.reg_write(UC_X86_REG_R11, uc.reg_read(UC_X86_REG_EFLAGS))
        return True

    def wow64_system_call(uc):
        """32-bit: a call into WOW64's transition (world.wow64_transition),
        from ntdll's stub or the program's own: eax the number, the stub's
        return address on top, its caller's above with the arguments. Served
        as the function the number names; then back to the stub, whose ret
        pops the arguments."""
        sp = uc.reg_read(UC_X86_REG_RSP)
        back = int.from_bytes(uc.mem_read(sp, 4), "little")
        number = uc.reg_read(UC_X86_REG_RAX) & 0xFFFF_FFFF
        site = world.call_site(lambda a, n: bytes(uc.mem_read(a, n)), back)
        how = "indirect" if module_low <= site < module_high else "direct"
        name = system_call_named(number, site, how)
        if name is None:
            seen.add(site, world.SYSCALL, f"system call {number:#x}")
            state["status"] = Status.SYSTEM_CALL
            state["detail"] = f"system call {number:#x} through WOW64 at {site:#x}"
            uc.emu_stop()
            return
        # The stub's caller's frame, as at a call: its return address on top.
        uc.reg_write(UC_X86_REG_RSP, sp + 4)
        serve(uc, name, modules.stub_name(arch, name), machine_run)
        if state["status"] is Status.IMPORT_WITHOUT_STUB:
            state["status"] = Status.SYSTEM_CALL
            state["detail"] = (f"{how} system call {name} ({number:#x}) "
                               f"through WOW64 at {site:#x}")
        if state["status"] is None and not state.get("raise"):
            # Back into the stub, as the transition's return would: its
            # own ret pops the arguments.
            uc.reg_write(UC_X86_REG_RIP, back)

    uc.hook_add(UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED
                | UC_HOOK_MEM_FETCH_UNMAPPED, on_unmapped)
    uc.hook_add(UC_HOOK_MEM_WRITE, on_write)
    uc.hook_add(UC_HOOK_CODE, on_code)

    def privileged(uc, port, size, *rest):
        # in and out read and write hardware ports. A user-mode Windows
        # process may not execute them - the CPU raises a privileged
        # instruction exception - but Unicorn runs them and makes up a value,
        # so two builds of one function disagreed over it (docs/equivalence.md,
        # E10). The harness does not do what a real process cannot (F48).
        if state["status"] is None:
            which = "out" if len(rest) == 2 else "in"
            state["status"] = Status.FAULT
            state["detail"] = (f"privileged instruction ({which}, port {port:#x}): "
                               "a user-mode process faults here")
        uc.emu_stop()
        return 0

    uc.hook_add(UC_HOOK_INSN, privileged, None, 1, 0, UC_X86_INS_IN)
    uc.hook_add(UC_HOOK_INSN, privileged, None, 1, 0, UC_X86_INS_OUT)
    _hook_world(uc, arch, lay, state, seen, clock, ldr_fields, arena,
                program_elsewhere, variant, system_service)
    if TRACE_BLOCKS.get():
        blocks = state["blocks"] = []

        def on_block(uc_, address, size, _):
            if len(blocks) < BLOCK_TRACE_LIMIT:
                blocks.append(address)
        uc.hook_add(UC_HOOK_BLOCK, on_block)

    def watched_read(uc, access, address, size, value, user_data):
        if state["read_watched"] is None:
            state["read_watched"] = address

    for start, end in watch_reads:
        # Unicorn's range is inclusive at both ends.
        uc.hook_add(UC_HOOK_MEM_READ, watched_read, None, start, end - 1)

    def binary_data(uc, access, address, size, value, user_data):
        # The binary's own data, touched from a K run: weak (WithCallees).
        state["read_invented"] = True

    for start, end in getattr(loader, "guarded", ()):
        uc.hook_add(UC_HOOK_MEM_READ | UC_HOOK_MEM_WRITE, binary_data, None,
                    start, end - 1)

    def dispatch():
        """Raise the pending exception, or carry on after a handler
        returned; where execution goes next, or None with the run's status
        set when nothing handles it."""
        from elenchus.emulation.exceptions import NAMES, Declined
        raising = arena.state["exceptions"]
        before = (state["status"], state["detail"])
        try:
            if state.pop("handler_returned", False):
                target = raising.returned(uc)
            else:
                pending = state.pop("raise")
                if pending[0] == "unwind":
                    # x86's RtlUnwind (exceptions.Dispatcher.unwind_seh).
                    target = raising.unwind_seh(uc, *pending[1:])
                else:
                    state["last_raise"] = pending
                    target = raising.raise_(uc, *pending[:5],
                                            sp_after=pending[5])
        except Declined as declined:
            state["status"] = Status.EXCEPTION
            state["detail"] = str(declined)
            return None
        if target is None:
            code, address = state["last_raise"][0], state["last_raise"][1]
            if before[0] is not None:
                # A fault nothing took: it stands as the fault it was.
                state["status"], state["detail"] = before
            else:
                state["status"] = Status.EXCEPTION
                state["detail"] = (f"unhandled "
                                   f"{NAMES.get(code, hex(code))} at "
                                   f"{address:#x}")
            return None
        state["status"], state["detail"] = None, ""
        return target

    def execute(call_address, call_placement, call_args):
        """Run one call to its return, and say how it ended.

        Returns None on a clean return, or a Status. Used for the chained
        initialiser and for the function under test, so both are subject to
        the same budget, timeout and hooks.
        """
        frame(call_placement, call_args)
        entry = call_address
        while True:
            # The budget belongs to the call, not to a segment of it: a forced
            # branch splits one call into several emu_start calls, and each
            # must not hand the function a fresh allowance.
            remaining = budget - state["count"]
            if remaining <= 0:
                return Status.BUDGET_EXHAUSTED
             # Each segment gets the whole allowance, as Unicorn's own timeout
            # gave it; the code hook enforces it (F44).
            state["deadline"] = time.monotonic() + timeout_us / 1_000_000
            try:
                uc.emu_start(entry, arch.sentinel, count=remaining)
            except UcError as error:
                if error.errno == UC_ERR_INSN_INVALID and not state.get("raise"):
                    raising = arena.state["exceptions"]
                    pc = uc.reg_read(UC_X86_REG_RIP)
                    if raising.has_handlers(uc, pc):
                        from elenchus.emulation.exceptions import (
                            ILLEGAL_INSTRUCTION,
                        )
                        state["raise"] = (ILLEGAL_INSTRUCTION, pc, pc, (), 0,
                                          None)
                if not state.get("raise"):
                    if state["status"] is None and not state["detail"]:
                        state["detail"] = _trap_detail(uc)
                    return state["status"] or Status.FAULT
            if state.get("raise") or state.get("handler_returned"):
                # An exception raised, or a handler returned (exceptions.py):
                # on to wherever dispatch sends execution next.
                target = dispatch()
                if target is None:
                    return state["status"]
                entry = target
                continue
            if state["status"] is not None:
                return state["status"]
            if state["resume_at"] is not None:
                # A branch was forced: carry on from where it was sent. The
                # jump itself never executed, which is the point.
                entry = state["resume_at"]
                state["resume_at"] = None
                state["pending"] = None
                continue
            if uc.reg_read(UC_X86_REG_RIP) != arch.sentinel:
                return (Status.BUDGET_EXHAUSTED if state["count"] >= budget
                        else Status.TIMED_OUT)
            return None

    call_args = args
    if prepare is not None:
        # The initialiser runs first, in this same emulator, so the context
        # the function under test receives is one the library built rather
        # than bytes we invented (docs/verifier.md, constructor chains). Each
        # version runs its own initialiser, so a context that holds a pointer
        # into its own binary stays valid.
        #
        # Two shapes: an in-place initialiser fills the buffer the function
        # will be given, and the arguments stand; a constructor returns the
        # context it built, and that return value becomes the function's first
        # argument, because the buffer we would have passed is not the context
        # it made.
        prepare_address, prepare_placement, prepare_args = prepare[:3]
        context_from_return = len(prepare) > 3 and prepare[3]
        failure = execute(prepare_address, prepare_placement, prepare_args)
        if failure is not None:
            # A half-built context is not a context: abandon the chain rather
            # than test the function on it.
            return Outcome(Status.CHAIN_FAILED, arch=arch,
                           detail=f"initialiser: {failure.value}"
                                  f"{': ' + state['detail'] if state['detail'] else ''}",
                           instructions=state["count"])
        if context_from_return:
            context = uc.reg_read(UC_X86_REG_RAX)
            if context == 0:
                # The constructor failed - out of memory, bad arguments - and
                # a null context is not one to test on.
                return Outcome(Status.CHAIN_FAILED, arch=arch,
                               detail="the constructor returned null",
                               instructions=state["count"])
            call_args = [context] + list(args[1:])
        # What the initialiser wrote is setup, not the function's effect.
        written.clear()
        state["status"] = None
        state["detail"] = ""
        # Nor are its calls, its first wild touch or its allocations. (Its
        # write_ranges, partial_writes and read_invented are not reset here;
        # that changes verdicts, and is measured on its own - the census
        # protocol in docs/verifier.md.)
        state["calls"].clear()
        state["calls_overflow"] = False
        state["first_wild"] = None
        state["arena_from"] = arena.next

    failure = execute(address, placement, call_args)
    if failure is not None:
        return Outcome(failure, arch=arch, detail=state["detail"],
                       instructions=state["count"])

    writes = {page: bytes(uc.mem_read(page, PAGE)) for page in sorted(written)}
    ret = placement.ret
    if arch.bits == 64:
        ret_int, ret_float = uc.reg_read(UC_X86_REG_RAX), _read_xmm0_low(uc)
    else:
        # 32-bit: an integer in EAX, a 64-bit one in EDX:EAX; a float in
        # x87's ST0. Only what the type defines is read.
        ret_int = uc.reg_read(UC_X86_REG_RAX)
        if ret.kind == "int" and ret.size == 8:
            ret_int |= uc.reg_read(UC_X86_REG_RDX) << 32
        ret_float = (_read_st0_bits(uc, ret.size) if ret.kind == "float"
                     else 0)
    return Outcome(Status.COMPLETED,
                   arch=arch,
                   ret_int=ret_int,
                   ret_float_bits=ret_float,
                   instructions=state["count"],
                   writes=writes,
                   globals=tuple(bytes(uc.mem_read(a, n))
                                 for a, n in globals_out),
                   ret_pointee=_pointee(uc, loader, ret_int,
                                        read_return))
