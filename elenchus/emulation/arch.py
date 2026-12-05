"""The address space a run lays out, by architecture.

Every run maps the same things: the binary's image, a stack, a sentinel
return address, a page of import traps, a region for the input buffers and
one for the allocator's blocks, all below the end of user space and above
a null guard left unmapped. Where each goes depends on how many bits an
address has: on x86-64 they sit far above any image (the stack near 2**47),
on 32-bit x86 everything has to fit below 2 GiB.

X64's values are the ones the harness has always used (docs/verifier.md);
they are only gathered here, so a second architecture can bring its own
(docs/roadmap.md, stage 2, C8). Nothing reads an address constant for an
architecture other than through one of these.
"""

from __future__ import annotations

from dataclasses import dataclass

WORLD_SIZE = 0x1_0000     # world.WORLD_SIZE; here so arch imports nothing
# KUSER_SHARED_DATA: one read-only page every Windows process has at this
# address, 32-bit and 64-bit alike (world.kuser_image).
KUSER_SHARED_DATA = 0x7FFE_0000


@dataclass(frozen=True)
class Arch:
    name: str
    bits: int                 # 64 or 32
    stack_top: int
    stack_size: int
    sentinel: int             # the return address the call is given
    trap_base: int            # the first import's trap
    null_guard: int           # below this nothing is mapped
    user_space_end: int       # an access at or above it faults
    input_base: int           # the input buffers' region
    input_end: int
    buffer_stride: int        # one buffer per stride
    arena_base: int           # the allocator's region
    arena_end: int
    fill_bits: int            # a fill word is below 2**fill_bits
    # Where the system DLLs a program asks for by name are said to be
    # loaded (GetModuleHandle, LoadLibrary; elenchus/emulation/winapi.py).
    module_base: int = 0
    # The thread's TEB, its process's PEB and heap header, and on 32-bit
    # the GDT fs is read through (elenchus/emulation/world.py).
    world_base: int = 0

    @property
    def word(self) -> int:
        """Bytes in a pointer."""
        return self.bits // 8

    @property
    def word_mask(self) -> int:
        return (1 << self.bits) - 1

    @property
    def fill_mask(self) -> int:
        return (1 << self.fill_bits) - 1

    @property
    def uc_mode(self) -> int:
        """Unicorn's mode for this architecture."""
        from unicorn import UC_MODE_32, UC_MODE_64
        return UC_MODE_64 if self.bits == 64 else UC_MODE_32

    def regions(self) -> tuple:
        """Every range a run maps for itself, as (start, end)."""
        return ((0, self.null_guard),
                (self.input_base, self.input_end),
                (self.arena_base, self.arena_end),
                (self.stack_top - self.stack_size, self.stack_top),
                (self.world_base, self.world_base + WORLD_SIZE),
                (KUSER_SHARED_DATA, KUSER_SHARED_DATA + 0x1000))

    def clashes(self, base: int, size: int) -> bool:
        """Whether an image at base would overlap a region of the run's, or
        reach past user space."""
        return (base + size > self.user_space_end
                or any(start < base + size and base < end
                       for start, end in self.regions()))


X64 = Arch(
    name="x86_64",
    bits=64,
    stack_top=0x0000_7FF0_0000_0000,
    stack_size=0x0010_0000,              # 1 MiB
    sentinel=0x0000_0000_0000_1000,
    trap_base=0x0000_0000_0000_2000,
    null_guard=0x1_0000,
    user_space_end=0x0000_8000_0000_0000,   # 128 TiB
    input_base=0x0000_2000_0000_0000,
    input_end=0x0000_2000_1000_0000,     # 256 MiB of buffer space
    buffer_stride=0x0010_0000,           # 1 MiB apart
    arena_base=0x0000_3000_0000_0000,
    arena_end=0x0000_3000_1000_0000,     # 256 MiB
    # Below user space's end, so a fill word read as a pointer leads where
    # a process could map (EQ5, F48).
    fill_bits=47,
    module_base=0x0000_7FF8_0000_0000,   # above the stack, below 2**47
    world_base=0x0000_7FF7_0000_0000,    # between the stack and the DLLs
)


# 32-bit x86: everything below 2 GiB, the end of a 32-bit Windows process's
# user space without /LARGEADDRESSAWARE. MinGW puts a DLL between 0x6000_0000
# and 0x7000_0000 by default and an executable at 0x40_0000; the regions sit
# clear of both, and a binary that overlaps one is declined, never run over
# it (Arch.clashes).
X86 = Arch(
    name="x86",
    bits=32,
    stack_top=0x7FF0_0000,
    stack_size=0x0010_0000,              # 1 MiB
    sentinel=0x1000,
    trap_base=0x2000,
    null_guard=0x1_0000,
    user_space_end=0x8000_0000,          # 2 GiB
    input_base=0x2000_0000,
    input_end=0x3000_0000,               # 256 MiB of buffer space
    buffer_stride=0x0010_0000,
    arena_base=0x3000_0000,
    arena_end=0x4000_0000,
    # A fill word read as a pointer leads below 2 GiB, where a process
    # could map, as X64's leads below 2**47.
    fill_bits=31,
    module_base=0x7700_0000,             # where Windows puts system DLLs
    # Where 32-bit Windows put the PEB and TEBs before randomising them.
    world_base=0x7FFD_0000,
)

# By the PE header's Machine field.
BY_MACHINE = {0x8664: X64, 0x14C: X86}
