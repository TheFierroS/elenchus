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
)
