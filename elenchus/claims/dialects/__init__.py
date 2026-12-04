"""Claims in a decompiler's C (docs/equivalence.md, EQ15).

A decompiler prints C of its own: Ghidra's `undefined4` and `CONCAT44`,
Hex-Rays' `_DWORD` and `LODWORD`. Pasted as a claim, none of it compiles.
A dialect is a header that defines those names, put in front of the claim,
and the build rules that read the claim the way its author meant it:

- `c` - the claim is C, as before; nothing is added.
- `ghidra` - Ghidra's types and helper operations.
- `hexrays` - Hex-Rays' types and helper macros.

A decompiler's arithmetic is the machine's: its `int` wraps, and it reads
one type through a pointer to another without regard to C's aliasing. So
the decompiler dialects also build K with -fwrapv and -fno-strict-aliasing
- which is what EQ3 asked: under -fwrapv a signed overflow is defined, and
E6 no longer makes such an input inconclusive.

The headers are written for Elenchus from the decompilers' documented
behaviour; neither copies the decompiler's own files.
"""

from __future__ import annotations

from importlib.resources import files

NAMES = ("c", "ghidra", "hexrays")
DEFAULT = "c"

# How a decompiler's claim is built, on top of K's own flags.
FLAGS = {
    "c": (),
    "ghidra": ("-fwrapv", "-fno-strict-aliasing"),
    "hexrays": ("-fwrapv", "-fno-strict-aliasing"),
}


class UnknownDialect(ValueError):
    """A dialect name this version does not know."""


def header(name: str) -> str:
    """The text put in front of a claim written in dialect name."""
    if name not in NAMES:
        raise UnknownDialect(
            f"unknown dialect {name!r}; known: {', '.join(NAMES)}")
    if name == "c":
        return ""
    return files(__package__).joinpath(f"{name}.h").read_text()


def prepare(source: str, name: str) -> str:
    """The claim as it is compiled: the dialect's header, then the claim,
    numbered from its own first line in a unit still called claim.c."""
    text = header(name)
    if not text:
        return source
    return f'{text}\n#line 1 "claim.c"\n{source}'
