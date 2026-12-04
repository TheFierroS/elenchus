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

import re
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


# How each decompiler names a function by its address (EQ18).
_CALLEE = {"ghidra": re.compile(r"\b(FUN_([0-9A-Fa-f]{6,16}))\b"),
           "hexrays": re.compile(r"\b(sub_([0-9A-Fa-f]{6,16}))\b")}


def callees(source: str, name: str, function: str | None = None) -> dict:
    """The binary's functions the claim calls by their address and does not
    define or declare: {name: address}. The claim's own function is never
    one."""
    pattern = _CALLEE.get(name)
    if pattern is None:
        return {}
    found = {}
    for m in pattern.finditer(source):
        callee = m.group(1)
        if callee == function or callee in found or _declared(source, callee):
            continue
        found[callee] = int(m.group(2), 16)
    return found


# Words that may stand before a call and are not a type.
_NOT_TYPES = {"return", "else", "case", "sizeof", "do", "goto"}


def _declared(source: str, callee: str) -> bool:
    """Whether a type name stands right before callee( - a definition or a
    prototype, which make it the claim's own."""
    for m in re.finditer(rf"\b([A-Za-z_]\w*)[\s*]*\b{callee}\s*\(", source):
        if m.group(1) not in _NOT_TYPES:
            return True
    return False


def prepare(source: str, name: str, function: str | None = None) -> str:
    """The claim as it is compiled: the dialect's header, then the claim,
    numbered from its own first line in a unit still called claim.c.

    Each of the binary's functions the claim calls by address becomes a
    call to that address (EQ18): K's run maps the binary beside it."""
    text = header(name)
    if not text:
        return source
    calls = "".join(f"#define {callee} ((elenchus_code *){address:#x}ULL)\n"
                    for callee, address in sorted(callees(source, name,
                                                          function).items()))
    return f'{text}\n{calls}#line 1 "claim.c"\n{source}'
