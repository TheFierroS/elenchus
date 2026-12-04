"""Targets: everything that ties the verifier to one kind of binary.

docs/equivalence.md, "Targets". A target is a binary format, an
architecture, a calling convention, an address-space policy, a C runtime
and the toolchain that builds the claim's reference for it. Everything
else - the comparison, the inputs, the claim's rules, the certificate -
is the same for every target and asks the target for these parts by name.

Rules (docs/equivalence.md): every certificate names its target; one
module per target; and a target enters only with its own V0 and R0, since
a new loader, convention or runtime is a new way to refute a true claim.
v1 has one target, pe-x86_64-win64.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from elenchus.emulation.arch import X64, Arch


class UnknownTarget(ValueError):
    """A target name this version of Elenchus does not implement."""


@dataclass(frozen=True)
class Target:
    """One kind of binary, and how the verifier works with it.

    name is what certificates record. The rest are the parts that differ
    from one kind of binary to the next:

    compiler, library_flags, library_suffix - how a claim becomes a
        library of this kind: K, and in measurement Q, are built with
        compiler, linked with library_flags, written as *library_suffix.
    load(path) - the binary, parsed and ready to map into an emulator.
    placement(abi) - where a signature's arguments and return value live
        under the calling convention; raises Undecidable when it cannot say.
    stubs - the C runtime's functions, by import, as the harness calls them.
    functions(path, unit) / variables(path, unit) - the debug information's
        functions and file-scope variables.
    user_space_end - the first address a user-mode access faults at.
    """

    name: str
    compiler: str
    library_flags: tuple[str, ...]
    library_suffix: str
    load: Callable
    placement: Callable
    stubs: Callable
    functions: Callable
    variables: Callable
    user_space_end: int
    # The address space a run lays out (elenchus/emulation/arch.py).
    arch: Arch = X64


DEFAULT = "pe-x86_64-win64"


def get(name: str = DEFAULT) -> Target:
    """The target called name."""
    if name == "pe-x86_64-win64":
        from elenchus.targets.pe_x86_64_win64 import TARGET
        return TARGET
    if name == "pe-x86-win32":
        from elenchus.targets.pe_x86_win32 import TARGET
        return TARGET
    raise UnknownTarget(
        f"unknown target {name!r}; this version implements {', '.join(NAMES)}")


NAMES = (DEFAULT, "pe-x86-win32")


def for_binary(path) -> str:
    """The target a binary is, by its PE header's machine."""
    import pefile
    try:
        machine = pefile.PE(str(path), fast_load=True).FILE_HEADER.Machine
    except (OSError, pefile.PEFormatError):
        return DEFAULT        # not a PE here: the caller says what is wrong
    return {0x8664: DEFAULT, 0x14C: "pe-x86-win32"}.get(machine, DEFAULT)
