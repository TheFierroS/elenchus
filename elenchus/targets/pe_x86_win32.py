"""pe-x86-win32: 32-bit Windows PE, the cdecl calling convention (C8).

The second target. Its parts beside the first's:

| part | where |
|---|---|
| format | `harness.Loader` reads PE32 as it reads PE32+; the machine picks the arch |
| architecture | 32-bit x86 in Unicorn (`arch.X86`): everything below 2 GiB |
| calling convention | cdecl (`abi.placement_cdecl`): EAX, EDX:EAX, ST0 |
| runtime | the same C runtime stubs, reading their arguments from the stack |
| toolchain | `i686-w64-mingw32-gcc`, a DLL exporting nothing, SSE2 arithmetic |
| debug information | DWARF in PE sections (`corpus/dwarf.py`), 4-byte pointers |

SSE2 arithmetic (-msse2 -mfpmath=sse): x87 keeps intermediates in 80 bits
and rounds them when it stores, which -O0 does at every statement and -O2
at its own choosing, so two builds of one source can disagree on a float in
its last bits - not a difference of the functions. MSVC has compiled 32-bit
code for SSE2 by default since 2012. A float still comes back in ST0, as
the convention says.

stdcall, fastcall and thiscall are not here yet: a function declared so is
called as cdecl, and its own `ret n` would pop what the harness never
pushed. They come with the Windows API layer (C9), which needs stdcall.
"""

from __future__ import annotations

from elenchus.emulation.arch import X86
from elenchus.targets import Target
from elenchus.targets.pe_x86_64_win64 import (
    _functions,
    _load,
    _stubs,
    _variables,
)


def _placement(abi):
    from elenchus.emulation.abi import placement_cdecl
    return placement_cdecl(abi)


TARGET = Target(
    name="pe-x86-win32",
    compiler="i686-w64-mingw32-gcc",
    library_flags=("-shared", "-Wl,--exclude-all-symbols",
                   "-msse2", "-mfpmath=sse"),
    library_suffix=".dll",
    load=_load,
    placement=_placement,
    stubs=_stubs,
    functions=_functions,
    variables=_variables,
    user_space_end=X86.user_space_end,
    arch=X86,
)
