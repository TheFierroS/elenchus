"""pe-x86_64-win64: 64-bit Windows PE, the Win64 calling convention.

The target v1 ships (docs/equivalence.md, "Targets"). Its parts already
existed before there were targets, and live where they were written:

| part | where |
|---|---|
| format | `harness.Loader`: PE sections, relocations, imports (F47) |
| architecture | x86-64 in Unicorn, `harness.run` |
| calling convention | Win64, `abi.placement` |
| address space | user space ends at 2**47 (`harness.USER_SPACE_END`, F48) |
| runtime | the MinGW / MSVC C runtime, by import name (`stubs.resolver`) |
| toolchain | `x86_64-w64-mingw32-gcc`, a DLL exporting nothing |
| debug information | DWARF in PE sections (`corpus/dwarf.py`) |

This module only names them; it changes none of them. The next target
(32-bit PE, docs/roadmap.md stage 2) brings its own loader, convention and
stubs here, and the harness's x86-64 register setup moves behind the same
seam then, when there is a second one to tell it apart from.
"""

from __future__ import annotations

from elenchus.targets import Target


def _load(path):
    from elenchus.emulation.harness import Loader
    return Loader(path)


def _placement(abi):
    from elenchus.emulation.abi import placement
    return placement(abi)


def _stubs(name):
    from elenchus.emulation.stubs import resolver
    return resolver(name)


def _functions(path, unit=None):
    from elenchus.corpus.dwarf import ground_truth
    return ground_truth(path, unit=unit)


def _variables(path, unit=None):
    from elenchus.corpus.dwarf import global_variables
    return global_variables(path, unit)


TARGET = Target(
    name="pe-x86_64-win64",
    compiler="x86_64-w64-mingw32-gcc",
    # A DLL with nothing exported: the function is found by its debug
    # information, never by name in an export table.
    library_flags=("-shared", "-Wl,--exclude-all-symbols"),
    library_suffix=".dll",
    load=_load,
    placement=_placement,
    stubs=_stubs,
    functions=_functions,
    variables=_variables,
    user_space_end=0x0000_8000_0000_0000,
)
