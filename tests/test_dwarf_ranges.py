"""Functions split into hot and cold parts (docs/equivalence.md, EQ2).

From -O2 GCC can move a function's unlikely paths into a .cold part; its
debug information then gives address ranges and no start address. These
tests build such functions and check that ground_truth finds them, at the
address the symbol table gives. They need MinGW.
"""

import shutil
import subprocess

import pytest

from elenchus.claims.reference import COMPILER, compile_source
from elenchus.corpus.dwarf import ground_truth

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")

# An unlikely path to abort: GCC puts it in mix.cold at -O2.
SPLIT = ("#include <stdlib.h>\n"
         "int mix(int a, int b) {\n"
         "    if (__builtin_expect(a == 12345, 0)) abort();\n"
         "    return (a << 3) ^ (b * 7); }\n"
         "int plain(int a) { return a + 1; }\n")


def symbols(path):
    out = subprocess.run(["x86_64-w64-mingw32-nm", str(path)], capture_output=True,
                         text=True, check=True).stdout
    return {line.split()[2]: int(line.split()[0], 16)
            for line in out.splitlines() if len(line.split()) == 3}


@pytest.mark.parametrize("level", ["O2", "O3"])
def test_a_split_function_is_found_at_its_entry(tmp_path, level):
    path, _, _ = compile_source(SPLIT, level, tmp_path,
                                flags=("-g", "-shared", "-fkeep-static-functions"))
    table = symbols(path)
    assert "mix.cold" in table                     # it really was split
    found = {f.name: f.address for f in ground_truth(path, unit="claim.c")}
    assert found["mix"] == table["mix"]
    assert found["plain"] == table["plain"]


def test_a_split_function_is_in_v0es_population(tmp_path):
    from elenchus.claims.v0e import build_q

    builds = build_q(SPLIT, "mix", tmp_path)
    assert set(builds) == {"O0", "O1", "O2", "O3"}
    assert builds["O2"][2] == "int mix(int, int)"
