"""A binary's file-scope variables, read and set (docs/equivalence.md, EQ7).

global_variables reads each variable's address, size and whether every
byte of it is a value; run sets variables before the call and reports them
after it. They need MinGW; the run needs unicorn.
"""

import shutil

import pytest

from elenchus.claims.reference import COMPILER, compile_source
from elenchus.corpus.dwarf import global_variables

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")

GLOBALS = ("int counter; int limit; long wide = 5; char name[10];\n"
           "int grid[2][3]; struct pair { char c; int i; } pair;\n"
           "int *where; double ratio; extern int elsewhere[];\n"
           "void bump(int x) { if (counter < limit) counter += x; }\n"
           "int touch(int i) { return wide + name[i] + grid[1][i] + pair.i\n"
           "    + *where + (int) ratio; }\n")


def test_variables_are_read_with_their_size_and_whether_they_are_plain(tmp_path):
    path, _, _ = compile_source(GLOBALS, "O0", tmp_path)
    found = global_variables(path, "claim.c")
    sizes = {name: (v.size, v.plain, v.element) for name, v in found.items()}
    assert sizes["counter"] == (4, True, 4)
    assert sizes["wide"] == (4, True, 4)            # long is 4 bytes on Windows
    assert sizes["name"] == (10, True, 1)
    assert sizes["grid"] == (24, True, 4)
    assert sizes["pair"] == (8, False, 0)           # padding: not plain
    assert sizes["where"] == (8, True, 8)
    assert sizes["ratio"] == (8, True, 8)
    assert "elsewhere" not in found                 # declared, not defined


def test_a_run_starts_from_the_variables_it_is_given_and_reports_them(tmp_path):
    pytest.importorskip("unicorn")
    from elenchus.claims.reference import build_reference
    from elenchus.emulation.abi import placement
    from elenchus.emulation.harness import Loader, run

    k = build_reference(GLOBALS, "bump", cache=tmp_path)
    found = global_variables(k.path, "claim.c")
    counter, limit = found["counter"].address, found["limit"].address
    outcome = run(Loader(k.path), k.address, placement(k.abi), [5],
                  budget=5000,
                  globals_in=((counter, (1).to_bytes(4, "little")),
                              (limit, (9).to_bytes(4, "little"))),
                  globals_out=((counter, 4), (limit, 4)))
    assert outcome.globals == ((6).to_bytes(4, "little"),
                               (9).to_bytes(4, "little"))

