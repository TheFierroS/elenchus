"""Tests for EQ8: what a returned pointer points at, and doing nothing.

docs/equivalence.md, EQ8. A returned pointer into read-only data is read
through its first NUL; both versions doing nothing at all is an
observation. They need MinGW and unicorn.
"""

import shutil

import pytest

pytest.importorskip("unicorn")

from elenchus.claims.reference import COMPILER, build_reference  # noqa: E402
from elenchus.claims.v0e import build_q, variables_by_name  # noqa: E402
from elenchus.claims.verify import verify_equivalence  # noqa: E402
from elenchus.emulation.abi import placement  # noqa: E402
from elenchus.emulation.harness import Loader, run  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")

SOURCE = ('const char *name(int t) {\n'
          '    switch (t) { case 1: return "one"; case 2: return "two"; }\n'
          '    return 0; }\n'
          'void nothing(int x) { (void) x; }\n'
          'int total;\n'
          'void add(int x) { total += x; }\n')


def claim(source, function, cache):
    q = build_q(source, function, cache)
    path, address, _, _ = q["O3"]
    return verify_equivalence(path, address, source, function, cache=cache,
                              variables=variables_by_name(path))


def test_a_returned_string_is_read_through_its_nul(tmp_path):
    k = build_reference(SOURCE, "name", cache=tmp_path)
    loader = Loader(k.path)
    outcome = run(loader, k.address, placement(k.abi), [2], budget=5000,
                  read_return=64)
    assert outcome.ret_pointee == b"two\0"
    unasked = run(loader, k.address, placement(k.abi), [2], budget=5000)
    assert unasked.ret_pointee is None


def test_a_function_returning_strings_survives_on_them(tmp_path):
    cert = claim(SOURCE, "name", tmp_path)
    assert cert["verdict"] == "survived"


def test_an_empty_function_survives_on_doing_nothing(tmp_path):
    """Silent before EQ8: nothing written, nothing returned."""
    assert claim(SOURCE, "nothing", tmp_path)["verdict"] == "survived"


def test_doing_nothing_does_not_save_a_claim_that_does_something(tmp_path):
    """Claiming `add` is empty: the binary changes `total` and the claim
    does not, so the shared variable refutes it."""
    wrong = SOURCE.replace("void add(int x) { total += x; }",
                           "void add(int x) { (void) x; }")
    q = build_q(SOURCE, "add", tmp_path)
    path, address, _, _ = q["O3"]
    cert = verify_equivalence(path, address, wrong, "add", cache=tmp_path,
                              variables=variables_by_name(path))
    assert cert["verdict"] == "refuted"


def test_a_store_into_the_image_is_not_nothing(tmp_path):
    """`add` with no map writes only its own variable, which nothing
    compares - but it did write, so it did not do nothing."""
    k = build_reference(SOURCE, "add", cache=tmp_path)
    outcome = run(Loader(k.path), k.address, placement(k.abi), [2],
                  budget=5000)
    assert outcome.stored
    q = build_q(SOURCE, "add", tmp_path)
    path, address, _, _ = q["O3"]
    empty = SOURCE.replace("void add(int x) { total += x; }",
                           "void add(int x) { (void) x; }")
    cert = verify_equivalence(path, address, empty, "add", cache=tmp_path)
    assert cert["verdict"] == "inconclusive"


def test_nothing_done_on_a_variable_left_unmatched_is_not_credited(tmp_path):
    """The binary does nothing because its own flag is zero; the claim is
    empty. Without a map the flag is the binary's alone, so doing nothing
    is not agreement."""
    source = ("int enabled;\n"
              "int hits;\n"
              "void maybe(int x) { if (enabled) hits += x; }\n")
    q = build_q(source, "maybe", tmp_path)
    path, address, _, _ = q["O3"]
    cert = verify_equivalence(path, address,
                              "void maybe(int x) { (void) x; }\n", "maybe",
                              cache=tmp_path)
    assert cert["verdict"] == "inconclusive"


# R0-E leaves out a neighbour compiled to the same straight-line code (EQ8).


def _o3(source, function, cache):
    from elenchus.claims.measure import _q_at_o3
    path, address, _ = _q_at_o3(source, function, cache)
    return path, address


def test_two_empty_functions_have_the_same_code(tmp_path):
    from elenchus.claims.measure import straight_line_code
    a = _o3("void a(int x) { (void) x; }\n", "a", tmp_path / "a")
    b = _o3("void b(int y) { }\n", "b", tmp_path / "b")
    assert straight_line_code(*a) == straight_line_code(*b) == b"\xc3"


def test_straight_line_arithmetic_is_compared_by_its_bytes(tmp_path):
    from elenchus.claims.measure import straight_line_code
    a = _o3("int a(int x) { return x * 3; }\n", "a", tmp_path / "a")
    b = _o3("int b(int x) { return x + x + x; }\n", "b", tmp_path / "b")
    c = _o3("int c(int x) { return x * 5; }\n", "c", tmp_path / "c")
    assert straight_line_code(*a) == straight_line_code(*b)
    assert straight_line_code(*a) != straight_line_code(*c)


def test_code_that_refers_to_the_image_or_branches_is_not_compared(tmp_path):
    """A RIP-relative operand is an address into each binary's own image,
    and a branch's target is the layout's: the same bytes need not mean the
    same function."""
    from elenchus.claims.measure import straight_line_code
    reads = _o3("int g;\nint a(void) { return g; }\n", "a", tmp_path / "a")
    branches = _o3("int b(int *p) { if (*p) *p = 7; return 0; }\n",
                   "b", tmp_path / "b")
    calls = _o3("int puts(const char *);\nvoid c(void) { puts(\"hi\"); }\n",
                "c", tmp_path / "c")
    assert straight_line_code(*reads) is None
    assert straight_line_code(*branches) is None
    assert straight_line_code(*calls) is None
