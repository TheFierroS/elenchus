"""Tests for mutants (elenchus/claims/mutants.py)."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("pycparser")

from elenchus.claims.mutants import (  # noqa: E402
    CannotMutate,
    mutants,
    parse,
    regenerate,
    sites,
)
from elenchus.claims.reference import COMPILER, build_reference  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")

FIXTURES = Path(__file__).parent / "fixtures" / "emulation"


def changes(source, function):
    return [(operator, change.split(" (line")[0])
            for _, operator, _, change in sites(source, function)]


def test_every_relational_operator_can_become_each_other_one():
    found = changes("int f(int a, int b) { return a < b; }\n", "f")
    assert found == [("relational", f"'<' -> {o!r}")
                     for o in ("<=", ">", ">=", "==", "!=")]


def test_arithmetic_logical_and_constant_sites():
    source = "int f(int a, int b) { return (a + 2) * b && (a << 1); }\n"
    found = set(changes(source, "f"))
    assert ("arithmetic", "'+' -> '-'") in found
    assert ("arithmetic", "'*' -> '/'") in found
    assert ("arithmetic", "'<<' -> '>>'") in found
    assert ("logical", "'&&' -> '||'") in found
    assert {("constant", "'2' -> '3'"), ("constant", "'2' -> '1'"),
            ("constant", "'1' -> '2'"), ("constant", "'1' -> '0'")} <= found


def test_a_literal_keeps_its_base_and_suffix():
    found = changes("unsigned f(void) { return 0x1fU; }\n", "f")
    assert found == [("constant", "'0x1fU' -> '0x20U'"),
                     ("constant", "'0x1fU' -> '0x1eU'")]


def test_zero_is_not_moved_below_zero():
    assert changes("int f(void) { return 0; }\n", "f") == [("constant", "'0' -> '1'")]


def test_arrows_strings_and_shifts_are_not_operators_to_mutate():
    source = ("struct s { int x; };\n"
              "int f(struct s *p) { const char *t = \"a<b-c\"; return p->x; }\n")
    assert [op for op, _ in changes(source, "f")] == []


def test_locals_may_lose_their_sign_but_parameters_never_do():
    source = "int f(int a) { int t = a; long u = t; return u; }\n"
    found = changes(source, "f")
    assert ("signedness", "'int' -> 'unsigned int'") in found
    assert ("signedness", "'long' -> 'unsigned long'") in found
    assert len([c for c in found if c[0] == "signedness"]) == 2


def test_only_the_claimed_function_is_mutated():
    source = "int g(int a) { return a + 1; }\nint f(int a) { return a; }\n"
    with pytest.raises(CannotMutate, match="no site"):
        mutants(source, "f")


def test_a_round_trip_through_the_tree_builds_with_the_same_signature(tmp_path):
    source = ("#define K 3\ntypedef unsigned u32;\n"
              "u32 f(u32 a, int b) { /* comment */ return a * K + (u32)b; }\n")
    again = regenerate(parse(source))
    assert "#define" not in again and "comment" not in again
    original = build_reference(source, "f", cache=tmp_path)
    regenerated = build_reference(again, "f", cache=tmp_path)
    assert regenerated.signature == original.signature


def test_mutants_are_deterministic_keep_the_signature_and_differ(tmp_path):
    source = "int f(int a, int b) { int t = a - b; return t < 4 ? t * 2 : t; }\n"
    first = mutants(source, "f", count=3, seed=1)
    assert first == mutants(source, "f", count=3, seed=1)
    assert first != mutants(source, "f", count=3, seed=2)
    assert len(first) == 3
    plain = regenerate(parse(source))
    signature = build_reference(source, "f", cache=tmp_path).signature
    for m in first:
        assert m.source != plain
        assert build_reference(m.source, "f", cache=tmp_path).signature == signature


def test_fewer_sites_than_asked_gives_every_site():
    assert len(mutants("int f(int a) { return a + 1; }\n", "f", count=10)) == 3


def test_a_gcc_extension_pycparser_cannot_read_does_not_parse():
    source = "int f(int a) { __typeof__(a) t = a; return t + 1; }\n"
    with pytest.raises(CannotMutate, match="does not parse"):
        mutants(source, "f")


def test_a_used_static_function_is_mutated_without_its_attribute(tmp_path):
    # AnghaBench's form for every static function.
    source = "__attribute__((used)) static int f(int a) { return a + 1; }\n"
    made = mutants(source, "f")
    assert made and all("__attribute__" not in m.source for m in made)
    assert build_reference(made[0].source, "f", cache=tmp_path).signature == "int f(int)"


def test_an_attribute_that_may_change_layout_leaves_the_source_unmutated():
    source = ("struct s { char c; int x; } __attribute__((aligned(16)));\n"
              "int f(struct s *p) { return p->x + 1; }\n")
    with pytest.raises(CannotMutate, match="attribute"):
        mutants(source, "f")


def test_every_mutant_of_the_fixtures_add3_is_refuted(tmp_path):
    # cases.c: int add3(int a, int b, int c) { return a * 3 + b - c; }
    pytest.importorskip("unicorn")
    from elenchus.claims.verify import verify_equivalence
    from elenchus.corpus.dwarf import ground_truth

    q = FIXTURES / "cases_O3.dll"
    address = next(f.address for f in ground_truth(q) if f.name == "add3")
    source = "int add3(int a, int b, int c) { return a * 3 + b - c; }\n"
    made = mutants(source, "add3", count=10)
    assert len(made) == 5        # * + - and the constant up and down
    for m in made:
        cert = verify_equivalence(q, address, m.source, "add3", cache=tmp_path)
        assert cert["verdict"] == "refuted", m.change
