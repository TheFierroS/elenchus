"""Tests for EQ7: a claim's variables matched to the binary's.

docs/equivalence.md, EQ7. A variable of the claim that a map ties to one of
the binary's is an input both versions share: set alike before the call,
compared after it. The hand-built tests need nothing; the rest need MinGW
and unicorn.
"""

import shutil
from types import SimpleNamespace

import pytest

from elenchus.claims.reference import COMPILER
from elenchus.emulation.compare import (
    VARIABLE_VALUES,
    SharedVariable,
    _variables_difference,
    _without,
    variable_fill,
)

GLOBALS = ("int counter; int limit; long wide = 5; char name[10];\n"
           "int grid[2][3]; struct pair { char c; int i; } pair;\n"
           "int *where; double ratio; extern int elsewhere[];\n"
           "void bump(int x) { if (counter < limit) counter += x; }\n"
           "int touch(int i) { return wide + name[i] + grid[1][i] + pair.i\n"
           "    + *where + (int) ratio; }\n")
BUMP_WRONG = GLOBALS.replace("counter < limit", "counter <= limit")


def variable(name="v", size=4, element=4):
    return SharedVariable(name, size, q=0x1000, k=0x2000, k_b=0x3000,
                          element=element)


# ------------------------------------------------------- what they start with


def test_a_fill_is_the_same_for_both_versions_and_moves_with_the_variant():
    v = variable(size=12, element=4)
    assert variable_fill(v, 0) == variable_fill(v, 0)
    assert variable_fill(v, 0) != variable_fill(v, 0xA5A5_A5A5)
    assert len(variable_fill(v, 0)) == 12


def test_small_values_rise_and_fall_with_the_variables_place():
    """`counter < limit` and `counter <= limit` part only where the two are
    equal or one above the other; the values make both happen."""
    v = variable()
    equal = VARIABLE_VALUES.index((0, 0))
    rising = VARIABLE_VALUES.index((0, 1))
    falling = VARIABLE_VALUES.index((1, -1))
    assert variable_fill(v, 0, equal, 0) == variable_fill(v, 0, equal, 1)
    assert variable_fill(v, 0, rising, 1) == (1).to_bytes(4, "little")
    assert variable_fill(v, 0, falling, 1) == (0).to_bytes(4, "little")


def test_every_element_of_an_array_takes_the_value():
    v = variable(size=6, element=2)
    index = VARIABLE_VALUES.index((8, 0))
    assert variable_fill(v, 0, index) == b"\x08\x00" * 3


# ------------------------------------------------------- the comparison


def outcome(*contents):
    return SimpleNamespace(globals=tuple(contents))


def test_a_variable_nobody_wrote_is_not_an_observation():
    """It agrees with itself, which says nothing (F34)."""
    v = variable()
    start = variable_fill(v, 0)
    o = outcome(start)
    assert _variables_difference(o, o, o, o, (v,), 0, 0, ()) == (0, [])


def test_a_written_variable_that_agrees_is_counted():
    v = variable()
    o = outcome((7).to_bytes(4, "little"))
    seen, differing = _variables_difference(o, o, o, o, (v,), 0, 0, ())
    assert seen == 4 and differing == []


def test_a_written_variable_that_differs_is_named():
    v = variable()
    q, k = outcome(b"\x07\0\0\0"), outcome(b"\x08\0\0\0")
    _, differing = _variables_difference(q, q, k, k, (v,), 0, 0, ())
    assert differing == ["v"]


def test_a_byte_that_moves_with_the_seed_is_not_compared():
    """Garbage in one version is not held against the claim (F22)."""
    v = variable()
    q_a, q_b = outcome(b"\x07\0\0\0"), outcome(b"\x09\0\0\0")
    k = outcome(b"\x08\0\0\0")
    seen, differing = _variables_difference(q_a, q_b, k, k, (v,), 0, 0, ())
    assert differing == [] and seen == 0     # the whole value, EQ13


def test_an_address_into_an_image_is_not_compared():
    """A variable holding a pointer to another of the binary's variables
    holds an address the two builds lay out differently (F35)."""
    v = variable(size=8, element=8)
    q = outcome((0x1_4000_1000).to_bytes(8, "little"))
    k = outcome((0x2_1000_2000).to_bytes(8, "little"))
    images = ((0x1_4000_0000, 0x1_4001_0000), (0x2_1000_0000, 0x2_1001_0000))
    assert _variables_difference(q, q, k, k, (v,), 0, 0, images) == (0, [])


def test_shared_variables_are_taken_out_of_the_watched_ranges():
    shared = (SharedVariable("a", 4, q=0, k=0x1010, k_b=0),
              SharedVariable("b", 8, q=0, k=0x1020, k_b=0))
    assert _without(((0x1000, 0x1100),), shared, "k") == (
        (0x1000, 0x1010), (0x1014, 0x1020), (0x1028, 0x1100))
    assert _without(((0x1000, 0x1100),), (), "k") == ((0x1000, 0x1100),)


# ------------------------------------------------------- end to end


@pytest.fixture
def bump(tmp_path):
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    q = build_q(GLOBALS, "bump", tmp_path)
    path, address, _, _ = q["O3"]
    return path, address, variables_by_name(path), tmp_path


def test_without_a_map_a_claim_on_variables_stays_silent(bump):
    from elenchus.claims.verify import OWN_DATA_REASON, verify_equivalence
    path, address, _, cache = bump
    cert = verify_equivalence(path, address, GLOBALS, "bump", cache=cache)
    assert cert["verdict"] == "inconclusive"
    assert OWN_DATA_REASON in cert["reason"]
    assert "variables" not in cert["claim"]


def test_with_a_map_the_true_claim_survives_on_its_variables(bump):
    from elenchus.claims.verify import verify_equivalence
    path, address, variables, cache = bump
    cert = verify_equivalence(path, address, GLOBALS, "bump", cache=cache,
                              variables=variables)
    assert cert["verdict"] == "survived"
    assert cert["survival"]["compared_bytes"] > 0
    assert {"counter", "limit"} <= set(cert["reference"]["shared"])
    assert "pair" in cert["reference"]["shared"]         # by its members
    assert cert["claim"]["variables"]["counter"]["size"] == 4


def test_with_a_map_the_wrong_claim_is_refuted_where_they_are_equal(bump):
    from elenchus.claims.verify import verify_equivalence
    path, address, variables, cache = bump
    cert = verify_equivalence(path, address, BUMP_WRONG, "bump", cache=cache,
                              variables=variables)
    assert cert["verdict"] == "refuted"
    assert cert["refutation"]["detail"] == {"variables": ["counter"]}


def test_a_variable_of_another_size_is_not_shared(bump):
    from elenchus.claims.verify import verify_equivalence
    path, address, variables, cache = bump
    variables["limit"] = (variables["limit"][0], 8)
    cert = verify_equivalence(path, address, GLOBALS, "bump", cache=cache,
                              variables=variables)
    assert "counter" in cert["reference"]["shared"]
    assert "limit" not in cert["reference"]["shared"]
    assert cert["verdict"] == "inconclusive"     # limit is still the claim's


def test_a_certificate_with_a_map_replays_unchanged(bump):
    from elenchus.claims.replay import replay
    from elenchus.claims.verify import verify_equivalence
    path, address, variables, cache = bump
    cert = verify_equivalence(path, address, BUMP_WRONG, "bump", cache=cache,
                              variables=variables)
    _, differences = replay(cert, path, cache=cache)
    assert differences == []


def test_the_command_line_takes_the_map(bump, monkeypatch, capsys):
    """`elenchus verify --variable NAME=ADDRESS`, once per variable: how an
    analyst gives the map for a stripped binary."""
    from elenchus.claims.cli import EXIT_REFUTED
    from elenchus.cli import main
    path, address, variables, cache = bump
    monkeypatch.setenv("ELENCHUS_CACHE", str(cache / "cli"))
    source = cache / "wrong.c"
    source.write_text(BUMP_WRONG)
    given = [f"--variable={name}={variables[name][0]:#x}"
             for name in ("counter", "limit")]
    code = main(["verify", str(path), hex(address), "--source", str(source),
                 "--function", "bump", *given])
    assert code == EXIT_REFUTED
    assert "a shared variable differs" in capsys.readouterr().out


def test_a_malformed_variable_is_a_usage_error(bump):
    from elenchus.cli import main
    path, address, _, cache = bump
    with pytest.raises(SystemExit) as stop:
        main(["verify", str(path), hex(address), "--source", "x.c",
              "--function", "bump", "--variable", "counter"])
    assert stop.value.code == 2


# EQ10: a function with no argument to vary still gets its inputs.


def test_vectors_are_repeated_in_turn_up_to_the_count():
    from elenchus.claims.verify import repeated_for_variables
    assert repeated_for_variables([[7]], 3) == [[7], [7], [7]]
    assert repeated_for_variables([[1], [2]], 5) == [[1], [2], [1], [2], [1]]
    assert repeated_for_variables([[1], [2], [3]], 2) == [[1], [2], [3]]
    assert repeated_for_variables([], 4) == []


def test_a_function_of_its_variables_alone_meets_their_small_values(tmp_path):
    """`open_mode` takes only a pointer: one vector of arguments. Before
    EQ10 its variables were only ever the fill, and a wrong claim that
    parts from the binary where a mask is 0 survived (rng_dev_open, read by
    hand in the full R0-E)."""
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    from elenchus.claims.verify import verify_equivalence
    source = ("int READ; int WRITE; int EINVAL;\n"
              "struct f { int mode; };\n"
              "int open_mode(struct f *f) {\n"
              "  if ((f->mode & READ) == 0) return -EINVAL;\n"
              "  if ((f->mode & WRITE) != 0) return -EINVAL;\n"
              "  return 0; }\n")
    wrong = source.replace("(f->mode & READ) == 0", "(f->mode & READ) == 1")
    q = build_q(source, "open_mode", tmp_path)
    path, address, _, _ = q["O3"]
    cert = verify_equivalence(path, address, wrong, "open_mode",
                              cache=tmp_path,
                              variables=variables_by_name(path))
    assert len(cert["results"]) == 9
    assert cert["verdict"] == "refuted"


# EQ13: an address into K's own image, stored by its two builds.

Q_IMAGE = (0x2_6F4D_0000, 0x2_6F4E_0000)
K_IMAGE = (0x3_76B6_0000, 0x3_76B7_0000)
K_B_IMAGE = (0x3_32E6_0000, 0x3_32E7_0000)   # shares a byte with K
IMAGES = (Q_IMAGE, K_IMAGE, K_B_IMAGE)


def test_a_pointer_into_ks_two_images_is_not_compared_byte_by_byte():
    """GetPrompt stores `prompt = ""`: an address into each build's own
    read-only data. K's two builds put it at addresses that agree in some
    bytes and not in others; the agreeing bytes alone differed from Q's,
    and a true claim was refuted as the image bases fell."""
    v = variable(size=8, element=8)
    q = outcome((Q_IMAGE[0] + 0x4000).to_bytes(8, "little"))
    k_a = outcome((K_IMAGE[0] + 0x4000).to_bytes(8, "little"))
    k_b = outcome((K_B_IMAGE[0] + 0x4000).to_bytes(8, "little"))
    seen, differing = _variables_difference(q, q, k_a, k_b, (v,), 0, 0, IMAGES)
    assert differing == [] and seen == 0


def test_a_pointer_written_into_a_buffer_by_ks_two_builds_is_not_compared():
    """Written memory was already safe: a store whose bytes move with the
    seed is garbage whole (_garbage_bytes), so no stable part of it is
    compared. Kept so it stays that way."""
    from elenchus.emulation.abi import Placement, Return
    from elenchus.emulation.harness import Outcome, Status
    page = 0x2000_0000_0000

    def wrote(address):
        content = bytearray(4096)
        content[16:24] = address.to_bytes(8, "little")
        return Outcome(Status.COMPLETED, writes={page: bytes(content)},
                       write_ranges=((page + 16, 8),), stored=True)

    from elenchus.emulation.compare import Verdict, _judge
    void = Placement(args=(), ret=Return("void", 0))
    q = wrote(Q_IMAGE[0] + 0x4000)
    k_a, k_b = wrote(K_IMAGE[0] + 0x4000), wrote(K_B_IMAGE[0] + 0x4000)
    result = _judge(q, q, k_a, k_b, void, IMAGES)
    assert result.verdict is not Verdict.REFUTED


def test_an_element_with_one_byte_that_moved_is_garbage_whole():
    """A 4-byte value whose low byte moves with the seed is not three bytes
    of answer and one of garbage; it is garbage (EQ13)."""
    from elenchus.emulation.compare import _stable_elements
    a = bytes([1, 2, 3, 4, 5, 6, 7, 8])
    b = bytes([9, 2, 3, 4, 5, 6, 7, 8])
    assert _stable_elements(a, b, 4) == {4: 5, 5: 6, 6: 7, 7: 8}
    assert _stable_elements(a, b, 1) == {j: a[j] for j in range(1, 8)}
    assert _stable_elements(a, a, 0) == dict(enumerate(a))


# EQ9: structures shared by their members.

PAIR = SharedVariable("pair", 8, q=0x1000, k=0x2000, k_b=0x3000,
                      leaves=((0, 1), (4, 4)))


def test_a_structure_s_padding_is_never_compared():
    """Bytes 1-3 of `struct { char c; int i; }` belong to no member: one
    build may copy them, another not, and both are right (F31)."""
    q = outcome(bytes([7, 1, 2, 3, 9, 0, 0, 0]))
    k = outcome(bytes([7, 4, 5, 6, 9, 0, 0, 0]))
    seen, differing = _variables_difference(q, q, k, k, (PAIR,), 0, 0, ())
    assert differing == [] and 0 < seen <= 5     # members only


def test_a_structure_s_member_that_differs_is_named():
    q = outcome(bytes([7, 0, 0, 0, 9, 0, 0, 0]))
    k = outcome(bytes([7, 0, 0, 0, 8, 0, 0, 0]))
    _, differing = _variables_difference(q, q, k, k, (PAIR,), 0, 0, ())
    assert differing == ["pair"]


def test_a_structure_takes_small_values_member_by_member():
    index = VARIABLE_VALUES.index((8, 0))
    filled = variable_fill(PAIR, 0, index)
    assert filled[0] == 8 and filled[4:8] == (8).to_bytes(4, "little")
    assert filled[1:4] == variable_fill(PAIR, 0, 0)[1:4]     # padding: fill


STRUCT_SOURCE = ("struct state { char mode; int count; } state;\n"
                 "void tick(int by) { if (state.mode) state.count += by; }\n")


def test_a_wrong_claim_on_a_structure_is_refuted(tmp_path):
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    from elenchus.claims.verify import verify_equivalence
    q = build_q(STRUCT_SOURCE, "tick", tmp_path)
    path, address, _, _ = q["O3"]
    variables = variables_by_name(path)
    true = verify_equivalence(path, address, STRUCT_SOURCE, "tick",
                              cache=tmp_path, variables=variables)
    assert true["verdict"] == "survived"
    assert "state" in true["reference"]["shared"]
    wrong = STRUCT_SOURCE.replace("count += by", "count -= by")
    cert = verify_equivalence(path, address, wrong, "tick", cache=tmp_path,
                              variables=variables)
    assert cert["verdict"] == "refuted"
    assert cert["refutation"]["detail"] == {"variables": ["state"]}
