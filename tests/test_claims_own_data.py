"""Tests for E2: a claim's own variables are not the binary's.

docs/equivalence.md, E2. An input on which K reads its own .data or .bss is
inconclusive: the claim's variables hold what its author wrote, the
binary's whatever its program put there. They need MinGW and unicorn.
"""

import shutil

import pytest

pytest.importorskip("unicorn")

from elenchus.claims.reference import COMPILER, build_reference, compile_source  # noqa: E402
from elenchus.claims.v0e import Q_FLAGS  # noqa: E402
from elenchus.claims.verify import OWN_DATA_REASON, verify_equivalence  # noqa: E402
from elenchus.corpus.dwarf import ground_truth  # noqa: E402
from elenchus.emulation.abi import placement  # noqa: E402
from elenchus.emulation.compare import OWN_DATA, compare  # noqa: E402
from elenchus.emulation.harness import Loader, run  # noqa: E402
from elenchus.emulation.inputs import input_vectors  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")

GLOBALS = ("int table[4] = {1, 2, 3, 4};\nint counter;\n"
           "int reads(int i) { return table[i & 3]; }\n"
           "int pure(int i) { return i * 3; }\n"
           "int bumps(int i) { counter = i; return i; }\n")


def k_of(source, function, cache):
    k = build_reference(source, function, cache=cache)
    return Loader(k.path), k


def test_the_watched_ranges_are_data_and_bss_not_the_import_table(tmp_path):
    loader, _ = k_of(GLOBALS, "reads", tmp_path)
    assert len(loader.data_ranges) == 2
    # Every import slot is read on every import call; none may be watched.
    assert not any(start <= slot < end for slot in loader.slots
                   for start, end in loader.data_ranges)


@pytest.mark.parametrize("function, flagged", [
    ("reads", True), ("pure", False), ("bumps", False)])
def test_a_run_says_whether_it_read_the_watched_ranges(tmp_path, function, flagged):
    loader, k = k_of(GLOBALS, function, tmp_path)
    place = placement(k.abi)
    watched = run(loader, k.address, place, [2], budget=5000,
                  watch_reads=loader.data_ranges)
    assert (watched.read_watched is not None) is flagged
    # Unasked, nothing is watched.
    assert run(loader, k.address, place, [2], budget=5000).read_watched is None


def _against_itself(source, function, cache, **kwargs):
    q, _, _ = compile_source(source, "O1", cache, flags=Q_FLAGS)
    q_address = next(f.address for f in ground_truth(q) if f.name == function)
    loader, k = k_of(source, function, cache)
    return compare(Loader(q), q_address, loader, k.address, placement(k.abi),
                   input_vectors(k.abi, count=4), budget=5000, **kwargs)


def test_an_input_on_which_k_reads_its_own_variables_decides_nothing(tmp_path):
    watched = _against_itself(GLOBALS, "reads", tmp_path, k_own_data=True)
    assert watched.verdict.value == "inconclusive"
    assert {r.reason for r in watched.inputs} == {OWN_DATA}


def test_without_the_flag_compare_is_as_it_was(tmp_path):
    # The identity verifier never sets it, and must see no change.
    plain = _against_itself(GLOBALS, "reads", tmp_path)
    assert plain.verdict.value == "survived"


def test_a_false_claim_resting_on_a_zero_global_no_longer_survives(tmp_path):
    # R0-E's neighbours: AnghaBench makes EINVAL a zeroed global, so
    # "return -EINVAL" agreed with "return 0". The claim reads its own EINVAL.
    binary = "int answer(int x) { return 0; }\n"
    claim = "int EINVAL;\nint answer(int x) { return -EINVAL; }\n"
    q, _, _ = compile_source(binary, "O1", tmp_path, flags=Q_FLAGS)
    address = next(f.address for f in ground_truth(q) if f.name == "answer")
    cert = verify_equivalence(q, address, claim, "answer", cache=tmp_path)
    assert cert["verdict"] == "inconclusive"
    assert {r["reason"] for r in cert["results"]} == {OWN_DATA_REASON}


def test_a_claim_with_constant_tables_is_still_judged(tmp_path):
    # const data lives in .rdata, which the claim states and may be read.
    source = ("static const int squares[4] = {0, 1, 4, 9};\n"
              "int square(int i) { return squares[i & 3]; }\n")
    q, _, _ = compile_source(source, "O1", tmp_path, flags=Q_FLAGS)
    address = next(f.address for f in ground_truth(q) if f.name == "square")
    cert = verify_equivalence(q, address, source, "square", cache=tmp_path)
    assert cert["verdict"] == "survived"
