"""Tests for testing an equivalence claim and its certificate.

Q is a function of the O3 fixture (tests/fixtures/emulation/cases.c); the
claims are C written here. They need MinGW and unicorn and skip without.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from elenchus.claims.reference import COMPILER, build_reference
from elenchus.claims.verify import (
    SCHEMA,
    UB_REASON,
    sha256_file,
    verify_equivalence,
)
from elenchus.corpus.dwarf import ground_truth

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")
pytest.importorskip("unicorn")

Q = Path(__file__).parent / "fixtures" / "emulation" / "cases_O3.dll"

TRUE_ADD3 = "int add3(int x, int y, int z) { return 3 * x + y - z; }\n"
FALSE_ADD3 = "int add3(int a, int b, int c) { return a * 3 + b + c; }\n"


def address_of(name):
    return next(f.address for f in ground_truth(Q) if f.name == name)


@pytest.fixture
def verify(tmp_path):
    def run(source, function, name=None, **kwargs):
        return verify_equivalence(Q, address_of(name or function), source,
                                  function, cache=tmp_path, **kwargs)
    return run


def test_a_true_claim_survives_and_says_what_was_compared(verify):
    cert = verify(TRUE_ADD3, "add3")
    assert cert["verdict"] == "survived"
    assert cert["refutation"] is None
    assert cert["survival"]["saw_return"] is True
    assert cert["survival"]["forced_only"] is False
    # 3 * x overflows on some inputs: undefined in C, so those inputs are
    # inconclusive (E6) and the rest survive.
    reasons = [r["reason"] for r in cert["results"]]
    assert len(reasons) == 6 + 3 + 3      # the ordinary inputs, EQ1's, EQ12's
    assert set(reasons) == {"agreed on this input", UB_REASON}
    assert cert["survival"]["inputs"] == reasons.count("agreed on this input") >= 2


def test_an_input_on_which_the_claim_is_undefined_says_so(tmp_path):
    from elenchus.claims.reference import compile_source
    from elenchus.claims.v0e import Q_FLAGS

    source = "int inc(int a) { return a + 1; }\n"
    q, _, _ = compile_source(source, "O3", tmp_path, flags=Q_FLAGS)
    address = next(f.address for f in ground_truth(q) if f.name == "inc")
    cert = verify_equivalence(q, address, source, "inc", cache=tmp_path)
    assert cert["verdict"] == "survived"
    # INT_MAX + 1 is signed overflow: K traps rather than wrapping.
    undefined = [r for r in cert["results"] if r["reason"] == UB_REASON]
    assert [r["args"] for r in undefined] == [[0x7FFF_FFFF]]
    assert undefined[0]["detail"]["detail"].startswith("undefined-behaviour trap at 0x")


def test_a_false_claim_is_refuted_with_its_counterexample(verify):
    cert = verify(FALSE_ADD3, "add3")
    assert cert["verdict"] == "refuted"
    refutation = cert["refutation"]
    assert refutation["observation"] == "return value differs"
    # The counterexample is checkable by hand: Q is a*3 + b - c, the claim
    # a*3 + b + c, both as 32-bit ints.
    a, b, c = (v & 0xFFFF_FFFF for v in refutation["args"])
    q_kind, q_value = refutation["detail"]["Q"]
    k_kind, k_value = refutation["detail"]["K"]
    assert q_kind == k_kind == "int"
    assert q_value == (a * 3 + b - c) & 0xFFFF_FFFF
    assert k_value == (a * 3 + b + c) & 0xFFFF_FFFF
    assert cert["results"][-1]["input"] == refutation["input"]


def test_the_certificate_records_the_claim_and_how_it_was_tested(verify):
    cert = verify(TRUE_ADD3, "add3", seed=3, budget=4000, inputs=4)
    assert cert["schema"] == SCHEMA
    assert cert["kind"] == "equivalence"
    assert cert["target"] == "pe-x86_64-win64"
    claim = cert["claim"]
    assert claim["binary"]["sha256"] == sha256_file(Q)
    assert claim["address"] == f"{address_of('add3'):#x}"
    assert claim["source_sha256"] == hashlib.sha256(TRUE_ADD3.encode()).hexdigest()
    assert claim["signature"] == "int add3(int, int, int)"
    assert cert["reference"]["level"] == "O0"
    assert "-Werror=return-type" in cert["reference"]["flags"]
    assert cert["reference"]["toolchain"]
    assert cert["experiment"] == {"seed": 3, "budget": 4000, "inputs": 4,
                                  "small": [2, 3, 8], "mixed": True,
                                  "nulls": True}
    assert len(cert["results"]) == 4 + 3 + 3
    assert cert["elenchus"]["version"]


def test_the_certificate_is_plain_json(verify):
    cert = verify(FALSE_ADD3, "add3")
    assert json.loads(json.dumps(cert)) == cert


def test_the_same_claim_gives_the_same_certificate(verify):
    # No wall clock, no paths that change between runs: replay rests on this.
    assert verify(FALSE_ADD3, "add3") == verify(FALSE_ADD3, "add3")
    assert verify(TRUE_ADD3, "add3") == verify(TRUE_ADD3, "add3")


def test_a_claim_that_does_not_build_is_inconclusive_with_the_log(verify):
    cert = verify("int add3(int a, int b, int c) { return a + ; }\n", "add3")
    assert cert["verdict"] == "inconclusive"
    assert cert["reason"] == "the claim does not build"
    assert "error" in cert["build_log"]
    assert cert["results"] == []


def test_a_claim_naming_a_function_its_source_lacks_is_inconclusive(verify):
    cert = verify(TRUE_ADD3, "add4", name="add3")
    assert cert["verdict"] == "inconclusive"
    assert "no function named 'add4'" in cert["reason"]


def test_a_variadic_claim_is_declined_not_judged(verify):
    source = "int vsum(int n, ...) { return n; }\n"
    cert = verify(source, "vsum")
    assert cert["verdict"] == "inconclusive"
    assert cert["reason"].startswith("the verifier declines this signature")


def test_each_binary_is_loaded_once_however_many_claims(verify, monkeypatch):
    import elenchus.claims.verify as module
    import elenchus.emulation.harness as harness

    built = []
    real = harness.Loader

    def counting(path):
        built.append(Path(path).name)
        return real(path)

    module._loader.cache_clear()
    monkeypatch.setattr(harness, "Loader", counting)
    first = verify(TRUE_ADD3, "add3")
    again = verify(TRUE_ADD3, "add3")
    assert first == again
    assert len(built) == 3                  # Q and K's two fills, once each


def test_a_privileged_instruction_faults_as_on_a_real_machine(tmp_path):
    # E10: a user-mode process cannot execute in or out.
    from elenchus.claims.reference import compile_source
    from elenchus.claims.v0e import Q_FLAGS

    source = ("unsigned char inb(unsigned short port) { unsigned char r;\n"
              "  __asm__ volatile (\"inb %1, %0\" : \"=a\"(r) : \"Nd\"(port));"
              " return r; }\n")
    q, _, _ = compile_source(source, "O0", tmp_path, flags=Q_FLAGS)
    address = next(f.address for f in ground_truth(q) if f.name == "inb")
    cert = verify_equivalence(q, address, source, "inb", cache=tmp_path)
    assert cert["verdict"] == "inconclusive"
    first = cert["results"][0]
    assert first["reason"] == "Q fault"
    assert first["detail"]["detail"].startswith("privileged instruction (in, port")


def test_a_loop_bounded_by_a_parameter_is_judged_on_a_feasible_path(tmp_path):
    # EQ1: rev(p, n) never looped on 0, 1, a negative or a limit; on 2, 3
    # and 8 it reverses that many bytes, which are compared.
    from elenchus.claims.reference import compile_source
    from elenchus.claims.v0e import Q_FLAGS

    source = ("void rev(unsigned char *p, int n) {\n"
              "    for (int i = 0, j = n - 1; i < j; i++, j--) {\n"
              "        unsigned char t = p[i]; p[i] = p[j]; p[j] = t; } }\n")
    q, _, _ = compile_source(source, "O3", tmp_path, flags=Q_FLAGS)
    address = next(f.address for f in ground_truth(q) if f.name == "rev")
    cert = verify_equivalence(q, address, source, "rev", cache=tmp_path)
    assert cert["verdict"] == "survived"
    assert cert["survival"]["forced_only"] is False
    assert cert["survival"]["compared_bytes"] > 0
    # And a claim that stops one byte short is caught there.
    short = source.replace("i < j", "i < j - 1")
    wrong = verify_equivalence(q, address, short, "rev", cache=tmp_path)
    assert wrong["verdict"] == "refuted"
    assert wrong["refutation"]["args"][1] in (2, 3, 8)   # one of EQ1's inputs


def test_an_address_outside_the_binary_is_an_error_not_a_verdict(tmp_path):
    with pytest.raises(ValueError, match="outside the image"):
        verify_equivalence(Q, 0x10, TRUE_ADD3, "add3", cache=tmp_path)


def test_a_missing_binary_is_an_error_not_a_verdict(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_equivalence(tmp_path / "absent.dll", 0x1000, TRUE_ADD3, "add3",
                           cache=tmp_path)


# EQ12: a wrong clamp that only unequal arguments can show.

CLAMP = ("int clamp(int x, int lo, int hi)"
         " { if (x < lo) return lo; if (x > hi) return hi; return x; }\n")
CLAMP_WRONG = ("int clamp(int v, int lo, int hi)"
               " { return v <= lo ? lo : (v > hi ? lo : v); }\n")


def test_a_wrong_clamp_is_refuted_on_unequal_arguments(tmp_path):
    q = build_reference(CLAMP, "clamp", level="O2", cache=tmp_path)
    cert = verify_equivalence(q.path, q.address, CLAMP_WRONG, "clamp",
                              cache=tmp_path)
    assert cert["verdict"] == "refuted"
    assert cert["experiment"]["mixed"] is True
    args = cert["refutation"]["args"]
    assert len(set(args)) == 3


def test_without_mixed_inputs_the_wrong_clamp_got_through(tmp_path):
    """The certificate an earlier version wrote, and replays still write."""
    q = build_reference(CLAMP, "clamp", level="O2", cache=tmp_path)
    cert = verify_equivalence(q.path, q.address, CLAMP_WRONG, "clamp",
                              cache=tmp_path, mixed=False)
    assert cert["verdict"] == "survived"
    assert "mixed" not in cert["experiment"]


# EQ11: a wrong answer on the NULL path, which only a NULL argument reaches.

BOTH = ("int both(int *a, int *b)"
        " { if (a == 0 || b == 0) return -1; return *a + *b; }\n")
BOTH_WRONG = ("int both(int *a, int *b)"
              " { if (a == 0 || b == 0) return 0; return *a + *b; }\n")
BOTH_DEREF = ("int both(int *a, int *b)"
              " { if (a == 0 && b == 0) return -1; return *a + *b; }\n")


def test_a_wrong_answer_for_null_is_refuted(tmp_path):
    q = build_reference(BOTH, "both", level="O2", cache=tmp_path)
    cert = verify_equivalence(q.path, q.address, BOTH_WRONG, "both",
                              cache=tmp_path)
    assert cert["experiment"]["nulls"] is True
    assert cert["verdict"] == "refuted"
    assert 0 in cert["refutation"]["args"]
    plain = verify_equivalence(q.path, q.address, BOTH_WRONG, "both",
                               cache=tmp_path, nulls=False)
    assert plain["verdict"] == "survived"
    assert "nulls" not in plain["experiment"]


def test_a_claim_that_reads_through_null_is_not_refuted_there(tmp_path):
    """`&&` for `||` dereferences the NULL it should have caught: undefined
    in the claim (E6), so those inputs say nothing either way - which is
    why NULL inputs refute wrong answers, not wrong checks."""
    q = build_reference(BOTH, "both", level="O2", cache=tmp_path)
    cert = verify_equivalence(q.path, q.address, BOTH_DEREF, "both",
                              cache=tmp_path)
    nulled = [r for r in cert["results"] if 0 in r["args"]
              and r["args"] != [0, 0]]
    assert nulled and all(r["verdict"] == "inconclusive" for r in nulled)


def test_agreeing_only_where_a_pointer_was_null_is_no_survival():
    """Many functions answer NULL alike - an error code - whatever else they
    do: such agreement may add to a survival, never make one (EQ11)."""
    from types import SimpleNamespace

    from elenchus.claims.verify import _null_only

    def result(*verdicts, forced=False):
        return SimpleNamespace(
            forced_only=forced,
            inputs=[SimpleNamespace(verdict=SimpleNamespace(value=v))
                    for v in verdicts])

    vectors = [[0x1000], [0x1000, 1], [0]]
    nulls = [[0]]
    assert _null_only(result("inconclusive", "inconclusive", "survived"),
                      vectors, nulls)
    assert not _null_only(result("survived", "inconclusive", "survived"),
                          vectors, nulls)
    assert not _null_only(result("inconclusive", "inconclusive", "survived",
                                 forced=True), vectors, nulls)
    assert not _null_only(result("survived", "survived", "survived"),
                          vectors, [])
