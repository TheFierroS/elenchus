"""Tests for V0-E's judgement of one function (elenchus/claims/v0e.py)."""

import shutil

import pytest

from elenchus.claims import v0e
from elenchus.claims.reference import COMPILER
from elenchus.claims.v0e import CLAIMS, Q_FLAGS, NotEligible, build_q, judge_true_claims

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")
pytest.importorskip("unicorn")


def test_q_is_built_without_the_claims_rules_and_keeps_statics():
    from elenchus.claims.reference import CLAIM_RULES

    assert not set(CLAIM_RULES) & set(Q_FLAGS)
    assert "-fkeep-static-functions" in Q_FLAGS


def test_undefined_behaviour_in_the_source_is_never_held_against_it(tmp_path):
    # E6, from V0-E's first 5000 files: a shift by the type's width or more
    # (AnghaBench makes uint64_t an int). -O0 and -O1 and up give different
    # values, so without the rule all four Q levels refuted a true claim.
    source = "typedef int u64;\nint hi(u64 x) { return x >> 32; }\n"
    result = judge_true_claims(source, "hi", cache=tmp_path)
    assert result.refuted == 0
    assert {c["reason"] for c in result.claims} == {
        "the claim's code has undefined behaviour on this input"}


def test_five_true_claims_per_function_with_the_control():
    assert CLAIMS == (("O0", "O0"), ("O1", "O0"), ("O2", "O0"), ("O3", "O0"),
                      ("O3", "O2"))


def test_a_function_gives_five_claims_none_refuted(tmp_path):
    source = "int mix(int a, int b) { return (a << 3) ^ (b * 7) ^ (a - b); }\n"
    result = judge_true_claims(source, "mix", cache=tmp_path)
    assert result.signature == "int mix(int, int)"
    assert [(c["q"], c["k"]) for c in result.claims] == list(CLAIMS)
    assert result.refuted == 0
    assert all(c["verdict"] == "survived" and c["saw_return"] for c in result.claims)


def test_a_function_that_writes_memory_compares_its_bytes(tmp_path):
    # A fixed length: no input generated today makes a loop bound a small
    # number above one (docs/equivalence.md, open questions).
    source = ("void put_le32(unsigned char *p, unsigned x) {\n"
              "    for (int i = 0; i < 4; i++)\n"
              "        p[i] = (unsigned char)(x >> (8 * i));\n}\n")
    result = judge_true_claims(source, "put_le32", cache=tmp_path)
    assert result.refuted == 0
    assert any(c["compared_bytes"] > 0 for c in result.claims)


def test_a_static_function_is_kept_at_every_level(tmp_path):
    # Nothing calls it, so without -fkeep-static-functions -O1 and up drop it.
    source = "static int twice(int x) { return 2 * x; }\n"
    builds = build_q(source, "twice", cache=tmp_path)
    assert set(builds) == {"O0", "O1", "O2", "O3"}


def test_a_function_calling_what_its_file_only_declares_is_not_eligible(tmp_path):
    source = "int helper(int);\nint f(int x) { return helper(x) + 1; }\n"
    with pytest.raises(NotEligible, match="does not build alone"):
        judge_true_claims(source, "f", cache=tmp_path)


def test_a_variadic_function_is_not_eligible(tmp_path):
    with pytest.raises(NotEligible, match="signature declined"):
        judge_true_claims("int v(int n, ...) { return n; }\n", "v", cache=tmp_path)


# The four kinds of false refutation the full V0-E found (docs/equivalence.md,
# E7-E10), each in a small form written for the test. Without its rule each
# was refuted at some Q level; with it, none may be.
FOUND_BY_THE_FULL_V0E = {
    "E7": ("int cos(float);\nfloat level;\n"
           "static float ease(float t, float d) { return cos(level * t / d) + 1; }\n",
           "ease"),
    "E8": ("typedef int handle;\n"
           "handle null_service(handle a) {\n"
           "    static char result; return (handle)&result; }\n",
           "null_service"),
    "E9": ("struct pair { int whole; long high; int low; };\n"
           "static unsigned seconds(struct pair t) {\n"
           "    struct pair s;\n"
           "    if (t.whole == 0) return 0;\n"
           "    s.whole = -t.whole / 1000;\n"
           "    if (s.high != 0) return 7;\n"
           "    return s.low; }\n",
           "seconds"),
    "E10": ("typedef int byte;\n"
            "byte read_port(unsigned short port) {\n"
            "    byte r;\n"
            "    __asm__ volatile (\"in %%dx, %%al\" : \"=a\"(r) : \"d\"(port));\n"
            "    return r; }\n",
            "read_port"),
}


@pytest.mark.parametrize("rule", sorted(FOUND_BY_THE_FULL_V0E))
def test_what_the_full_v0e_refuted_is_never_refuted(rule, tmp_path):
    source, function = FOUND_BY_THE_FULL_V0E[rule]
    result = judge_true_claims(source, function, cache=tmp_path)
    assert result.refuted == 0
    # And no agreement on a feasible path: what is undefined proves nothing.
    assert not [c for c in result.claims
                if c["verdict"] == "survived" and not c["forced_only"]]


def test_a_missing_return_leaves_the_claims_inconclusive_never_refuted(tmp_path):
    # tls_arr_push, the smoke test's false refutation (E5): Q builds, as a
    # real binary would; the claim does not.
    source = ("typedef int zval;\nstruct tl_tree { int dummy; };\n"
              "void *tls_arr_push(void **IP, void **Data, zval **arr,"
              " struct tl_tree **vars) {\n  ++arr;\n  *arr = 0;\n}\n")
    result = judge_true_claims(source, "tls_arr_push", cache=tmp_path)
    assert result.refuted == 0
    assert {c["reason"] for c in result.claims} == {
        "the claim does not define its return"}


def test_a_refutation_keeps_its_whole_certificate(tmp_path, monkeypatch):
    # A true claim refuted is a finding, so it must be replayable.
    real = v0e.__dict__.get("verify_equivalence")
    assert real is None  # imported inside the function, patched at its source

    import elenchus.claims.verify as verify

    def refuting(*args, **kwargs):
        return {"verdict": "refuted", "reason": "return value differs",
                "survival": None, "claim": {"function": "mix"}}

    monkeypatch.setattr(verify, "verify_equivalence", refuting)
    source = "int mix(int a, int b) { return a ^ b; }\n"
    result = judge_true_claims(source, "mix", cache=tmp_path)
    assert result.refuted == len(CLAIMS)
    assert result.refutations[0]["claim"]["function"] == "mix"
