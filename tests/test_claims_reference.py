"""Tests for building K from a claim's source (elenchus/claims/reference.py).

They need the MinGW cross compiler and skip without it. The last tests are
the first equivalence verdicts: a claim written differently from the
fixture's source but meaning the same thing must survive, and a claim with
one operator changed must be refuted.
"""

import shutil
from pathlib import Path

import pytest

from elenchus.claims import reference
from elenchus.claims.reference import (
    COMPILER,
    FLAGS,
    ClaimDoesNotBuild,
    build_key,
    build_reference,
    compile_source,
    toolchain,
)
from elenchus.corpus.dwarf import ground_truth

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")

FIXTURES = Path(__file__).parent / "fixtures" / "emulation"

ADD = "int add(int a, int b) { return a + b; }\n"


def test_builds_the_function_and_reads_its_signature(tmp_path):
    k = build_reference(ADD, "add", cache=tmp_path)
    assert k.path.exists()
    assert k.signature == "int add(int, int)"
    assert [p["kind"] for p in k.abi["params"]] == ["int", "int"]
    assert k.level == "O0"
    assert k.toolchain.version  # recorded with every verdict


def test_k_is_built_with_the_claims_rules_in_one_piece():
    from elenchus.claims.reference import CLAIM_RULES, CORPUS_FLAGS, K_SHAPE

    assert FLAGS == CORPUS_FLAGS + CLAIM_RULES + K_SHAPE
    assert {"-Werror=return-type", "-fsanitize=undefined",
            "-fsanitize-trap=undefined",
            "-Werror=pointer-to-int-cast"} <= set(CLAIM_RULES)
    assert "-w" not in FLAGS


def test_k_at_o2_is_still_found(tmp_path):
    # E6's trap paths would be split into a .cold part at -O2 (K_SHAPE).
    source = "int mix(int a, int b) { return (a << 3) ^ (b * 7); }\n"
    assert build_reference(source, "mix", level="O2", cache=tmp_path).address
    # And a static function nothing calls would be dropped.
    lonely = "static int lonely(int x) { return x + 1; }\n"
    assert build_reference(lonely, "lonely", level="O2", cache=tmp_path).address


def test_a_function_that_can_end_without_returning_does_not_build(tmp_path):
    # E5: its return value is undefined, and two builds disagree about it.
    source = "void *f(void **p) { ++p; *p = 0; }\n"
    with pytest.raises(ClaimDoesNotBuild) as caught:
        build_reference(source, "f", cache=tmp_path)
    assert "return-type" in caught.value.log


def test_a_missing_return_is_named_as_such(tmp_path):
    with pytest.raises(ClaimDoesNotBuild, match="does not define its return"):
        build_reference("int f(int *p) { *p = 1; }\n", "f", cache=tmp_path)


def test_a_floating_point_library_function_declared_wrongly_does_not_build(tmp_path):
    # E7: the call goes through RAX where cos expects XMM0.
    source = "int cos(float);\nfloat f(float x) { return cos(x); }\n"
    with pytest.raises(ClaimDoesNotBuild,
                       match="floating-point library function 'cos'"):
        build_reference(source, "f", cache=tmp_path)


def test_other_library_functions_declared_loosely_still_build(tmp_path):
    # The stubs serve memcpy by the real calling convention.
    source = ("int memcpy(void *, void *, int);\n"
              "void f(char *p, char *q) { memcpy(p, q, 4); }\n")
    assert build_reference(source, "f", cache=tmp_path).address


def test_a_pointer_made_a_narrower_integer_does_not_build(tmp_path):
    # E8: the low half of an address is neither an address nor a value.
    source = "int f(void) { static char r; return (int)&r; }\n"
    with pytest.raises(ClaimDoesNotBuild,
                       match="pointer to an integer of another width"):
        build_reference(source, "f", cache=tmp_path)


def test_a_read_before_any_write_that_gcc_sees_does_not_build(tmp_path):
    # E9, statically: found only by an optimising pass, so the claim is
    # also linted at -O1. (GCC misses some: int x; if (a) x = 1; return x;
    # folds to 1 and goes unwarned. The dynamic half of E9 covers those.)
    source = "int f(int a) { int x; if (a > 3) x = a; return x * 2; }\n"
    with pytest.raises(ClaimDoesNotBuild, match="read a variable before writing"):
        build_reference(source, "f", cache=tmp_path)


def test_k_is_built_with_each_fill_of_its_unwritten_locals(tmp_path):
    # E9, dynamically: two builds, two cache entries, one function.
    zero = build_reference(ADD, "add", cache=tmp_path, fill="zero")
    pattern = build_reference(ADD, "add", cache=tmp_path, fill="pattern")
    assert zero.key != pattern.key and zero.signature == pattern.signature
    with pytest.raises(ValueError):
        build_reference(ADD, "add", cache=tmp_path, fill="random")


def test_a_syntax_error_is_not_mistaken_for_a_rule(tmp_path):
    # A body that does not parse has no return either; the mistake is the
    # reason, not E5.
    with pytest.raises(ClaimDoesNotBuild) as caught:
        build_reference("int f(int a) { return a + ; }\n", "f", cache=tmp_path)
    assert caught.value.reason == "the claim does not build"


def test_source_that_does_not_compile_does_not_build(tmp_path):
    with pytest.raises(ClaimDoesNotBuild) as caught:
        build_reference("int add(int a, int b) { return a + ; }\n", "add",
                        cache=tmp_path)
    assert caught.value.reason == "the claim does not build"
    assert "error" in caught.value.log


def test_a_call_to_a_function_the_source_does_not_define_does_not_link(tmp_path):
    # E3: the claim must carry its own helpers.
    source = "int helper(int);\nint f(int x) { return helper(x) + 1; }\n"
    with pytest.raises(ClaimDoesNotBuild):
        build_reference(source, "f", cache=tmp_path)


def test_a_function_the_source_does_not_define(tmp_path):
    with pytest.raises(ClaimDoesNotBuild, match="no function named 'sub'"):
        build_reference(ADD, "sub", cache=tmp_path)


def test_a_static_helper_is_kept_and_can_be_the_claim(tmp_path):
    source = "static int twice(int x) { return 2 * x; }\n" \
             "int f(int x) { return twice(x) + 1; }\n"
    k = build_reference(source, "twice", cache=tmp_path)
    assert k.signature == "int twice(int)"


def test_a_second_build_of_the_same_claim_comes_from_the_cache(tmp_path, monkeypatch):
    first = build_reference(ADD, "add", cache=tmp_path)

    def no_compiler(*args, **kwargs):
        raise AssertionError("compiled twice")

    monkeypatch.setattr(reference.subprocess, "run", no_compiler)
    second = build_reference(ADD, "add", cache=tmp_path)
    assert second.path == first.path
    assert second.address == first.address


def test_the_key_covers_source_and_level():
    tools = toolchain()
    base = build_key(ADD, tools, "O0")
    assert build_key(ADD + "\n", tools, "O0") != base
    assert build_key(ADD, tools, "O2") != base
    assert build_key(ADD, tools, "O0") == base
    assert build_key(ADD, tools, "O0", FLAGS + ("-fkeep-static-functions",)) != base


def test_the_cache_may_be_given_as_a_string(tmp_path):
    k = build_reference(ADD, "add", cache=str(tmp_path))
    assert k.path.parent == tmp_path


def test_only_the_claims_own_unit_is_read_and_it_gives_the_same_entry(tmp_path):
    k = build_reference(ADD, "add", cache=tmp_path)
    everything = list(ground_truth(k.path))
    ours = list(ground_truth(k.path, unit="claim.c"))
    assert [f.name for f in ours] == ["add"]
    assert len(everything) > 10             # MinGW's startup code is in the DLL
    assert ours == [f for f in everything if f.name == "add"]


def test_a_dlls_functions_are_read_once_per_process(tmp_path, monkeypatch):
    k = build_reference(ADD, "add", cache=tmp_path)
    first = reference.functions_in(k.path)

    def no_second_read(*args, **kwargs):
        raise AssertionError("read twice")

    # The target reads the debug information through corpus.dwarf.
    monkeypatch.setattr("elenchus.corpus.dwarf.ground_truth", no_second_read)
    assert reference.functions_in(k.path) == first
    assert build_reference(ADD, "add", cache=tmp_path).address == k.address


def test_the_compiler_never_searches_windows_directories(tmp_path, monkeypatch):
    # WSL appends Windows's PATH under /mnt/; the linker driver looking for
    # its programs there made every link about 18 times slower.
    monkeypatch.setenv("PATH", "/mnt/c/Windows:/usr/local/bin:"
                               "/mnt/c/Program Files/Tool:/usr/bin:/bin")
    env = reference.compiler_env()
    assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert env["LC_ALL"] == "C"
    assert build_reference(ADD, "add", cache=tmp_path).address


def test_an_unknown_level_is_refused(tmp_path):
    with pytest.raises(ValueError):
        compile_source(ADD, "O9", cache=tmp_path)


def test_a_failed_build_leaves_nothing_in_the_cache(tmp_path):
    with pytest.raises(ClaimDoesNotBuild):
        compile_source("not c at all", cache=tmp_path)
    assert not list(tmp_path.glob("*.dll"))


# --- the first equivalence verdicts -----------------------------------------

def _verdict(source, function):
    pytest.importorskip("unicorn")
    from elenchus.emulation.abi import placement
    from elenchus.emulation.compare import compare
    from elenchus.emulation.harness import Loader
    from elenchus.emulation.inputs import input_vectors
    from elenchus.emulation.stubs import resolver

    q_path = FIXTURES / "cases_O3.dll"
    q = next(f for f in ground_truth(q_path) if f.name == function)
    k = _verdict.build(source, function)
    result = compare(Loader(q_path), q.address, Loader(k.path), k.address,
                     placement(k.abi), input_vectors(k.abi, count=6),
                     budget=5000, stub_resolver=resolver)
    return result.verdict.value


@pytest.fixture(autouse=True)
def _build_into(tmp_path):
    _verdict.build = lambda s, f: build_reference(s, f, cache=tmp_path)


def test_a_true_claim_written_differently_survives():
    # cases.c: int add3(int a, int b, int c) { return a * 3 + b - c; }
    claim = "int add3(int x, int y, int z) { int t = x + x + x; return t - z + y; }\n"
    assert _verdict(claim, "add3") == "survived"


def test_a_claim_with_one_operator_changed_is_refuted():
    claim = "int add3(int a, int b, int c) { return a * 3 + b + c; }\n"
    assert _verdict(claim, "add3") == "refuted"


def test_a_true_claim_about_written_memory_survives():
    # cases.c's fill writes v + i into p[i] for i in [0, n); this one counts
    # down instead.
    claim = ("void fill(unsigned char *p, int n, unsigned char v) {\n"
             "    while (n > 0) { n--; p[n] = (unsigned char)(v + n); }\n}\n")
    assert _verdict(claim, "fill") == "survived"


def test_a_claim_that_writes_one_byte_too_few_is_refuted():
    claim = ("void fill(unsigned char *p, int n, unsigned char v) {\n"
             "    for (int i = 1; i < n; i++) p[i] = (unsigned char)(v + i);\n}\n")
    assert _verdict(claim, "fill") == "refuted"
