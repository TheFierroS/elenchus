"""Tests for EQ15: a decompiler's output as a claim.

docs/equivalence.md, EQ15. A dialect puts a header in front of the claim -
Ghidra's types and helpers, or Hex-Rays' - and builds K with -fwrapv and
-fno-strict-aliasing, so the decompiler's C compiles as it stands and its
arithmetic is the machine's.

The headers' own tests compile them with the host's C compiler when there
is one; the rest need MinGW and unicorn. Each skips without.
"""

import shutil
import subprocess

import pytest

from elenchus.claims import dialects
from elenchus.claims.reference import COMPILER

# Q is plain C, built as V0-E builds it; the claims are what the two
# decompilers print for such functions, with their names and types.
Q_SOURCE = (
    "unsigned long long pack(unsigned hi, unsigned lo)\n"
    "{ return ((unsigned long long)hi << 32) | lo; }\n"
    "int scale(int x) { return x * 3 + 1; }\n"
    "unsigned char second(unsigned x) { return (x >> 8) & 0xff; }\n"
    "unsigned rot(unsigned x) { return (x << 5) | (x >> 27); }\n"
)

GHIDRA_PACK = ("undefined8 FUN_140001450(uint param_1,uint param_2)\n"
               "{\n  return CONCAT44(param_1,param_2);\n}\n")
GHIDRA_PACK_WRONG = GHIDRA_PACK.replace("param_1,param_2", "param_2,param_1")
GHIDRA_SCALE = ("int FUN_140001470(int param_1)\n"
                "{\n  return param_1 * 3 + 1;\n}\n")
GHIDRA_SECOND = ("undefined1 FUN_140001480(uint param_1)\n"
                 "{\n  return SUB41(param_1 >> 8,0);\n}\n")

HEXRAYS_PACK = ("__int64 __fastcall sub_140001450(unsigned int a1, "
                "unsigned int a2)\n{\n  return __PAIR64__(a1, a2);\n}\n")
HEXRAYS_SECOND = ("char __fastcall sub_140001480(unsigned int a1)\n"
                  "{\n  return BYTE1(a1);\n}\n")
HEXRAYS_ROT = ("__int64 __fastcall sub_140001490(unsigned int a1)\n"
               "{\n  return (unsigned int)__ROL4__(a1, 5);\n}\n")
HEXRAYS_ROT_WRONG = HEXRAYS_ROT.replace("__ROL4__", "__ROR4__")


# ------------------------------------------------------- the dialects


def test_plain_c_is_left_as_it_is():
    assert dialects.prepare("int f(void);\n", "c") == "int f(void);\n"
    assert dialects.FLAGS["c"] == ()


def test_a_decompiler_dialect_numbers_the_claim_from_its_own_first_line():
    text = dialects.prepare("int f(void);\n", "ghidra")
    assert text.endswith('#line 1 "claim.c"\nint f(void);\n')
    assert "CONCAT44" in text


def test_an_unknown_dialect_is_named():
    with pytest.raises(dialects.UnknownDialect, match="ida"):
        dialects.header("ida")


def test_the_decompilers_arithmetic_is_the_machines():
    """EQ3: their int wraps, and they read a type through another's pointer."""
    for name in ("ghidra", "hexrays"):
        assert set(dialects.FLAGS[name]) == {"-fwrapv", "-fno-strict-aliasing"}


# ------------------------------------------------------- the headers' meaning

HOST_CC = shutil.which("cc") or shutil.which("gcc")

GHIDRA_PROBE = r"""
int printf(const char *, ...);
int main(void) {
  undefined8 x = CONCAT44(0x11223344u, 0xaabbccddu);
  printf("%llx %x %x %llx %lld %d %d %d %d %d %zu %zu %zu\n",
         (unsigned long long)x, (unsigned)SUB84(x, 4),
         (unsigned)SUB42(0x12345678, 1),
         (unsigned long long)ZEXT48(0xffffffffu),
         (long long)SEXT48(0xffffffffu),
         CARRY4(0xffffffffu, 1u), SCARRY4(0x7fffffff, 1),
         SBORROW4(0x80000000u, 1), CARRY4(1u, 2u), POPCOUNT(0xf0u),
         sizeof(longlong), sizeof(ImageBaseOffset32), sizeof(undefined8));
  printf("%d %d %d %d\n", CARRY8(~0ULL, 1ULL), CARRY8(1ULL, 2ULL),
         SCARRY8(0x7fffffffffffffffLL, 1LL), SBORROW8(0LL, 1LL));
  return 0;
}
"""
GHIDRA_EXPECTED = ("11223344aabbccdd 11223344 3456 ffffffff -1 1 1 1 0 4 8 4 8"
                   "\n1 0 1 0")

HEXRAYS_PROBE = r"""
int printf(const char *, ...);
int main(void) {
  unsigned long long v = 0x1122334455667788ULL;
  unsigned int u = 0xffffffffu;
  LODWORD(v) = 0xdeadbeef;
  printf("%llx %x %x %x %x %d %d %d %llx %zu\n", v,
         (unsigned)HIDWORD(v), (unsigned)BYTE1(v),
         __ROL4__(0x80000001u, 1), __ROR1__((unsigned char)1, 1),
         __CFADD__(u, 1u), __OFADD__(0x7fffffff, 1), __CFADD__(1u, 2u),
         (unsigned long long)__PAIR64__(1u, 2u), sizeof(_OWORD));
  return 0;
}
"""
HEXRAYS_EXPECTED = "11223344deadbeef 11223344 be 3 80 1 1 0 100000002 16"


@pytest.mark.skipif(HOST_CC is None, reason="no host C compiler")
@pytest.mark.parametrize("name, probe, expected", [
    ("ghidra", GHIDRA_PROBE, GHIDRA_EXPECTED),
    ("hexrays", HEXRAYS_PROBE, HEXRAYS_EXPECTED),
])
def test_the_helpers_mean_what_the_decompiler_means(tmp_path, name, probe,
                                                    expected):
    src = tmp_path / f"{name}.c"
    src.write_text(dialects.header(name) + probe)
    exe = tmp_path / name
    build = subprocess.run([HOST_CC, "-Wall", "-Werror", *dialects.FLAGS[name],
                            "-o", str(exe), str(src)],
                           capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    assert subprocess.run([str(exe)], capture_output=True,
                          text=True).stdout.strip() == expected


@pytest.mark.skipif(HOST_CC is None, reason="no host C compiler")
@pytest.mark.parametrize("name", ["ghidra", "hexrays"])
@pytest.mark.parametrize("std", ["c99", "gnu17", "c2x"])
def test_a_header_lives_beside_the_standard_headers(tmp_path, name, std):
    """A claim may include <stdbool.h> or <stdint.h> after the header."""
    src = tmp_path / "claim.c"
    src.write_text(dialects.prepare(
        "#include <stdbool.h>\n#include <stdint.h>\n#include <string.h>\n"
        "bool f(uint32_t x) { return x != 0; }\n", name))
    build = subprocess.run([HOST_CC, f"-std={std}", "-Wall", "-Werror", "-c",
                            "-o", str(tmp_path / "claim.o"), str(src)],
                           capture_output=True, text=True)
    assert build.returncode == 0, build.stderr


# ------------------------------------------------------- end to end

@pytest.fixture
def q(tmp_path):
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.v0e import build_q

    def at(function, level="O2"):
        path, address, _, _ = build_q(Q_SOURCE, function, tmp_path)[level]
        return path, address
    return at


def verify(q, function, source, claim_function, dialect, **kwargs):
    from elenchus.claims.verify import verify_equivalence
    path, address = q(function)
    return verify_equivalence(path, address, source, claim_function,
                              cache=path.parent, dialect=dialect, **kwargs)


def test_ghidras_output_survives_as_it_stands(q):
    cert = verify(q, "pack", GHIDRA_PACK, "FUN_140001450", "ghidra")
    assert cert["verdict"] == "survived", cert["reason"]
    assert cert["claim"]["dialect"] == "ghidra"
    assert "-fwrapv" in cert["reference"]["flags"]


def test_ghidras_output_with_its_halves_swapped_is_refuted(q):
    cert = verify(q, "pack", GHIDRA_PACK_WRONG, "FUN_140001450", "ghidra")
    assert cert["verdict"] == "refuted"


def test_ghidras_sub_helper_survives(q):
    cert = verify(q, "second", GHIDRA_SECOND, "FUN_140001480", "ghidra")
    assert cert["verdict"] == "survived", cert["reason"]


@pytest.mark.parametrize("function, source, name", [
    ("pack", HEXRAYS_PACK, "sub_140001450"),
    ("second", HEXRAYS_SECOND, "sub_140001480"),
    ("rot", HEXRAYS_ROT, "sub_140001490"),
])
def test_hexrays_output_survives_as_it_stands(q, function, source, name):
    cert = verify(q, function, source, name, "hexrays")
    assert cert["verdict"] == "survived", cert["reason"]


def test_hexrays_output_rotating_the_other_way_is_refuted(q):
    cert = verify(q, "rot", HEXRAYS_ROT_WRONG, "sub_140001490", "hexrays")
    assert cert["verdict"] == "refuted"


def test_as_plain_c_the_decompilers_output_does_not_build(q):
    cert = verify(q, "pack", GHIDRA_PACK, "FUN_140001450", "c")
    assert cert["verdict"] == "inconclusive"
    assert "dialect" not in cert["claim"]


def test_an_overflow_is_an_input_in_a_dialect_not_undefined(q):
    """EQ3: the same text, read as C, leaves its overflowing inputs
    inconclusive (E6); read as Ghidra's, every input is compared."""
    from elenchus.claims.verify import UB_REASON
    as_c = verify(q, "scale", GHIDRA_SCALE.replace("FUN_140001470", "scale"),
                  "scale", "c")
    as_ghidra = verify(q, "scale", GHIDRA_SCALE, "FUN_140001470", "ghidra")
    reasons_c = [r["reason"] for r in as_c["results"]]
    reasons_g = [r["reason"] for r in as_ghidra["results"]]
    assert UB_REASON in reasons_c
    assert UB_REASON not in reasons_g
    assert as_ghidra["verdict"] == "survived"
    assert as_ghidra["survival"]["inputs"] > as_c["survival"]["inputs"]


def test_a_compiler_message_points_into_the_claim_not_the_header(q):
    cert = verify(q, "pack", "undefined8 f(uint a)\n{\n  return nope;\n}\n",
                  "f", "ghidra")
    assert cert["verdict"] == "inconclusive"
    assert "claim.c:3:" in cert["build_log"]


def test_a_dialects_certificate_replays_unchanged(q):
    from elenchus.claims.replay import replay
    path, _ = q("rot")
    cert = verify(q, "rot", HEXRAYS_ROT_WRONG, "sub_140001490", "hexrays")
    _, differences = replay(cert, path, cache=path.parent)
    assert differences == []


def test_a_plain_claims_certificate_is_as_before(q):
    """No dialect field, and K's key is the one it always was."""
    from elenchus.claims.reference import FILLS, FLAGS, build_key, toolchain
    source = "unsigned rot(unsigned x) { return (x << 5) | (x >> 27); }\n"
    cert = verify(q, "rot", source, "rot", "c")
    assert "dialect" not in cert["claim"]
    flags = FLAGS + (f"-ftrivial-auto-var-init={FILLS[0]}",)
    assert cert["reference"]["key"] == build_key(source, toolchain(COMPILER),
                                                 "O0", flags)


def test_an_unknown_dialect_is_an_error_before_anything_is_built(tmp_path):
    from elenchus.claims.verify import verify_equivalence
    with pytest.raises(dialects.UnknownDialect):
        verify_equivalence(tmp_path / "missing.dll", 0, "", "f",
                           dialect="ida")


def test_the_command_line_takes_the_dialect(q, monkeypatch, capsys):
    from elenchus.claims.cli import EXIT_REFUTED
    from elenchus.cli import main
    path, address = q("rot")
    monkeypatch.setenv("ELENCHUS_CACHE", str(path.parent / "cli"))
    source = path.parent / "rot.c"
    source.write_text(HEXRAYS_ROT_WRONG)
    code = main(["verify", str(path), hex(address), "--source", str(source),
                 "--function", "sub_140001490", "--dialect", "hexrays"])
    assert code == EXIT_REFUTED
    assert "dialect    hexrays" in capsys.readouterr().out


# ------------------------------------------------------- variables named by address

COUNTER = "int counter;\nvoid bump(int x) { counter += x; }\n"
GHIDRA_BUMP = ("undefined4 DAT_{t:x};\n\n"
               "void FUN_{a:x}(int param_1)\n{{\n"
               "  DAT_{t:x} = DAT_{t:x} + param_1;\n  return;\n}}\n")


@pytest.fixture
def bump(tmp_path):
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    path, address, _, _ = build_q(COUNTER, "bump", tmp_path)["O2"]
    counter = variables_by_name(path)["counter"][0]
    return path, address, counter


def test_a_global_named_by_its_address_is_the_binarys_variable(bump):
    """Item 6: DAT_<address> needs no --variable; without it the claim's
    write to its own global would leave it silent (E2)."""
    from elenchus.claims.verify import verify_equivalence
    path, address, counter = bump
    claim = GHIDRA_BUMP.format(t=counter, a=address)
    cert = verify_equivalence(path, address, claim, f"FUN_{address:x}",
                              cache=path.parent, dialect="ghidra")
    name = f"DAT_{counter:x}"
    assert cert["verdict"] == "survived", cert["reason"]
    assert cert["reference"]["shared"] == [name]
    assert cert["claim"]["variables"][name]["address"] == f"{counter:#x}"


def test_a_wrong_claim_on_a_global_named_by_address_is_refuted(bump):
    from elenchus.claims.replay import replay
    from elenchus.claims.verify import verify_equivalence
    path, address, counter = bump
    claim = GHIDRA_BUMP.format(t=counter, a=address).replace(" + ", " - ")
    cert = verify_equivalence(path, address, claim, f"FUN_{address:x}",
                              cache=path.parent, dialect="ghidra")
    assert cert["verdict"] == "refuted"
    assert cert["refutation"]["detail"] == {"variables": [f"DAT_{counter:x}"]}
    _, differences = replay(cert, path, cache=path.parent)
    assert differences == []


def test_a_name_outside_the_image_or_already_mapped_is_left_alone():
    from types import SimpleNamespace

    from elenchus.claims.verify import variables_named_by_address
    q = SimpleNamespace(base=0x140000000, size=0x10000)
    names = {"DAT_140003010": None, "_DAT_140003020": None,
             "g_140003030": None, "DAT_150000000": None, "counter": None,
             "DAT_140003040": None}
    assert variables_named_by_address(names, {"DAT_140003040": 0x1}, q) == {
        "DAT_140003010": 0x140003010, "_DAT_140003020": 0x140003020,
        "g_140003030": 0x140003030}


@pytest.mark.skipif(HOST_CC is None, reason="no host C compiler")
@pytest.mark.parametrize("std", ["gnu17", "c2x"])
def test_ghidras_calls_through_code_pointers_and_library_types_build(tmp_path,
                                                                   std):
    """In C23 - GCC 15's default - `()` means no arguments."""
    src = tmp_path / "claim.c"
    src.write_text(dialects.prepare(
        "size_t FUN_1(FILE *param_1, DWORD param_2, LPCWSTR param_3)\n{\n"
        "  sbyte b = (sbyte)param_2;\n"
        "  (*(code *)param_1)(param_2, param_3);\n"
        "  return (*(code *)param_1)(b) + param_2;\n}\n", "ghidra"))
    build = subprocess.run([HOST_CC, f"-std={std}", "-Wall", "-Werror", "-c",
                            "-o", str(tmp_path / "claim.o"), str(src)],
                           capture_output=True, text=True)
    assert build.returncode == 0, build.stderr


@pytest.mark.parametrize("name", ["ghidra", "hexrays"])
def test_a_library_call_is_the_librarys_as_in_the_binary(tmp_path, name):
    """EQ17: with <stdio.h> in the header, MinGW built its own printf into
    K - locks, its runtime's globals, a character at a time - where the
    binary imports the library's, and two true claims of D0 were refuted.
    K must import printf, putchar and puts as the binary does."""
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.reference import build_reference
    from elenchus.emulation.harness import Loader
    k = build_reference('void f(unsigned x) { printf("a %s", "b");\n'
                        '  if (x) puts("c"); putchar(10); }\n', "f",
                        cache=tmp_path, dialect=name)
    imported = {fn for _dll, fn, _trap in Loader(k.path).slots.values()}
    assert {"printf", "puts", "putchar"} <= imported


# ------------------------------------------------------- the binary's own callees

CALLER = ("static int sq(int x) { return x * x + 1; }\n"
          "int helper_total;\n"
          "static int add_to_total(int x) { helper_total += x; return helper_total; }\n"
          "int top(int a, int b) { return sq(a) - sq(b) + 3; }\n"
          "int top2(int a) { return add_to_total(a) * 2; }\n")


def test_the_callees_are_those_called_and_not_defined_or_declared():
    source = ("undefined8 FUN_140001000(int param_1)\n{\n"
              "  int x = FUN_140001200(param_1);\n  FUN_140001300();\n"
              "  if (FUN_140001400(1) == 0) return FUN_140001500(x);\n"
              "  return (int)FUN_140001600(2);\n}\n"
              "int FUN_140001700(int a);\nint y = FUN_140001700(1);\n")
    assert sorted(dialects.callees(source, "ghidra", "FUN_140001000")) == [
        "FUN_140001200", "FUN_140001300", "FUN_140001400", "FUN_140001500",
        "FUN_140001600"]
    assert dialects.callees("int sub_14000AB00(int a1)\n{ return "
                            "sub_14000AC00(a1); }\n", "hexrays",
                            "sub_14000AB00") == {"sub_14000AC00": 0x14000AC00}
    assert dialects.callees(source, "c") == {}


@pytest.fixture
def caller(tmp_path):
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.reference import functions_in
    from elenchus.claims.v0e import build_q
    path = build_q(CALLER, "top", tmp_path)["O0"][0]
    return path, {f.name: f.address for f in functions_in(path)}


def _top(at, constant=3):
    a, s = at["top"], at["sq"]
    return (f"int FUN_{a:x}(int param_1,int param_2)\n{{\n"
            f"  int iVar1 = FUN_{s:x}(param_1);\n"
            f"  int iVar2 = FUN_{s:x}(param_2);\n"
            f"  return (iVar1 - iVar2) + {constant};\n}}\n")


def test_a_claim_calls_the_binarys_own_function_at_its_address(caller):
    """EQ18: Ghidra's C calls FUN_<address>, which the claim does not
    define; K's runs map the binary beside K and call it there."""
    from elenchus.claims.verify import verify_equivalence
    path, at = caller
    cert = verify_equivalence(path, at["top"], _top(at), f"FUN_{at['top']:x}",
                              cache=path.parent, dialect="ghidra")
    assert cert["verdict"] == "survived", cert["reason"]
    assert "invented_only" not in cert["survival"]     # full evidence
    assert cert["reference"]["callees"] == {f"FUN_{at['sq']:x}": f"{at['sq']:#x}"}


def test_a_wrong_claim_around_the_binarys_callee_is_refuted(caller):
    from elenchus.claims.replay import replay
    from elenchus.claims.verify import verify_equivalence
    path, at = caller
    cert = verify_equivalence(path, at["top"], _top(at, 4), f"FUN_{at['top']:x}",
                              cache=path.parent, dialect="ghidra")
    assert cert["verdict"] == "refuted"
    _, differences = replay(cert, path, cache=path.parent)
    assert differences == []


def test_a_callee_touching_the_binarys_data_can_agree_but_never_refute(caller):
    """In K's run the binary's globals are as loaded, not as Q's run left
    them: such a run's evidence is weak (F32)."""
    from elenchus.claims.verify import verify_equivalence
    path, at = caller
    a, t = at["top2"], at["add_to_total"]
    right = (f"int FUN_{a:x}(int param_1)\n{{\n  int i = FUN_{t:x}(param_1);\n"
             "  return i * 2;\n}\n")
    for claim in (right, right.replace("* 2", "* 3")):
        cert = verify_equivalence(path, a, claim, f"FUN_{a:x}",
                                  cache=path.parent, dialect="ghidra")
        assert cert["verdict"] != "refuted"


def test_a_callee_outside_the_binary_is_inconclusive(caller):
    from elenchus.claims.verify import verify_equivalence
    path, at = caller
    claim = _top(at).replace(f"FUN_{at['sq']:x}", "FUN_00001000")
    cert = verify_equivalence(path, at["top"], claim, f"FUN_{at['top']:x}",
                              cache=path.parent, dialect="ghidra")
    assert cert["verdict"] == "inconclusive"
    assert "outside the binary" in cert["reason"]


# ------------------------------------------------------- _DAT_, read as another type

WIDE = "long long wide;\nint low(void) { return (int)wide; }\n"


def test_an_alias_reads_the_same_global_as_another_type(tmp_path):
    """EQ19: `_DAT_x` is DAT_x read as another type; as an alias over the
    same bytes it shares DAT_x's map entry and its values."""
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address, _, _ = build_q(WIDE, "low", tmp_path)["O2"]
    wide = variables_by_name(path)["wide"][0]
    claim = (f"undefined8 DAT_{wide:x};\n"
             f"#define _DAT_{wide:x} (*(uint *)&DAT_{wide:x})\n\n"
             f"uint FUN_{address:x}(void)\n{{\n  return _DAT_{wide:x};\n}}\n")
    cert = verify_equivalence(path, address, claim, f"FUN_{address:x}",
                              cache=tmp_path, dialect="ghidra")
    assert cert["verdict"] == "survived", cert["reason"]
    assert cert["reference"]["shared"] == [f"DAT_{wide:x}"]
    wrong = claim.replace("(*(uint *)&", "(*(ushort *)&")
    cert = verify_equivalence(path, address, wrong, f"FUN_{address:x}",
                              cache=tmp_path, dialect="ghidra")
    assert cert["verdict"] == "refuted"
