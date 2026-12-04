"""Tests for the 32-bit target, pe-x86-win32 (C8).

The layout and the calling convention are tested on their own; the rest
builds with i686-w64-mingw32-gcc and runs in unicorn, and skips without.
"""

import json
import shutil
import struct

import pytest

from elenchus.emulation.abi import FloatArg, IntArg, Undecidable, placement_cdecl
from elenchus.emulation.arch import X64, X86

COMPILER32 = "i686-w64-mingw32-gcc"


def param(kind, size, signed=False):
    return {"kind": kind, "size": size, "signed": signed}


# ------------------------------------------------------- the layout


def test_everything_lies_below_two_gibibytes_and_apart():
    regions = sorted(X86.regions())
    for (_, end), (start, _) in zip(regions, regions[1:]):
        assert end <= start
    assert regions[-1][1] <= X86.user_space_end == 0x8000_0000
    assert X86.word == 4 and X86.fill_mask < X86.user_space_end


def test_an_image_over_the_runs_memory_is_declined_not_run_over():
    assert not X86.clashes(0x6628_0000, 0x10_0000)      # MinGW's DLLs
    assert not X86.clashes(0x40_0000, 0x10_0000)        # an executable
    assert X86.clashes(0x2000_0000, 0x1000)             # the buffers
    assert X86.clashes(0x7FFF_0000, 0x2_0000)           # past user space
    assert not X64.clashes(0x1_4000_0000, 0x10_0000)


# ------------------------------------------------------- cdecl


def test_every_argument_goes_on_the_stack_in_its_slot():
    place = placement_cdecl({"params": [param("int", 4, True),
                                        param("int", 8, True),
                                        param("float", 8),
                                        param("float", 4),
                                        param("pointer", 4)],
                             "return": param("int", 8, True)})
    assert [a.stack_offset for a in place.args] == [0, 4, 12, 20, 24]
    assert all(a.register is None for a in place.args)
    assert isinstance(place.args[2], FloatArg) and isinstance(place.args[4], IntArg)
    assert (place.ret.kind, place.ret.size) == ("int", 8)
    assert place.stack_bytes == 28


def test_a_pointer_return_is_four_bytes_and_a_float_comes_back_as_one():
    assert placement_cdecl({"params": [], "return": param("pointer", 4)}).ret.size == 4
    ret = placement_cdecl({"params": [], "return": param("float", 8)}).ret
    assert (ret.kind, ret.size) == ("float", 8)


@pytest.mark.parametrize("abi, why", [
    ({"params": [param("struct", 12)]}, "aggregate passed by value"),
    ({"params": [], "return": param("struct", 8)}, "aggregate returned"),
    ({"params": [param("float", 12)]}, "long double"),
    ({"params": [], "variadic": True}, "variadic"),
])
def test_what_the_conventions_disagree_on_is_declined(abi, why):
    with pytest.raises(Undecidable, match=why):
        placement_cdecl(abi)


# ------------------------------------------------------- end to end

SOURCE = r"""
unsigned int strlen(const char *);
int counter;
int add3(int a, int b, int c) { counter++; return 3 * a + b - c; }
long long wide(long long a, int b) { return a * b + 1; }
double half(double x) { return x / 2 + 0.25; }
float triple(float x) { return x * 3.0f; }
void upper(char *s) { for (; *s; s++) if (*s >= 'a' && *s <= 'z') *s -= 32; }
unsigned long long mix(unsigned a, unsigned long long b) { return b ^ a; }
int slen(const char *s) { return (int)strlen(s) + 1; }
void bump(int x) { counter += x; }
void steps(char *s, int n) { for (int i = 0; i < n && i < 16; i++) s[i] = i * 3; }
"""

WRONG = {
    "add3": ("3 * a + b - c", "3 * a + b + c"),
    "wide": ("a * b + 1", "a * b + 2"),
    "half": ("x / 2 + 0.25", "x / 2 + 0.5"),
    "triple": ("x * 3.0f", "x * 3.5f"),
    "mix": ("b ^ a", "b + a"),
    "slen": ("+ 1; }", "+ 2; }"),
    "bump": ("counter += x", "counter -= x"),
}


@pytest.fixture(scope="module")
def q32(tmp_path_factory):
    pytest.importorskip("unicorn")
    if shutil.which(COMPILER32) is None:
        pytest.skip(f"{COMPILER32} is not installed")
    from elenchus.claims.reference import functions_in
    from elenchus.claims.v0e import build_q
    cache = tmp_path_factory.mktemp("q32")
    path = build_q(SOURCE, "add3", cache, "pe-x86-win32")["O2"][0]
    return path, {f.name: f.address for f in functions_in(path)}, cache


def verify32(q32, function, source, **kwargs):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, at, cache = q32
    return verify_equivalence(path, at[function], source, function, cache=cache,
                              target="pe-x86-win32",
                              variables=variables_by_name(path, "pe-x86-win32"),
                              **kwargs)


def test_a_32_bit_binary_is_loaded_as_one(q32):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.emulation.harness import Loader
    path, _, _ = q32
    assert Loader(path).arch is X86
    counter = variables_by_name(path, "pe-x86-win32")["counter"]
    assert counter[1] == 4 and counter[0] < X86.user_space_end


@pytest.mark.parametrize("function", sorted(WRONG))
def test_a_true_claim_survives_and_a_wrong_one_is_refuted(q32, function):
    """Integers, a long long in EDX:EAX, a double and a float in x87's ST0,
    a runtime call reading its argument from the stack, a global."""
    true = verify32(q32, function, SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    assert true["target"] == "pe-x86-win32"
    old, new = WRONG[function]
    wrong = verify32(q32, function, SOURCE.replace(old, new))
    assert wrong["verdict"] == "refuted", wrong["reason"]


def test_a_buffer_written_on_32_bit_is_compared(q32):
    true = verify32(q32, "steps", SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    assert true["survival"]["compared_bytes"] > 0
    wrong = verify32(q32, "steps", SOURCE.replace("s[i] = i * 3", "s[i] = i * 4"))
    assert wrong["verdict"] == "refuted"


def test_a_32_bit_certificate_replays_unchanged(q32):
    from elenchus.claims.replay import replay
    path, _, cache = q32
    cert = verify32(q32, "wide", SOURCE.replace("a * b + 1", "a * b + 2"))
    _, differences = replay(cert, path, cache=cache)
    assert differences == []


def test_the_target_is_read_from_the_binary(q32, capsys, tmp_path):
    from elenchus.claims.cli import EXIT_REFUTED
    from elenchus.cli import main
    path, at, _ = q32
    source = tmp_path / "wrong.c"
    source.write_text(SOURCE.replace("x * 3.0f", "x * 3.5f"))
    code = main(["verify", str(path), hex(at["triple"]), "--source",
                 str(source), "--function", "triple", "--json"])
    assert code == EXIT_REFUTED
    assert json.loads(capsys.readouterr().out)["target"] == "pe-x86-win32"


def test_the_wrong_target_is_named_not_guessed(q32):
    from elenchus.claims.verify import verify_equivalence
    path, at, cache = q32
    with pytest.raises(ValueError, match="--target pe-x86-win32"):
        verify_equivalence(path, at["add3"], SOURCE, "add3", cache=cache)


def test_running_a_32_bit_function(q32):
    from elenchus.explore import as_json, run_function
    path, at, _ = q32

    def run(function, *args, returns="int"):
        return as_json(run_function(path, at[function], list(args),
                                    returns=returns))["result"]

    assert run("add3", "5", "2", "1")["returns"]["int32"] == 16
    assert run("half", "f64:3.0", returns="double")["returns"] == {"xmm0": 1.75}
    r = run("upper", "str:abc", returns="void")
    assert bytes.fromhex(r["buffers"][0]["after"]) == b"ABC\0"
    assert run("slen", "str:abcd")["calls"] == ["strlen"]


def test_an_x87_return_is_read_from_the_top_of_its_stack():
    """ST0 is the physical register at TOP, as (mantissa, sign and
    exponent); rounded to the declared width."""
    pytest.importorskip("unicorn")
    from unicorn import UC_ARCH_X86, UC_MODE_32, Uc

    from elenchus.emulation.harness import _read_st0_bits
    uc = Uc(UC_ARCH_X86, UC_MODE_32)
    uc.mem_map(0x1000, 0x1000)
    code = bytes.fromhex("dd0500180000d9e8d9e8dec1")   # fld [x]; fld1; fld1; faddp
    uc.mem_write(0x1000, code)
    uc.mem_write(0x1800, struct.pack("<d", -1.5))
    uc.emu_start(0x1000, 0x1000 + len(code))
    assert _read_st0_bits(uc, 8) == struct.unpack("<Q", struct.pack("<d", 2.0))[0]
    assert _read_st0_bits(uc, 4) == struct.unpack("<I", struct.pack("<f", 2.0))[0]
