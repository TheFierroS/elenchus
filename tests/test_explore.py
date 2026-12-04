"""Tests for `elenchus run` (elenchus/explore.py): one function, run once.

The arguments' parsing needs nothing; the runs need MinGW and unicorn and
skip without.
"""

import json
import shutil
import struct

import pytest

from elenchus.explore import BadArgument, parse_argument

SOURCE = r"""
void *malloc(unsigned long long);
unsigned long long strlen(const char *);
char *strcpy(char *, const char *);
unsigned long __stdcall GetActiveProcessorCount(unsigned short);
int counter;
int add3(int a, int b, int c) { counter += 1; return 3 * a + b - c; }
void upper(char *s) { for (; *s; s++) if (*s >= 'a' && *s <= 'z') *s -= 32; }
const char *name(int i) { return i ? "yes" : "no"; }
double half(double x) { return x / 2; }
char *dup(const char *s) { char *p = malloc(strlen(s) + 1); strcpy(p, s); return p; }
int garbage(int x) { int y; if (x) y = 1; return y; }
int bump(void) { return ++counter; }
unsigned long ticks(void) { return GetActiveProcessorCount(0xFFFF); }
void past(char *s) { s[4] = 'x'; }
"""


# ------------------------------------------------------- the arguments


def test_an_integer_is_read_in_any_base():
    assert parse_argument("5", 0).value == 5
    assert parse_argument("-1", 0).value == -1
    assert parse_argument("0x10", 0).kind == "int"


def test_a_float_is_passed_as_its_bits():
    a = parse_argument("f64:1.5", 0)
    assert (a.kind, a.size) == ("float", 8)
    assert a.value == struct.unpack("<Q", struct.pack("<d", 1.5))[0]
    assert parse_argument("f32:1.5", 0).size == 4


def test_buffers_hold_what_was_given_each_at_its_own_address():
    s = parse_argument("str:hi", 0)
    h = parse_argument("hex:00ff", 1)
    z = parse_argument("buf:3", 2)
    assert (s.given, h.given, z.given) == (b"hi\0", b"\x00\xff", bytes(3))
    assert len({s.value, h.value, z.value}) == 3


@pytest.mark.parametrize("text", ["what:1", "hex:zz", "buf:0", "12abc"])
def test_a_bad_argument_says_which_and_why(text):
    with pytest.raises(BadArgument, match="argument 2"):
        parse_argument(text, 1)


# ------------------------------------------------------- runs


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    pytest.importorskip("unicorn")
    from elenchus.claims.reference import COMPILER, compile_source, functions_in
    from elenchus.claims.v0e import Q_FLAGS
    if shutil.which(COMPILER) is None:
        pytest.skip(f"{COMPILER} is not installed")
    cache = tmp_path_factory.mktemp("run")
    path, _, _ = compile_source(SOURCE, "O0", cache, flags=Q_FLAGS)
    return path, {f.name: f.address for f in functions_in(path)}


def run(demo, function, *args, returns="int", **kwargs):
    from elenchus.explore import as_json, run_function
    path, at = demo
    return as_json(run_function(path, at[function], list(args),
                                returns=returns, **kwargs))


def test_the_return_and_the_global_it_wrote(demo):
    result = run(demo, "add3", "5", "2", "1")
    r = result["result"]
    assert result["stable"]
    assert r["returns"]["int32"] == 16
    assert [(g["before"], g["after"]) for g in r["globals"]] == [("00", "01")]


def test_a_global_set_before_the_call(demo):
    from elenchus.claims.v0e import variables_by_name
    path, _ = demo
    counter = variables_by_name(path)["counter"][0]
    r = run(demo, "bump", globals_in=[(counter, (41).to_bytes(4, "little"))])
    assert r["result"]["returns"]["int32"] == 42


def test_what_it_wrote_into_a_buffer(demo):
    r = run(demo, "upper", "str:hello,World", returns="void")["result"]
    (buffer,) = r["buffers"]
    assert bytes.fromhex(buffer["after"]) == b"HELLO,WORLD\0"
    assert buffer["changed"] == [[0, 5], [7, 11]]
    assert r["returns"] == {}


def test_a_write_past_the_bytes_given_is_shown(demo):
    r = run(demo, "past", "hex:61626364", returns="void")["result"]
    assert r["buffers"][0]["written_past_the_end"] == [[4, 5]]


def test_a_returned_pointer_is_followed(demo):
    assert run(demo, "name", "1")["result"]["returns"]["points_to"] == \
        {"read_only_data": "yes\0"}
    r = run(demo, "dup", "str:copy")["result"]
    assert bytes.fromhex(r["returns"]["points_to"]["allocated"]) == b"copy\0"
    assert r["calls"] == ["strlen", "malloc", "strcpy"]
    assert r["allocations"] == [5]


def test_a_double_comes_back_in_xmm0(demo):
    r = run(demo, "half", "f64:3.0", returns="double")
    assert r["result"]["returns"] == {"xmm0": 1.5}


def test_a_result_resting_on_memory_nobody_gave_is_unstable(demo):
    """`y` is never written when x is 0: the two seeds' stacks differ."""
    result = run(demo, "garbage", "0")
    assert result["stable"] is False
    assert "other_seed" in result
    assert run(demo, "garbage", "1")["stable"] is True


def test_a_fault_and_an_import_without_a_stub_are_said(demo):
    r = run(demo, "upper", "0", returns="void")["result"]
    assert r["status"] == "fault" and "null" in r["detail"]
    r = run(demo, "ticks")["result"]
    assert r["status"] == "import without a stub"
    assert "GetActiveProcessorCount" in r["detail"]


def test_the_command_line(demo, capsys, tmp_path):
    from elenchus.cli import main
    path, at = demo
    out = tmp_path / "run.json"
    code = main(["run", str(path), hex(at["upper"]), "str:abc",
                 "--returns", "void", "--out", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "after    41 42 43 00  ABC." in text
    assert json.loads(out.read_text())["schema"] == "elenchus.run/1"
    assert main(["run", str(path), hex(at["upper"]), "0"]) == 1
    assert main(["run", str(path), hex(at["upper"]), "what:1"]) == 2
    assert main(["run", str(path), "0x10", "1"]) == 2
    assert "outside the image" in capsys.readouterr().err
