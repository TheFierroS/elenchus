"""Tests for the C runtime stubs of C9 (elenchus/emulation/crt.py).

Each stub against its C behaviour, corners first. The format core is also
checked against the host's own C library, printf for printf, where there is
a C compiler; the end-to-end tests need MinGW and unicorn.
"""

import shutil
import subprocess

import pytest

from elenchus.emulation.crt import (
    CTYPE,
    Arguments,
    format_string,
)
from elenchus.emulation.harness import Arena, StubDeclined
from elenchus.emulation.stubs import STUBS


class Machine:
    """Sparse memory, a real Arena, positional arguments; `word` as the run's."""

    def __init__(self, args, word=8):
        self._args = list(args)
        self.arena = Arena()
        self.byte = {}
        self.returned = None
        self.word = word

    def arg(self, index):
        return self._args[index]

    def read(self, address, size):
        return bytes(self.byte.get(address + i, 0) for i in range(size))

    def write(self, address, data):
        for i, value in enumerate(data):
            self.byte[address + i] = value

    def bound(self, size):
        if size > 1 << 24:
            raise StubDeclined("past the bound")
        return size

    def set_return(self, value):
        self.returned = value & ((1 << (8 * self.word)) - 1)

    def put(self, address, data):
        self.write(address, data)
        return address

    def string(self, address):
        out = bytearray()
        while self.byte.get(address + len(out), 0):
            out.append(self.byte[address + len(out)])
        return bytes(out)


def call(name, args, word=8, setup=None):
    m = Machine(args, word)
    if setup:
        setup(m)
    STUBS[name](m)
    return m


def signed(value, bits=32):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


FMT, OUT, S1 = 0x1000, 0x2000, 0x3000


def fmt(text, *values, strings=()):
    """format_string over values given as a stub's arguments."""
    m = Machine(values)
    for i, s in enumerate(strings):
        m.put(S1 + 0x100 * i, s + b"\0")
    return format_string(text, Arguments(m, first=0))


# ------------------------------------------------------- the format core

CASES = [
    (b"%d|%i|%u", (-5, 42, 0xFFFFFFFF)),
    (b"%5d|%-5d|%05d|%+d|% d", (42, 42, 42, 42, 42)),
    (b"%.3d|%.0d|%8.3d|%-8.3d|", (7, 0, -7, 7)),
    (b"%x|%X|%#x|%#X|%#x|%o|%#o|%#o", (255, 255, 255, 255, 0, 8, 8, 0)),
    (b"%hd|%hu|%hhd|%hhu|%ld|%lu", (0x18000, 0x18000, 0x1FF, 0x1FF, -1, 0xFFFFFFFF)),
    (b"%c%c|%3c|%-3c|", (ord("o"), ord("k"), ord("x"), ord("y"))),
    (b"%*d|%-*d|%*d|%.*d|%.*d", (6, 1, 6, 1, -6, 1, 3, 5, -1, 5)),
    (b"100%%|%d%%", (9,)),
    (b"%d %d", (-2147483648, 2147483647)),
]


@pytest.mark.parametrize("text, values", CASES)
def test_integers_and_characters_are_formatted_as_c_does(text, values):
    assert fmt(text, *values) == expected(text, values)


def test_strings_with_width_and_precision():
    s = (S1, S1 + 0x100)
    assert fmt(b"[%s][%8s][%-8s][%.2s][%5.1s]", *s, *s[1:], s[1], s[1],
               strings=(b"hello", b"abc")) == b"[hello][     abc][abc     ][ab][    a]"


@pytest.mark.parametrize("text", [b"%f", b"%e", b"%p", b"%n", b"%lld", b"%I64d",
                                  b"%zu", b"%ls", b"%lc", b"%", b"%5"])
def test_what_it_cannot_do_exactly_it_declines(text):
    with pytest.raises(StubDeclined):
        fmt(text, 1, 2)


def test_a_null_string_declines():
    with pytest.raises(StubDeclined, match="null"):
        fmt(b"%s", 0)


# The expected outputs: the host's own printf where there is one (it follows
# the C standard for these conversions), else the values written here.
HOST_CC = shutil.which("cc") or shutil.which("gcc")
EXPECTED = {
    CASES[0][0]: b"-5|42|4294967295",
    CASES[1][0]: b"   42|42   |00042|+42| 42",
    CASES[2][0]: b"007||    -007|007     |",
    CASES[3][0]: b"ff|FF|0xff|0XFF|0|10|010|0",
    CASES[4][0]: b"-32768|32768|-1|255|-1|4294967295",
    CASES[5][0]: b"ok|  x|y  |",
    CASES[6][0]: b"     1|1     |1     |005|5",
    CASES[7][0]: b"100%|9%",
    CASES[8][0]: b"-2147483648 2147483647",
}


def expected(text, values):
    return EXPECTED[text]


@pytest.mark.skipif(HOST_CC is None, reason="no host C compiler")
def test_the_expected_outputs_are_the_c_librarys(tmp_path):
    """The table above, checked against printf itself: int arguments are
    passed as C would pass them (signed 32-bit), `l` as long."""
    lines = []
    for text, values in CASES:
        literal = text.decode()
        # Windows' long is 32 bits; the host's may be 64, so its %ld and
        # %lu are handed the 32-bit value widened as Windows' would read.
        conversions = [c for c in literal.replace("%%", "").split("%")[1:]]
        args = []
        for i, v in enumerate(values):
            spec = conversions[i] if i < len(conversions) else ""
            if spec.startswith("ld"):
                args.append(f"(long){signed(v)}")
            elif spec.startswith("lu"):
                args.append(f"(unsigned long){v & 0xFFFFFFFF}u")
            else:
                args.append(f"{signed(v)}")
        args = ", ".join(args)
        lines.append(f'  printf("{literal}\\n"{", " if args else ""}{args});')
    src = tmp_path / "p.c"
    src.write_text("#include <stdio.h>\nint main(void) {\n" + "\n".join(lines)
                   + "\n  return 0;\n}\n")
    exe = tmp_path / "p"
    build = subprocess.run([HOST_CC, "-w", "-o", str(exe), str(src)],
                           capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    out = subprocess.run([str(exe)], capture_output=True).stdout.split(b"\n")
    assert out[:len(CASES)] == [EXPECTED[t] for t, _ in CASES]


# ------------------------------------------------------- the formatting stubs


def test_sprintf_writes_the_text_and_a_nul_and_returns_its_length():
    def setup(m):
        m.put(FMT, b"id=%04d name=%s\0")
        m.put(S1, b"ann\0")
    m = call("sprintf", [OUT, FMT, 7, S1], setup=setup)
    assert m.string(OUT) == b"id=0007 name=ann"
    assert m.byte[OUT + 16] == 0 and m.returned == 16


def test_vsprintf_reads_a_va_list_of_slots_by_the_words_width():
    for word in (8, 4):
        def setup(m, word=word):
            m.put(FMT, b"%d-%x\0")
            m.put(0x4000, (5).to_bytes(word, "little") + (255).to_bytes(word, "little"))
        m = call("vsprintf", [OUT, FMT, 0x4000], word=word, setup=setup)
        assert m.string(OUT) == b"5-ff" and m.returned == 4


def test_vscprintf_counts_without_writing():
    def setup(m):
        m.put(FMT, b"%5d\0")
        m.put(0x4000, (3).to_bytes(8, "little"))
    m = call("_vscprintf", [FMT, 0x4000], setup=setup)
    assert m.returned == 5 and not any(a >= OUT and a < OUT + 16 for a in m.byte)


@pytest.mark.parametrize("count, written, returned", [
    (10, b"abcd\0", 4),           # room: the text and a NUL
    (4, b"abcd", 4),              # exactly: no NUL
    (2, b"ab", -1),               # short: truncated, no NUL, negative
    (0, b"", -1),
])
def test_snprintf_follows_microsofts_documented_rule(count, written, returned):
    def setup(m):
        m.put(FMT, b"abcd\0")
    m = call("_snprintf", [OUT, count, FMT], setup=setup)
    assert m.read(OUT, len(written)) == written
    assert m.byte.get(OUT + len(written)) is None
    assert signed(m.returned, 64) == returned


# ------------------------------------------------------- characters


def test_the_c_locales_classes():
    def is_(name, c):
        return call(name, [c & 0xFFFFFFFF]).returned != 0
    assert all(is_("isalpha", c) for c in b"azAZ") and not is_("isalpha", ord("0"))
    assert is_("isdigit", ord("7")) and not is_("isdigit", ord("a"))
    assert all(is_("isspace", c) for c in b" \t\n\v\f\r")
    assert is_("isxdigit", ord("F")) and not is_("isxdigit", ord("g"))
    assert is_("ispunct", ord("!")) and not is_("ispunct", ord(" "))
    assert is_("isprint", ord(" ")) and not is_("isgraph", ord(" "))
    assert is_("iscntrl", 0x7F) and not is_("iscntrl", ord("a"))
    # Nothing above 127 is in any class in the C locale, nor is EOF.
    assert not any(CTYPE[c] for c in range(128, 256))
    assert not is_("isalpha", -1)


def test_tolower_and_toupper_change_only_letters():
    assert call("tolower", [ord("Q")]).returned == ord("q")
    assert call("tolower", [ord("q")]).returned == ord("q")
    assert call("toupper", [ord("z")]).returned == ord("Z")
    assert call("toupper", [0xE9]).returned == 0xE9
    assert call("toupper", [0xFFFFFFFF]).returned == 0xFFFFFFFF      # EOF


def test_a_character_no_table_holds_declines():
    with pytest.raises(StubDeclined):
        call("isalpha", [300])


# ------------------------------------------------------- numbers


def strto(name, text, base, end=True, word=8):
    def setup(m):
        m.put(S1, text + b"\0")
    m = call(name, [S1, 0x5000 if end else 0, base], word=word, setup=setup)
    consumed = (int.from_bytes(m.read(0x5000, word), "little") - S1) if end else None
    errno = m.arena.runtime_state.get("errno")
    errno = errno and int.from_bytes(m.read(errno, 4), "little")
    return signed(m.returned), consumed, errno


def test_strtol_parses_as_c_says():
    assert strto("strtol", b"  -42xyz", 10) == (-42, 5, None)
    assert strto("strtol", b"0x1F", 0) == (31, 4, None)
    assert strto("strtol", b"0x1F", 16) == (31, 4, None)
    assert strto("strtol", b"017", 0) == (15, 3, None)
    assert strto("strtol", b"0xg", 0) == (0, 1, None)      # "0", then stop
    assert strto("strtol", b"zz", 36) == (35 * 36 + 35, 2, None)
    assert strto("strtol", b"abc", 10) == (0, 0, None)     # no conversion
    assert strto("strtol", b"12", 10, word=4) == (12, 2, None)


def test_strtol_saturates_a_32_bit_long_and_sets_erange():
    assert strto("strtol", b"99999999999", 10) == (0x7FFFFFFF, 11, 34)
    assert strto("strtol", b"-99999999999", 10) == (-0x80000000, 12, 34)


def test_strtoul_wraps_a_negative_and_saturates():
    assert strto("strtoul", b"-1", 10)[0] == -1         # 0xFFFFFFFF
    assert strto("strtoul", b"4294967296", 10) == (-1, 10, 34)


def test_atoi_and_an_overflow_it_leaves_undefined():
    def setup(m):
        m.put(S1, b" 123abc\0")
    assert call("atoi", [S1], setup=setup).returned == 123

    def big(m):
        m.put(S1, b"99999999999\0")
    with pytest.raises(StubDeclined):
        call("atoi", [S1], setup=big)


# ------------------------------------------------------- rand, wide, files


def test_rand_is_microsofts_generator_seeded_with_one():
    m = Machine([])
    values = []
    for _ in range(3):
        STUBS["rand"](m)
        values.append(m.returned)
    assert values == [41, 18467, 6334]           # rand() after srand(1)
    m._args = [7]
    STUBS["srand"](m)
    STUBS["rand"](m)
    assert m.returned == (7 * 214013 + 2531011 >> 16) & 0x7FFF


def test_wcslen_counts_two_byte_units():
    def setup(m):
        m.put(S1, "héllo".encode("utf-16-le") + b"\0\0")
    assert call("wcslen", [S1], setup=setup).returned == 5


def test_no_file_exists():
    m = call("fopen", [S1, S1])
    assert m.returned == 0
    assert int.from_bytes(m.read(m.arena.runtime_state["errno"], 4), "little") == 2
    assert signed(call("_open", [S1, 0]).returned) == -1
    assert call("_close", [1]).returned == 0
    assert signed(call("_close", [5]).returned) == -1
    assert call("_write", [1, S1, 12]).returned == 12
    assert signed(call("_write", [7, S1, 12]).returned) == -1


def test_the_windows_api_pops_its_own_arguments_on_32_bit():
    """stdcall: a lock stub marks one slot, the C runtime none."""
    assert STUBS["EnterCriticalSection"].stdcall_slots == 1
    assert STUBS["InitializeCriticalSectionAndSpinCount"].stdcall_slots == 2
    assert not hasattr(STUBS["memcpy"], "stdcall_slots")
    m = Machine([0, 0])
    STUBS["InitializeCriticalSectionAndSpinCount"](m)
    assert m.returned == 1                       # it succeeds


# ------------------------------------------------------- end to end

SOURCE = r"""
int sprintf(char *, const char *, ...);
int rand(void);
void srand(unsigned);
int tolower(int);
long strtol(const char *, char **, int);
void *fopen(const char *, const char *);
void label(char *out, int id, int n)
{ sprintf(out, "#%04d:%x-%s", id, n, n > 0 ? "up" : "dn"); }
int dice(unsigned seed) { srand(seed); return rand() % 6 + rand() % 6; }
int lower_of(int c) { return tolower((c & 0x3F) | 0x40); }
long parse(const char *s)
{ char *end; long v = strtol(s, &end, 0); return v + (end - s); }
int config(const char *path) { return fopen(path, "r") ? 1 : -1; }
"""

WRONG = {
    "label": ('"#%04d:%x-%s"', '"#%04d:%X-%s"'),
    "dice": ("rand() % 6 + rand() % 6", "rand() % 6 + rand() % 5"),
    "lower_of": ("tolower((c", "((c"),
    "parse": ("v + (end - s)", "v + (end - s) + 1"),
    "config": ("? 1 : -1", "? 1 : -2"),
}


@pytest.mark.parametrize("target, compiler", [
    ("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
    ("pe-x86-win32", "i686-w64-mingw32-gcc"),
])
@pytest.mark.parametrize("function", sorted(WRONG))
def test_a_claim_on_these_calls_is_judged(tmp_path, target, compiler, function):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address, _, _ = build_q(SOURCE, function, tmp_path, target)["O2"]

    def verify(source):
        return verify_equivalence(path, address, source, function, cache=tmp_path,
                                  target=target,
                                  variables=variables_by_name(path, target))
    true = verify(SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    old, new = WRONG[function]
    assert verify(SOURCE.replace(old, new))["verdict"] == "refuted"


# ------------------------------------------------------- compiler helpers (M1)


def _call64(name, a, b):
    """A 32-bit helper's call: each 64-bit argument two slots, low first;
    the result EDX:EAX."""
    mask = (1 << 64) - 1
    slots = [a & mask & 0xFFFFFFFF, (a & mask) >> 32,
             b & mask & 0xFFFFFFFF, (b & mask) >> 32]
    m = Machine(slots, word=4)
    high = []
    m.set_return_high = high.append
    STUBS[name](m)
    return m.returned | high[0] << 32


def _c_division(a, b):
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


@pytest.mark.parametrize("a, b", [(7, 2), (-7, 2), (7, -2), (-7, -2),
                                  (1 << 40, 3), (-(1 << 62), 12345),
                                  (0x7FFF_FFFF_FFFF_FFFF, 1 << 32)])
def test_64_bit_division_truncates_toward_zero_as_c_does(a, b):
    mask = (1 << 64) - 1
    q = _c_division(a, b)
    for name in ("__divdi3", "_alldiv"):
        assert _call64(name, a, b) == q & mask
    for name in ("__moddi3", "_allrem"):
        assert _call64(name, a, b) == (a - q * b) & mask
    ua, ub = a & mask, b & mask
    for name in ("__udivdi3", "_aulldiv"):
        assert _call64(name, ua, ub) == ua // ub
    for name in ("__umoddi3", "_aullrem"):
        assert _call64(name, ua, ub) == ua % ub
    assert _call64("_allmul", a, b) == (a * b) & mask


def test_64_bit_helpers_decline_what_has_no_value():
    for name in ("__divdi3", "_alldiv", "__udivdi3", "__umoddi3"):
        with pytest.raises(StubDeclined):
            _call64(name, 5, 0)
    with pytest.raises(StubDeclined):
        _call64("__divdi3", -(1 << 63), -1)
    with pytest.raises(StubDeclined):
        STUBS["__divdi3"](Machine([1, 0, 1, 0], word=8))     # 64-bit run


def test_msvcs_helpers_pop_their_arguments_and_gccs_do_not():
    assert STUBS["_alldiv"].stdcall_slots == 4
    assert not hasattr(STUBS["__divdi3"], "stdcall_slots")
