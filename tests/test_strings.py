"""Tests for the strings a function builds (M4, elenchus/emulation/strings.py).

The tracker first, on stores and a memory it is given; then functions that
decode a string, build one on the stack, widen one, format one with
sprintf - and, as important, that copy one the binary already holds or
the input gave them, which must not be reported - compiled for both
targets.
"""

import shutil

import pytest

from elenchus.emulation import strings
from elenchus.emulation.arch import X64


class Memory:
    def __init__(self):
        self.bytes = {}

    def store(self, written, address, data, writer=0x401000):
        # Told before it lands, as the write hook is.
        written.read = self.read
        written.data(address, data, writer)
        for i, byte in enumerate(data):
            self.bytes[address + i] = byte

    def read(self, address, size):
        return bytes(self.bytes.get(address + i, 0) for i in range(size))


def _found(written, memory):
    return {(s.text, s.wide) for s in written.strings(memory.read)}


def test_text_stored_a_letter_at_a_time_is_found_with_its_writer():
    w, m = strings.Written(), Memory()
    for i, letter in enumerate(b"gate.php"):
        m.store(w, 0x1000 + i, bytes([letter]), 0x401000 + i)
    built = w.strings(m.read)
    assert [(s.text, s.address, s.writer) for s in built] == [
        ("gate.php", 0x1000, 0x401000)]


def test_text_wiped_afterwards_is_caught_before_it_goes():
    w, m = strings.Written(), Memory()
    m.store(w, 0x1000, b"secret!!")
    m.store(w, 0x1000, b"\0" * 8)
    built = w.strings(m.read)
    assert [(s.text, s.wiped) for s in built] == [("secret!!", True)]


def test_only_the_functions_own_letters_count():
    w, m = strings.Written(), Memory()
    m.bytes.update({0x1000 + i: b for i, b in enumerate(b"abcd")})  # not stored
    m.store(w, 0x1004, b"efgh")
    assert _found(w, m) == {("efgh", False)}


def test_utf16_is_text_stored_in_utf16_units():
    w, m = strings.Written(), Memory()
    m.store(w, 0x1000, b"Run\0")                         # an ASCII string
    for i, letter in enumerate("Soft"):
        m.store(w, 0x1004 + 2 * i, letter.encode("utf-16-le"))
    assert _found(w, m) == {("Soft", True)}               # not "nSoft"


def test_stores_without_text_are_not_kept():
    w = strings.Written()
    w.value(0x1000, 8, 0x0000_7FF7_0000_1000, lambda: 0x401000)
    w.value(0x1000, 4, 5, lambda: 0x401000)
    assert w.text == {} and w.captured == []


def test_a_string_handed_to_a_call_is_said_with_it():
    w, m = strings.Written(), Memory()
    m.store(w, 0x2000, b"evil.dll\0")
    w.passed([0x2000, 0x10, 0], "LoadLibraryA")
    built = strings.built(w.strings(m.read), [])
    assert [(s.text, s.passed_to) for s in built] == [("evil.dll",
                                                       "LoadLibraryA")]


def test_what_the_run_supplied_and_repeats_are_left_out():
    found = [strings.Built("kernel32.dll", 0x10, 1),
             strings.Built("kernel32.dll", 0x20, 2),
             strings.Built("KERNEL32.DLL", 0x30, 3, True),
             strings.Built("AAAAAAAA", 0x40, 4),
             strings.Built("gate.php", 0x50, 5)]
    supplied = [b"..." + "KERNEL32.DLL".encode("utf-16-le") + b"..."]
    kept = strings.built(found, supplied)
    assert [s.text for s in kept] == ["kernel32.dll", "gate.php"]


def test_only_what_both_seeds_built_is_kept():
    a = (strings.Built("gate.php", 1, 1), strings.Built("x7#Q", 2, 2))
    b = (strings.Built("gate.php", 9, 9),)
    assert [s.text for s in strings.agreed(a, b)] == ["gate.php"]


def test_where_a_string_lies():
    assert strings.region(X64, X64.stack_top - 0x100) == "stack"
    assert strings.region(X64, X64.arena_base + 0x10) == "heap"
    assert strings.region(X64, X64.input_base + 0x10) == "an input buffer"


# ------------------------------------------------------- end to end

SOURCE = r"""
#include <windows.h>
#include <stdio.h>
static const unsigned char enc[] = {0x3d,0x21,0x21,0x25,0x6f,0x7a,0x7a,0x30,
    0x2d,0x34,0x38,0x25,0x39,0x30,0x7b,0x21,0x30,0x26,0x21,0x7a,0x32,0x34,
    0x21,0x30,0x7b,0x25,0x3d,0x25};
static const char plain[] = "PlainStaticText";
volatile char sink;

int decode(int n)
{
    char out[64];
    unsigned i;
    for (i = 0; i < sizeof enc; i++) out[i] = enc[i] ^ 0x55;
    out[i] = 0;
    volatile char stack[] = {'k','e','r','n','e','l','3','2','.','d','l','l',0};
    WCHAR wide[16];
    const char key[] = "Software\\Run";
    for (i = 0; key[i]; i++) wide[i] = key[i];
    wide[i] = 0;
    sink = stack[3];
    return lstrlenA(out) + lstrlenW(wide) + n;
}
int copies(const char *given, int n)
{
    char a[32], b[32];
    unsigned i;
    for (i = 0; plain[i]; i++) a[i] = plain[i];
    a[i] = 0;
    for (i = 0; i < 16; i++) b[i] = given[i];
    b[16] = 0;
    return lstrlenA(a) + lstrlenA(b) + n;
}
int wipes(int n)
{
    char name[16];
    unsigned i;
    static const unsigned char enc[] = {0x30,0x23,0x3c,0x39,0x7b,0x31,0x39,0x39};
    volatile unsigned char key = 0x55;     /* decoded at run time, not folded */
    for (i = 0; i < sizeof enc; i++) name[i] = enc[i] ^ key;
    name[i] = 0;
    HMODULE h = LoadLibraryA(name);
    SecureZeroMemory(name, sizeof name);
    return (h != 0) + n;
}
int formats(int n)
{
    char out[32];
    sprintf(out, "id=%d&v=%d", n, 7);
    return lstrlenA(out);
}
"""

TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _run(tmp_path, target, compiler, function, args):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    from elenchus.explore import as_json, run_function
    path, address, _, _ = build_q(SOURCE, function, tmp_path, target)["O2"]
    result = as_json(run_function(path, address, args, target=target))
    return path, address, {(s["text"], s["wide"]): s
                           for s in result.get("strings", ())}


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_decoded_stacked_and_widened_strings_are_found(tmp_path, target,
                                                       compiler):
    _, _, found = _run(tmp_path, target, compiler, "decode", ["1"])
    assert ("http://example.test/gate.php", False) in found
    assert ("kernel32.dll", False) in found
    assert ("Software\\Run", True) in found
    url = found[("http://example.test/gate.php", False)]
    assert url["where"] == "stack" and int(url["writer"], 16) > 0


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_copies_of_the_binarys_text_and_of_the_input_are_not_reported(
        tmp_path, target, compiler):
    _, _, found = _run(tmp_path, target, compiler, "copies",
                       ["buf:64", "1"])
    assert found == {}


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_string_used_and_wiped_is_found_with_its_call(tmp_path, target,
                                                        compiler, monkeypatch):
    from elenchus.emulation import system
    # A stock Windows, where evil.dll is not on disk: LoadLibrary is NULL.
    monkeypatch.setattr(system, "_listing",
                        lambda bits: frozenset({"system32\\", "system\\"}))
    _, _, found = _run(tmp_path, target, compiler, "wipes", ["1"])
    name = found[("evil.dll", False)]
    assert name["passed_to"] == "LoadLibraryA" and name["wiped"]


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_string_a_stub_formats_is_found_at_the_call(tmp_path, target,
                                                      compiler):
    _, _, found = _run(tmp_path, target, compiler, "formats", ["42"])
    assert ("id=42&v=7", False) in found


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_certificate_carries_the_built_strings(tmp_path, target, compiler):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address, _ = _run(tmp_path, target, compiler, "decode", ["1"])
    cert = verify_equivalence(path, address, SOURCE, "decode", cache=tmp_path,
                              target=target,
                              variables=variables_by_name(path, target))
    assert cert["verdict"] == "survived", cert["reason"]
    assert "http://example.test/gate.php" in {s["text"]
                                              for s in cert["strings"]}
