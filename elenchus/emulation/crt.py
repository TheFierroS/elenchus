"""More of the C runtime: formatted output, character classes, numbers from
text, rand, and a file system with no files (C9, docs/roadmap.md).

Chosen by measurement, as docs/verifier.md asks: over the true claims V0-E
left silent on an import in 5000 files, sprintf was the import met most,
then the file calls, rand and srand, _vsnprintf and _vscprintf; D0 met the
same names, tolower among them. Each stub here is held to the three rules
of docs/verifier.md: the behaviour the C standard - and, where it leaves a
choice, Microsoft's documented C runtime - gives the function, nothing
more; its own test; deterministic.

Windows sizes apply: `long` is 32 bits on both x86 and x86-64.

What a stub cannot do exactly it declines (StubDeclined), so the input is
inconclusive - a floating-point conversion in a format, `%p`, `%n`, a wide
or 64-bit length modifier, a character class asked of a value no table
holds.
"""

from __future__ import annotations

from elenchus.emulation.harness import StubDeclined

ERANGE = 34
ENOENT = 2
EBADF = 9

CSTRING_CAP = 1 << 20


# --- the runtime's own state -------------------------------------------------

def runtime_state(m, name: str, size: int = 64) -> int:
    """The address of a per-name zeroed block, allocated once per run: what
    a runtime function hands out a pointer to (errno, the stdio table)."""
    cache = m.arena.runtime_state
    if name not in cache:
        address = m.arena.allocate(size)
        m.write(address, b"\x00" * size)
        cache[name] = address
    return cache[name]


def set_errno(m, value: int) -> None:
    """errno, where `_errno()` points (stubs.errno_location)."""
    m.write(runtime_state(m, "errno", 8), (value & 0xFFFFFFFF).to_bytes(4, "little"))


def _word(m) -> int:
    """Bytes in a pointer of the run: 8 on x86-64, 4 on x86."""
    return getattr(m, "word", 8)


def _cstring(m, address, limit=CSTRING_CAP):
    out = bytearray()
    while len(out) < limit:
        byte = m.read(address + len(out), 1)[0]
        if byte == 0:
            return bytes(out)
        out.append(byte)
    if limit < CSTRING_CAP:
        return bytes(out)
    raise StubDeclined("string longer than the cap, or unterminated")


def _int32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >> 31 else value


# --- formatted output: sprintf and its kin -----------------------------------

class Arguments:
    """A variadic call's arguments, one at a time, from a stub's own
    argument positions (sprintf) or from a va_list (vsprintf).

    On Windows a va_list is a pointer to the arguments laid out in slots:
    8 bytes each on x86-64, 4 on x86. Only int-sized values and pointers
    are ever taken, each one slot."""

    def __init__(self, m, first: int | None = None, va_list: int | None = None):
        self.m, self.index, self.va = m, first, va_list

    def next(self) -> int:
        word = _word(self.m)
        if self.va is not None:
            value = int.from_bytes(self.m.read(self.va, word), "little")
            self.va += word
            return value
        value = self.m.arg(self.index)
        self.index += 1
        return value


_FLAGS = b"-+ #0"
_INTEGER = b"diouxX"


def format_string(fmt: bytes, args: Arguments) -> bytes:
    """What printf writes for fmt and args, for the conversions it can do
    exactly: d i o u x X c s and %%, with flags, width and precision (each
    may be *), and the length modifiers hh, h and l (32 bits on Windows).
    Anything else declines."""
    out = bytearray()
    i = 0
    while i < len(fmt):
        c = fmt[i]
        if c != ord("%"):
            out.append(c)
            i += 1
            continue
        i += 1
        flags = set()
        while i < len(fmt) and fmt[i] in _FLAGS:
            flags.add(chr(fmt[i]))
            i += 1
        width = None
        if i < len(fmt) and fmt[i] == ord("*"):
            width = _int32(args.next())
            if width < 0:
                flags.add("-")
                width = -width
            i += 1
        else:
            start = i
            while i < len(fmt) and chr(fmt[i]).isdigit():
                i += 1
            width = int(fmt[start:i]) if i > start else None
        precision = None
        if i < len(fmt) and fmt[i] == ord("."):
            i += 1
            if i < len(fmt) and fmt[i] == ord("*"):
                precision = _int32(args.next())
                if precision < 0:
                    precision = None          # as if omitted
                i += 1
            else:
                start = i
                while i < len(fmt) and chr(fmt[i]).isdigit():
                    i += 1
                precision = int(fmt[start:i] or b"0")
        length = ""
        while i < len(fmt) and chr(fmt[i]) in "hlLqjztI":
            length += chr(fmt[i])
            i += 1
        if length not in ("", "h", "hh", "l"):
            raise StubDeclined(f"length modifier {length!r} in a format")
        if i >= len(fmt):
            raise StubDeclined("a format ending inside a conversion")
        conversion = fmt[i]
        i += 1
        if conversion == ord("%"):
            out += b"%"
            continue
        if conversion in _INTEGER:
            out += _format_integer(chr(conversion), args.next(), flags, width,
                                   precision, length)
        elif conversion == ord("c"):
            if length == "l":
                raise StubDeclined("a wide character in a format")
            out += _pad(bytes([args.next() & 0xFF]), flags, width)
        elif conversion == ord("s"):
            if length == "l":
                raise StubDeclined("a wide string in a format")
            address = args.next() & ((1 << (8 * _word(args.m))) - 1)
            if address == 0:
                # The runtimes print "(null)" here, but C leaves it
                # undefined; not guessed.
                raise StubDeclined("a null string in a format")
            text = (_cstring(args.m, address, precision) if precision is not None
                    else _cstring(args.m, address))
            out += _pad(text, flags, width)
        else:
            raise StubDeclined(f"conversion %{chr(conversion)} in a format")
        if len(out) > CSTRING_CAP:
            raise StubDeclined("formatted output past the cap")
    return bytes(out)


def _format_integer(conversion, raw, flags, width, precision, length) -> bytes:
    bits = {"hh": 8, "h": 16}.get(length, 32)
    value = raw & ((1 << bits) - 1)
    negative = False
    if conversion in "di":
        if value >> (bits - 1):
            value -= 1 << bits
        negative, value = value < 0, abs(value)
    base = {"o": 8, "x": 16, "X": 16}.get(conversion, 10)
    digits = ""
    n = value
    while n:
        digits = "0123456789abcdef"[n % base] + digits
        n //= base
    if conversion == "X":
        digits = digits.upper()
    if precision is None:
        digits = digits or "0"
    else:
        digits = digits.rjust(precision, "0")     # precision 0, value 0: ""
    prefix = ""
    if conversion in "di":
        prefix = "-" if negative else "+" if "+" in flags else " " if " " in flags else ""
    elif "#" in flags:
        if conversion == "o" and not digits.startswith("0"):
            digits = "0" + digits
        elif conversion in "xX" and value:
            prefix = "0" + conversion
    body = digits
    if width is not None and "0" in flags and "-" not in flags and precision is None:
        body = digits.rjust(width - len(prefix), "0")
    return _pad((prefix + body).encode(), flags, width)


def _pad(text: bytes, flags, width) -> bytes:
    if width is None or len(text) >= width:
        return text
    fill = b" " * (width - len(text))
    return text + fill if "-" in flags else fill + text


def sprintf(m) -> None:
    """int sprintf(char *buf, const char *fmt, ...). The text and a NUL into
    buf; the text's length."""
    text = format_string(_cstring(m, m.arg(1)), Arguments(m, first=2))
    m.write(m.arg(0), text + b"\x00")
    m.set_return(len(text))


def vsprintf(m) -> None:
    """int vsprintf(char *buf, const char *fmt, va_list ap)."""
    text = format_string(_cstring(m, m.arg(1)), Arguments(m, va_list=m.arg(2)))
    m.write(m.arg(0), text + b"\x00")
    m.set_return(len(text))


def vscprintf(m) -> None:
    """int _vscprintf(const char *fmt, va_list ap). The length the text
    would have, nothing written."""
    text = format_string(_cstring(m, m.arg(0)), Arguments(m, va_list=m.arg(1)))
    m.set_return(len(text))


def _bounded_write(m, buffer, count, text) -> None:
    """_snprintf's rule, as Microsoft documents it: with len the text's
    length, len < count writes it and a NUL and returns len; len == count
    writes it, no NUL, and returns len; len > count writes count bytes, no
    NUL, and returns a negative value."""
    m.bound(count)
    if len(text) < count:
        m.write(buffer, text + b"\x00")
        m.set_return(len(text))
    elif len(text) == count:
        if count:
            m.write(buffer, text)
        m.set_return(len(text))
    else:
        if count:
            m.write(buffer, text[:count])
        m.set_return((1 << 64) - 1)                # -1


def snprintf_ms(m) -> None:
    """int _snprintf(char *buf, size_t count, const char *fmt, ...)."""
    text = format_string(_cstring(m, m.arg(2)), Arguments(m, first=3))
    _bounded_write(m, m.arg(0), m.arg(1), text)


def vsnprintf_ms(m) -> None:
    """int _vsnprintf(char *buf, size_t count, const char *fmt, va_list ap)."""
    text = format_string(_cstring(m, m.arg(2)), Arguments(m, va_list=m.arg(3)))
    _bounded_write(m, m.arg(0), m.arg(1), text)


FORMATTED = {
    "sprintf": sprintf,
    "vsprintf": vsprintf,
    "_vscprintf": vscprintf,
    "_snprintf": snprintf_ms,
    "_vsnprintf": vsnprintf_ms,
}


# --- character classes: the C locale ----------------------------------------

# Microsoft's ctype bits, and the table the C locale gives - ASCII only, so
# 128 to 255 belong to no class.
_UPPER, _LOWER, _DIGIT, _SPACE, _PUNCT, _CONTROL, _BLANK, _HEX = (
    0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80)
_ALPHA = 0x100 | _UPPER | _LOWER


def _class_of(c: int) -> int:
    if c == 0x20:
        return _SPACE | _BLANK
    if c == 0x09:
        return _CONTROL | _SPACE | _BLANK
    if 0x0A <= c <= 0x0D:
        return _CONTROL | _SPACE
    if c < 0x20 or c == 0x7F:
        return _CONTROL
    if 0x30 <= c <= 0x39:
        return _DIGIT | _HEX
    if 0x41 <= c <= 0x46:
        return 0x100 | _UPPER | _HEX
    if 0x47 <= c <= 0x5A:
        return 0x100 | _UPPER
    if 0x61 <= c <= 0x66:
        return 0x100 | _LOWER | _HEX
    if 0x67 <= c <= 0x7A:
        return 0x100 | _LOWER
    if c < 0x80:
        return _PUNCT
    return 0


CTYPE = tuple(_class_of(c) for c in range(256))


def _character(m) -> int:
    """The argument, which C allows to be EOF or an unsigned char's value."""
    c = _int32(m.arg(0))
    if c == -1:
        return -1
    if not 0 <= c <= 255:
        raise StubDeclined(f"character class of {c}, outside unsigned char")
    return c


def _classifier(mask: int):
    def stub(m) -> None:
        c = _character(m)
        m.set_return(0 if c < 0 else CTYPE[c] & mask)
    return stub


def tolower(m) -> None:
    """int tolower(int c). In the C locale, A-Z to a-z; anything else as is."""
    c = _character(m)
    m.set_return((c + 32 if 0x41 <= c <= 0x5A else c) & 0xFFFFFFFF)


def toupper(m) -> None:
    """int toupper(int c). In the C locale, a-z to A-Z; anything else as is."""
    c = _character(m)
    m.set_return((c - 32 if 0x61 <= c <= 0x7A else c) & 0xFFFFFFFF)


CHARACTER = {
    "isalpha": _classifier(_ALPHA),
    "isupper": _classifier(_UPPER),
    "islower": _classifier(_LOWER),
    "isdigit": _classifier(_DIGIT),
    "isxdigit": _classifier(_HEX),
    "isspace": _classifier(_SPACE),
    "ispunct": _classifier(_PUNCT),
    "isalnum": _classifier(_ALPHA | _DIGIT),
    "isprint": _classifier(_BLANK | _PUNCT | _ALPHA | _DIGIT),
    "isgraph": _classifier(_PUNCT | _ALPHA | _DIGIT),
    "iscntrl": _classifier(_CONTROL),
    "tolower": tolower,
    "toupper": toupper,
}


# --- numbers from text: strtol and its kin ----------------------------------

def _parse_integer(text: bytes, base: int):
    """(value, digits consumed, negative) of strtol's parse, or None where no
    conversion is performed. C99 7.20.1.4."""
    i = 0
    while i < len(text) and text[i] in b" \t\n\v\f\r":
        i += 1
    negative = False
    if i < len(text) and text[i] in b"+-":
        negative = text[i] == ord("-")
        i += 1
    if base in (0, 16) and text[i:i + 2].lower() == b"0x" and (
            i + 2 < len(text) and chr(text[i + 2]).lower() in "0123456789abcdef"):
        i += 2
        base = 16
    elif base == 0:
        base = 8 if text[i:i + 1] == b"0" else 10
    start, value = i, 0
    while i < len(text):
        c = chr(text[i])
        digit = (int(c, 36) if c.isascii() and c.isalnum() else 99)
        if digit >= base:
            break
        value = value * base + digit
        i += 1
    if i == start:
        return None
    return value, i, negative


def _strto(m, signed: bool) -> None:
    address, end_pointer, base = m.arg(0), m.arg(1), _int32(m.arg(2))
    if base not in range(2, 37) and base != 0:
        raise StubDeclined(f"strtol base {base}")
    text = _cstring(m, address)
    parsed = _parse_integer(text, base)
    word = _word(m)
    if parsed is None:
        result, end = 0, address
    else:
        value, consumed, negative = parsed
        end = address + consumed
        if signed:
            result = -value if negative else value
            if result > 0x7FFFFFFF:
                result = 0x7FFFFFFF
                set_errno(m, ERANGE)
            elif result < -0x80000000:
                result = -0x80000000
                set_errno(m, ERANGE)
        else:
            if value > 0xFFFFFFFF:
                result = 0xFFFFFFFF
                set_errno(m, ERANGE)
            else:
                result = (-value if negative else value) & 0xFFFFFFFF
    if end_pointer & ((1 << (8 * word)) - 1):
        m.write(end_pointer, end.to_bytes(word, "little"))
    m.set_return(result & 0xFFFFFFFF)


def strtol(m) -> None:
    """long strtol(const char *s, char **end, int base), long 32-bit."""
    _strto(m, signed=True)


def strtoul(m) -> None:
    """unsigned long strtoul(const char *s, char **end, int base)."""
    _strto(m, signed=False)


def atoi(m) -> None:
    """int atoi(const char *s). strtol in base 10 where it fits; C leaves
    an overflow undefined, so one declines."""
    parsed = _parse_integer(_cstring(m, m.arg(0)), 10)
    if parsed is None:
        m.set_return(0)
        return
    value, _, negative = parsed
    result = -value if negative else value
    if not -0x80000000 <= result <= 0x7FFFFFFF:
        raise StubDeclined("atoi of a value past int")
    m.set_return(result & 0xFFFFFFFF)


NUMBERS = {
    "strtol": strtol,
    "strtoul": strtoul,
    "atoi": atoi,
    "atol": atoi,              # long is int's width on Windows
}


# --- rand: the C runtime's own generator ------------------------------------

def _random_state(m) -> dict:
    state = m.arena.state
    state.setdefault("rand", 1)        # as if srand(1), C 7.20.2.2
    return state


def rand(m) -> None:
    """int rand(void). Microsoft's generator: state * 214013 + 2531011,
    bits 16 to 30 of the new state."""
    state = _random_state(m)
    state["rand"] = (state["rand"] * 214013 + 2531011) & 0xFFFFFFFF
    m.set_return((state["rand"] >> 16) & 0x7FFF)


def srand(m) -> None:
    """void srand(unsigned seed)."""
    _random_state(m)["rand"] = m.arg(0) & 0xFFFFFFFF


RANDOM = {"rand": rand, "srand": srand}


# --- wide strings ------------------------------------------------------------

def wcslen(m) -> None:
    """size_t wcslen(const wchar_t *s). 2-byte units before the 0 unit."""
    address, n = m.arg(0), 0
    while n < CSTRING_CAP:
        if m.read(address + 2 * n, 2) == b"\x00\x00":
            m.set_return(n)
            return
        n += 1
    raise StubDeclined("wide string longer than the cap, or unterminated")


WIDE = {"wcslen": wcslen}


# --- files: a file system with no files --------------------------------------

# The run's world has no files: opening one fails as opening a file that is
# not there fails, with ENOENT, the same in both versions. A function that
# handles the failure is judged on that path; one that goes on to read a
# stream it never got faults, inconclusive. The standard handles 0, 1 and 2
# exist, and what is written to 1 or 2 is output (as fwrite is).

def fopen(m) -> None:
    """FILE *fopen(const char *path, const char *mode). NULL, ENOENT."""
    set_errno(m, ENOENT)
    m.set_return(0)


def open_(m) -> None:
    """int _open(const char *path, int flags, ...). -1, ENOENT."""
    set_errno(m, ENOENT)
    m.set_return(0xFFFFFFFF)


def close_(m) -> None:
    """int _close(int fd). 0 for a standard handle, else -1 and EBADF."""
    if _int32(m.arg(0)) in (0, 1, 2):
        m.set_return(0)
        return
    set_errno(m, EBADF)
    m.set_return(0xFFFFFFFF)


def write_(m) -> None:
    """int _write(int fd, const void *buf, unsigned n). n for stdout or
    stderr, else -1 and EBADF."""
    if _int32(m.arg(0)) in (1, 2):
        m.set_return(m.arg(2) & 0xFFFFFFFF)
        return
    set_errno(m, EBADF)
    m.set_return(0xFFFFFFFF)


FILES = {"fopen": fopen, "_open": open_, "_close": close_}
# Output, and counted as such (compare.STREAM_OUTPUT).
FILE_OUTPUT = {"_write": write_}


# --- compiler helpers: 64-bit arithmetic on 32-bit x86 --------------------------
#
# A 32-bit compiler has no instruction for a 64-bit division, so it calls a
# helper: GCC's libgcc (__divdi3 and kin, cdecl, each 64-bit argument two
# stack slots, the result in EDX:EAX) and MSVC's runtime (_alldiv and kin,
# the same but stdcall: the helper pops its own 16 bytes). Their result is
# C's: the quotient truncated toward zero, the remainder taking the
# dividend's sign. A zero divisor raises #DE in MSVC's helper and is
# undefined in C; INT64_MIN / -1 overflows. Both are declined rather than
# given a value. Only on 32-bit: a 64-bit build never calls them.

def _int64_args(m, count: int) -> list:
    if _word(m) != 4:
        raise StubDeclined("a 32-bit compiler helper called in a 64-bit run")
    words = [m.arg(i) & 0xFFFFFFFF for i in range(2 * count)]
    return [words[2 * i] | words[2 * i + 1] << 32 for i in range(count)]


def _signed64(value: int) -> int:
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >> 63 else value


def _return64(m, value: int) -> None:
    value &= (1 << 64) - 1
    m.set_return(value & 0xFFFFFFFF)
    high = getattr(m, "set_return_high", None)
    if high is not None:
        high(value >> 32)


def _divide(signed: bool, remainder: bool):
    def helper(m) -> None:
        a, b = _int64_args(m, 2)
        if signed:
            a, b = _signed64(a), _signed64(b)
        if b == 0:
            raise StubDeclined("64-bit division by zero")
        if signed and a == -(1 << 63) and b == -1:
            raise StubDeclined("INT64_MIN / -1 overflows")
        quotient = abs(a) // abs(b)
        if (a < 0) != (b < 0):
            quotient = -quotient
        _return64(m, a - quotient * b if remainder else quotient)
    return helper


def _multiply(m) -> None:
    a, b = _int64_args(m, 2)
    _return64(m, a * b)


def _stdcall(slots: int, stub):
    def wrapped(m) -> None:
        stub(m)
    wrapped.stdcall_slots = slots
    wrapped.__doc__ = stub.__doc__
    return wrapped


COMPILER_HELPERS = {
    # libgcc, cdecl
    "__divdi3": _divide(True, False),
    "__moddi3": _divide(True, True),
    "__udivdi3": _divide(False, False),
    "__umoddi3": _divide(False, True),
    # MSVC, stdcall
    "_alldiv": _stdcall(4, _divide(True, False)),
    "_allrem": _stdcall(4, _divide(True, True)),
    "_aulldiv": _stdcall(4, _divide(False, False)),
    "_aullrem": _stdcall(4, _divide(False, True)),
    "_allmul": _stdcall(4, _multiply),
}
