"""Strings a function builds while it runs (docs/roadmap.md, M4).

Protected code and malware keep their strings out of sight - a C2 address,
a registry path, an API name - encrypted in the binary or built a
character at a time on the stack, and decode them just before use. Mandiant's
FLOSS answers this by emulating the function and reading what it wrote.
Every Elenchus run already emulates, so every run can answer it: each byte
the function stores is kept with the instruction that stored it, and when
the run ends the readable text among them is what the function built.

What is reported is a fact of the run, not a guess, so what the run itself
supplied is left out:

  - text already in the binary, in the run's world (the process block, the
    module list), or in a system DLL's image: copied, not built;
  - text in the input the run gave the function: its buffers' invented
    bytes, its strings, its globals;
  - text from invented memory, which differs between seeds: a string is
    kept only when the run's other seed built it too (`agreed`).

A string is at least MIN_LENGTH characters, ASCII or UTF-16LE, and is
reported with the instruction that wrote its first character - for a
string a stub wrote (sprintf), the call. A string erased before the run
ended is caught just before the store that erases it (M4.1); a string
handed to a call - LoadLibraryA's name, a URL to an unstubbed InternetOpen
- is reported with the call, even when the run stops there.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

MIN_LENGTH = 4
MAX_LENGTH = 256
STRING_LIMIT = 64
LETTER_LIMIT = 1 << 18

# Bytes text is made of: printable ASCII, tab, line breaks.
TEXT = frozenset(range(0x20, 0x7F)) | {0x09, 0x0A, 0x0D}


@dataclass(frozen=True)
class Built:
    """A string the function wrote: its text, where it lies, which
    instruction wrote its first character, whether it is UTF-16, whether
    it was erased before the run ended (seen just before), and the API it
    was handed to, if any."""
    text: str
    address: int
    writer: int
    wide: bool = False
    wiped: bool = False
    passed_to: str = ""


# For bytes.translate: deleting these leaves only the text a store holds.
_NOT_TEXT = bytes(b for b in range(256) if b not in TEXT)
PAGE_SHIFT = 12


class Written:
    """The text the function has stored, letter by letter, as it stands:
    each letter with its writer and whether it was stored as UTF-16 is.

    Most stores hold no text - pointers, counters - and are passed over at
    C speed. A store that would erase letters is seen before it lands (the
    write hook runs first), so a string decoded, used and wiped is caught
    as it was. And a call can ask whether an argument points at one."""

    def __init__(self):
        self.text: dict = {}
        self.pages: set = set()
        self.captured: list = []
        self.read = None          # memory as it stands; the harness sets it
        self.full = False

    def value(self, address: int, size: int, value: int, writer) -> None:
        """A store of `value`; `writer()` gives the storing instruction,
        asked only of a store that holds text."""
        data = (value & ((1 << 8 * size) - 1)).to_bytes(size, "little")
        if data.translate(None, _NOT_TEXT):
            self._keep(address, data, writer())
        elif self.pages and ((address >> PAGE_SHIFT) in self.pages or
                             ((address + size - 1) >> PAGE_SHIFT)
                             in self.pages):
            self._erase(address, len(data))

    def data(self, address: int, data: bytes, writer: int) -> None:
        """A stub's write, given before it lands."""
        if data.translate(None, _NOT_TEXT):
            self._keep(address, data, writer)
        elif self.pages:
            self._erase(address, len(data))

    def _keep(self, address: int, data: bytes, writer: int) -> None:
        # Letters stored as UTF-16 is stored: a store of whole 16-bit units
        # whose high halves are all zero. The last letter of an ASCII string
        # beside its terminator is not one.
        shaped = len(data) % 2 == 0 and not any(data[1::2])
        text = self.text
        if len(text) >= LETTER_LIMIT:
            self.full = True
            return
        self.pages.add(address >> PAGE_SHIFT)
        self.pages.add((address + len(data) - 1) >> PAGE_SHIFT)
        for offset, byte in enumerate(data):
            at = address + offset
            if byte in TEXT:
                text[at] = (byte, writer, shaped and offset % 2 == 0)
            elif at in text:
                self._erase(at, 1)

    def _erase(self, address: int, size: int) -> None:
        if size == 1:
            if address not in self.text:
                return
            hit = [address]
        else:
            found = self.text.keys() & range(address, address + size)
            if not found:
                return
            hit = sorted(found)
        if self.read is not None and len(self.captured) < STRING_LIMIT and \
                self._in_a_run(hit[0]) and not self._caught(hit[0]):
            for item in self._strings_at(hit[0]):
                # A wipe starts where the buffer starts: letters before it
                # belong to a neighbour, not to the string wiped.
                unit = 2 if item.wide else 1
                skip = (hit[0] - item.address) // unit
                if len(item.text) - skip >= MIN_LENGTH:
                    self.captured.append(replace(
                        item, text=item.text[skip:], address=hit[0],
                        writer=self.text[hit[0]][1], wiped=True))
        for a in hit:
            del self.text[a]

    def _in_a_run(self, address: int) -> bool:
        """Whether `address` is among MIN_LENGTH letters in a row, a byte or
        a UTF-16 unit apart - a few dictionary lookups, so a lone letter
        overwritten (a counter's byte) costs no scan of memory."""
        text = self.text
        for step in (1, 2):
            count = 1
            for direction in (-step, step):
                at = address + direction
                while at in text and count < MIN_LENGTH:
                    count += 1
                    at += direction
            if count >= MIN_LENGTH:
                return True
        return False

    def _caught(self, address: int) -> bool:
        """Whether a wiped string already caught holds `address`: a string
        erased a byte at a time (rep stosb) is caught once, whole."""
        return any(c.wiped and c.address <= address < c.address
                   + len(c.text) * (2 if c.wide else 1) for c in self.captured)

    def _strings_at(self, address: int) -> list:
        """The strings that hold `address`, from memory as it is now."""
        low = max(address - 2 * MAX_LENGTH, 0)
        found = self._in(low, address + 2 * MAX_LENGTH + 2, self.read,
                         address)
        return [b for b in found
                if b.address <= address < b.address
                + len(b.text) * (2 if b.wide else 1)]

    def passed(self, pointers, name: str) -> None:
        """A call to `name` with these arguments: any that points at a
        string the function built is recorded as handed to it."""
        if not self.text or self.read is None:
            return
        for pointer in pointers:
            if pointer not in self.text or len(self.captured) >= STRING_LIMIT:
                continue
            for item in self._in(pointer, pointer + 2 * MAX_LENGTH + 2,
                                 self.read, pointer):
                if item.address == pointer:
                    self.captured.append(replace(item, passed_to=name))
                    break

    def strings(self, read) -> list:
        """The strings handed to calls or wiped on the way, then every run
        of text the function wrote that is still in memory."""
        found = list(self.captured)
        addresses = sorted(self.text)
        if not addresses:
            return found
        start = previous = addresses[0]
        for address in addresses[1:] + [None]:
            # A gap of one byte may be UTF-16's zero half: keep it in the span.
            if address is not None and address - previous <= 2:
                previous = address
                continue
            found += self._in(start, previous + 3, read)
            if address is not None:
                start = previous = address
        return found

    def _in(self, low: int, high: int, read, anchor: int | None = None) -> list:
        try:
            memory = bytes(read(low, high - low))
        except Exception:                          # noqa: BLE001 - unmapped
            # The window reaches past mapped memory - the top of the stack:
            # the page that holds the string will do.
            at = low if anchor is None else anchor
            low = max(low, at & ~0xFFF)
            high = min(high, (at | 0xFFF) + 1)
            try:
                memory = bytes(read(low, high - low))
            except Exception:                      # noqa: BLE001 - unmapped
                return []
        text = self.text
        found = []

        def letter(at):
            """A character the function stored there, still there."""
            entry = text.get(at)
            return entry is not None and entry[0] == memory[at - low]

        # ASCII: stretches of the function's own printable characters.
        start = None
        for i in range(len(memory) + 1):
            if i < len(memory) and letter(low + i):
                if start is None:
                    start = i
                continue
            if start is not None and i - start >= MIN_LENGTH:
                found.append(Built(memory[start:i].decode("ascii")[:MAX_LENGTH],
                                   low + start, text[low + start][1]))
            start = None
        # UTF-16LE: stretches of characters stored as UTF-16 is stored.
        for parity in (0, 1):
            start = None
            i = parity
            while i <= len(memory):
                if i + 1 < len(memory) and memory[i + 1] == 0 and \
                        letter(low + i) and text[low + i][2]:
                    if start is None:
                        start = i
                elif start is not None:
                    if (i - start) // 2 >= MIN_LENGTH:
                        word = memory[start:i].decode("utf-16-le")
                        found.append(Built(word[:MAX_LENGTH], low + start,
                                           text[low + start][1], True))
                    start = None
                i += 2
        return found


def written(arena) -> Written:
    existing = arena.state.get("written")
    if existing is None:
        existing = arena.state["written"] = Written()
    return existing


def _present(text: str, wide: bool, blobs) -> bool:
    needle = text.encode("utf-16-le" if wide else "ascii")
    return any(needle in blob for blob in blobs)


def built(found: list, supplied) -> tuple:
    """The strings the function built: those not in `supplied` (blobs of
    what the run gave it), one per text and encoding, at most
    STRING_LIMIT."""
    kept: dict = {}
    for item in found:
        key = (item.text, item.wide)
        if key in kept:
            # One string, seen more than once: wiped, handed to a call,
            # still there - say all of it.
            have = kept[key]
            kept[key] = replace(have, wiped=have.wiped or item.wiped,
                                passed_to=have.passed_to or item.passed_to)
            continue
        if len(set(item.text)) == 1 or len(kept) >= STRING_LIMIT:
            continue
        if _present(item.text, item.wide, supplied):
            continue
        kept[key] = item
    return tuple(kept.values())


def agreed(first: tuple, second: tuple) -> tuple:
    """The strings both seeds' runs built: what invented memory made
    differs between them."""
    other = {(s.text, s.wide) for s in second}
    return tuple(s for s in first if (s.text, s.wide) in other)


def region(arch, address: int) -> str:
    if arch.stack_top - arch.stack_size <= address < arch.stack_top:
        return "stack"
    if arch.arena_base <= address < arch.arena_end:
        return "heap"
    if arch.input_base <= address < arch.input_end:
        return "an input buffer"
    return "memory"
