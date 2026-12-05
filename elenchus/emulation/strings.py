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
string a stub wrote (sprintf), the call.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_LENGTH = 4
MAX_LENGTH = 256
STRING_LIMIT = 64
STORE_LIMIT = 1 << 18

# Bytes text is made of: printable ASCII, tab, line breaks.
TEXT = frozenset(range(0x20, 0x7F)) | {0x09, 0x0A, 0x0D}


@dataclass(frozen=True)
class Built:
    """A string the function wrote: its text, where it lies, which
    instruction wrote its first character, and whether it is UTF-16."""
    text: str
    address: int
    writer: int
    wide: bool = False


# For bytes.translate: deleting these leaves only the text a store holds.
_NOT_TEXT = bytes(b for b in range(256) if b not in TEXT)


class Written:
    """The stores that held text, each with its writer. Most stores hold
    none - pointers, counters - and are passed over at C speed; what a
    later store overwrote is found at the end, against memory as it stands."""

    def __init__(self):
        self.stores: list = []
        self.full = False

    def value(self, address: int, size: int, value: int, writer) -> None:
        """A store of `value`; `writer()` gives the storing instruction,
        asked only of a store that holds text."""
        data = (value & ((1 << 8 * size) - 1)).to_bytes(size, "little")
        if data.translate(None, _NOT_TEXT):
            self._keep(address, data, writer())

    def data(self, address: int, data: bytes, writer: int) -> None:
        if data.translate(None, _NOT_TEXT):
            self._keep(address, data, writer)

    def _keep(self, address: int, data: bytes, writer: int) -> None:
        if len(self.stores) < STORE_LIMIT:
            self.stores.append((address, data, writer))
        else:
            self.full = True

    def strings(self, read) -> list:
        """Every run of text the function wrote that is still in memory,
        ASCII and UTF-16LE. `read(address, size)` reads memory as the run
        left it; a character counts only if the function wrote it there."""
        mine: dict = {}
        # Letters stored as UTF-16 is stored: by a store of whole 16-bit
        # units whose high halves are all zero. The last letter of an ASCII
        # string next to its terminator is not one.
        wide: dict = {}
        for address, data, writer in self.stores:
            shaped = len(data) % 2 == 0 and not any(data[1::2])
            for offset, byte in enumerate(data):
                if byte in TEXT:
                    mine[address + offset] = (byte, writer)
                    wide[address + offset] = shaped and offset % 2 == 0
                else:
                    mine.pop(address + offset, None)
                    wide.pop(address + offset, None)
        if not mine:
            return []
        found = []
        addresses = sorted(mine)
        start = previous = addresses[0]
        for address in addresses[1:] + [None]:
            # A gap of one byte may be UTF-16's zero half: keep it in the span.
            if address is not None and address - previous <= 2:
                previous = address
                continue
            found += self._in(start, previous + 3, mine, wide, read)
            if address is not None:
                start = previous = address
        return found

    def _in(self, low: int, high: int, mine: dict, wide: dict,
            read) -> list:
        try:
            memory = bytes(read(low, high - low))
        except Exception:                          # noqa: BLE001 - unmapped
            return []
        found = []

        def letter(at):
            """A character the function stored there, still there."""
            entry = mine.get(at)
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
                                   low + start, mine[low + start][1]))
            start = None
        # UTF-16LE: stretches of characters stored as UTF-16 is stored.
        for parity in (0, 1):
            start = None
            i = parity
            while i <= len(memory):
                if i + 1 < len(memory) and memory[i + 1] == 0 and \
                        letter(low + i) and wide.get(low + i):
                    if start is None:
                        start = i
                elif start is not None:
                    if (i - start) // 2 >= MIN_LENGTH:
                        text = memory[start:i].decode("utf-16-le")
                        found.append(Built(text[:MAX_LENGTH], low + start,
                                           mine[low + start][1], True))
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
    seen, kept = set(), []
    for item in found:
        key = (item.text, item.wide)
        if key in seen or len(set(item.text)) == 1:
            continue
        if _present(item.text, item.wide, supplied):
            continue
        seen.add(key)
        kept.append(item)
        if len(kept) >= STRING_LIMIT:
            break
    return tuple(kept)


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
