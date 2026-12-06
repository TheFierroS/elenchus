"""x86-64 stack unwinding, as RtlVirtualUnwind does it (M5.2).

An exception on x86-64 is looked for, frame by frame, in each function's
unwind data: the image's .pdata says, for every function that is not a
leaf, where its UNWIND_INFO is, and the unwind codes there undo the
function's prolog - the registers it pushed or saved, the stack it took,
the frame register it set - so the caller's registers come back. A leaf
function has no entry: its return address is on top of the stack.

The rules here are the documented ones (Microsoft's "x64 exception
handling": UNWIND_INFO, UNWIND_CODE, chained info) and, where the
documentation leaves it to the implementation, Wine's RtlVirtualUnwind:
codes whose prolog offset is past the instruction are not yet done and
are skipped; an instruction inside an epilog - add/lea rsp, pops, then
ret or a jump out - is finished by interpreting the epilog itself.

`read(address, size) -> bytes` reads the process; a context is a dict of
register names (rax ... r15, rip) to values.
"""

from __future__ import annotations

import struct

REGISTERS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")

UWOP_PUSH_NONVOL = 0
UWOP_ALLOC_LARGE = 1
UWOP_ALLOC_SMALL = 2
UWOP_SET_FPREG = 3
UWOP_SAVE_NONVOL = 4
UWOP_SAVE_NONVOL_FAR = 5
UWOP_EPILOG = 6                     # version 2: epilog descriptions
UWOP_SAVE_XMM128 = 8
UWOP_SAVE_XMM128_FAR = 9
UWOP_PUSH_MACHFRAME = 10
# How many 16-bit slots each code takes (its own and its operand's).
SLOTS = {UWOP_PUSH_NONVOL: 1, UWOP_ALLOC_SMALL: 1, UWOP_SET_FPREG: 1,
         UWOP_SAVE_NONVOL: 2, UWOP_SAVE_NONVOL_FAR: 3, UWOP_EPILOG: 2,
         UWOP_SAVE_XMM128: 2, UWOP_SAVE_XMM128_FAR: 3,
         UWOP_PUSH_MACHFRAME: 1}

UNW_FLAG_EHANDLER = 0x1
UNW_FLAG_UHANDLER = 0x2
UNW_FLAG_CHAININFO = 0x4


class Unwindable(Exception):
    """Unwind data this cannot follow faithfully."""


def _u64(read, address: int) -> int:
    return int.from_bytes(read(address, 8), "little")


# --- finding a function's entry ------------------------------------------------------


def _directory(read, base: int, index: int) -> tuple:
    nt = base + int.from_bytes(read(base + 0x3C, 4), "little")
    optional = nt + 24
    magic = int.from_bytes(read(optional, 2), "little")
    if magic != 0x20B:
        return 0, 0
    return struct.unpack("<II", read(optional + 0x70 + 8 * index, 8))


def table(read, base: int, cache: dict | None = None) -> list:
    """The image's RUNTIME_FUNCTION entries: [(begin, end, unwind, entry
    address)], sorted by begin, as .pdata keeps them."""
    if cache is not None and base in cache:
        return cache[base]
    rva, size = _directory(read, base, 3)
    entries = []
    if rva and size:
        data = read(base + rva, size - size % 12)
        for i in range(0, len(data), 12):
            begin, end, unwind = struct.unpack_from("<III", data, i)
            entries.append((begin, end, unwind, base + rva + i))
    entries.sort()
    if cache is not None:
        cache[base] = entries
    return entries


def lookup(read, images, pc: int, cache: dict | None = None):
    """(image base, (begin, end, unwind, entry address)) of the function
    holding `pc` - RtlLookupFunctionEntry - or (base, None) for a leaf in
    an image, or None outside every image."""
    for base, size in images:
        if base <= pc < base + size:
            break
    else:
        return None
    offset = pc - base
    entries = table(read, base, cache)
    low, high = 0, len(entries)
    while low < high:
        middle = (low + high) // 2
        if entries[middle][0] <= offset:
            low = middle + 1
        else:
            high = middle
    if low and entries[low - 1][0] <= offset < entries[low - 1][1]:
        return base, entries[low - 1]
    return base, None


# --- the epilog -----------------------------------------------------------------------


def _in_epilog(code: bytes, base: int, begin: int, end: int, pc: int) -> bool:
    """Whether `code` (the bytes at pc) is an epilog's rest: an optional
    add rsp / lea rsp first, then pops, then ret - or a jump out of the
    function (a tail call)."""
    i = 0
    if len(code) > 1 and code[0] & 0xF8 == 0x48:
        if code[1] == 0x81 and code[0] == 0x48 and code[2] == 0xC4:
            i = 7
        elif code[1] == 0x83 and code[0] == 0x48 and code[2] == 0xC4:
            i = 4
        elif code[1] == 0x8D:
            modrm = code[2]
            if code[0] & 0x06 or (modrm >> 3) & 7 != 4 or modrm & 7 == 4:
                return False
            if modrm >> 6 == 1:
                i = 4
            elif modrm >> 6 == 2:
                i = 7
            else:
                return False
    while i < len(code):
        if code[i] & 0xF0 == 0x40:
            i += 1
            if i >= len(code):
                return False
        op = code[i]
        if 0x58 <= op <= 0x5F:
            i += 1
            continue
        if op in (0xC2, 0xC3):
            return True
        if op == 0xF3:
            return i + 1 < len(code) and code[i + 1] == 0xC3
        if op == 0xE9:
            target = pc + i + 5 + struct.unpack_from("<i", code, i + 1)[0]
            return not base + begin <= target < base + end
        if op == 0xEB:
            target = pc + i + 2 + struct.unpack_from("<b", code, i + 1)[0]
            return not base + begin <= target < base + end
        if op == 0xFF and i + 1 < len(code) and code[i + 1] == 0x25:
            return True                      # jmp [rip+n]: an import
        return False
    return False


def _finish_epilog(read, code: bytes, ctx: dict) -> None:
    i = 0
    if code[0] & 0xF8 == 0x48:
        if code[1] == 0x81:
            ctx["rsp"] += struct.unpack_from("<i", code, 3)[0]
            i = 7
        elif code[1] == 0x83:
            ctx["rsp"] += struct.unpack_from("<b", code, 3)[0]
            i = 4
        elif code[1] == 0x8D:
            register = REGISTERS[(code[2] & 7) + (code[0] & 1) * 8]
            if code[2] >> 6 == 1:
                ctx["rsp"] = ctx[register] + struct.unpack_from("<b", code, 3)[0]
                i = 4
            else:
                ctx["rsp"] = ctx[register] + struct.unpack_from("<i", code, 3)[0]
                i = 7
    while True:
        rex = 0
        if code[i] & 0xF0 == 0x40:
            rex = code[i] & 0xF
            i += 1
        op = code[i]
        if 0x58 <= op <= 0x5F:
            ctx[REGISTERS[op - 0x58 + (rex & 1) * 8]] = _u64(read, ctx["rsp"])
            ctx["rsp"] += 8
            i += 1
            continue
        # ret, ret n, rep ret, or a tail jump: the return address is next,
        # and the function's caller is what comes back.
        ctx["rip"] = _u64(read, ctx["rsp"])
        ctx["rsp"] += 8
        if op == 0xC2:
            ctx["rsp"] += struct.unpack_from("<H", code, i + 1)[0]
        return


# --- one frame ----------------------------------------------------------------------


class Info:
    """One UNWIND_INFO, parsed."""

    def __init__(self, read, base: int, rva: int):
        head = read(base + rva, 4)
        self.version, self.flags = head[0] & 7, head[0] >> 3
        if self.version not in (1, 2):
            raise Unwindable(f"unwind data of version {self.version}")
        self.prolog, self.count = head[1], head[2]
        self.frame_register, self.frame_offset = head[3] & 0xF, head[3] >> 4
        self.codes = read(base + rva + 4, 2 * self.count)
        self.after = base + rva + 4 + 2 * ((self.count + 1) & ~1)

    def handler(self, read):
        """(handler address RVA, its data's address) if it has one."""
        if self.flags & UNW_FLAG_CHAININFO or not self.flags & (
                UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER):
            return None
        return int.from_bytes(read(self.after, 4), "little"), self.after + 4

    def chained(self, read):
        """The RUNTIME_FUNCTION this info continues."""
        return struct.unpack("<III", read(self.after, 12))


def virtual_unwind(read, base: int, function: tuple, ctx: dict,
                   flags: int = UNW_FLAG_EHANDLER):
    """Undo one function's frame in `ctx` (to its caller's registers), as
    RtlVirtualUnwind. Returns (handler, handler data, establisher frame,
    unwind flags): the handler only if its flags meet `flags` and the
    instruction is past the prolog, else (None, None, ...)."""
    begin, end, unwind = function[:3]
    pc = ctx["rip"]
    info = Info(read, base, unwind)
    first = info
    machine_frame = False
    depth = 0
    frame = ctx["rsp"]
    in_prolog = base + begin <= pc < base + begin + info.prolog
    prolog_offset = pc - base - begin if in_prolog else None
    if not in_prolog:
        code = read(pc, 32)
        if _in_epilog(code, base, begin, end, pc):
            establisher = ctx["rsp"]
            if info.frame_register:
                establisher = ctx[REGISTERS[info.frame_register]] - \
                    16 * info.frame_offset
            _finish_epilog(read, code, ctx)
            return None, None, establisher, first.flags
    while True:
        if info.frame_register:
            frame = ctx[REGISTERS[info.frame_register]] - 16 * info.frame_offset
            if prolog_offset is not None and not _fp_set(info, prolog_offset):
                frame = ctx["rsp"]
        else:
            frame = ctx["rsp"]
        establisher = frame
        i = 0
        while i < info.count:
            offset, op = info.codes[2 * i], info.codes[2 * i + 1]
            code, operand = op & 0xF, op >> 4
            size = SLOTS.get(code)
            if code == UWOP_ALLOC_LARGE:
                size = 2 if operand == 0 else 3
            if size is None:
                raise Unwindable(f"unwind code {code}")
            skip = prolog_offset is not None and offset > prolog_offset
            if not skip:
                slot = 2 * (i + 1)
                if code == UWOP_PUSH_NONVOL:
                    ctx[REGISTERS[operand]] = _u64(read, ctx["rsp"])
                    ctx["rsp"] += 8
                elif code == UWOP_ALLOC_LARGE:
                    if operand == 0:
                        ctx["rsp"] += 8 * struct.unpack_from(
                            "<H", info.codes, slot)[0]
                    else:
                        ctx["rsp"] += struct.unpack_from("<I", info.codes,
                                                         slot)[0]
                elif code == UWOP_ALLOC_SMALL:
                    ctx["rsp"] += 8 * operand + 8
                elif code == UWOP_SET_FPREG:
                    ctx["rsp"] = frame
                elif code == UWOP_SAVE_NONVOL:
                    at = frame + 8 * struct.unpack_from("<H", info.codes, slot)[0]
                    ctx[REGISTERS[operand]] = _u64(read, at)
                elif code == UWOP_SAVE_NONVOL_FAR:
                    at = frame + struct.unpack_from("<I", info.codes, slot)[0]
                    ctx[REGISTERS[operand]] = _u64(read, at)
                elif code == UWOP_PUSH_MACHFRAME:
                    if operand:
                        ctx["rsp"] += 8
                    ctx["rip"] = _u64(read, ctx["rsp"])
                    ctx["rsp"] = _u64(read, ctx["rsp"] + 24)
                    machine_frame = True
                # XMM saves and epilog descriptions restore nothing here.
            i += size
        if not info.flags & UNW_FLAG_CHAININFO:
            break
        depth += 1
        if depth > 32:
            raise Unwindable("a chain of unwind data that does not end")
        begin, end, unwind = info.chained(read)
        info = Info(read, base, unwind)
        prolog_offset = None                 # a chained parent: all of it
    if not machine_frame:
        ctx["rip"] = _u64(read, ctx["rsp"])
        ctx["rsp"] += 8
    found = info.handler(read)
    if found is None or not info.flags & flags or in_prolog:
        return None, None, establisher, info.flags
    return base + found[0], found[1], establisher, info.flags


def _fp_set(info: Info, prolog_offset: int) -> bool:
    """Whether the prolog has set its frame register by `prolog_offset`."""
    i = 0
    while i < info.count:
        offset, op = info.codes[2 * i], info.codes[2 * i + 1]
        code = op & 0xF
        if code == UWOP_SET_FPREG:
            return offset <= prolog_offset
        size = SLOTS.get(code, 1)
        if code == UWOP_ALLOC_LARGE:
            size = 2 if op >> 4 == 0 else 3
        i += size
    return True


def step(read, images, ctx: dict, cache: dict | None = None,
         flags: int = UNW_FLAG_EHANDLER):
    """One frame up from `ctx` (changed in place): (image base, function
    entry or None, handler, handler data, establisher, unwind flags). A
    leaf - no entry - returns to the address on top of its stack."""
    found = lookup(read, images, ctx["rip"], cache)
    if found is None:
        raise Unwindable(f"a frame at {ctx['rip']:#x}, outside every image")
    base, function = found
    if function is None:
        establisher = ctx["rsp"]
        ctx["rip"] = _u64(read, ctx["rsp"])
        ctx["rsp"] += 8
        return base, None, None, None, establisher, 0
    handler, data, establisher, unwind_flags = virtual_unwind(
        read, base, function, ctx, flags)
    return base, function, handler, data, establisher, unwind_flags
