"""Exceptions raised on purpose, and the handlers that catch them (M5).

Anti-analysis code raises exceptions to steer its own control flow: an
int3 under a vectored handler that skips it, a division by zero inside
__try, a filter set with SetUnhandledExceptionFilter. Without a debugger
the handler runs and the code goes on one way; under a debugger the
debugger takes the breakpoint, the handler never runs, and it goes the
other. Before M5 a run stopped at the exception, named.

Here the run dispatches it as Windows does, in Windows's order:

  1. the vectored handlers (AddVectoredExceptionHandler), first added first
     unless added at the end;
  2. the frame handlers: on x86 the SEH chain at fs:[0], each handler
     checked as the loader checks it (an image marked NO_SEH has none, one
     with a SafeSEH table only those listed); on x86-64 the language
     handler of the function the exception is in, from the image's .pdata -
     __C_specific_handler's scope table (MSVC's __try/__except) evaluated
     here, as its documented layout says, any other handler called;
  3. the unhandled-exception filter (SetUnhandledExceptionFilter), unless a
     debugger is attached.

The record and context are written on the stack below the faulting frame,
laid out as the SDK headers lay them (measured per pointer width), and a
handler that returns "continue execution" resumes from the context as it
left it - so the common `context->Rip += 1` works. A __try whose filter
says "execute" resumes at its except block with the exception code in the
accumulator.

Declined, named, rather than guessed: an exception that must be unwound
through other frames to reach its handler (x64), a handler in a system DLL,
a context left with hardware breakpoints enabled, RtlUnwind past one
frame, int 2d. In the debugged world (world.py) a breakpoint or a
single-step trap is the debugger's: it continues past it and the program's
handlers never see it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from elenchus.emulation import world

# Exception codes (ntstatus.h).
BREAKPOINT = 0x8000_0003
SINGLE_STEP = 0x8000_0004
ACCESS_VIOLATION = 0xC000_0005
ILLEGAL_INSTRUCTION = 0xC000_001D
INTEGER_DIVIDE_BY_ZERO = 0xC000_0094
NAMES = {BREAKPOINT: "EXCEPTION_BREAKPOINT", SINGLE_STEP: "EXCEPTION_SINGLE_STEP",
         ACCESS_VIOLATION: "EXCEPTION_ACCESS_VIOLATION",
         ILLEGAL_INSTRUCTION: "EXCEPTION_ILLEGAL_INSTRUCTION",
         INTEGER_DIVIDE_BY_ZERO: "EXCEPTION_INT_DIVIDE_BY_ZERO"}
EXCEPTION_NONCONTINUABLE = 0x1

# Handler answers.
CONTINUE_EXECUTION = 0         # a frame handler's ExceptionContinueExecution
CONTINUE_SEARCH = 1            # ExceptionContinueSearch
VEH_CONTINUE_EXECUTION = -1    # a vectored handler's / filter's answers
VEH_CONTINUE_SEARCH = 0
EXECUTE_HANDLER = 1

# Layouts, measured from the SDK headers (MinGW-w64's) per pointer width.
RECORD = {64: dict(size=152, code=0, flags=4, address=16, count=24, info=32),
          32: dict(size=80, code=0, flags=4, address=12, count=16, info=20)}
CONTEXT = {
    64: dict(size=1232, flags=48, mxcsr=52, eflags=68, dr0=72, dr7=112,
             rax=120, rcx=128, rdx=136, rbx=144, rsp=152, rbp=160, rsi=168,
             rdi=176, r8=184, r9=192, r10=200, r11=208, r12=216, r13=224,
             r14=232, r15=240, rip=248),
    32: dict(size=716, flags=0, dr0=4, dr7=24, edi=156, esi=160, ebx=164,
             edx=168, ecx=172, eax=176, ebp=180, eip=184, eflags=192,
             esp=196),
}
# CONTEXT_FULL | CONTEXT_DEBUG_REGISTERS: what a context handed to a handler
# holds.
CONTEXT_FLAGS = {64: 0x0010_001F, 32: 0x0001_001F}
DISPATCHER_CONTEXT_SIZE = 80
NO_SEH = 0x0400                # IMAGE_DLLCHARACTERISTICS_NO_SEH
UNW_FLAG_EHANDLER = 0x1
UNW_FLAG_CHAININFO = 0x4
SEH_END = 0xFFFF_FFFF


class Declined(Exception):
    """An exception this world cannot dispatch faithfully."""


@dataclass
class Raised:
    """One exception being dispatched."""
    code: int
    address: int
    record: int
    context: int
    pointers: int
    base_sp: int                     # where handler calls are set up
    handlers: list = field(default_factory=list)
    step: tuple = ()                 # what the handler now running is
    scope: tuple = ()                # a __try being evaluated: (entries, index)


def _registers(bits):
    from unicorn import x86_const as x
    if bits == 64:
        names = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                 "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "rip")
        regs = {n: getattr(x, f"UC_X86_REG_{n.upper()}") for n in names}
        regs["eflags"] = x.UC_X86_REG_EFLAGS
        return regs
    names = ("eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "eip")
    regs = {n: getattr(x, f"UC_X86_REG_{n.upper()}") for n in names}
    regs["eflags"] = x.UC_X86_REG_EFLAGS
    return regs


class Dispatcher:
    """Exception dispatch for one run: its handlers and the exception now
    being dispatched (Arena.state["exceptions"])."""

    def __init__(self, arch, images, return_trap: int, seen, variant: str,
                 traps=None):
        self.arch = arch
        self.images = images             # ((base, size), ...) of the PE images
        self.return_trap = return_trap
        self.seen = seen
        self.variant = variant
        self.vectored: list = []         # handler addresses, in call order
        self.filter = 0                  # SetUnhandledExceptionFilter's
        self.raised: Raised | None = None
        self.regs = _registers(arch.bits)
        self.w = arch.word
        self.traps = traps or {}         # import traps, by address

    # --- what the stubs register ------------------------------------------------

    def add_vectored(self, handler: int, first: bool) -> None:
        if first:
            self.vectored.insert(0, handler)
        else:
            self.vectored.append(handler)

    def remove_vectored(self, handler: int) -> bool:
        if handler in self.vectored:
            self.vectored.remove(handler)
            return True
        return False

    # --- raising ------------------------------------------------------------------

    def has_handlers(self, uc, pc: int) -> bool:
        """Whether anything could catch an exception at `pc` now: asked
        before a fault becomes a dispatch, so a fault nothing would catch
        ends the run exactly as it did before M5."""
        if self.vectored or self.filter:
            return True
        if self.arch.bits == 32:
            return self._seh_head(uc) != SEH_END
        try:
            return bool(self._pdata_handler(uc, pc))
        except Exception:                            # noqa: BLE001 - unmapped
            return False

    def raise_(self, uc, code: int, address: int, resume: int,
               parameters=(), flags: int = 0, sp_after: int | None = None):
        """Begin dispatching; returns where execution goes next, or None
        when nothing handles it. `resume` is the context's instruction
        pointer; `sp_after` the context's stack pointer if not the
        current one (RaiseException's, past its own frame)."""
        name = NAMES.get(code, f"exception {code:#x}")
        self.seen.add(address, world.EXCEPTION, f"raises {name}")
        if self.variant == world.DEBUGGED and code in (BREAKPOINT, SINGLE_STEP):
            # The debugger takes its own kind of exception and goes on past
            # it; the program's handlers never see it.
            self.seen.add(address, world.DEBUGGER,
                          "the debugger takes the exception; its handlers "
                          "never run")
            return resume + 1 if code == BREAKPOINT else resume
        regs, w = self.regs, self.w
        sp = uc.reg_read(regs["rsp" if self.arch.bits == 64 else "esp"])
        layout_c, layout_r = CONTEXT[self.arch.bits], RECORD[self.arch.bits]
        # Below the faulting frame, as the kernel builds it: the context, the
        # record, the pointers to both, room for the handler's call.
        context = (sp - 0x100 - layout_c["size"]) & ~0x3F
        record = (context - layout_r["size"]) & ~0xF
        pointers = (record - 2 * w) & ~0xF
        base_sp = (pointers - 0x80) & ~0xF
        self._write_context(uc, context, resume, sp_after)
        self._write_record(uc, record, code, address, parameters, flags)
        uc.mem_write(pointers, struct.pack("<QQ" if w == 8 else "<II",
                                           record, context))
        self.raised = Raised(code, address, record, context, pointers, base_sp)
        self._watch(uc)
        self.raised.handlers = (
            [("vectored", h) for h in self.vectored]
            + self._frame_handlers(uc, resume)
            + ([("filter", self.filter)]
               if self.filter and self.variant != world.DEBUGGED else []))
        return self._next(uc)

    def _write_context(self, uc, at, resume, sp_after) -> None:
        layout = CONTEXT[self.arch.bits]
        block = bytearray(layout["size"])
        struct.pack_into("<I", block, layout["flags"],
                         CONTEXT_FLAGS[self.arch.bits])
        fmt = "<Q" if self.w == 8 else "<I"
        for name, register in self.regs.items():
            if name == "eflags":
                struct.pack_into("<I", block, layout["eflags"],
                                 uc.reg_read(register) & 0xFFFF_FFFF)
                continue
            value = uc.reg_read(register)
            if name in ("rip", "eip"):
                value = resume
            if name in ("rsp", "esp") and sp_after is not None:
                value = sp_after
            struct.pack_into(fmt, block, layout[name], value)
        if self.arch.bits == 64:
            struct.pack_into("<I", block, layout["mxcsr"], 0x1F80)
        uc.mem_write(at, bytes(block))

    def _write_record(self, uc, at, code, address, parameters, flags) -> None:
        layout = RECORD[self.arch.bits]
        block = bytearray(layout["size"])
        fmt = "<Q" if self.w == 8 else "<I"
        struct.pack_into("<II", block, 0, code, flags)
        struct.pack_into(fmt, block, layout["address"], address)
        struct.pack_into("<I", block, layout["count"], len(parameters))
        for i, value in enumerate(parameters[:15]):
            struct.pack_into(fmt, block, layout["info"] + self.w * i, value)
        uc.mem_write(at, bytes(block))

    # --- the frame handlers ---------------------------------------------------------

    def _seh_head(self, uc) -> int:
        teb = world.layout(self.arch).teb
        return int.from_bytes(uc.mem_read(teb, 4), "little")

    def _frame_handlers(self, uc, pc) -> list:
        if self.arch.bits == 32:
            return self._seh_chain(uc)
        return self._pdata_handler(uc, pc)

    def _seh_chain(self, uc) -> list:
        handlers, frame, seen = [], self._seh_head(uc), set()
        while frame != SEH_END and frame not in seen and len(handlers) < 64:
            seen.add(frame)
            try:
                next_frame, handler = struct.unpack(
                    "<II", bytes(uc.mem_read(frame, 8)))
            except Exception:                        # noqa: BLE001 - unmapped
                raise Declined("an SEH chain through unmapped memory")
            handlers.append(("seh", frame, handler))
            frame = next_frame
        return handlers

    def _image_of(self, address):
        for base, size in self.images:
            if base <= address < base + size:
                return base
        return None

    def _headers(self, uc, base):
        """(optional header offset, is PE32+) of the image at base."""
        nt = base + int.from_bytes(uc.mem_read(base + 0x3C, 4), "little")
        optional = nt + 24
        magic = int.from_bytes(uc.mem_read(optional, 2), "little")
        return optional, magic == 0x20B

    def _directory(self, uc, base, index):
        optional, wide = self._headers(uc, base)
        at = optional + (0x70 if wide else 0x60) + 8 * index
        return struct.unpack("<II", bytes(uc.mem_read(at, 8)))

    def _valid_seh(self, uc, handler) -> bool:
        """RtlIsValidHandler, as far as the image tells: none in a NO_SEH
        image, only those listed in a SafeSEH table, any in an image with
        neither. A handler outside every image is not judged here."""
        base = self._image_of(handler)
        if base is None:
            raise Declined("an SEH handler outside the program's images")
        optional, _ = self._headers(uc, base)
        characteristics = int.from_bytes(uc.mem_read(optional + 0x46, 2),
                                         "little")
        if characteristics & NO_SEH:
            return False
        rva, size = self._directory(uc, base, 10)            # load config
        if rva and size >= 0x48:
            table, count = struct.unpack(
                "<II", bytes(uc.mem_read(base + rva + 0x40, 8)))
            if table and count:
                listed = struct.unpack(f"<{count}I",
                                       bytes(uc.mem_read(table, 4 * count)))
                return handler - base in listed
        return True

    def _pdata_handler(self, uc, pc) -> list:
        base = self._image_of(pc)
        if base is None:
            return []
        rva, size = self._directory(uc, base, 3)             # exception
        if not rva:
            return []
        table = bytes(uc.mem_read(base + rva, size))
        offset = pc - base
        for i in range(0, len(table) - 11, 12):
            begin, end, unwind = struct.unpack_from("<III", table, i)
            if begin <= offset < end:
                return self._unwind_handler(uc, base, base + rva + i, unwind)
        # A leaf function has no entry: its caller's handler would need an
        # unwind - not done here.
        return []

    def _unwind_handler(self, uc, base, entry, unwind) -> list:
        head = bytes(uc.mem_read(base + unwind, 4))
        flags, codes = head[0] >> 3, head[2]
        frame_register, frame_offset = head[3] & 0xF, head[3] >> 4
        if flags & UNW_FLAG_CHAININFO or not flags & UNW_FLAG_EHANDLER:
            return []
        at = base + unwind + 4 + 2 * ((codes + 1) & ~1)
        handler_rva = int.from_bytes(uc.mem_read(at, 4), "little")
        return [("language", base, entry, base + handler_rva, at + 4,
                 frame_register, frame_offset)]

    # --- calling handlers -----------------------------------------------------------

    def _call(self, uc, target, args) -> int:
        """Set up a call of `target` with `args`, returning to the trap."""
        regs, sp = self.regs, self.raised.base_sp
        if self.arch.bits == 64:
            for register, value in zip(("rcx", "rdx", "r8", "r9"), args):
                uc.reg_write(regs[register], value)
            sp -= 32                                       # shadow space
            sp -= 8
            uc.mem_write(sp, struct.pack("<Q", self.return_trap))
            uc.reg_write(regs["rsp"], sp)
        else:
            for value in reversed(args):
                sp -= 4
                uc.mem_write(sp, struct.pack("<I", value & 0xFFFF_FFFF))
            sp -= 4
            uc.mem_write(sp, struct.pack("<I", self.return_trap))
            uc.reg_write(regs["esp"], sp)
        return target

    def _next(self, uc):
        raised = self.raised
        while raised.handlers:
            step = raised.handlers.pop(0)
            raised.step = step
            kind = step[0]
            if kind == "vectored":
                self.seen.add(step[1], world.EXCEPTION,
                              "its vectored handler is called")
                return self._call(uc, step[1], [raised.pointers])
            if kind == "filter":
                self.seen.add(step[1], world.EXCEPTION,
                              "its unhandled-exception filter is called")
                return self._call(uc, step[1], [raised.pointers])
            if kind == "seh":
                _, frame, handler = step
                if not self._valid_seh(uc, handler):
                    # The loader refuses it, and the process ends.
                    self.seen.add(handler, world.EXCEPTION,
                                  "its SEH handler is refused (the image "
                                  "allows no such handler)")
                    raised.handlers = []
                    break
                self.seen.add(handler, world.EXCEPTION,
                              "its SEH handler is called")
                return self._call(uc, handler, [raised.record, frame,
                                                raised.context, 0])
            if kind == "language":
                target = self._language(uc, step)
                if target is not None:
                    return target
        self._done(uc)
        return None

    def _establisher(self, uc, step) -> int:
        _, _, _, _, _, frame_register, frame_offset = step
        layout = CONTEXT[64]
        if frame_register:
            names = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                     "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
            at = layout[names[frame_register]]
            value = int.from_bytes(uc.mem_read(self.raised.context + at, 8),
                                   "little")
            return value - 16 * frame_offset
        return int.from_bytes(uc.mem_read(self.raised.context + layout["rsp"],
                                          8), "little")

    def _language(self, uc, step):
        """A function's language handler: __C_specific_handler's scope
        table evaluated here, any other handler called."""
        _, base, entry, handler, data, _, _ = step
        raised = self.raised
        if _is_c_specific(uc, handler, self.traps):
            count = int.from_bytes(uc.mem_read(data, 4), "little")
            entries = [struct.unpack("<IIII", bytes(uc.mem_read(
                data + 4 + 16 * i, 16))) for i in range(min(count, 256))]
            raised.scope = (base, entries, 0, self._establisher(uc, step))
            return self._scope_next(uc)
        dispatcher = raised.base_sp - 0x100
        establisher = self._establisher(uc, step)
        control = raised.address
        uc.mem_write(dispatcher, struct.pack(
            "<QQQQQQQQII", control, base, entry, establisher, 0,
            raised.context, handler, data, 0, 0))
        self.seen.add(handler, world.EXCEPTION, "its language handler is called")
        raised.step = ("frame",)
        return self._call(uc, handler, [raised.record, establisher,
                                        raised.context, dispatcher])

    def _scope_next(self, uc):
        raised = self.raised
        base, entries, index, establisher = raised.scope
        offset = raised.address - base
        while index < len(entries):
            begin, end, handler, jump = entries[index]
            index += 1
            if not begin <= offset < end or jump == 0:
                continue                         # a __finally, or not here
            raised.scope = (base, entries, index, establisher)
            if handler == EXECUTE_HANDLER:
                return self._execute(uc, base + jump)
            self.seen.add(base + handler, world.EXCEPTION,
                          "its __except filter is called")
            raised.step = ("scope filter", base + jump)
            return self._call(uc, base + handler, [raised.pointers,
                                                   establisher])
        raised.scope = ()
        return self._next(uc)

    def _execute(self, uc, target):
        """Resume at a __except block: the context as raised, its stack
        the function's own, the exception code in rax."""
        raised = self.raised
        self.seen.add(target, world.EXCEPTION,
                      "its __except block runs")
        self._restore(uc, raised.context)
        uc.reg_write(self.regs["rax"], raised.code)
        self._done(uc)
        return target

    # --- a handler returned --------------------------------------------------------

    def returned(self, uc):
        """A handler returned to the trap: where execution goes next, or
        None when nothing handles the exception."""
        raised = self.raised
        if raised is None:
            raise Declined("a return to the exception trap with nothing raised")
        answer = uc.reg_read(self.regs["rax" if self.arch.bits == 64
                                       else "eax"]) & 0xFFFF_FFFF
        signed = answer - (1 << 32) if answer >> 31 else answer
        kind = raised.step[0]
        if kind in ("vectored", "filter"):
            if signed == VEH_CONTINUE_EXECUTION:
                return self._continue(uc)
            if kind == "filter":
                # EXECUTE_HANDLER or CONTINUE_SEARCH: the process ends.
                self._done(uc)
                return None
            if signed != VEH_CONTINUE_SEARCH:
                raise Declined(f"a vectored handler answered {signed}")
            return self._next(uc)
        if kind in ("seh", "frame"):
            if answer == CONTINUE_EXECUTION:
                return self._continue(uc)
            if answer != CONTINUE_SEARCH:
                raise Declined(f"a frame handler answered {answer}")
            return self._next(uc)
        if kind == "scope filter":
            if signed > 0:
                return self._execute(uc, raised.step[1])
            if signed < 0:
                return self._continue(uc)
            return self._scope_next(uc)
        raise Declined(f"a handler of kind {kind} returned")

    def _continue(self, uc):
        raised = self.raised
        layout = CONTEXT[self.arch.bits]
        dr7 = int.from_bytes(uc.mem_read(raised.context + layout["dr7"],
                                         self.w), "little")
        if dr7 & 0xFF:
            raise Declined("the handler set hardware breakpoints in the "
                           "context, which are not emulated")
        target = self._restore(uc, raised.context)
        self.seen.add(target, world.EXCEPTION,
                      "its handler continues execution here")
        self._done(uc)
        return target

    def _restore(self, uc, context) -> int:
        layout = CONTEXT[self.arch.bits]
        block = bytes(uc.mem_read(context, layout["size"]))
        fmt = "<Q" if self.w == 8 else "<I"
        target = 0
        for name, register in self.regs.items():
            if name == "eflags":
                uc.reg_write(register, struct.unpack_from(
                    "<I", block, layout["eflags"])[0])
                continue
            value = struct.unpack_from(fmt, block, layout[name])[0]
            if name in ("rip", "eip"):
                target = value
                continue
            uc.reg_write(register, value)
        return target

    def _watch(self, uc) -> None:
        """While the exception is dispatched, a read of the context's
        Dr0-Dr7 - a handler looking for hardware breakpoints - is an
        observation."""
        from unicorn import UC_HOOK_MEM_READ
        layout = CONTEXT[self.arch.bits]
        start = self.raised.context + layout["dr0"]
        end = self.raised.context + layout["dr7"] + self.w
        ip = self.regs["rip" if self.arch.bits == 64 else "eip"]

        def read(uc_, access, address, size, value, _):
            self.seen.add(uc.reg_read(ip), world.DEBUGGER,
                          "reads Dr0-Dr7 from the exception's context")
        self._hook = uc.hook_add(UC_HOOK_MEM_READ, read, None, start, end - 1)

    def _done(self, uc) -> None:
        hook = getattr(self, "_hook", None)
        if hook is not None:
            uc.hook_del(hook)
            self._hook = None
        self.raised = None


def _is_c_specific(uc, handler, traps) -> bool:
    """Whether `handler` is the image's thunk to __C_specific_handler: a
    jmp through the import slot (FF 25), or the slot's trap itself."""
    if traps.get(handler) == "__C_specific_handler":
        return True
    code = bytes(uc.mem_read(handler, 6))
    if code[:2] != b"\xFF\x25":
        return False
    slot = handler + 6 + struct.unpack("<i", code[2:6])[0]
    target = int.from_bytes(uc.mem_read(slot, 8), "little")
    return traps.get(target) == "__C_specific_handler"


def dispatcher(arena):
    return arena.state.get("exceptions")
