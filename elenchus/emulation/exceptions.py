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

M5.2. On x86-64 the frames are walked as RtlDispatchException walks them:
each function's unwind data (.pdata, UNWIND_INFO) undoes its frame
(unwind.py), so an exception in a callee reaches a __try in its caller,
and a __except there resumes in that frame, its registers as the unwind
restores them. On x86 RtlUnwind calls each SEH handler between the chain's
head and the target frame to unwind - MSVC's _except_handler runs its
__finally blocks so - unlinks them, and returns. Hardware breakpoints:
Dr0-Dr3 and Dr7, set in a handler's context or with SetThreadContext,
raise EXCEPTION_SINGLE_STEP where the processor would - before an
instruction at an execute breakpoint, after one that touched a data
breakpoint's bytes - and RF in the context lets the instruction run once,
as on the processor. GetThreadContext reads them back.

M5.3: the termination handlers (__finally) an x86-64 unwind leaves run
first, innermost first, as __C_specific_handler runs them.

M5.3, measured (experiments/measure_windows, exports/measured.json): int
2d raises EXCEPTION_BREAKPOINT with the address and instruction pointer
the kit saw; an I/O breakpoint is kept and never fires; under x64dbg
(default settings, Run at each stop) an int3, an int 2d and the program's
own hardware breakpoint reach the program's handlers.

Declined, named, rather than guessed: a frame handler other than
__C_specific_handler that unwinding would call, a handler in a system DLL,
and under the debugger any breakpoint or single-step the kit did not
measure (icebp, the trap flag, RaiseException of one).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from elenchus.emulation import unwind, world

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
UNW_FLAG_UHANDLER = 0x2
UNW_FLAG_CHAININFO = 0x4
SEH_END = 0xFFFF_FFFF
EXCEPTION_UNWINDING = 0x2
EXCEPTION_EXIT_UNWIND = 0x4
STATUS_UNWIND = 0xC000_0027
DR6_RESERVED = 0xFFFF_0FF0          # Dr6's bits that read as 1
RESUME_FLAG = 0x1_0000              # EFLAGS.RF
FRAME_LIMIT = 64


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
    scope: tuple = ()                # a __try being evaluated
    frames: list = field(default_factory=list)   # x64: the walk (_walk)
    queue: list = field(default_factory=list)    # __finally blocks to run
    pending: tuple = ()                          # then: (target, frame)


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
        self.pdata = {}                  # image base: its .pdata, read once
        self.unwinding = None            # x86 RtlUnwind under way
        # The debug registers: Dr0-Dr3, Dr6, Dr7 (M5.2).
        self.dr = [0, 0, 0, 0]
        # Dr6 reads 0 at the start, the kit measured; after a breakpoint,
        # its reserved bits read 1 with the breakpoint's.
        self.dr6 = world.measured().get("dr6_at_start", DR6_RESERVED)
        self.dr7 = 0
        self.source = None               # what raised it: int3, int2d, icebp
        self.executes = {}               # address: breakpoint index
        self.data_hooks = []
        self.hit = None                  # a data breakpoint touched
        self.skip = None                 # RF: run this instruction once
        self.armed = False               # any breakpoint, or RF pending
        self.hardware = False            # the exception now is one of them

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
            ctx = {name: uc.reg_read(self.regs[name])
                   for name in unwind.REGISTERS}
            ctx["rip"] = pc
            return any(f["handler"] and f["flags"] & UNW_FLAG_EHANDLER
                       for f in self._walk(uc, ctx))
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
        hardware, self.hardware = self.hardware, False
        source, self.source = self.source, None
        if self.variant == world.DEBUGGED and code in (BREAKPOINT, SINGLE_STEP):
            # Under x64dbg, default settings, Run at each stop: the kit
            # measured which of these it passes on to the program's
            # handlers - an int3, an int 2d, a hardware breakpoint the
            # program set. What it was not measured on is not guessed.
            what = "hardware_breakpoint" if hardware else source
            if what not in world.measured().get("debugger_passes", ()):
                raise Declined(f"what the debugger does with "
                               f"{what or name} is not measured")
            self.seen.add(address, world.DEBUGGER,
                          "the debugger passes the exception on to its "
                          "handlers")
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
            + self._frame_handlers(uc)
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
        # The debug registers as they stand (M5.2).
        for i, value in enumerate(self.dr + [self.dr6, self.dr7_read()]):
            struct.pack_into(fmt, block, layout["dr0"] + self.w * i, value)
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

    def _frame_handlers(self, uc) -> list:
        if self.arch.bits == 32:
            return self._seh_chain(uc)
        layout = CONTEXT[64]
        block = bytes(uc.mem_read(self.raised.context, layout["size"]))
        ctx = {name: struct.unpack_from("<Q", block, layout[name])[0]
               for name in unwind.REGISTERS + ("rip",)}
        try:
            self.raised.frames = self._walk(uc, ctx)
        except unwind.Unwindable as reason:
            raise Declined(f"the stack cannot be unwound: {reason}")
        return [("language", i) for i, f in enumerate(self.raised.frames)
                if f["handler"] and f["flags"] & UNW_FLAG_EHANDLER]

    def _walk(self, uc, ctx: dict) -> list:
        """x64: the frames from `ctx` up to the function under test's
        caller, each as it stood: {ctx (its registers inside the function),
        base, function, handler, data, establisher, flags}."""
        def read(address, size):
            return bytes(uc.mem_read(address, size))
        ctx = dict(ctx)
        frames = []
        stops = (self.arch.sentinel, self.return_trap, 0)
        while ctx["rip"] not in stops:
            if len(frames) >= FRAME_LIMIT:
                raise unwind.Unwindable(f"more than {FRAME_LIMIT} frames")
            before = dict(ctx)
            base, function, handler, data, establisher, flags = unwind.step(
                read, self.images, ctx, self.pdata,
                UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)
            if ctx["rsp"] <= before["rsp"]:
                raise unwind.Unwindable("a frame that does not unwind upward")
            frames.append(dict(ctx=before, base=base, function=function,
                               handler=handler, data=data,
                               establisher=establisher, flags=flags))
        return frames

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

    # --- calling handlers -----------------------------------------------------------

    def _call(self, uc, target, args, sp: int | None = None) -> int:
        """Set up a call of `target` with `args`, returning to the trap."""
        regs = self.regs
        sp = self.raised.base_sp if sp is None else sp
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

    def _language(self, uc, step):
        """A frame's language handler: __C_specific_handler's scope table
        evaluated here, any other handler called."""
        raised = self.raised
        index = step[1]
        frame = raised.frames[index]
        base, handler, data = frame["base"], frame["handler"], frame["data"]
        establisher = frame["establisher"]
        if _is_c_specific(uc, handler, self.traps):
            count = int.from_bytes(uc.mem_read(data, 4), "little")
            entries = [struct.unpack("<IIII", bytes(uc.mem_read(
                data + 4 + 16 * i, 16))) for i in range(min(count, 256))]
            raised.scope = (index, entries, 0)
            return self._scope_next(uc)
        dispatcher = raised.base_sp - 0x100
        uc.mem_write(dispatcher, struct.pack(
            "<QQQQQQQQII", frame["ctx"]["rip"], base, frame["function"][3],
            establisher, 0, raised.context, handler, data, 0, 0))
        self.seen.add(handler, world.EXCEPTION, "its language handler is called")
        raised.step = ("frame",)
        return self._call(uc, handler, [raised.record, establisher,
                                        raised.context, dispatcher])

    def _scope_next(self, uc):
        raised = self.raised
        index, entries, at = raised.scope
        frame = raised.frames[index]
        base = frame["base"]
        offset = frame["ctx"]["rip"] - base
        while at < len(entries):
            begin, end, handler, jump = entries[at]
            at += 1
            if not begin <= offset < end or jump == 0:
                continue                         # a __finally, or not here
            raised.scope = (index, entries, at)
            if handler == EXECUTE_HANDLER:
                return self._execute(uc, base + jump)
            self.seen.add(base + handler, world.EXCEPTION,
                          "its __except filter is called")
            raised.step = ("scope filter", base + jump)
            return self._call(uc, base + handler, [raised.pointers,
                                                   frame["establisher"]])
        raised.scope = ()
        return self._next(uc)

    def _execute(self, uc, target):
        """Go to a __except block, as RtlUnwindEx gets there: first each
        termination handler (__finally) the unwind leaves - those of the
        frames it unwinds through, innermost first, then those of the
        __try's own frame inside the __try - called as
        __C_specific_handler calls them, (TRUE, establisher frame); then
        the block, with the frame's registers as the unwind restores them
        and the exception code in rax. A frame whose unwind handler is not
        __C_specific_handler is declined."""
        raised = self.raised
        index, entries, at = raised.scope
        frame = raised.frames[index]
        queue = []
        for inner in raised.frames[:index]:
            queue += self._terminations(uc, inner)
        queue += self._terminations(uc, frame, entries[:at - 1],
                                    target - frame["base"])
        raised.pending = (target, index)
        raised.queue = queue
        return self._unwind_queue(uc)

    def _unwind_queue(self, uc):
        raised = self.raised
        if raised.queue:
            handler, establisher = raised.queue.pop(0)
            self.seen.add(handler, world.EXCEPTION,
                          "its __finally block runs, unwinding")
            raised.step = ("termination",)
            return self._call(uc, handler, [1, establisher])
        target, index = raised.pending
        frame = raised.frames[index]
        self.seen.add(target, world.EXCEPTION, "its __except block runs")
        if index:
            self.seen.add(target, world.EXCEPTION,
                          f"the exception is unwound through {index} "
                          f"frame{'s' if index > 1 else ''} to it")
        self._restore(uc, raised.context)
        for name in unwind.REGISTERS:
            uc.reg_write(self.regs[name], frame["ctx"][name])
        uc.reg_write(self.regs["rax"], raised.code)
        self._done(uc)
        return target

    def _terminations(self, uc, frame, entries=None, target=None) -> list:
        """The termination handlers unwinding `frame` runs, in order:
        [(handler, establisher)]. In the target frame (`target`, an RVA)
        a __finally whose range holds the target is not left, so not run."""
        if not frame["handler"] or not frame["flags"] & UNW_FLAG_UHANDLER:
            return []
        if not _is_c_specific(uc, frame["handler"], self.traps):
            raise Declined("unwinding would call a frame's own unwind "
                           "handler, which is not __C_specific_handler")
        if entries is None:
            data = frame["data"]
            count = int.from_bytes(uc.mem_read(data, 4), "little")
            entries = [struct.unpack("<IIII", bytes(uc.mem_read(
                data + 4 + 16 * i, 16))) for i in range(min(count, 256))]
        offset = frame["ctx"]["rip"] - frame["base"]
        found = []
        for begin, end, handler, jump in entries:
            if jump != 0 or not begin <= offset < end:
                continue
            if target is not None and begin <= target < end:
                continue
            found.append((frame["base"] + handler, frame["establisher"]))
        return found

    # --- a handler returned --------------------------------------------------------

    def returned(self, uc):
        """A handler returned to the trap: where execution goes next, or
        None when nothing handles the exception."""
        if self.unwinding is not None:
            return self._unwound(uc)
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
        if kind == "termination":
            return self._unwind_queue(uc)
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
        fmt = "<Q" if self.w == 8 else "<I"
        block = bytes(uc.mem_read(raised.context + layout["dr0"], 6 * self.w))
        values = [struct.unpack_from(fmt, block, self.w * i)[0]
                  for i in range(6)]
        if values[:4] != self.dr or values[5] != self.dr7:
            # The handler set hardware breakpoints in the context: they are
            # the thread's now, as NtContinue makes them (M5.2).
            self.seen.add(uc.reg_read(self.regs["rip" if self.arch.bits == 64
                                                 else "eip"]),
                          world.EXCEPTION, "its handler sets hardware "
                          "breakpoints in the context")
            self.set_debug(uc, values[:4], values[5])
        self.dr6 = values[4] | DR6_RESERVED
        target = self._restore(uc, raised.context)
        flags = struct.unpack_from("<I", bytes(uc.mem_read(
            raised.context + layout["eflags"], 4)))[0]
        if flags & RESUME_FLAG:
            # RF: the instruction resumed at runs once without its
            # breakpoint, as the processor lets it.
            self.skip = target
            uc.reg_write(self.regs["eflags"], flags & ~RESUME_FLAG)
        self.seen.add(target, world.EXCEPTION,
                      "its handler continues execution here")
        self._done(uc)
        self.armed = bool(self.executes or self.data_hooks or self.skip)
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


    # --- hardware breakpoints (M5.2) ---------------------------------------------

    LENGTHS = {0: 1, 1: 2, 3: 4, 2: 8}

    def set_debug(self, uc, dr: list, dr7: int) -> None:
        """Make Dr0-Dr3 and Dr7 the thread's: an execute breakpoint where
        Dr7 enables one with R/W 00 (length 00), a data breakpoint with R/W
        01 (writes) or 11 (reads and writes) over its length's aligned
        bytes. An I/O breakpoint (R/W 10), or a length the width does not
        have, is declined."""
        from unicorn import UC_HOOK_MEM_READ, UC_HOOK_MEM_WRITE
        mask = (1 << (8 * self.w)) - 1
        dr = [value & mask for value in dr]
        dr7 &= 0xFFFF_FFFF
        executes, data = {}, []
        for i in range(4):
            if not dr7 >> (2 * i) & 3:
                continue
            kind = dr7 >> (16 + 4 * i) & 3
            length = dr7 >> (18 + 4 * i) & 3
            if kind == 2:
                # An I/O breakpoint: Windows keeps it (the kit read it
                # back), and no user-mode instruction reaches a port, so it
                # never fires.
                kept = world.measured().get("io_breakpoint", {}).get(
                    str(self.arch.bits))
                if kept != "kept":
                    raise Declined("an I/O breakpoint (Dr7 R/W 10)")
                continue
            if kind == 0:
                if length:
                    raise Declined("an execute breakpoint with a length")
                executes.setdefault(dr[i], i)
                continue
            if length == 2 and self.arch.bits == 32:
                raise Declined("an 8-byte data breakpoint on 32-bit")
            size = self.LENGTHS[length]
            data.append((i, dr[i] & ~(size - 1), size, kind))
        for hook in self.data_hooks:
            uc.hook_del(hook)
        self.data_hooks = []
        def touched(uc_, access, address, width, value, index):
            self.hit = index
        for i, start, size, kind in data:
            types = UC_HOOK_MEM_WRITE | (UC_HOOK_MEM_READ if kind == 3 else 0)
            self.data_hooks.append(uc.hook_add(types, touched, i, start,
                                               start + size - 1))
        if data:
            # Code already translated reads and writes past new hooks:
            # translate again, so the next access is seen.
            uc.ctl_flush_tb()
        self.dr, self.dr7, self.executes = dr, dr7, executes
        self.armed = bool(executes or data or self.skip)

    def dr7_read(self) -> int:
        """Dr7 as reading it gives it back: on x64 Windows sets bit 10 of
        a Dr7 that is not 0 (measured); on 32-bit nothing."""
        if not self.dr7:
            return 0
        return self.dr7 | world.measured().get("dr7_read_or", {}).get(
            str(self.arch.bits), 0)

    def breakpoint(self, address: int) -> int | None:
        """Called before each instruction while armed: the breakpoint that
        fires here - a data breakpoint the last instruction touched, or an
        execute breakpoint on this one - or None. Sets Dr6 as the
        processor does."""
        index = None
        if self.hit is not None:
            index, self.hit = self.hit, None
        elif self.skip is not None and address == self.skip:
            self.skip = None
        else:
            self.skip = None
            index = self.executes.get(address)
        self.armed = bool(self.executes or self.data_hooks or self.skip)
        if index is None:
            return None
        self.dr6 = DR6_RESERVED | 1 << index
        self.hardware = True
        self.seen.add(address, world.EXCEPTION,
                      f"its hardware breakpoint {index} fires")
        return index

    # --- x86's RtlUnwind (M5.2) ----------------------------------------------------

    def unwind_seh(self, uc, target_frame: int, target_ip: int, record: int,
                   value: int, ret: int, after: int):
        """RtlUnwind(TargetFrame, TargetIp, ExceptionRecord, ReturnValue):
        each SEH frame from the chain's head to the target is called with
        the record marked unwinding, then unlinked; then back to the
        caller, eax the return value, the callee-saved registers as they
        were. A target not on the chain is declined."""
        regs = self.regs
        saved = {name: uc.reg_read(regs[name])
                 for name in ("ebx", "esi", "edi", "ebp")}
        sp = uc.reg_read(regs["esp"])
        context = (sp - 0x400 - CONTEXT[32]["size"]) & ~0x3F
        self._write_context(uc, context, ret, after)
        uc.mem_write(context + CONTEXT[32]["eax"], struct.pack("<I", value))
        flags = EXCEPTION_UNWINDING | (0 if target_frame else
                                       EXCEPTION_EXIT_UNWIND)
        if record:
            old = int.from_bytes(uc.mem_read(record + 4, 4), "little")
            uc.mem_write(record + 4, struct.pack("<I", old | flags))
        else:
            record = (context - RECORD[32]["size"]) & ~0xF
            self._write_record(uc, record, STATUS_UNWIND, ret, (), flags)
        dispatcher = (record - 0x20) & ~0xF
        uc.mem_write(dispatcher, bytes(0x20))
        frames, frame, seen = [], self._seh_head(uc), set()
        while frame != SEH_END and frame != target_frame:
            if frame in seen or len(frames) >= FRAME_LIMIT:
                raise Declined("an SEH chain that does not end")
            seen.add(frame)
            try:
                next_frame, handler = struct.unpack(
                    "<II", bytes(uc.mem_read(frame, 8)))
            except Exception:                        # noqa: BLE001 - unmapped
                raise Declined("an SEH chain through unmapped memory")
            frames.append((frame, next_frame, handler))
            frame = next_frame
        if target_frame and frame != target_frame:
            raise Declined("RtlUnwind to a frame not on the SEH chain")
        self.seen.add(ret, world.EXCEPTION,
                      f"RtlUnwind unwinds {len(frames)} SEH frame"
                      f"{'' if len(frames) == 1 else 's'}")
        self.unwinding = dict(frames=frames, record=record, context=context,
                              dispatcher=dispatcher,
                              base_sp=(dispatcher - 0x40) & ~0xF,
                              saved=saved, value=value, ret=ret, after=after,
                              target=target_frame, current=None)
        return self._unwind_next(uc)

    def _unwind_next(self, uc):
        u = self.unwinding
        teb = world.layout(self.arch).teb
        if u["frames"]:
            frame, next_frame, handler = u["frames"].pop(0)
            u["current"] = next_frame
            self.seen.add(handler, world.EXCEPTION,
                          "its SEH handler is called to unwind")
            return self._call(uc, handler, [u["record"], frame, u["context"],
                                            u["dispatcher"]], sp=u["base_sp"])
        if u["target"]:
            uc.mem_write(teb, struct.pack("<I", u["target"]))
        for name, value in u["saved"].items():
            uc.reg_write(self.regs[name], value)
        uc.reg_write(self.regs["eax"], u["value"])
        uc.reg_write(self.regs["esp"], u["after"])
        self.unwinding = None
        return u["ret"]

    def _unwound(self, uc):
        """An unwind handler returned: ExceptionContinueSearch, as it must;
        its frame comes off the chain."""
        answer = uc.reg_read(self.regs["eax"]) & 0xFFFF_FFFF
        if answer != CONTINUE_SEARCH:
            raise Declined(f"an unwind handler answered {answer}")
        teb = world.layout(self.arch).teb
        uc.mem_write(teb, struct.pack("<I", self.unwinding["current"]))
        return self._unwind_next(uc)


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
