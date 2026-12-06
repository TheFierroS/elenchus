"""Tests for unwinding and hardware breakpoints (M5.2).

An exception in a callee reaching a __try in its caller on x86-64, the
frames between undone by their unwind data, registers restored; a
__finally on the way declined; a program walking its own stack with
RtlCaptureContext, RtlLookupFunctionEntry and RtlVirtualUnwind; x86's
RtlUnwind calling the SEH frames above its target; and hardware
breakpoints set with SetThreadContext - a patchless hook on a function,
a watch on a variable - firing as the processor fires them.
"""

import shutil
import subprocess

import pytest

from elenchus.emulation import unwind, world

TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _run(path, address, target, args=("3",)):
    from elenchus.explore import run_function
    return run_function(path, address, list(args), target=target)


# ------------------------------------------------------- the unwinder itself


def _reader(memory: dict):
    def read(address, size):
        return bytes(memory.get(address + i, 0) for i in range(size))
    return read


def _put(memory, address, data):
    for i, byte in enumerate(data):
        memory[address + i] = byte


def test_unwind_codes_undo_a_prolog():
    """push rbx; push rbp; sub rsp, 0x28 - undone from the body, and only
    as much as has run from inside the prolog."""
    memory, base = {}, 0x10000
    # UNWIND_INFO at rva 0x100: version 1, no flags, prolog 6, 3 codes:
    # (6, ALLOC_SMALL 0x28 -> info 4), (2, PUSH_NONVOL rbp), (1, PUSH rbx).
    _put(memory, base + 0x100, bytes([1, 6, 3, 0,
                                      6, unwind.UWOP_ALLOC_SMALL | 4 << 4,
                                      2, unwind.UWOP_PUSH_NONVOL | 5 << 4,
                                      1, unwind.UWOP_PUSH_NONVOL | 3 << 4, 0, 0]))
    sp = 0x5000
    _put(memory, sp + 0x28, (0xBBBB).to_bytes(8, "little"))      # rbp
    _put(memory, sp + 0x30, (0xAAAA).to_bytes(8, "little"))      # rbx
    _put(memory, sp + 0x38, (0x77777).to_bytes(8, "little"))     # return
    _put(memory, base + 0x210, b"\x90" * 16)                     # the body
    function = (0x200, 0x300, 0x100, 0)
    ctx = {name: 0 for name in unwind.REGISTERS}
    ctx.update(rip=base + 0x210, rsp=sp)
    unwind.virtual_unwind(_reader(memory), base, function, ctx)
    assert (ctx["rip"], ctx["rsp"], ctx["rbx"], ctx["rbp"]) == (
        0x77777, sp + 0x40, 0xAAAA, 0xBBBB)
    # After push rbx only (prolog offset 1): just that push is undone.
    ctx = {name: 0 for name in unwind.REGISTERS}
    _put(memory, sp + 0x8, (0x66666).to_bytes(8, "little"))
    _put(memory, sp, (0xCCCC).to_bytes(8, "little"))
    ctx.update(rip=base + 0x201, rsp=sp)
    unwind.virtual_unwind(_reader(memory), base, function, ctx)
    assert (ctx["rip"], ctx["rsp"], ctx["rbx"]) == (0x66666, sp + 0x10, 0xCCCC)


def test_an_epilog_is_finished_not_unwound():
    memory, base = {}, 0x10000
    _put(memory, base + 0x100, bytes([1, 6, 1, 0,
                                      1, unwind.UWOP_PUSH_NONVOL | 3 << 4, 0, 0]))
    # add rsp, 0x20; pop rbx; ret
    _put(memory, base + 0x220, b"\x48\x83\xc4\x20\x5b\xc3")
    sp = 0x5000
    _put(memory, sp + 0x20, (0x1234).to_bytes(8, "little"))
    _put(memory, sp + 0x28, (0x99999).to_bytes(8, "little"))
    ctx = {name: 0 for name in unwind.REGISTERS}
    ctx.update(rip=base + 0x220, rsp=sp)
    handler, *_ = unwind.virtual_unwind(_reader(memory), base,
                                        (0x200, 0x300, 0x100, 0), ctx)
    assert handler is None
    assert (ctx["rip"], ctx["rsp"], ctx["rbx"]) == (0x99999, sp + 0x30, 0x1234)


# ------------------------------------------------------- x86-64 through frames

# outer: __try { inner() } __except (1) { return rbx + 1000 } - rbx set to 7
# before the call; inner (pushes rbx, sets 99) divides by zero, or calls a
# leaf with no unwind data that does. The unwind must give rbx back as 7.
# shielded: the division under a __finally of its own (it adds 500 to
# `counted`), which unwinding to outer's __except runs first.
FRAMES = r"""
#include <windows.h>
int counted;
__asm__(
"    .text\n"
"    .globl outer\n    .def outer; .scl 2; .type 32; .endef\n"
"    .seh_proc outer\n"
"outer:\n"
"    push %rbx\n    .seh_pushreg %rbx\n"
"    sub $32, %rsp\n    .seh_stackalloc 32\n    .seh_endprologue\n"
"    mov $7, %ebx\n"
"    test %ecx, %ecx\n"
"    jz 7f\n"
"    cmp $2, %ecx\n"
"    je 8f\n"
"1:  call inner\n"
"    nop\n"
"2:  mov %ebx, %eax\n"
"    add $32, %rsp\n    pop %rbx\n    ret\n"
"7:  call leafy\n"
"    jmp 2b\n"
"8:  call shielded\n"
"    jmp 2b\n"
"3:  lea 1000(%rbx), %eax\n"
"    add counted(%rip), %eax\n"
"    add $32, %rsp\n    pop %rbx\n    ret\n"
"    .seh_handler __C_specific_handler, @except\n"
"    .seh_handlerdata\n"
"    .long 1\n"
"    .rva 1b, 3b\n"
"    .long 1\n"
"    .rva 3b\n"
"    .text\n"
"    .seh_endproc\n"
"    .globl inner\n    .def inner; .scl 2; .type 32; .endef\n"
"    .seh_proc inner\n"
"inner:\n"
"    push %rbx\n    .seh_pushreg %rbx\n"
"    sub $32, %rsp\n    .seh_stackalloc 32\n    .seh_endprologue\n"
"    mov $99, %ebx\n"
"    xor %ecx, %ecx\n    mov $5, %eax\n    cltd\n    idiv %ecx\n"
"    add $32, %rsp\n    pop %rbx\n    ret\n"
"    .seh_endproc\n"
"    .globl leafy\n"
"leafy:\n"
"    xor %ecx, %ecx\n    mov $5, %eax\n    cltd\n    idiv %ecx\n    ret\n"
"    .globl shielded\n    .def shielded; .scl 2; .type 32; .endef\n"
"    .seh_proc shielded\n"
"shielded:\n"
"    push %rbx\n    .seh_pushreg %rbx\n"
"    sub $32, %rsp\n    .seh_stackalloc 32\n    .seh_endprologue\n"
"4:  xor %ecx, %ecx\n    mov $5, %eax\n    cltd\n    idiv %ecx\n"
"5:  nop\n"
"6:  add $32, %rsp\n    pop %rbx\n    ret\n"
"    .seh_handler __C_specific_handler, @except, @unwind\n"
"    .seh_handlerdata\n"
"    .long 1\n"
"    .rva 4b, 5b, 9f\n"
"    .long 0\n"
"    .text\n"
"    .seh_endproc\n"
"9:  addl $500, counted(%rip)\n"
"    ret\n"
);
"""


def _assembled(tmp_path, source, name):
    pytest.importorskip("unicorn")
    if shutil.which("x86_64-w64-mingw32-gcc") is None:
        pytest.skip("MinGW is not installed")
    path = tmp_path / f"{name}.c"
    path.write_text(source)
    dll = tmp_path / f"{name}.dll"
    subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", "-shared", "-o", str(dll),
                    str(path)], check=True)
    symbols = subprocess.run(["x86_64-w64-mingw32-nm", str(dll)],
                             capture_output=True, text=True, check=True).stdout
    return dll, {parts[2]: int(parts[0], 16) for parts in
                 (line.split() for line in symbols.splitlines())
                 if len(parts) == 3}


@pytest.mark.parametrize("argument", ["1", "0"])
def test_an_exception_in_a_callee_reaches_the_callers_try(tmp_path, argument):
    """Through a function with unwind data (1), and through a leaf (0)."""
    from elenchus.emulation.harness import Status
    dll, symbols = _assembled(tmp_path, FRAMES, "frames")
    outcome = _run(dll, symbols["outer"], "pe-x86_64-win64", (argument,)).runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == 1007        # rbx restored to 7
    said = {o.what for o in outcome.observations}
    assert "its __except block runs" in said
    assert any("unwound through 1 frame" in w for w in said), said


def test_a_finally_on_the_way_runs_first(tmp_path):
    from elenchus.emulation.harness import Status
    dll, symbols = _assembled(tmp_path, FRAMES, "frames")
    outcome = _run(dll, symbols["outer"], "pe-x86_64-win64", ("2",)).runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == 1507
    said = [o.what for o in outcome.observations]
    assert "its __finally block runs, unwinding" in said
    assert said.index("its __finally block runs, unwinding") < \
        said.index("its __except block runs")


WALK = r"""
#include <windows.h>
__attribute__((noinline)) static int depth(void)
{
    CONTEXT c;
    int n = 0;
    RtlCaptureContext(&c);
    while (c.Rip >= 0x10000 && n < 16) {
        DWORD64 base;
        PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(c.Rip, &base, NULL);
        if (!f) {
            c.Rip = *(DWORD64 *)c.Rsp;
            c.Rsp += 8;
        } else {
            PVOID data;
            DWORD64 frame;
            RtlVirtualUnwind(0, base, c.Rip, f, &c, &data, &frame, NULL);
        }
        n++;
    }
    return n;
}
int walk(int n) { return depth() * 100 + n; }
"""


def test_a_program_walks_its_own_stack(tmp_path):
    from elenchus.claims.v0e import build_q
    from elenchus.emulation.harness import Status
    pytest.importorskip("unicorn")
    if shutil.which("x86_64-w64-mingw32-gcc") is None:
        pytest.skip("MinGW is not installed")
    path, address, _, _ = build_q(WALK, "walk", tmp_path, "pe-x86_64-win64")["O2"]
    outcome = _run(path, address, "pe-x86_64-win64").runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    # depth's frame, then walk's: back at the caller.
    assert outcome.ret_int & 0xFFFF_FFFF == 203
    assert {"RtlCaptureContext", "RtlLookupFunctionEntry",
            "RtlVirtualUnwind"} <= set(outcome.calls)


# ------------------------------------------------------- x86's RtlUnwind

RTL_UNWIND = r"""
#include <windows.h>
#include <intrin.h>
struct frame { struct frame *next; void *handler; };
static int unwound;
static EXCEPTION_DISPOSITION __cdecl unwinding(EXCEPTION_RECORD *r, void *f,
                                               CONTEXT *c, void *d)
{
    if (r->ExceptionFlags & 2)
        unwound += 10;
    return ExceptionContinueSearch;
}
int unwinds(int n)
{
    struct frame target, inner;
    unwound = 0;
    target.next = (struct frame *)__readfsdword(0);
    target.handler = unwinding;
    __writefsdword(0, (DWORD)&target);
    inner.next = &target;
    inner.handler = unwinding;
    __writefsdword(0, (DWORD)&inner);
    RtlUnwind(&target, 0, 0, 0);
    int head = __readfsdword(0) == (DWORD)&target;
    __writefsdword(0, (DWORD)target.next);
    return n + unwound + head * 100;
}
"""


def test_rtl_unwind_calls_the_frames_above_its_target(tmp_path):
    from elenchus.claims.v0e import build_q
    from elenchus.emulation.harness import Status
    pytest.importorskip("unicorn")
    if shutil.which("i686-w64-mingw32-gcc") is None:
        pytest.skip("MinGW is not installed")
    path, address, _, _ = build_q(RTL_UNWIND, "unwinds", tmp_path,
                                  "pe-x86-win32")["O2"]
    outcome = _run(path, address, "pe-x86-win32").runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == 113
    assert any("RtlUnwind unwinds 1 SEH frame" == o.what
               for o in outcome.observations)


# ------------------------------------------------------- hardware breakpoints

HARDWARE = r"""
#include <windows.h>
static volatile int calls;
static volatile int watched;
__attribute__((noipa)) int doubled(int x) { return x * 2; }

static LONG CALLBACK hook(EXCEPTION_POINTERS *e)
{
    if (e->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP)
        return EXCEPTION_CONTINUE_SEARCH;
    calls++;
    e->ContextRecord->EFlags |= 0x10000;          /* RF: run it this once */
    return EXCEPTION_CONTINUE_EXECUTION;
}

static void arm(DWORD_PTR dr0, DWORD_PTR dr1, DWORD dr7)
{
    CONTEXT c = {0};
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    c.Dr0 = dr0;
    c.Dr1 = dr1;
    c.Dr7 = dr7;
    SetThreadContext(GetCurrentThread(), &c);
}

int patchless(int n)
{
    PVOID h = AddVectoredExceptionHandler(1, hook);
    calls = 0;
    arm((DWORD_PTR)doubled, 0, 1);
    int r = doubled(n) + doubled(n);
    arm(0, 0, 0);
    r += doubled(n);
    RemoveVectoredExceptionHandler(h);
    return r * 10 + calls;
}

int watches(int n)
{
    PVOID h = AddVectoredExceptionHandler(1, hook);
    calls = 0;
    /* Dr1: writes (R/W 01) to 4 bytes (LEN 11). */
    arm(0, (DWORD_PTR)&watched, (1 << 2) | (1 << 20) | (3 << 22));
    watched = n;
    watched = n + 1;
    int seen = watched;
    arm(0, 0, 0);
    watched = 0;
    RemoveVectoredExceptionHandler(h);
    return seen * 10 + calls;
}

#ifdef _WIN64
#define IP(c) ((c)->Rip)
#else
#define IP(c) ((c)->Eip)
#endif
static volatile LONG_PTR int2d_gap;
static LONG CALLBACK on_int2d(EXCEPTION_POINTERS *e)
{
    if (e->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT)
        return EXCEPTION_CONTINUE_SEARCH;
    int2d_gap = (LONG_PTR)e->ExceptionRecord->ExceptionAddress
                - (LONG_PTR)IP(e->ContextRecord);
    IP(e->ContextRecord) += 2;                     /* past the two nops */
    return EXCEPTION_CONTINUE_EXECUTION;
}

int kernel_debug_service(int n)
{
    PVOID h = AddVectoredExceptionHandler(1, on_int2d);
    int2d_gap = 0;
    __asm__ volatile("xor %%eax, %%eax\n int $0x2d\n nop\n nop\n"
                     ::: "eax", "memory");
    RemoveVectoredExceptionHandler(h);
    return n * 10 + (int)int2d_gap;
}

int io_kept(int n)
{
    CONTEXT r = {0};
    arm(0x80, 0, 1 | (2 << 16));
    r.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    GetThreadContext(GetCurrentThread(), &r);
    arm(0, 0, 0);
    return (int)(r.Dr7 - (1 | (2 << 16))) + (int)r.Dr0 + n;
}

static LONG CALLBACK on_handle(EXCEPTION_POINTERS *e)
{
    return e->ExceptionRecord->ExceptionCode == 0xC0000008
        ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

int closes(int n)
{
    PVOID h = AddVectoredExceptionHandler(1, on_handle);
    SetLastError(0);
    BOOL ok = CloseHandle((HANDLE)(ULONG_PTR)0x12345678);
    DWORD error = GetLastError();
    RemoveVectoredExceptionHandler(h);
    return n + ok * 100 + (int)error * 10;
}

int looks(int n)
{
    CONTEXT c = {0};
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    GetThreadContext(GetCurrentThread(), &c);
    return (c.Dr0 | c.Dr1 | c.Dr2 | c.Dr3 | (c.Dr7 & 0xFF)) ? -1 : n;
}
"""


def _built(tmp_path, target, compiler, function):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(HARDWARE, function, tmp_path, target)["O2"]
    return path, address


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("function, expected", [("patchless", 182),
                                                ("watches", 42),
                                                ("looks", 3)])
def test_hardware_breakpoints_fire_as_the_processors_do(
        tmp_path, target, compiler, function, expected):
    from elenchus.emulation.harness import Status
    path, address = _built(tmp_path, target, compiler, function)
    report = _run(path, address, target)
    outcome = report.runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == expected
    said = {(o.kind, o.what) for o in outcome.observations}
    if function == "looks":
        assert (world.DEBUGGER, "reads its debug registers (Dr0-Dr7)") in said
    else:
        assert any("hardware breakpoint" in w for _, w in said), said
        # Under x64dbg the program's own breakpoint reaches its handler,
        # as the kit measured: the same answer as on a clean machine.
        worlds = {name: o for name, o, _ in report.worlds}
        if "hardware_breakpoint" in world.measured().get("debugger_passes",
                                                         ()):
            debugged = worlds[world.DEBUGGED]
            assert debugged.status is Status.COMPLETED, debugged.detail
            assert debugged.ret_int & 0xFFFF_FFFF == expected


# ------------------------------------------------------- as measured (M5.3)


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_what_the_kit_measured_is_what_the_worlds_do(tmp_path, target,
                                                     compiler):
    """int 2d: a breakpoint one past the instruction pointer, which is past
    the instruction; an I/O breakpoint kept, Dr7 read back with bit 10 on
    x64; an invalid handle closed under the debugger, continued: an error
    on x64, success on 32-bit - each as experiments/measure_windows saw on
    a real Windows and x64dbg."""
    from elenchus.emulation.harness import Status
    measured = world.measured()
    if not measured:
        pytest.skip("no measurements here")
    bits = "64" if "64" in target else "32"
    gap = measured["int2d"]["address_offset"] - measured["int2d"]["ip_offset"]
    dr7 = measured["dr7_read_or"][bits]
    handle = measured["invalid_handle_under_debugger"][bits]
    expected = {
        "kernel_debug_service": {None: 30 + gap},
        "io_kept": {None: dr7 + 0x80 + 3},
        "closes": {None: 63, world.DEBUGGED: 3 + 100 * handle["close_handle"]
                   + 10 * handle["error"]},
    }
    for function, answers in expected.items():
        path, address = _built(tmp_path / function, target, compiler, function)
        report = _run(path, address, target)
        outcome = report.runs[0]
        assert outcome.status is Status.COMPLETED, (function, outcome.detail)
        assert outcome.ret_int & 0xFFFF_FFFF == answers[None], function
        worlds = {name: o for name, o, _ in report.worlds}
        for name, value in answers.items():
            if name is None:
                continue
            assert worlds[name].status is Status.COMPLETED, worlds[name].detail
            assert worlds[name].ret_int & 0xFFFF_FFFF == value, (function, name)
