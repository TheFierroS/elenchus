"""Tests for exceptions raised on purpose and their handlers (M5,
elenchus/emulation/exceptions.py).

Functions that steer themselves with exceptions, as anti-analysis code
does, compiled for both targets: a vectored handler that skips an int3, an
SEH handler on x86's fs:[0] chain, an unhandled-exception filter after
RaiseException - and on x86-64 MSVC's __try/__except, written as MSVC
lays it out (a .pdata entry whose handler is __C_specific_handler, with a
scope table), since GCC has no __try. Each must run to what a clean machine
gives, and the debugged world to what a debugger gives.
"""

import shutil
import subprocess

import pytest

from elenchus.emulation import exceptions, world

SOURCE = r"""
#include <windows.h>

static volatile int hits;

static LONG CALLBACK skip(EXCEPTION_POINTERS *e)
{
    if (e->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT)
        return EXCEPTION_CONTINUE_SEARCH;
#ifdef _WIN64
    e->ContextRecord->Rip += 1;
#else
    e->ContextRecord->Eip += 1;
#endif
    hits++;
    return EXCEPTION_CONTINUE_EXECUTION;
}

int vectored(int n)
{
    hits = 0;
    PVOID handle = AddVectoredExceptionHandler(1, skip);
    __debugbreak();
    RemoveVectoredExceptionHandler(handle);
    return hits ? n + 100 : n;
}

static LONG WINAPI last(EXCEPTION_POINTERS *e)
{
    hits += (int)e->ExceptionRecord->ExceptionInformation[0];
    return EXCEPTION_CONTINUE_EXECUTION;
}

int filtered(int n)
{
    ULONG_PTR seven = 7;
    hits = 0;
    SetUnhandledExceptionFilter(last);
    RaiseException(0xE0000001, 0, 1, &seven);
    return n + hits;
}

#ifndef _WIN64
static EXCEPTION_DISPOSITION __cdecl frame_handler(EXCEPTION_RECORD *r,
    void *frame, CONTEXT *c, void *d)
{
    if (r->ExceptionCode != EXCEPTION_BREAKPOINT)
        return ExceptionContinueSearch;
    c->Eip += 1;
    hits++;
    return ExceptionContinueExecution;
}
#endif

int chained(int n)
{
#ifndef _WIN64
    hits = 0;
    __asm__ volatile (
        "pushl %0\n\t"
        "pushl %%fs:0\n\t"
        "movl %%esp, %%fs:0\n\t"
        "int3\n\t"
        "movl (%%esp), %%eax\n\t"
        "movl %%eax, %%fs:0\n\t"
        "addl $8, %%esp"
        :: "r"(frame_handler) : "eax", "memory");
    return hits ? n + 200 : n;
#else
    return n + 200;
#endif
}
"""

TARGETS = [("pe-x86_64-win64", "x86_64-w64-mingw32-gcc"),
           ("pe-x86-win32", "i686-w64-mingw32-gcc")]


def _built(tmp_path, target, compiler, function):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(SOURCE, function, tmp_path, target)["O2"]
    return path, address


def _run(path, address, target, args=("3",)):
    from elenchus.explore import run_function
    return run_function(path, address, list(args), target=target)


@pytest.mark.parametrize("target, compiler", TARGETS)
@pytest.mark.parametrize("function, clean", [("vectored", 103),
                                             ("filtered", 10),
                                             ("chained", 203)])
def test_a_handled_exception_runs_on(tmp_path, target, compiler, function,
                                     clean):
    from elenchus.emulation.harness import Status
    path, address = _built(tmp_path, target, compiler, function)
    report = _run(path, address, target)
    outcome = report.runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == clean
    said = {o.what for o in outcome.observations}
    if function != "chained" or "86-win32" in target:
        assert any(w.startswith("raises") for w in said), said
        assert any("handler" in w or "filter" in w for w in said), said


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_the_debugger_passes_the_breakpoint_on_as_measured(
        tmp_path, target, compiler):
    """Under x64dbg, default settings, Run at each stop, the program's own
    int3 reaches its handler (experiments/measure_windows): the same as on
    a clean machine - an int3 check does not see x64dbg."""
    if "int3" not in world.measured().get("debugger_passes", ()):
        pytest.skip("not measured here")
    path, address = _built(tmp_path, target, compiler, "vectored")
    report = _run(path, address, target)
    worlds = {name: outcome for name, outcome, _ in report.worlds}
    assert worlds[world.DEBUGGED].ret_int & 0xFFFF_FFFF == 103
    assert any(o.what == "the debugger passes the exception on to its handlers"
               for o in worlds[world.DEBUGGED].observations)


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_debugger_keeps_the_filter_from_running(tmp_path, target, compiler):
    from elenchus.emulation.harness import Status
    path, address = _built(tmp_path, target, compiler, "filtered")
    report = _run(path, address, target)
    debugged = {name: outcome for name, outcome, _ in report.worlds}
    if world.DEBUGGED in debugged:
        outcome = debugged[world.DEBUGGED]
        assert outcome.status is Status.EXCEPTION
        assert "unhandled" in outcome.detail


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_claim_without_the_handler_falls_on_a_clean_machine(
        tmp_path, target, compiler):
    from elenchus.claims.v0e import variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address = _built(tmp_path, target, compiler, "vectored")

    def verify(source):
        return verify_equivalence(path, address, source, "vectored",
                                  cache=tmp_path, target=target,
                                  variables=variables_by_name(path, target))
    true = verify(SOURCE)
    assert true["verdict"] == "survived", true["reason"]
    wrong = verify(SOURCE.replace("return hits ? n + 100 : n;",
                                  "return n;"))
    assert wrong["verdict"] == "refuted"


# ------------------------------------------------------- x86-64 __try

# __try { n / 0 } __except (EXCEPTION_EXECUTE_HANDLER) { return code }, and
# __try { *(int *)0 } __except (filter(...)) { return code }, laid out as
# MSVC lays them: a .pdata entry, __C_specific_handler, a scope table.
ASSEMBLY = r"""
#include <windows.h>
long __cdecl only_access(EXCEPTION_POINTERS *p, void *frame)
{
    return p->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION;
}
__asm__(
"    .text\n"
"    .globl divides\n"
"    .def divides; .scl 2; .type 32; .endef\n"
"    .seh_proc divides\n"
"divides:\n"
"    sub $40, %rsp\n"
"    .seh_stackalloc 40\n"
"    .seh_endprologue\n"
"    mov %ecx, %eax\n"
"    xor %edx, %edx\n"
"    xor %r8d, %r8d\n"
"1:  divl %r8d\n"
"2:  nop\n"
"    add $40, %rsp\n"
"    ret\n"
"3:  add $40, %rsp\n"
"    ret\n"
"    .seh_handler __C_specific_handler, @except\n"
"    .seh_handlerdata\n"
"    .long 1\n"
"    .rva 1b, 2b\n"
"    .long 1\n"
"    .rva 3b\n"
"    .text\n"
"    .seh_endproc\n"
"    .globl touches\n"
"    .def touches; .scl 2; .type 32; .endef\n"
"    .seh_proc touches\n"
"touches:\n"
"    sub $40, %rsp\n"
"    .seh_stackalloc 40\n"
"    .seh_endprologue\n"
"    xor %eax, %eax\n"
"4:  mov (%rax), %eax\n"
"5:  nop\n"
"    add $40, %rsp\n"
"    ret\n"
"6:  add $40, %rsp\n"
"    ret\n"
"    .seh_handler __C_specific_handler, @except\n"
"    .seh_handlerdata\n"
"    .long 1\n"
"    .rva 4b, 5b, only_access, 6b\n"
"    .text\n"
"    .seh_endproc\n"
);
"""


def _assembled(tmp_path):
    pytest.importorskip("unicorn")
    if shutil.which("x86_64-w64-mingw32-gcc") is None:
        pytest.skip("MinGW is not installed")
    source = tmp_path / "try.c"
    source.write_text(ASSEMBLY)
    dll = tmp_path / "try.dll"
    subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", "-shared", "-o", str(dll),
                    str(source)], check=True)
    symbols = subprocess.run(["x86_64-w64-mingw32-nm", str(dll)],
                             capture_output=True, text=True, check=True).stdout
    found = {parts[2]: int(parts[0], 16) for parts in
             (line.split() for line in symbols.splitlines()) if len(parts) == 3}
    return dll, found


@pytest.mark.parametrize("function, code", [
    ("divides", exceptions.INTEGER_DIVIDE_BY_ZERO),
    ("touches", exceptions.ACCESS_VIOLATION)])
def test_a_try_except_on_x64_runs_its_except_block(tmp_path, function, code):
    from elenchus.emulation.harness import Status
    dll, symbols = _assembled(tmp_path)
    report = _run(dll, symbols[function], "pe-x86_64-win64", ("1",))
    outcome = report.runs[0]
    assert outcome.status is Status.COMPLETED, outcome.detail
    assert outcome.ret_int & 0xFFFF_FFFF == code
    said = {o.what for o in outcome.observations}
    assert "its __except block runs" in said, said
    if function == "touches":
        assert "its __except filter is called" in said


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_an_exception_nothing_catches_is_what_it_was(tmp_path, target,
                                                     compiler):
    """Without a handler a null read is still a fault and an int3 still an
    unhandled exception: nothing changes for code that does not ask."""
    from elenchus.emulation.harness import Status
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    source = ("#include <intrin.h>\n"
              "int null_read(int n) { return *(volatile int *)0 + n; }\n"
              "int bare_break(int n) { __debugbreak(); return n; }\n")
    for function, status in (("null_read", Status.FAULT),
                             ("bare_break", Status.EXCEPTION)):
        path, address, _, _ = build_q(source, function, tmp_path / function,
                                      target)["O2"]
        outcome = _run(path, address, target).runs[0]
        assert outcome.status is status, outcome.detail


DR_SOURCE = r"""
#include <windows.h>
static volatile int armed;
static LONG CALLBACK look(EXCEPTION_POINTERS *e)
{
    CONTEXT *c = e->ContextRecord;
    armed = (c->Dr0 | c->Dr1 | c->Dr2 | c->Dr3) != 0;
#ifdef _WIN64
    c->Rip += 1;
#else
    c->Eip += 1;
#endif
    return EXCEPTION_CONTINUE_EXECUTION;
}
int hardware(int n)
{
    PVOID h = AddVectoredExceptionHandler(1, look);
    __debugbreak();
    RemoveVectoredExceptionHandler(h);
    return armed * 10 + n;
}
"""


@pytest.mark.parametrize("target, compiler", TARGETS)
def test_a_handler_looking_for_hardware_breakpoints_is_seen(tmp_path, target,
                                                           compiler):
    pytest.importorskip("unicorn")
    if shutil.which(compiler) is None:
        pytest.skip(f"{compiler} is not installed")
    from elenchus.claims.v0e import build_q
    path, address, _, _ = build_q(DR_SOURCE, "hardware", tmp_path, target)["O2"]
    outcome = _run(path, address, target).runs[0]
    assert outcome.ret_int & 0xFFFF_FFFF == 3, outcome.detail
    assert any(o.kind == world.DEBUGGER and "Dr0-Dr7" in o.what
               for o in outcome.observations)
