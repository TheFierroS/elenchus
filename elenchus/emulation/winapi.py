"""The Windows API, first families (C9.2, docs/roadmap.md).

Chosen by the import census over the real programs of a Windows
installation (experiments/import_census.py: 13,038 64-bit binaries), past
the calls the compiler's own start-up code adds to every program: the
last-error value, the heap and virtual memory, the code-page conversions,
finding a function at run time (GetModuleHandle, LoadLibrary,
GetProcAddress - a third to over half of all programs, and how code that
hides its imports finds them), the registry, and COM's BSTR strings.

Each stub is held to docs/verifier.md's three rules: the behaviour
Microsoft documents for the function, nothing more; its own test;
deterministic. And each is stdcall on 32-bit x86 (stubs.windows), popping
its own arguments.

The world these stubs describe is a machine that is not being debugged, on
which no registry key exists and only the system DLLs below are loaded.
What they cannot say exactly, they decline: an input is then
inconclusive, never refuted.
"""

from __future__ import annotations

from elenchus.emulation import world
from elenchus.emulation.harness import StubDeclined

ERROR_SUCCESS = 0
ERROR_FILE_NOT_FOUND = 2
ERROR_INVALID_HANDLE = 6
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_MOD_NOT_FOUND = 126
ERROR_PROC_NOT_FOUND = 127
ERROR_NO_UNICODE_TRANSLATION = 1113

WIDE_CAP = 1 << 19                # 2-byte units: past any real string here


def windows(slots: int):
    """The stdcall mark (stubs.windows), here so this module stands alone."""
    def mark(stub):
        stub.stdcall_slots = slots
        return stub
    return mark


def _word(m) -> int:
    return getattr(m, "word", 8)


def _arch(m):
    """The run's architecture: a harness Machine says; a test's machine
    by its word."""
    arch = getattr(m, "arch", None)
    if arch is None:
        from elenchus.emulation.arch import X64, X86
        arch = X64 if _word(m) == 8 else X86
    return arch


def _mask(m) -> int:
    return (1 << (8 * _word(m))) - 1


def _signed32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >> 31 else value


def _system_read(m, address: int, size: int) -> bytes:
    """The process's own structures (world.py): read as the system reads
    them, not as an input the function reached."""
    reader = getattr(m, "system_read", None) or m.read
    return reader(address, size)


def _system_write(m, address: int, data: bytes) -> None:
    writer = getattr(m, "system_write", None) or m.write
    writer(address, data)


def _last_error(m) -> int:
    """The thread's last-error value, where Windows keeps it: the TEB's
    LastErrorValue, so a function reading the TEB itself reads the same."""
    return int.from_bytes(
        _system_read(m, world.last_error_address(_arch(m)), 4), "little")


def _set_last_error(m, value: int) -> None:
    _system_write(m, world.last_error_address(_arch(m)),
                  (value & 0xFFFFFFFF).to_bytes(4, "little"))


def _observe(m, kind: str, what: str) -> None:
    """Record what a stub saw the function ask for (world.Observation)."""
    world.observations(m.arena).add(getattr(m, "call_site", 0), kind, what)


def _clock(m) -> world.Clock:
    return world.clock(m.arena)


def _ansi(m, address: int, cap: int = 1 << 20) -> bytes:
    out = bytearray()
    while len(out) < cap:
        byte = m.read(address + len(out), 1)[0]
        if byte == 0:
            return bytes(out)
        out.append(byte)
    raise StubDeclined("string longer than the cap, or unterminated")


def _wide(m, address: int, cap: int = WIDE_CAP) -> bytes:
    """The UTF-16LE bytes before the 0 unit."""
    out = bytearray()
    while len(out) < 2 * cap:
        unit = m.read(address + len(out), 2)
        if unit == b"\x00\x00":
            return bytes(out)
        out += unit
    raise StubDeclined("wide string longer than the cap, or unterminated")


def _pointer_out(m, address: int, value: int) -> None:
    m.write(address, (value & _mask(m)).to_bytes(_word(m), "little"))


# --- the process -------------------------------------------------------------

# Pseudo-handles and identifiers, the same in every run and both versions.
PROCESS_ID = 0x1000
THREAD_ID = 0x1004


@windows(0)
def get_last_error(m) -> None:
    """DWORD GetLastError(void). The run's last-error value, 0 at the start."""
    m.set_return(_last_error(m))


@windows(1)
def set_last_error(m) -> None:
    """void SetLastError(DWORD code)."""
    _set_last_error(m, m.arg(0))
    m.set_return(0)


@windows(0)
def get_current_process(m) -> None:
    """HANDLE GetCurrentProcess(void). The pseudo-handle (HANDLE)-1."""
    m.set_return(_mask(m))


@windows(0)
def get_current_thread(m) -> None:
    """HANDLE GetCurrentThread(void). The pseudo-handle (HANDLE)-2."""
    m.set_return(_mask(m) - 1)


@windows(0)
def get_current_process_id(m) -> None:
    """DWORD GetCurrentProcessId(void)."""
    m.set_return(PROCESS_ID)


@windows(0)
def get_current_thread_id(m) -> None:
    """DWORD GetCurrentThreadId(void)."""
    m.set_return(THREAD_ID)


@windows(1)
def close_handle(m) -> None:
    """BOOL CloseHandle(HANDLE h). The pseudo-handles close (TRUE); NULL
    and INVALID_HANDLE_VALUE do not (FALSE, ERROR_INVALID_HANDLE). Any other
    handle came from somewhere these stubs never were: declined."""
    handle = m.arg(0) & _mask(m)
    if handle in (_mask(m), _mask(m) - 1):
        m.set_return(1)
    elif handle == 0:
        _set_last_error(m, ERROR_INVALID_HANDLE)
        m.set_return(0)
    elif _invalid_handle(handle, m):
        m.arena.state["error_before"] = _last_error(m)
        _set_last_error(m, ERROR_INVALID_HANDLE)
        m.set_return(0)
        _closed_invalid(m, "CloseHandle", 1)
    else:
        from elenchus.emulation.system import close_snapshot
        if not close_snapshot(m, handle):
            raise StubDeclined("CloseHandle of a handle no stub made")
        m.set_return(1)


# A handle no fresh process can hold: past HANDLE_LIMIT, the low two bits
# (which the kernel ignores) set aside, and not a pseudo-handle. A
# process's handle table grows as it opens objects; the world's process
# is fresh, with a few hundred at most - 2**22 handles is a bound no
# such process nears.
HANDLE_LIMIT = 1 << 24
STATUS_INVALID_HANDLE = 0xC000_0008


def _invalid_handle(handle: int, m) -> bool:
    mask = _mask(m)
    if handle >= mask - 0xF:                      # -1 ... -16: pseudo-handles
        return False
    return (handle & ~3) >= HANDLE_LIMIT


def _closed_invalid(m, function: str, slots: int) -> None:
    """Closing a handle that is none: an error (the caller has set it),
    except under a debugger, where Windows raises EXCEPTION_INVALID_HANDLE
    (0xC0000008) - an anti-debugging check the references list, and the
    measuring kit saw under x64dbg. A handler that continues returns from
    the call with what the kit measured it returns then: on x64 the error,
    on 32-bit (WOW64) success - CloseHandle TRUE, NtClose 0, the last
    error untouched."""
    _observe(m, world.DEBUGGER, f"{function} of an invalid handle")
    if not _debugged(m):
        return
    from elenchus.emulation.harness import RaiseRequested
    arch = _arch(m)
    found = world.measured().get("invalid_handle_under_debugger", {}).get(
        str(arch.bits))
    if found is not None:
        if not found["raised"]:
            return
        if function == "CloseHandle":
            if found["close_handle"]:
                _set_last_error(m, m.arena.state.get("error_before", 0))
            m.set_return(found["close_handle"])
        else:
            m.set_return(found["nt_close"])
    sp = m.stack_pointer
    ret = int.from_bytes(m.read(sp, arch.word), "little")
    after = sp + arch.word + (4 * slots if arch.bits == 32 else 0)
    raise RaiseRequested(STATUS_INVALID_HANDLE, m.call_site, ret, (), 0, after)


@windows(1)
def sleep(m) -> None:
    """void Sleep(DWORD ms). The clock moves on by ms (world.Clock); nothing
    else happens. INFINITE (0xFFFFFFFF) would never return: declined."""
    milliseconds = m.arg(0) & 0xFFFFFFFF
    if milliseconds == 0xFFFFFFFF:
        raise StubDeclined("Sleep(INFINITE) never returns")
    _clock(m).sleep(milliseconds)
    m.set_return(0)


@windows(2)
def sleep_ex(m) -> None:
    """DWORD SleepEx(DWORD ms, BOOL alertable). No APC is ever queued in
    this world, so it sleeps the whole time and returns 0."""
    milliseconds = m.arg(0) & 0xFFFFFFFF
    if milliseconds == 0xFFFFFFFF:
        raise StubDeclined("SleepEx(INFINITE) never returns")
    _clock(m).sleep(milliseconds)
    m.set_return(0)


@windows(0)
def is_debugger_present(m) -> None:
    """BOOL IsDebuggerPresent(void). FALSE: a claim is about the program as
    it runs, which is undebugged (docs/roadmap.md, M1) - TRUE in the
    debugged world (M3)."""
    m.set_return(1 if _debugged(m) else 0)


@windows(2)
def check_remote_debugger_present(m) -> None:
    """BOOL CheckRemoteDebuggerPresent(HANDLE process, PBOOL present). For
    this process: *present = FALSE, TRUE. Another process's: declined."""
    if m.arg(0) & _mask(m) != _mask(m):
        raise StubDeclined("CheckRemoteDebuggerPresent of another process")
    out = m.arg(1) & _mask(m)
    if out == 0:
        _set_last_error(m, ERROR_INVALID_PARAMETER)
        m.set_return(0)
        return
    m.write(out, (1 if _debugged(m) else 0).to_bytes(4, "little"))
    m.set_return(1)


def _debugged(m) -> bool:
    return world.variant_of(m.arena) == world.DEBUGGED


# NtQueryInformationProcess's documented classes (winternl.h).
PROCESS_BASIC_INFORMATION, PROCESS_DEBUG_PORT = 0, 7
STATUS_INFO_LENGTH_MISMATCH = 0xC000_0004
STATUS_PENDING = 0x103                       # a running process's exit status


@windows(5)
def nt_query_information_process(m) -> None:
    """NTSTATUS NtQueryInformationProcess(HANDLE, PROCESSINFOCLASS, PVOID,
    ULONG, PULONG). For this process, the two classes Microsoft documents
    the contents of: ProcessBasicInformation (the PEB's address, the ids)
    and ProcessDebugPort (0: no debugger). Any other class, or another
    process, is declined - the anti-debugging ones (ProcessDebugFlags,
    ProcessDebugObjectHandle) are not documented, and their answers are
    left to a later step that cites where they come from."""
    arch = _arch(m)
    if m.arg(0) & _mask(m) != _mask(m):
        raise StubDeclined("NtQueryInformationProcess of another process")
    klass = m.arg(1) & 0xFFFFFFFF
    out, length = m.arg(2) & _mask(m), m.arg(3) & 0xFFFFFFFF
    returned = m.arg(4) & _mask(m)
    w = arch.word
    if klass == PROCESS_DEBUG_PORT:
        _observe(m, world.DEBUGGER, "asks ProcessDebugPort")
        port = _mask(m) if _debugged(m) else 0     # -1 under a debugger
        data = port.to_bytes(w, "little")
    elif klass == PROCESS_BASIC_INFORMATION:
        # ExitStatus, PebBaseAddress, AffinityMask, BasePriority,
        # UniqueProcessId, InheritedFromUniqueProcessId: each a word (the
        # 4-byte fields padded to one on x64).
        from elenchus.emulation.system import parent_id
        values = (STATUS_PENDING, world.layout(arch).peb,
                  (1 << world.PROCESSORS) - 1, 8, world.PROCESS_ID,
                  parent_id(world.variant_of(m.arena)))
        data = b"".join(v.to_bytes(w, "little") for v in values)
    else:
        raise StubDeclined(f"NtQueryInformationProcess class {klass}")
    if length != len(data):
        if returned:
            m.write(returned, len(data).to_bytes(4, "little"))
        m.set_return(STATUS_INFO_LENGTH_MISMATCH)
        return
    m.write(out, data)
    if returned:
        m.write(returned, len(data).to_bytes(4, "little"))
    m.set_return(0)


PROCESS = {
    "GetLastError": get_last_error,
    "SetLastError": set_last_error,
    "GetCurrentProcess": get_current_process,
    "GetCurrentThread": get_current_thread,
    "GetCurrentProcessId": get_current_process_id,
    "GetCurrentThreadId": get_current_thread_id,
    "CloseHandle": close_handle,
    "Sleep": sleep,
    "SleepEx": sleep_ex,
    "IsDebuggerPresent": is_debugger_present,
    "CheckRemoteDebuggerPresent": check_remote_debugger_present,
}

STATUS_SUCCESS = 0
STATUS_INVALID_PARAMETER = 0xC000_000D
THREAD_HIDE_FROM_DEBUGGER = 0x11


def _current(m, index: int, pseudo: int, what: str) -> None:
    """Decline unless argument `index` is this process's (pseudo -1) or
    this thread's (pseudo -2) own handle."""
    if m.arg(index) & _mask(m) != (_mask(m) + 1 + pseudo) & _mask(m):
        raise StubDeclined(f"{what} of another {'process' if pseudo == -1 else 'thread'}")


def _pointer(m, address: int) -> int:
    return int.from_bytes(m.read(address, _word(m)), "little")


@windows(1)
def nt_close(m) -> None:
    """NTSTATUS NtClose(HANDLE). A handle no fresh process can hold:
    STATUS_INVALID_HANDLE, raised as an exception under a debugger
    (CloseHandle's check, one layer down). A snapshot's: closed. Any
    other handle, a pseudo-handle included, is declined."""
    handle = m.arg(0) & _mask(m)
    if _invalid_handle(handle, m) and handle:
        m.set_return(STATUS_INVALID_HANDLE)
        _closed_invalid(m, "NtClose", 1)
        return
    from elenchus.emulation.system import close_snapshot
    if handle == 0 or not close_snapshot(m, handle):
        raise StubDeclined("NtClose of a handle no stub made")
    m.set_return(STATUS_SUCCESS)


@windows(6)
def nt_allocate_virtual_memory(m) -> None:
    """NTSTATUS NtAllocateVirtualMemory(HANDLE process, PVOID *base,
    ULONG_PTR zero_bits, PSIZE_T size, ULONG type, ULONG protect).
    VirtualAlloc's work, one layer down: committed pages for this process,
    *base and *size set to the region. A chosen base, zero bits, or
    reserving without committing are declined, as VirtualAlloc's are."""
    _current(m, 0, -1, "NtAllocateVirtualMemory")
    base_out, size_out = m.arg(1) & _mask(m), m.arg(3) & _mask(m)
    if not base_out or not size_out:
        raise StubDeclined("NtAllocateVirtualMemory without its in/out pointers")
    size = _pointer(m, size_out)
    if _pointer(m, base_out) or m.arg(2) & _mask(m) or \
            not m.arg(4) & MEM_COMMIT or size == 0:
        raise StubDeclined("NtAllocateVirtualMemory other than committing "
                           "fresh pages")
    size = (size + 0xFFF) & ~0xFFF
    block = _allocate(m, size, zero=True, align=0x10000)
    m.write(base_out, block.to_bytes(_word(m), "little"))
    m.write(size_out, size.to_bytes(_word(m), "little"))
    m.set_return(STATUS_SUCCESS)


@windows(4)
def nt_free_virtual_memory(m) -> None:
    """NTSTATUS NtFreeVirtualMemory(HANDLE process, PVOID *base, PSIZE_T
    size, ULONG type). A region NtAllocateVirtualMemory or VirtualAlloc
    made, released; *size is then its size."""
    _current(m, 0, -1, "NtFreeVirtualMemory")
    base_out, size_out = m.arg(1) & _mask(m), m.arg(2) & _mask(m)
    if not base_out or not size_out:
        raise StubDeclined("NtFreeVirtualMemory without its in/out pointers")
    base = _pointer(m, base_out)
    size = m.arena.size_of(base)
    m.arena.free(base)
    m.write(size_out, ((size + 0xFFF) & ~0xFFF).to_bytes(_word(m), "little"))
    m.set_return(STATUS_SUCCESS)


@windows(5)
def nt_protect_virtual_memory(m) -> None:
    """NTSTATUS NtProtectVirtualMemory(HANDLE process, PVOID *base, PSIZE_T
    size, ULONG protect, PULONG old). As VirtualProtect: protection is not
    modelled, *old = PAGE_READWRITE; *base and *size rounded out to whole
    pages, as the call returns them."""
    _current(m, 0, -1, "NtProtectVirtualMemory")
    base_out, size_out = m.arg(1) & _mask(m), m.arg(2) & _mask(m)
    old = m.arg(4) & _mask(m)
    if not base_out or not size_out or not old:
        raise StubDeclined("NtProtectVirtualMemory without its pointers")
    base, size = _pointer(m, base_out), _pointer(m, size_out)
    start, end = base & ~0xFFF, (base + size + 0xFFF) & ~0xFFF
    m.write(base_out, start.to_bytes(_word(m), "little"))
    m.write(size_out, (end - start).to_bytes(_word(m), "little"))
    m.write(old, PAGE_READWRITE.to_bytes(4, "little"))
    m.set_return(STATUS_SUCCESS)


@windows(2)
def nt_delay_execution(m) -> None:
    """NTSTATUS NtDelayExecution(BOOLEAN alertable, PLARGE_INTEGER delay).
    A negative delay is relative, in 100 ns units: the clock moves on by
    it, as Sleep's does. An absolute time, or none, is declined."""
    pointer = m.arg(1) & _mask(m)
    if not pointer:
        raise StubDeclined("NtDelayExecution without a delay")
    delay = int.from_bytes(m.read(pointer, 8), "little", signed=True)
    if delay > 0 or delay == -(1 << 63):
        raise StubDeclined("NtDelayExecution until an absolute time")
    _observe(m, world.TIMING, "NtDelayExecution")
    _clock(m).advance(-delay)
    m.set_return(STATUS_SUCCESS)


@windows(2)
def nt_query_performance_counter(m) -> None:
    """NTSTATUS NtQueryPerformanceCounter(PLARGE_INTEGER counter,
    PLARGE_INTEGER frequency). The clock's count; the frequency if asked."""
    counter, frequency = m.arg(0) & _mask(m), m.arg(1) & _mask(m)
    if not counter:
        raise StubDeclined("NtQueryPerformanceCounter without a counter")
    m.write(counter, _clock(m).performance_counter().to_bytes(8, "little"))
    if frequency:
        m.write(frequency, world.QPC_FREQUENCY.to_bytes(8, "little"))
    m.set_return(STATUS_SUCCESS)


@windows(4)
def nt_set_information_thread(m) -> None:
    """NTSTATUS NtSetInformationThread(HANDLE thread, THREADINFOCLASS,
    PVOID, ULONG length). ThreadHideFromDebugger (0x11) for this thread:
    from then on a debugger sees none of its exceptions - a breakpoint or
    single-step goes to the program's handlers, and with none it ends the
    process - which is the check's whole point. A length other than 0 is
    STATUS_INFO_LENGTH_MISMATCH, as Windows answers (and tools hiding
    from this check get wrong). Any other class or thread is declined."""
    _current(m, 0, -2, "NtSetInformationThread")
    klass = m.arg(1) & 0xFFFF_FFFF
    if klass != THREAD_HIDE_FROM_DEBUGGER:
        raise StubDeclined(f"NtSetInformationThread class {klass:#x}")
    _observe(m, world.DEBUGGER, "hides its thread from the debugger "
                                "(ThreadHideFromDebugger)")
    if m.arg(3) & 0xFFFF_FFFF:
        m.set_return(STATUS_INFO_LENGTH_MISMATCH)
        return
    raising = m.arena.state.get("exceptions")
    if raising is not None:
        raising.variant = world.CLEAN
    m.set_return(STATUS_SUCCESS)


NTDLL = {
    "NtQueryInformationProcess": nt_query_information_process,
    "ZwQueryInformationProcess": nt_query_information_process,
    "NtClose": nt_close,
    "NtAllocateVirtualMemory": nt_allocate_virtual_memory,
    "NtFreeVirtualMemory": nt_free_virtual_memory,
    "NtProtectVirtualMemory": nt_protect_virtual_memory,
    "NtDelayExecution": nt_delay_execution,
    "NtQueryPerformanceCounter": nt_query_performance_counter,
    "NtSetInformationThread": nt_set_information_thread,
}
NTDLL.update({"Zw" + name[2:]: stub for name, stub in list(NTDLL.items())
              if name.startswith("Nt")})


# --- time: one clock (world.Clock) ---------------------------------------------

@windows(0)
def get_tick_count(m) -> None:
    """DWORD GetTickCount(void). Milliseconds since boot, wrapping at 2**32."""
    m.set_return(_clock(m).milliseconds() & 0xFFFFFFFF)


@windows(0)
def get_tick_count64(m) -> None:
    """ULONGLONG GetTickCount64(void). In EDX:EAX on 32-bit."""
    value = _clock(m).milliseconds()
    m.set_return(value)
    _high_half(m, value)


def _high_half(m, value: int) -> None:
    """A 64-bit return's high half in EDX, on 32-bit only."""
    setter = getattr(m, "set_return_high", None)
    if _word(m) == 4 and setter is not None:
        setter(value >> 32)


@windows(1)
def query_performance_counter(m) -> None:
    """BOOL QueryPerformanceCounter(LARGE_INTEGER *count). TRUE."""
    m.write(m.arg(0) & _mask(m),
            _clock(m).performance_counter().to_bytes(8, "little"))
    m.set_return(1)


@windows(1)
def query_performance_frequency(m) -> None:
    """BOOL QueryPerformanceFrequency(LARGE_INTEGER *frequency). 10 MHz,
    what Windows 10 reports on most machines. TRUE."""
    m.write(m.arg(0) & _mask(m), world.QPC_FREQUENCY.to_bytes(8, "little"))
    m.set_return(1)


@windows(1)
def get_system_time_as_file_time(m) -> None:
    """void GetSystemTimeAsFileTime(FILETIME *t). 100 ns since 1601, UTC."""
    m.write(m.arg(0) & _mask(m), _clock(m).filetime().to_bytes(8, "little"))
    m.set_return(0)


@windows(0)
def time_get_time(m) -> None:
    """DWORD timeGetTime(void) (winmm). Milliseconds since boot."""
    m.set_return(_clock(m).milliseconds() & 0xFFFFFFFF)


TIME = {
    "GetTickCount": get_tick_count,
    "GetTickCount64": get_tick_count64,
    "QueryPerformanceCounter": query_performance_counter,
    "QueryPerformanceFrequency": query_performance_frequency,
    "GetSystemTimeAsFileTime": get_system_time_as_file_time,
    "GetSystemTimePreciseAsFileTime": get_system_time_as_file_time,
}


# --- memory: the process heap, local memory, virtual memory -------------------

HEAP_ZERO_MEMORY = 0x08
LMEM_MOVEABLE, LMEM_ZEROINIT = 0x02, 0x40
MEM_COMMIT, MEM_RESERVE = 0x1000, 0x2000
PAGE_READWRITE = 0x04
def process_heap(arch) -> int:
    """The process heap's handle: its header's address (world.py), whose
    Flags and ForceFlags read as an undebugged heap's."""
    return world.process_heap(arch)


def _heap(m) -> int:
    heap = m.arg(0) & _mask(m)
    if heap != process_heap(_arch(m)):
        raise StubDeclined("a heap other than the process heap")
    return heap


def _allocate(m, size: int, zero: bool, align: int = 16) -> int:
    m.bound(size)
    address = m.arena.allocate(size, align) if align != 16 else m.arena.allocate(size)
    if zero and size:
        m.write(address, b"\x00" * size)
    return address


@windows(0)
def get_process_heap(m) -> None:
    """HANDLE GetProcessHeap(void)."""
    m.set_return(process_heap(_arch(m)))


@windows(3)
def heap_alloc(m) -> None:
    """LPVOID HeapAlloc(HANDLE heap, DWORD flags, SIZE_T n). From the arena;
    zeroed with HEAP_ZERO_MEMORY, else uninitialised as the heap's is."""
    _heap(m)
    flags = m.arg(1) & 0xFFFFFFFF
    m.set_return(_allocate(m, m.arg(2) & _mask(m), bool(flags & HEAP_ZERO_MEMORY)))


@windows(3)
def heap_free(m) -> None:
    """BOOL HeapFree(HANDLE heap, DWORD flags, LPVOID p). TRUE; NULL is
    allowed and frees nothing."""
    _heap(m)
    m.arena.free(m.arg(2) & _mask(m))           # declines a bad pointer
    m.set_return(1)


@windows(4)
def heap_realloc(m) -> None:
    """LPVOID HeapReAlloc(HANDLE heap, DWORD flags, LPVOID p, SIZE_T n).
    Moves always (allowed unless HEAP_REALLOC_IN_PLACE_ONLY, declined);
    the old contents kept, any growth zeroed with HEAP_ZERO_MEMORY."""
    _heap(m)
    flags = m.arg(1) & 0xFFFFFFFF
    if flags & 0x10:                             # HEAP_REALLOC_IN_PLACE_ONLY
        raise StubDeclined("HeapReAlloc in place only")
    old, size = m.arg(2) & _mask(m), m.arg(3) & _mask(m)
    if old == 0:
        raise StubDeclined("HeapReAlloc of NULL")  # undefined, not malloc
    old_size = m.arena.size_of(old)
    new = _allocate(m, size, bool(flags & HEAP_ZERO_MEMORY))
    keep = min(old_size, size)
    if keep:
        m.write(new, m.read(old, keep))
    m.arena.free(old)
    m.set_return(new)


@windows(3)
def heap_size(m) -> None:
    """SIZE_T HeapSize(HANDLE heap, DWORD flags, LPCVOID p). The size asked."""
    _heap(m)
    m.set_return(m.arena.size_of(m.arg(2) & _mask(m)))


@windows(2)
def local_alloc(m) -> None:
    """HLOCAL LocalAlloc(UINT flags, SIZE_T n). Fixed memory only: a
    moveable block is a handle, not a pointer, and is declined."""
    flags = m.arg(0) & 0xFFFFFFFF
    if flags & LMEM_MOVEABLE:
        raise StubDeclined("LocalAlloc of moveable memory")
    m.set_return(_allocate(m, m.arg(1) & _mask(m), bool(flags & LMEM_ZEROINIT)))


@windows(1)
def local_free(m) -> None:
    """HLOCAL LocalFree(HLOCAL h). NULL on success; NULL itself is allowed."""
    m.arena.free(m.arg(0) & _mask(m))
    m.set_return(0)


@windows(4)
def virtual_alloc(m) -> None:
    """LPVOID VirtualAlloc(LPVOID at, SIZE_T n, DWORD type, DWORD protect).
    Committed pages, zeroed, at a 64 KiB boundary, as Windows gives them.
    A chosen address, or reserving without committing, is declined."""
    at, size = m.arg(0) & _mask(m), m.arg(1) & _mask(m)
    kind = m.arg(2) & 0xFFFFFFFF
    if at or not kind & MEM_COMMIT or size == 0:
        raise StubDeclined("VirtualAlloc other than committing fresh pages")
    size = (size + 0xFFF) & ~0xFFF
    m.set_return(_allocate(m, size, zero=True, align=0x10000))


@windows(3)
def virtual_free(m) -> None:
    """BOOL VirtualFree(LPVOID p, SIZE_T n, DWORD type). TRUE for a block
    VirtualAlloc made; the pages are not reused."""
    m.arena.free(m.arg(0) & _mask(m))
    m.set_return(1)


@windows(4)
def virtual_protect(m) -> None:
    """BOOL VirtualProtect(LPVOID p, SIZE_T n, DWORD new, PDWORD old).
    TRUE, *old = PAGE_READWRITE: protection is not modelled, every page the
    run has is read-write-execute. A NULL old is ERROR_INVALID_PARAMETER."""
    old = m.arg(3) & _mask(m)
    if old == 0:
        _set_last_error(m, ERROR_INVALID_PARAMETER)
        m.set_return(0)
        return
    m.write(old, PAGE_READWRITE.to_bytes(4, "little"))
    m.set_return(1)


MEMORY = {
    "GetProcessHeap": get_process_heap,
    "HeapAlloc": heap_alloc,
    "HeapFree": heap_free,
    "HeapReAlloc": heap_realloc,
    "HeapSize": heap_size,
    "LocalAlloc": local_alloc,
    "LocalFree": local_free,
    "VirtualAlloc": virtual_alloc,
    "VirtualFree": virtual_free,
    "VirtualProtect": virtual_protect,
}


# --- strings: lengths and code pages -------------------------------------------

CP_ACP, CP_UTF8 = 0, 65001


@windows(1)
def lstrlen_a(m) -> None:
    """int lstrlenA(LPCSTR s). Bytes before the NUL; 0 for NULL."""
    address = m.arg(0) & _mask(m)
    m.set_return(len(_ansi(m, address)) if address else 0)


@windows(1)
def lstrlen_w(m) -> None:
    """int lstrlenW(LPCWSTR s). Units before the 0; 0 for NULL."""
    address = m.arg(0) & _mask(m)
    m.set_return(len(_wide(m, address)) // 2 if address else 0)


def _code_page(m, index: int) -> int:
    page = m.arg(index) & 0xFFFFFFFF
    if page not in (CP_ACP, CP_UTF8):
        raise StubDeclined(f"code page {page}")
    return page


def _counted_out(m, buffer, capacity, data: bytes, unit: int) -> None:
    """The conversions' output rule: capacity 0 asks the size; a buffer too
    small is ERROR_INSUFFICIENT_BUFFER and 0."""
    count = len(data) // unit
    if capacity == 0:
        m.set_return(count)
        return
    if count > capacity:
        _set_last_error(m, ERROR_INSUFFICIENT_BUFFER)
        m.set_return(0)
        return
    if data:
        m.write(buffer, data)
    m.set_return(count)


@windows(6)
def multi_byte_to_wide_char(m) -> None:
    """int MultiByteToWideChar(UINT cp, DWORD flags, LPCCH src, int n,
    LPWSTR dst, int capacity). CP_UTF8, and CP_ACP for ASCII alone (the
    ANSI code page is the machine's; beyond ASCII it is not known here).
    n = -1 takes the NUL too. An invalid UTF-8 sequence is declined:
    Windows replaces it or fails by flags and version."""
    page = _code_page(m, 0)
    flags = m.arg(1) & 0xFFFFFFFF
    if flags & ~0x8:                                # MB_ERR_INVALID_CHARS only
        raise StubDeclined(f"MultiByteToWideChar flags {flags:#x}")
    src, n = m.arg(2) & _mask(m), _signed32(m.arg(3))
    dst, capacity = m.arg(4) & _mask(m), _signed32(m.arg(5))
    if n == 0 or capacity < 0 or src == 0:
        _set_last_error(m, ERROR_INVALID_PARAMETER)
        m.set_return(0)
        return
    data = _ansi(m, src) + b"\x00" if n < 0 else m.read(src, m.bound(n))
    if page == CP_ACP and any(b >= 0x80 for b in data):
        raise StubDeclined("CP_ACP beyond ASCII")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise StubDeclined("an invalid UTF-8 sequence") from None
    _counted_out(m, dst, capacity, text.encode("utf-16-le"), 2)


@windows(8)
def wide_char_to_multi_byte(m) -> None:
    """int WideCharToMultiByte(UINT cp, DWORD flags, LPCWCH src, int n,
    LPSTR dst, int capacity, LPCCH default, LPBOOL used). CP_UTF8, and
    CP_ACP for ASCII alone; for CP_UTF8 the last two must be NULL
    (ERROR_INVALID_PARAMETER otherwise). A lone surrogate is declined."""
    page = _code_page(m, 0)
    flags = m.arg(1) & 0xFFFFFFFF
    if flags & ~0x80:                               # WC_ERR_INVALID_CHARS only
        raise StubDeclined(f"WideCharToMultiByte flags {flags:#x}")
    src, n = m.arg(2) & _mask(m), _signed32(m.arg(3))
    dst, capacity = m.arg(4) & _mask(m), _signed32(m.arg(5))
    default, used = m.arg(6) & _mask(m), m.arg(7) & _mask(m)
    if n == 0 or capacity < 0 or src == 0:
        _set_last_error(m, ERROR_INVALID_PARAMETER)
        m.set_return(0)
        return
    if page == CP_UTF8 and (default or used):
        _set_last_error(m, ERROR_INVALID_PARAMETER)
        m.set_return(0)
        return
    data = _wide(m, src) + b"\x00\x00" if n < 0 else m.read(src, m.bound(2 * n))
    try:
        text = data.decode("utf-16-le")
    except UnicodeDecodeError:
        raise StubDeclined("a lone surrogate") from None
    if page == CP_ACP:
        if any(ord(ch) >= 0x80 for ch in text):
            raise StubDeclined("CP_ACP beyond ASCII")
        if used:
            m.write(used, (0).to_bytes(4, "little"))   # no default used
    _counted_out(m, dst, capacity, text.encode("utf-8"), 1)


STRINGS = {
    "lstrlenA": lstrlen_a,
    "lstrlenW": lstrlen_w,
    "MultiByteToWideChar": multi_byte_to_wide_char,
    "WideCharToMultiByte": wide_char_to_multi_byte,
}


# --- modules: finding a function at run time ----------------------------------

# The system DLLs said to be loaded, each at its own base (Arch.module_base).
# A handle is that base. Nothing is mapped there yet: code that reads a
# module's headers itself reads memory nobody gave it (M2 maps them).
MODULES = ("kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll",
           "advapi32.dll", "oleaut32.dll", "ole32.dll", "msvcrt.dll",
           "ws2_32.dll", "shell32.dll", "shlwapi.dll", "gdi32.dll",
           "crypt32.dll", "bcrypt.dll", "wininet.dll", "winhttp.dll",
           "version.dll", "winmm.dll", "iphlpapi.dll")
MODULE_STRIDE = {64: 0x0100_0000, 32: 0x0010_0000}

# Which of these DLLs export each function a stub serves - only where it is
# certain. GetProcAddress answers for these pairs alone, and declines any
# other: returning NULL for a function a DLL does export would be a lie.
_KERNEL32 = ("kernel32.dll",)
EXPORTS = {}


def _exported(names, dlls):
    for name in names:
        EXPORTS.setdefault(name, set()).update(dlls)


def _module_name(raw: str) -> str:
    name = raw.replace("/", "\\").rsplit("\\", 1)[-1].lower()
    return name if "." in name else name + ".dll"


def module_handle(m, name: str) -> int | None:
    arch = _arch(m)
    name = _module_name(name)
    if name.startswith(("api-", "ext-")):
        # An API set: the DLL its schema hosts it in (modules.apiset_host).
        from elenchus.emulation.modules import apiset_host
        name = apiset_host(name) or name
    if name not in MODULES:
        return None
    return arch.module_base + MODULES.index(name) * MODULE_STRIDE[arch.bits]


def _module_of(m, handle: int) -> str | None:
    for name in MODULES:
        if module_handle(m, name) == handle:
            return name
    return None


def _name_arg(m, index: int, wide: bool) -> str:
    address = m.arg(index) & _mask(m)
    if address == 0:
        raise StubDeclined("a module asked for by NULL: the program's own")
    raw = _wide(m, address).decode("utf-16-le", "replace") if wide else \
        _ansi(m, address).decode("latin-1")
    _observe(m, world.IMPORT, f"asks for module {raw!r}")
    return raw


def _get_module(wide: bool, load: bool):
    def stub(m) -> None:
        if not load and m.arg(0) & _mask(m) == 0:
            # GetModuleHandle(NULL): the program's own base - the binary's,
            # in both versions' runs (harness, WithCallees.program).
            base, elsewhere = m.arena.state.get("program", (0, True))
            if elsewhere or not base:
                raise StubDeclined("the program's own handle, which the "
                                   "claim's reference does not share")
            m.set_return(base)
            return
        raw = _name_arg(m, 0, wide)
        handle = module_handle(m, raw)
        if handle is None:
            # Not one of the system DLLs here: not loaded. LoadLibrary would
            # load it from disk if it is there - which this world cannot
            # do, so that is declined; if it is not, NULL (system.py's
            # listing of a stock Windows; no listing, not known).
            if load:
                from elenchus.emulation.system import FILE, library_on_disk
                found = library_on_disk(_arch(m).bits, raw)
                if found is None:
                    raise StubDeclined(f"whether {raw!r} is on disk is not "
                                       "known here")
                if found == FILE:
                    raise StubDeclined(f"{raw!r} is on disk, but loading it "
                                       "is not modelled")
            _set_last_error(m, ERROR_MOD_NOT_FOUND)
            m.set_return(0)
            return
        # The DLL's address is the function's now: touching its image is
        # not a wild touch (harness, admit_module).
        m.arena.state.setdefault("modules_given", set()).add(
            _module_of(m, handle))
        m.set_return(handle)
    stub.__doc__ = (f"HMODULE {'LoadLibrary' if load else 'GetModuleHandle'}"
                    f"{'W' if wide else 'A'}(name). A system DLL's handle; "
                    "any other not loaded: NULL and ERROR_MOD_NOT_FOUND"
                    + (", if not on disk either." if load else "."))
    return stub


def _load_library_ex(wide: bool):
    inner = _get_module(wide, load=True)

    def stub(m) -> None:
        if m.arg(1) & _mask(m) or m.arg(2) & 0xFFFFFFFF:
            raise StubDeclined("LoadLibraryEx with a file handle or flags")
        inner(m)
    stub.__doc__ = "LoadLibraryEx(name, NULL, 0): LoadLibrary."
    return stub


@windows(1)
def free_library(m) -> None:
    """BOOL FreeLibrary(HMODULE h). TRUE for a system DLL's handle; the
    DLL stays loaded, as a system DLL does."""
    if _module_of(m, m.arg(0) & _mask(m)) is None:
        raise StubDeclined("FreeLibrary of a module no stub loaded")
    m.set_return(1)


@windows(2)
def get_proc_address(m) -> None:
    """FARPROC GetProcAddress(HMODULE h, LPCSTR name). The function's
    address in the DLL's image - the one its export table holds, so found
    either way it is one function (modules.py) - for a name or ordinal the
    DLL exports; called, its stub serves it, or the run ends naming it.
    A name the DLL does not export, when its list is that Windows's own:
    NULL, ERROR_PROC_NOT_FOUND. Declined: a module no stub loaded, an
    ordinal it does not export (what Windows answers then is not
    documented), and anything the list cannot settle."""
    arch = _arch(m)
    module = _module_of(m, m.arg(0) & _mask(m))
    if module is None:
        raise StubDeclined("GetProcAddress in a module no stub loaded")
    from elenchus.emulation import modules
    pointer = m.arg(1) & _mask(m)
    if pointer < 0x10000:
        _observe(m, world.IMPORT, f"asks for {module} ordinal {pointer}")
        if not modules.exports_ordinal(arch, module, pointer):
            raise StubDeclined(f"GetProcAddress of ordinal {pointer}, which "
                               f"{module} does not export as far as is known")
        address = modules.export_address(arch, module, f"#{pointer}")
        if address is None:
            raise StubDeclined(f"where {module}'s ordinal {pointer} leads is "
                               "not known here")
        m.set_return(address)
        return
    name = _ansi(m, pointer, cap=256).decode("latin-1")
    _observe(m, world.IMPORT, f"asks for {module}!{name}")
    address = modules.export_address(arch, module, name)
    if address is None:
        if modules.complete(arch, module) and \
                name not in (modules.names_of(arch, module) or ()):
            _set_last_error(m, ERROR_PROC_NOT_FOUND)
            m.set_return(0)
            return
        raise StubDeclined(f"whether {module} exports {name} is not known here")
    m.set_return(address)


def _get_module_file_name(wide: bool):
    def stub(m) -> None:
        """DWORD GetModuleFileName(HMODULE, LPTSTR buffer, DWORD size).
        The path the loader's list holds (modules.full_name): the
        program's for NULL or its own handle, a system DLL's for its
        handle. Too small a buffer gets the path cut to size - 1 characters
        and a terminator, returns size and sets ERROR_INSUFFICIENT_BUFFER,
        as documented since Windows Vista."""
        from elenchus.emulation.modules import full_name
        handle = m.arg(0) & _mask(m)
        base, elsewhere = m.arena.state.get("program", (0, True))
        if handle == 0 or (base and handle == base):
            if handle and elsewhere:
                raise StubDeclined("the program's own handle, which the "
                                   "claim's reference does not share")
            module = "program"
        else:
            module = _module_of(m, handle)
            if module is None:
                raise StubDeclined("GetModuleFileName of a module no stub "
                                   "loaded")
        path = full_name(module)
        _observe(m, world.PROCESS_BLOCK, f"asks for its module path ({path})")
        buffer, size = m.arg(1) & _mask(m), m.arg(2) & 0xFFFF_FFFF
        unit = 2 if wide else 1
        if size == 0 or not buffer:
            raise StubDeclined("GetModuleFileName with no buffer")
        text = path[:size - 1]
        data = text.encode("utf-16-le" if wide else "latin-1") + bytes(unit)
        m.write(buffer, data)
        if len(path) >= size:
            _set_last_error(m, ERROR_INSUFFICIENT_BUFFER)
            m.set_return(size)
            return
        m.set_return(len(path))
    return stub


def _get_command_line(wide: bool):
    def stub(m) -> None:
        """LPTSTR GetCommandLine(void). The process's command line, where
        the parameters hold it (W) or kernelbase's ANSI copy (A): the
        program started from Explorer, its quoted path."""
        _observe(m, world.PROCESS_BLOCK, "asks for its command line")
        m.set_return(world.command_line_address(_arch(m), wide))
    return stub


MODULE_FUNCTIONS = {
    "GetModuleFileNameA": windows(3)(_get_module_file_name(False)),
    "GetModuleFileNameW": windows(3)(_get_module_file_name(True)),
    "GetCommandLineA": windows(0)(_get_command_line(False)),
    "GetCommandLineW": windows(0)(_get_command_line(True)),
    "GetModuleHandleA": windows(1)(_get_module(False, False)),
    "GetModuleHandleW": windows(1)(_get_module(True, False)),
    "LoadLibraryA": windows(1)(_get_module(False, True)),
    "LoadLibraryW": windows(1)(_get_module(True, True)),
    "LoadLibraryExA": windows(3)(_load_library_ex(False)),
    "LoadLibraryExW": windows(3)(_load_library_ex(True)),
    "FreeLibrary": free_library,
    "GetProcAddress": get_proc_address,
}


# --- the registry: no key exists ------------------------------------------------

# The predefined roots (HKEY_CLASSES_ROOT ... HKEY_CURRENT_CONFIG) are open
# handles; nothing under them exists. Opening or querying fails as it fails
# for a missing key; creating or setting would succeed on a real machine,
# changing a registry this run does not have, and is not stubbed.
_ROOTS = range(0x8000_0000, 0x8000_0006)


def _root(m, index: int) -> bool:
    return (m.arg(index) & 0xFFFFFFFF) in _ROOTS and (
        m.arg(index) & _mask(m)) >> 32 in (0, 0xFFFFFFFF)


def _reg_query(m) -> None:
    if not _root(m, 0):
        raise StubDeclined("a registry key no stub opened")
    m.set_return(ERROR_FILE_NOT_FOUND)


@windows(1)
def reg_close_key(m) -> None:
    """LSTATUS RegCloseKey(HKEY h). A predefined root, or a key a stub
    opened (system.py), closes; any other came from nowhere here."""
    from elenchus.emulation.system import opened_key
    if not _root(m, 0) and not opened_key(m.arg(0) & _mask(m)):
        raise StubDeclined("a registry key no stub opened")
    m.set_return(ERROR_SUCCESS)


# RegOpenKeyEx is system.py's: a VM's key exists on a virtual machine.
REGISTRY = {
    "RegQueryValueExA": windows(6)(_reg_query),
    "RegQueryValueExW": windows(6)(_reg_query),
    "RegCloseKey": reg_close_key,
}


# --- BSTR: COM's counted strings ------------------------------------------------

# A BSTR points at UTF-16 text; the 4 bytes before it hold its length in
# bytes, and a 0 unit follows it. NULL is the empty BSTR.

def _bstr(m, data: bytes | None, length_bytes: int) -> int:
    m.bound(length_bytes)
    block = m.arena.allocate(4 + length_bytes + 2)
    m.write(block, length_bytes.to_bytes(4, "little"))
    if data is not None:
        m.write(block + 4, data[:length_bytes])
    m.write(block + 4 + length_bytes, b"\x00\x00")
    return block + 4


@windows(1)
def sys_alloc_string(m) -> None:
    """BSTR SysAllocString(const OLECHAR *s). NULL for NULL."""
    source = m.arg(0) & _mask(m)
    if source == 0:
        m.set_return(0)
        return
    data = _wide(m, source)
    m.set_return(_bstr(m, data, len(data)))


@windows(2)
def sys_alloc_string_len(m) -> None:
    """BSTR SysAllocStringLen(const OLECHAR *s, UINT n). n units; from s if
    given, else uninitialised."""
    source, n = m.arg(0) & _mask(m), m.arg(1) & 0xFFFFFFFF
    data = m.read(source, m.bound(2 * n)) if source else None
    m.set_return(_bstr(m, data, 2 * n))


@windows(2)
def sys_alloc_string_byte_len(m) -> None:
    """BSTR SysAllocStringByteLen(LPCSTR s, UINT n). n bytes."""
    source, n = m.arg(0) & _mask(m), m.arg(1) & 0xFFFFFFFF
    data = m.read(source, m.bound(n)) if source else None
    m.set_return(_bstr(m, data, n))


@windows(1)
def sys_free_string(m) -> None:
    """void SysFreeString(BSTR b). NULL is allowed."""
    bstr = m.arg(0) & _mask(m)
    if bstr:
        m.arena.free(bstr - 4)
    m.set_return(0)


@windows(1)
def sys_string_len(m) -> None:
    """UINT SysStringLen(BSTR b). Units; 0 for NULL."""
    bstr = m.arg(0) & _mask(m)
    m.set_return(int.from_bytes(m.read(bstr - 4, 4), "little") // 2 if bstr else 0)


@windows(1)
def sys_string_byte_len(m) -> None:
    """UINT SysStringByteLen(BSTR b). Bytes; 0 for NULL."""
    bstr = m.arg(0) & _mask(m)
    m.set_return(int.from_bytes(m.read(bstr - 4, 4), "little") if bstr else 0)


BSTR = {
    "SysAllocString": sys_alloc_string,
    "SysAllocStringLen": sys_alloc_string_len,
    "SysAllocStringByteLen": sys_alloc_string_byte_len,
    "SysFreeString": sys_free_string,
    "SysStringLen": sys_string_len,
    "SysStringByteLen": sys_string_byte_len,
}


# What each DLL exports, of the names stubs serve: certain pairs only.
_exported(list(PROCESS) + list(MEMORY) + list(STRINGS) + list(MODULE_FUNCTIONS)
          + ["InitializeCriticalSection", "InitializeCriticalSectionAndSpinCount",
             "DeleteCriticalSection", "EnterCriticalSection",
             "LeaveCriticalSection", "AcquireSRWLockShared",
             "AcquireSRWLockExclusive", "ReleaseSRWLockShared",
             "ReleaseSRWLockExclusive", "InitOnceExecuteOnce"], _KERNEL32)
_exported(TIME, _KERNEL32)
_exported(["timeGetTime"], ("winmm.dll",))
_exported(NTDLL, ("ntdll.dll",))
# The machine's traces (system.py).
_exported(["CreateToolhelp32Snapshot", "Process32First", "Process32FirstW",
           "Process32Next", "Process32NextW", "GetFileAttributesA",
           "GetFileAttributesW"], _KERNEL32)
_exported(["FindWindowA", "FindWindowW"], ("user32.dll",))
_exported(["AddVectoredExceptionHandler", "RemoveVectoredExceptionHandler",
           "SetUnhandledExceptionFilter", "RaiseException"], _KERNEL32)
_exported(["GetThreadContext", "SetThreadContext", "RtlUnwind",
           "RtlCaptureContext", "RtlLookupFunctionEntry", "RtlVirtualUnwind"],
          _KERNEL32)
_exported(["NtGetContextThread", "ZwGetContextThread", "NtSetContextThread",
           "ZwSetContextThread", "RtlUnwind", "RtlCaptureContext",
           "RtlLookupFunctionEntry", "RtlVirtualUnwind"], ("ntdll.dll",))
_exported(["GetAdaptersInfo", "GetAdaptersAddresses"], ("iphlpapi.dll",))
_exported(REGISTRY, ("advapi32.dll",))
_exported(["RegOpenKeyExA", "RegOpenKeyExW"], ("advapi32.dll",))
_exported(BSTR, ("oleaut32.dll",))
_exported(["memcpy", "memmove", "memset", "memcmp", "strlen", "strcmp",
           "strncmp", "strchr", "strrchr", "strstr", "strcpy", "strncpy",
           "strcat", "malloc", "calloc", "realloc", "free", "sprintf",
           "vsprintf", "_snprintf", "_vsnprintf", "_vscprintf", "tolower",
           "toupper", "isalpha", "isdigit", "isspace", "isupper", "islower",
           "isxdigit", "isalnum", "ispunct", "isprint", "isgraph", "iscntrl",
           "strtol", "strtoul", "atoi", "atol", "rand", "srand", "wcslen",
           "fopen", "_open", "_close", "_write"], ("msvcrt.dll",))

WINDOWS = {**PROCESS, **NTDLL, **TIME, "timeGetTime": time_get_time,
           **MEMORY, **STRINGS, **MODULE_FUNCTIONS, **REGISTRY, **BSTR}
