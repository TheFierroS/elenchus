/* Elenchus's measuring kit (M5.3): what Windows, and a debugger, do where
 * no document says - measured once on a real machine, so the emulator's
 * worlds answer as that machine does instead of guessing.
 *
 * Build (in WSL): bash experiments/measure_windows/build.sh
 * Run on Windows, twice for each of measure64.exe and measure32.exe:
 *   1. on its own (double-click, or from cmd);
 *   2. under x64dbg (x32dbg for measure32.exe), default settings: open it,
 *      press F9 (Run) whenever it stops - at the system breakpoint, the
 *      entry point, or an exception. If it stops at the same place more
 *      than three times, close it and say so: that is a result too.
 * Each run appends to measure-results.txt next to the program, one line per
 * probe, written as soon as the probe ends.
 *
 * Every probe is this program's own harmless code: it raises exceptions on
 * itself, sets its own debug registers, closes a handle no process has,
 * and lists window classes and titles that contain "dbg".
 */
#include <windows.h>
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static FILE *out;
static int debugged;

static void say(const char *probe, const char *fmt, ...)
{
    va_list args;
    char line[1024];
    va_start(args, fmt);
    vsnprintf(line, sizeof line, fmt, args);
    va_end(args);
    fprintf(out, "{\"bits\": %d, \"debugged\": %d, \"probe\": \"%s\", %s}\n",
            (int)(sizeof(void *) * 8), debugged, probe, line);
    fflush(out);
    printf("%s: %s\n", probe, line);
}

/* --- exceptions on purpose --------------------------------------------------- */

static volatile LONG seen_code, handled;
static volatile ULONG_PTR seen_address, seen_ip, seen_dr6;
static volatile ULONG_PTR resume_at;
static volatile int single_steps;

#ifdef _WIN64
#define IP(c) ((c)->Rip)
#else
#define IP(c) ((c)->Eip)
#endif

static LONG CALLBACK catcher(EXCEPTION_POINTERS *e)
{
    DWORD code = e->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_SINGLE_STEP) {
        single_steps++;
        seen_dr6 = e->ContextRecord->Dr6;
        e->ContextRecord->EFlags |= 0x10000;           /* RF */
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (!resume_at)
        return EXCEPTION_CONTINUE_SEARCH;
    seen_code = (LONG)code;
    seen_address = (ULONG_PTR)e->ExceptionRecord->ExceptionAddress;
    seen_ip = IP(e->ContextRecord);
    handled++;
    IP(e->ContextRecord) = resume_at;
    return EXCEPTION_CONTINUE_EXECUTION;
}

/* Each probe: the instruction at *_site, nops, then *_after. */
extern char int2d_site[], int2d_after[], int3_site[], int3_after[];
void probe_int2d(void);
void probe_int3(void);
#ifdef _WIN64
__asm__(".globl probe_int2d, int2d_site, int2d_after\n"
        "probe_int2d: xor %eax, %eax\n"
        "int2d_site: int $0x2d\n nop\n nop\n nop\n nop\n"
        "int2d_after: ret\n"
        ".globl probe_int3, int3_site, int3_after\n"
        "probe_int3:\n"
        "int3_site: int3\n nop\n nop\n nop\n nop\n"
        "int3_after: ret\n");
#else
__asm__(".globl _probe_int2d, _int2d_site, _int2d_after\n"
        "_probe_int2d: xor %eax, %eax\n"
        "_int2d_site: int $0x2d\n nop\n nop\n nop\n nop\n"
        "_int2d_after: ret\n"
        ".globl _probe_int3, _int3_site, _int3_after\n"
        "_probe_int3:\n"
        "_int3_site: int3\n nop\n nop\n nop\n nop\n"
        "_int3_after: ret\n");
#endif

static void instruction(const char *probe, void (*run)(void), char *site,
                        char *after)
{
    seen_code = 0; handled = 0; seen_address = 0; seen_ip = 0;
    resume_at = (ULONG_PTR)after;
    run();
    resume_at = 0;
    say(probe, "\"handled\": %ld, \"code\": \"0x%08lx\", "
        "\"address_offset\": %ld, \"ip_offset\": %ld",
        (long)handled, (unsigned long)seen_code,
        handled ? (long)(seen_address - (ULONG_PTR)site) : 0,
        handled ? (long)(seen_ip - (ULONG_PTR)site) : 0);
}

/* --- debug registers ---------------------------------------------------------- */

__attribute__((noinline, noipa)) int watched_function(int x) { return x + 1; }

static BOOL debug_registers(DWORD_PTR dr0, DWORD dr7, DWORD *error)
{
    CONTEXT c;
    memset(&c, 0, sizeof c);
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    c.Dr0 = dr0;
    c.Dr7 = dr7;
    BOOL ok = SetThreadContext(GetCurrentThread(), &c);
    *error = ok ? 0 : GetLastError();
    return ok;
}

static void hardware_breakpoint(void)
{
    DWORD error;
    single_steps = 0;
    seen_dr6 = 0;
    BOOL ok = debug_registers((DWORD_PTR)watched_function, 1, &error);
    int r = watched_function(1);
    debug_registers(0, 0, &error);
    say("hardware_breakpoint", "\"set\": %d, \"single_steps\": %d, "
        "\"dr6\": \"0x%lx\", \"result\": %d", ok, single_steps,
        (unsigned long)seen_dr6, r);
}

static void io_breakpoint(void)
{
    DWORD error;
    CONTEXT c;
    /* Dr0 = port 0x80, R/W0 = 10 (I/O), L0. */
    BOOL ok = debug_registers(0x80, 1 | (2 << 16), &error);
    memset(&c, 0, sizeof c);
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    BOOL read = GetThreadContext(GetCurrentThread(), &c);
    say("io_breakpoint", "\"set\": %d, \"error\": %lu, \"read\": %d, "
        "\"dr0\": \"0x%lx\", \"dr7\": \"0x%lx\"", ok, (unsigned long)error,
        read, (unsigned long)c.Dr0, (unsigned long)c.Dr7);
    debug_registers(0, 0, &error);
}

static void debug_registers_at_start(void)
{
    CONTEXT c;
    memset(&c, 0, sizeof c);
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    BOOL read = GetThreadContext(GetCurrentThread(), &c);
    say("debug_registers", "\"read\": %d, \"dr0\": \"0x%lx\", \"dr1\": \"0x%lx\", "
        "\"dr2\": \"0x%lx\", \"dr3\": \"0x%lx\", \"dr6\": \"0x%lx\", "
        "\"dr7\": \"0x%lx\"", read, (unsigned long)c.Dr0, (unsigned long)c.Dr1,
        (unsigned long)c.Dr2, (unsigned long)c.Dr3, (unsigned long)c.Dr6,
        (unsigned long)c.Dr7);
}

/* --- an invalid handle ------------------------------------------------------- */

static volatile LONG handle_code;

static LONG CALLBACK handle_catcher(EXCEPTION_POINTERS *e)
{
    if (e->ExceptionRecord->ExceptionCode == 0xC0000008) {   /* INVALID_HANDLE */
        handle_code = (LONG)e->ExceptionRecord->ExceptionCode;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static void invalid_handle(void)
{
    PVOID h = AddVectoredExceptionHandler(1, handle_catcher);
    handle_code = 0;
    SetLastError(0);
    BOOL closed = CloseHandle((HANDLE)(ULONG_PTR)0x12345678);
    DWORD error = GetLastError();
    LONG first = handle_code;
    typedef LONG (NTAPI *NtClose_t)(HANDLE);
    NtClose_t nt_close = (NtClose_t)GetProcAddress(GetModuleHandleA("ntdll.dll"),
                                                   "NtClose");
    handle_code = 0;
    LONG status = nt_close((HANDLE)(ULONG_PTR)0x12345678);
    RemoveVectoredExceptionHandler(h);
    say("invalid_handle", "\"close_handle\": %d, \"error\": %lu, "
        "\"exception\": \"0x%08lx\", \"nt_close\": \"0x%08lx\", "
        "\"nt_exception\": \"0x%08lx\"", closed, (unsigned long)error,
        (unsigned long)first, (unsigned long)status,
        (unsigned long)handle_code);
}

/* --- module paths ------------------------------------------------------------ */

static void module_paths(void)
{
    WCHAR path[MAX_PATH];
    char narrow[MAX_PATH * 2];
    GetModuleFileNameW(GetModuleHandleW(L"kernel32.dll"), path, MAX_PATH);
    WideCharToMultiByte(CP_UTF8, 0, path, -1, narrow, sizeof narrow, 0, 0);
    for (char *p = narrow; *p; p++)
        if (*p == '\\')
            *p = '/';
    LPWSTR line = GetCommandLineW();
    say("module_paths", "\"kernel32\": \"%s\", \"command_line_quoted\": %d",
        narrow, line[0] == L'"');
}

/* --- windows ----------------------------------------------------------------- */

static BOOL CALLBACK window(HWND hwnd, LPARAM unused)
{
    char klass[256] = "", title[256] = "", lower[512];
    GetClassNameA(hwnd, klass, sizeof klass);
    GetWindowTextA(hwnd, title, sizeof title);
    snprintf(lower, sizeof lower, "%s %s", klass, title);
    for (char *p = lower; *p; p++)
        *p = (char)tolower((unsigned char)*p);
    if (!strstr(lower, "dbg"))
        return TRUE;
    for (char *p = title; *p; p++)
        if (*p == '"' || *p == '\\')
            *p = '\'';
    title[80] = 0;
    say("window", "\"class\": \"%s\", \"title\": \"%s\", \"visible\": %d",
        klass, title, IsWindowVisible(hwnd));
    return TRUE;
}

int main(int argc, char **argv)
{
    char where[MAX_PATH], *slash;
    GetModuleFileNameA(NULL, where, sizeof where);
    slash = strrchr(where, '\\');
    strcpy(slash ? slash + 1 : where, "measure-results.txt");
    out = fopen(where, "a");
    if (!out)
        out = stdout;
    debugged = IsDebuggerPresent();
    say("version", "\"build\": %lu",
        (unsigned long)*(volatile ULONG *)0x7FFE0260);
    PVOID h = AddVectoredExceptionHandler(1, catcher);
    debug_registers_at_start();
    instruction("int3", probe_int3, int3_site, int3_after);
    instruction("int2d", probe_int2d, int2d_site, int2d_after);
    hardware_breakpoint();
    io_breakpoint();
    RemoveVectoredExceptionHandler(h);
    invalid_handle();
    module_paths();
    EnumWindows(window, 0);
    say("done", "\"ok\": 1");
    if (out != stdout)
        fclose(out);
    printf("Results: %s\n", where);
    if (argc < 2 && !debugged) {
        printf("Press Enter to close.\n");
        getchar();
    }
    return 0;
}
