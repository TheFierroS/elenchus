# Roadmap

Written 2 December 2026. It replaces the week-by-week plan the project grew
up with. The order is binding; the dates are not.

## What Elenchus is for

Reverse engineers - malware analysts, vulnerability and bug-bounty
researchers, people solving crackmes - spend their days making statements
about code they did not write: *this function decrypts the strings*, *this
one checks the serial*, *this one is CRC-32*. Most of those statements are
never checked. A debugger can check some of them, at the price of running
the whole program, past its anti-debugging, in a virtual machine; a
language model can make many more of them, and is wrong often enough that
its reports are not to be trusted on their own.

Elenchus makes such statements checkable. Its core is a verifier that runs
a function of a binary in an emulator, beside the reader's claim about it,
and either refutes the claim with the input that proves it wrong or reports
that it could not; and it never refutes a true claim (`docs/verifier.md`,
`docs/equivalence.md`). Around that core it is to become a workbench a
reverse engineer keeps open all day.

## What it will not be

Elenchus does not rewrite what Ghidra, x64dbg and their peers already do
well. Their disassembly, decompilation and debugging are the work of large
teams over many years; a weaker copy would be no reason to switch. Ghidra
already runs behind Elenchus as a headless engine, and its decompiler
output is shown, not reproduced. The effort goes into what none of them
has.

## Three things no other tool puts together

1. **A function sandbox (`elenchus run`).** Pick one function, give it
   inputs, see what it returns, what memory it writes and which APIs it
   calls - without running the program, its anti-debugging, or anything
   else in it. A malware sample's string or configuration decoder can be
   fed its encrypted blobs without the sample ever executing; a crackme's
   check can be tried on fifty serials.
2. **A judge (`elenchus verify`).** A claim about a function - C code that
   is said to behave as it, and later a name, a known algorithm, or a
   patch - is tested by running both. Refuted, with the counterexample;
   survived, with what was compared; or inconclusive, with why.
3. **A model with a judge.** A language model reads a function and writes C
   for it; the judge tests it; a refutation goes back to the model with its
   counterexample, and the loop ends when a claim survives or the model
   gives up. What reaches the reader is not "the model says", but "the
   model says, and running it found no input on which it is wrong".

### Two modes, never mixed

- **Exploration** (`run`) is for understanding. An API with no faithful
  stub is recorded and answered with a plausible value so the run goes on;
  the reader is shown that it was faked.
- **Evidence** (`verify`) is for conclusions. Nothing is faked: an API with
  no faithful stub makes the input inconclusive.

A "verified" mark in any view comes only from evidence mode. Exploration
can show anything; it can prove nothing.

## Stages

Each stage ends with something a person can use, and with a definition of
done written before it starts.

### Stage 1 - The judge is solid (released as v0.8.0)

- V0-E on the full 40,000-file sample: zero refuted in at least 3000
  functions; R0-E with the hand reading of fifty survived mutants.
  *Run 3 December at 80df719: PASS, 0 refuted in 6899 functions; of the
  fifty, 9 equivalent and 41 beyond the inputs' reach, none a verifier
  error (`docs/equivalence.md`, "The full sample (3 December)"). The
  reading gave EQ10, done; with it, again PASS in 6899 functions, mutants
  refuted 23.0%, neighbours surviving 5.2%.*
- E2's rule (K reading its own writable data), measured on both sides.
  *Done: V0-E's feasible survivals -35%, R0-E's surviving neighbours
  12.4% -> 6.6% (`docs/equivalence.md`, E2).*
- EQ1: small positive integer inputs, by its own protocol. *Done: 2, 3
  and 8 after the ordinary inputs; bytes compared +46%, 0 refuted.*
- EQ2: functions split into hot and cold parts read from the debug
  information.
  *Done: entered at the first range; 2 more functions in 5000.*
- The silent claims (EQ5, EQ6): fill words a pointer can follow, a
  `survived (invented)` tier, returned pointers into the input buffers.
  *Done: plain survival's likelihood ratio 4.94 -> 5.40, true claims
  inconclusive 67% -> 64%, 0 refuted. What stays silent is mostly the
  claim's own variables: matching them to the binary's is the next lever.*
- Integer arguments that differ from one another (EQ12), found writing
  the README's example. *Done: a wrong clamp refuted; on AnghaBench one
  mutant more, 0 refuted.*
- A function of pointers alone gets every input when it has shared
  variables (EQ10). *Done: true claims surviving 65.3% -> 66.9%, mutants
  refuted 290 -> 302 in 5000 files, 0 refuted.*
- The claim's variables matched to the binary's (EQ7), by a map given
  with the claim (`--variable NAME=ADDRESS`; a corpus binary's debug
  information). *Done: true claims surviving 32% -> 49%, inconclusive
  64% -> 45%, mutants refuted +41%, likelihood ratio 5.40 -> 8.06, 0
  refuted.*
- Returned pointers read, and doing nothing as an observation (EQ8);
  R0-E's neighbours leave out pairs compiled to the same code. *Done: true
  claims inconclusive 45% -> 29%, surviving 49% -> 65%, likelihood ratio
  10.0 -> 12.2 (equivalent neighbours left out of both), 0 refuted.*
- Crash isolation: an emulator crash marks one claim inconclusive and the
  run goes on, recorded, never hidden. *Done: a worker that dies takes only
  its own file; the chunks in flight are run again alone to find it, the
  file is counted as `crashed` in the funnel and listed under `crashes`,
  and the smoke test names it. An exception in Python is still an error
  that stops the run: it is a bug, not a crash.*
- Speed: the full V0-E took about an hour on eight workers; find where the
  time goes before choosing a fix. *Measured and done for now: 62 -> 22
  minutes (WSL's Windows PATH in every link, the C runtime's debug units
  read for nothing, DLLs loaded again per claim; sixteen workers agree
  with eight row for row).*
- The verifier's target-specific parts behind one interface
  (`docs/equivalence.md`, "Targets"), changing no verdict. *Done:
  `elenchus/targets`, one module per target; the claims layer asks the
  target for its compiler, library flags, loader, calling convention,
  stubs and debug information, `elenchus verify --target` names it, and
  replay refuses a target this version lacks. 117 certificates, true
  claims and mutants, are byte for byte the same before and after, and
  1000 files of V0-E and R0-E row for row. The harness's x86-64 register
  setup moves behind the seam with the second target, when there is one
  to tell it from.*

*Done when:* V0-E passes on the full sample with E2 and EQ1 in place, and
`elenchus verify` gives the same certificates before and after the target
refactor. Release **v0.8.0**. *Released 4 December: V0-E at the release
commit passed, 0 refuted in 6899 functions, after the run before it had
failed on one and given EQ13.*

### Stage 2 - The engine reaches real binaries (now)

Planned 4 December, after a look at what is already out there. Windows
emulation is not new - Mandiant's Speakeasy models hundreds of Windows
APIs, Qiling emulates functions as well as whole programs - and neither
judges anything. FLOSS emulates a malware sample's string decoders to
recover what they hide; it finds strings, it does not say a decoder was
understood. And raw decompiler output re-executes correctly for about a
quarter of functions (Agent4Decompile, 2026), with input-output checks
known to miss changes to global state (DecompileBench). What Elenchus
adds is the judge: a verdict that never refutes a true claim, a
certificate, and measurements that say how far to trust both. Stage 2
takes that judge to the code an analyst actually has.

Every step as in stage 1: thresholds written before a measurement, code
with tests and a mutation check, the first 5000 files before and after,
V0-E's rule above everything.

**A. What stage 1 left open**

1. Speed. The full V0-E went from 22 to 35 minutes with stage 1's rules;
   win it back without moving a verdict, before the 32-bit target doubles
   every run. *Done 4 December.* Timed on 600 files, the run was compiling
   for 40% and emulating for 35%, and reading debug information and
   loading binaries for much of the rest. Five changes, none to a rule:
   DWARF read for the claim's unit only, and once per build; binaries
   parsed from bytes, which spares pefile a full garbage collection per
   load; the image and the stack mapped from copies made once instead of
   written into fresh memory every run; E9's lint run once per source
   instead of once per build of K; a 1 MiB translation buffer, which makes
   an emulator in half the time. 600 files: 143 s -> 93 s. The first 5000
   files on two workers: V0-E 10.2 -> 6.7 minutes, R0-E 8.2 -> 6.1, every
   row the same; 117 certificates the same, byte for byte. Compiling is
   now half of what is left - the compiler itself, nine runs of it per
   claim.
2. A NULL pointer argument (EQ11): three of the fifty survived mutants
   differ only there, and real code checks for NULL everywhere. Measured
   for its gain against its time. *Done 4 December: four more mutants and
   three more neighbours refuted in 5000 files, for 10% more time; a
   survival may not rest on NULL inputs alone.*
3. Structures shared like other variables (EQ9): member bytes compared,
   padding left out, by DWARF's member layout. Windows programs keep their
   state in global structures. *Done 4 December: true claims surviving
   66.9% -> 68.4%, five more mutants refuted in 5000 files, 0 refuted.*
4. Writes through a pointer we invented (F30), in the narrow case where the
   pointer came straight from an input buffer and is the same in both
   versions: tried and measured; left closed if V0-E says so. *Tried 4
   December and closed: three true claims refuted in 5000 files
   (`docs/equivalence.md`, EQ14). Reverted.*

**B. The analyst's own claims**

5. Decompiler output as a claim. A compatibility header for Ghidra's and
   Hex-Rays' types and helpers (`undefined4`, `CONCAT44`, `SUB41`, ...),
   included for the claim, so pseudocode pasted from either compiles. And
   a measurement, D0: Ghidra's own decompilation of V0-E's functions,
   claimed against their binaries - how often a decompiler's output
   survives, is refuted, or cannot be judged. EQ3 (E6 for decompiled
   claims) is settled here.
   *Done 4 December: `--dialect ghidra|hexrays`, and EQ3 settled - a
   dialect's claim is read with the machine's arithmetic, a C claim as C
   (`docs/equivalence.md`, EQ15). D0's runner is `elenchus verify-d0`.
   First run, 500 files: 0 refuted, 71 of the 82 claims that built
   survived; 96 did not build, most for an undeclared `DAT_` global.
   Second run, with item 6: 147 built, and its two refutations were
   Elenchus's own mistake - the header's `<stdio.h>` built MinGW's
   `printf` into K (EQ17, fixed).*
6. The variable map from the claim's own names: a global called
   `DAT_140003010` or `g_140003010` is the binary's variable at that
   address, with no `--variable` to type.
   *Done 4 December (EQ16); `verify-d0` also declares the globals with
   Ghidra's own types, so its claims use it. And the binary's own
   functions, called by address (`FUN_`, `sub_`), are called in the
   binary (EQ18); `_DAT_` reads are aliases of their global (EQ19).*
7. `elenchus run`: the function sandbox, in exploration mode. Run the
   function at an address with given arguments and memory; report its
   return, the memory it wrote, the calls it made - as text and JSON.
   What an analyst asks before there is any claim to test.
   *Done 4 December: `elenchus run BINARY ADDRESS [ARG ...]` - integers,
   `f64:`/`f32:` floats, and buffers (`str:`, `hex:`, `buf:N`); `--global`
   sets the image's bytes first. It reports the return (and where a
   returned pointer leads: a buffer, read-only data, a block it
   allocated), every byte it changed in the buffers and the globals, the
   runtime calls and allocations, and whether it read memory nobody gave
   it. It runs twice, on the verifier's two seeds, and says UNSTABLE where
   they differ.*

**Left for later, on purpose** (4 December). Each was weighed for what
it would add against what it could break:

- pyghidra's `open_program` is deprecated. Its replacement is a project
  and loader API that `open_fresh` - the corpus scan's entry too - would
  move to; done only where Ghidra runs, in a patch of its own, since a
  mistake there breaks the scan.
- GCC 14 and later make an undeclared function an error. The dialects
  rely on leaving the C library's functions undeclared (EQ17); before
  the toolchain moves, the headers must declare them plainly, without
  MinGW's inline versions.
- EQ14, writes through a pointer we invented, stays closed: it refuted
  true claims, and reopening it needs taint tracking - knowing a pointer
  was read whole out of an input buffer.
- Types that exist only in Ghidra's program (`_union_552`): 2 claims of
  500 files; exporting Ghidra's data types into the claim is a larger
  piece of work than they justify now.

**C. Reach**

8. 32-bit PE (`pe-x86-win32`): cdecl, stdcall, fastcall, thiscall,
   behind the target interface of stage 1; its own V0-E and R0-E, from
   AnghaBench built with the 32-bit MinGW compiler. The harness's register
   setup moves behind the seam here.
   In three steps, each its own patch with V0-E as the guard:
   (8.1) every address the harness lays out - stack, sentinel, traps,
   null guard, buffers, arena, the fill's width - gathered in one `Arch`
   per architecture, x86-64's values unchanged; (8.2) the 32-bit run: a
   PE32 loader, a layout below 2 GiB, arguments on the stack, EAX,
   EDX:EAX and x87 returns, stubs reading their arguments from the stack;
   (8.3) the target itself, its toolchain (`i686-w64-mingw32-gcc`) and
   DWARF, and V0-E on it. *8.1 done 4 December: `elenchus/emulation/
   arch.py`; the smoke test's counts identical. 8.2 and 8.3 done the
   same day: `pe-x86-win32`, cdecl, measured from zero - on 1000 files
   V0-E 0 refuted, 73% of true claims surviving, R0-E as x86-64's
   (`docs/equivalence.md`, Targets, rule 5). stdcall, fastcall and
   thiscall wait for C9.*
9. A Windows API layer: the most-used kernel32, advapi32 and user32
   functions, chosen by counting imports over real binaries; faithful
   stubs for evidence mode and recorded fakes for exploration, each under
   the stub rules of `docs/verifier.md`. Speakeasy (MIT) is a reference
   for behaviour, never a source of verdicts.
   In steps. (9.1) What does not wait for the count: a Windows API stub
   pops its own arguments on 32-bit (stdcall) - the lock stubs did not,
   and would have left a 32-bit caller's stack four bytes a slot out - and
   a stub reads Win64's stack arguments past the fourth; and the C
   runtime gaps the import census over V0-E's silent claims named
   (`experiments/import_census.py` counts real binaries' imports; over
   AnghaBench only 47 of 855 functions were held up by an import at all):
   sprintf and its kin, the C locale's character classes, strtol and
   atoi, rand and srand, wcslen, a file system with no files. *Done 4
   December (`elenchus/emulation/crt.py`); the smoke test, 0 refuted on
   both targets, true claims surviving 570 -> 585 (x86-64) and 600 -> 620
   (x86), mutants refuted 58 -> 61 and 57 -> 60.* (9.2) The Windows API
   functions themselves, in the order the census over the real programs
   of a Windows installation ranks them. *Done 5 December
   (`elenchus/emulation/winapi.py`).* The census, over System32 and
   Program Files on one machine: 13,038 64-bit and 13,233 32-bit binaries;
   the most-imported kernel32 functions are what the compiler's start-up
   code calls in every program (GetCurrentThreadId, QueryPerformanceCounter,
   GetSystemTimeAsFileTime, 70%), and past them the program's own: the
   last error (65%), GetProcAddress (59%), GetModuleHandleW (56%),
   CloseHandle (55%), the heap (45%), the code-page conversions (39-46%),
   LoadLibraryExW (37%); the registry in advapi32 (RegCloseKey 17%,
   RegOpenKeyExW 13%); BSTRs in oleaut32 (SysFreeString 20%). Stubbed,
   each family by Microsoft's documentation and tested on its own: the
   process (last error, pseudo-handles, ids, CloseHandle, Sleep,
   IsDebuggerPresent as undebugged); memory (the process heap, LocalAlloc,
   VirtualAlloc's zeroed pages at 64 KiB); lstrlen and the conversions
   (UTF-8, and the ANSI code page for ASCII alone); modules (the system
   DLLs at bases of their own; GetProcAddress hands out a trap fixed by
   the function's name, so the same in every run and both versions, and
   answers only for a function the module certainly exports); a registry
   with no keys; BSTRs. Every one is stdcall on 32-bit. The smoke test's
   counts did not move - AnghaBench's code calls none of them - and end to
   end, claims on each, a function found with GetProcAddress and called
   among them, survive when right and fall when wrong on both targets.
   Of the 13,233 32-bit binaries, 10,558 are .NET assemblies (AnyCPU ones
   are PE32 whatever they run as): see N.

**M. Modern protections** (added 4 December, redrawn 5 December)

What protected programs and current malware do to an analyst, and what
each asks of Elenchus. Running a function rather than reading it already
answers control-flow flattening, opaque predicates and MBA expressions -
a claim states what the function computes, however it computes it, and
proving a deobfuscated function equal to its obfuscated original is a use
no static tool offers.

The first plan was to recognise each anti-analysis device and fall silent
on it, named. Redrawn on 5 December, after a survey of what is in use and
how the established tools answer it (anti-debugging is the most common
evasion and its most common forms read the PEB or call IsDebuggerPresent;
API hashing in Lazarus, Kimsuky, Latrodectus; direct system calls and
Heaven's Gate in HijackLoader; FLOSS's emulated string recovery; packed
Themida and VMProtect samples giving up their strings and C2 to an
unpacker; Trail of Bits' CoBRA for MBA): the device is modelled where its
answer on a real, undebugged machine is documented, so the function runs
on instead of stopping; and wherever it looks, Elenchus says so - an
observation, with its address, never a guess. Silence stays for what has
no documented answer, and says exactly what it was.

- M1. *Done 5 December (`elenchus/emulation/world.py`).* The world the
  process lives in: its TEB and PEB at gs (x86-64) and fs (x86, through a
  GDT as Windows sets one), with an undebugged process's values; the
  process heap's header with an undebugged heap's flags; one clock for
  rdtsc, GetTickCount, QueryPerformanceCounter and the system time, moved
  on by Sleep, starting where the input says; cpuid as bare metal -
  Unicorn's own answers set the hypervisor bit, so before this every VM
  check said "virtual machine". The last error lives in the TEB, where
  Windows keeps it. CheckRemoteDebuggerPresent, and NtQueryInformationProcess
  for the classes Microsoft documents. Exceptions raised on purpose (int3,
  int 2d, icebp) and direct system calls (syscall, sysenter, int 2e,
  Heaven's Gate) end the run with a status of their own, named. Every
  look is an observation - where, what kind, what - in `elenchus run`'s
  output and in a certificate. Measured on functions doing each of these,
  on both targets: before, every one faulted at its first look; after,
  each returns what an undebugged machine returns, claims on them survive
  when right and fall when wrong. Found on the way and served: the helpers
  a 32-bit compiler calls for 64-bit division (libgcc's __divdi3 and kin,
  MSVC's _alldiv and kin).
- M2. *Done 5 December (`elenchus/emulation/modules.py`).* The loader's
  module list (PEB.Ldr) in Windows 10's three orders, and every loaded
  system DLL as an image with its full export table - 10,800 names on
  x86-64 and 10,300 on x86, from MinGW-w64's import libraries - each
  export a trap of its own that runs its stub or ends the run naming it.
  GetProcAddress hands out the same addresses. Code that walks the list
  to KERNEL32.DLL and its export table to a name by its hash finds the
  function, and the observations say which: "finds
  KERNEL32.DLL!CreateRemoteThread in the export table" - the malware as
  its own hash oracle. Reads of a system function's own bytes (a hook or
  breakpoint check) are observed too. Measured on a djb2 resolver of our
  own, on both targets: it finds and calls the function, names it, and
  claims on it survive when right and fall when wrong. Found on the way:
  verify's budget of 5,000 instructions a run silenced every such
  function - the walk takes about 97,000 - so a claim none of whose
  inputs was judged on its own path, and some ran out, now probes one
  input at 1,000,000 and, if both versions finish, is judged at that; a
  survival on forced paths alone no longer stands in for it.
  *M2.1, the same day:* what M2 had to excuse, served. A claim's reference
  runs as the binary's process - the binary's image beside it, the PEB,
  module list and GetModuleHandle(NULL) naming the binary - so a function
  reading where it was loaded or its own headers is compared, not weak: a
  wrong claim on its own PE header, inconclusive before, is refuted. And
  the export lists can be read from a real Windows's DLLs
  (`export_names.py --windows`), bringing KERNELBASE, ntdll's C runtime,
  forwarders (followed, the forwarding export's stub serving the target)
  and that Windows's version for the world. *M2.2:* its first run on a
  real Windows (10.0.26100) showed kernel32 forwarding 211 exports, many
  to API sets, which nothing resolved - GetProcAddress fell silent on
  InitOnceExecuteOnce. The API set schema is now read from the same
  Windows (apisetschema.dll) and forwarders through it followed. The smoke
  test, on both targets: true claims unchanged, 0 refuted, and more wrong
  ones refuted: mutants 61 -> 63 on x86-64, 60 -> 62 on x86.
- M3. *Done 5 December.* The other worlds: a function that looked for a
  debugger, at the clock or at the CPU is run again on a debugged machine,
  a slow clock or a virtual machine - each changing only what its name
  says, to the references' values - and `elenchus run` reports what it
  returned there and, from block traces, where its path left the clean
  one: the check, its place and its effect, without stepping through it.
  `verify` judges the claim on those machines too, so a decompilation that
  dropped a check - agreeing on a clean machine - is refuted on the one it
  was for, and the certificate names it. Tested on a function with all
  three checks, on both targets: each world's answer and parting reported;
  a claim missing any one check refuted on exactly that machine.
  *M3.1, the same day:* the traces besides the CPU and the PEB, per world
  (`elenchus/emulation/system.py`): the process list (a debugger's
  process, the program's parent, VMware Tools' processes), FindWindow, the
  VMware Tools registry key and driver files, the network card's MAC
  prefix - the checks al-khaser and real anti-analysis code make. Before,
  no world had any of them, so such checks read the same everywhere. The
  structures are laid out as the SDK headers lay them, measured per
  pointer width; what a world cannot say is declined. iphlpapi.dll joins
  the loaded DLLs.
- M4. *Done 5 December (`elenchus/emulation/strings.py`).* Built strings:
  every store that holds text is kept with the instruction that made it,
  and when the run ends the text still in memory that the function wrote -
  ASCII, and UTF-16 stored in 16-bit units - is reported with that
  instruction and where it lies: decoders, stack strings, sprintf's
  output. FLOSS's question, asked of every run. Left out, as the run's
  own: text in the binary, the world or a DLL's image, in the input (its
  buffers' invented bytes, its strings, its globals, the bytes of its
  integer arguments), and anything the run's other seed did not build too.
  `elenchus run` lists them; a certificate carries those of a run with the
  binary's own data - the comparison gives globals invented contents, and
  a decoder decoding invented bytes builds nothing worth reading. Stores
  are filtered for text at C speed and the writer read from the
  instruction hook already running: about 7% on the most store-heavy
  function measured.
  *M4.1, the same day:* what M4 missed. A string decoded, used and wiped
  (SecureZeroMemory) is caught just before the store that erases it - the
  write hook runs before the write lands - and reported as wiped after
  use, from where the wipe began. A string handed to a call is reported
  with the call ("passed to LoadLibraryA"), even when the call has no stub
  and the run stops there - often the most useful line an analyst gets.
  Text that appears only among the code's bytes - a string's letters as an
  instruction's immediate - counts as built: that is what a stack string
  is made of. Letters are tracked as they are stored; an erased letter
  triggers a scan of memory only when it stood among four in a row. About
  5% on the most store-heavy function measured.
- M5. *Done 5 December (`elenchus/emulation/exceptions.py`).* Exceptions
  raised on purpose are dispatched as Windows dispatches them: the
  vectored handlers, then the frame handlers - x86's SEH chain at fs:[0],
  each handler checked as the loader checks it (NO_SEH, SafeSEH), and
  x86-64's language handler from .pdata, with __C_specific_handler's
  scope table (MSVC's __try/__except) evaluated as its documented layout
  says - then the unhandled-exception filter. The record and the context
  are written on the stack as the SDK lays them out, and a handler that
  continues resumes from the context as it left it. Sources: int3, icebp,
  division by zero, an invalid instruction, a null access - each only
  when something could catch it, so a fault nothing catches ends the run
  exactly as before - and RaiseException. In the debugged world the
  debugger takes a breakpoint or a single-step trap and the handlers never
  run, and the unhandled-exception filter is never called: the classic
  checks part there. A handler reading Dr0-Dr7 from the context is a
  debugger check. Declined, named: an exception that must be unwound
  through other frames to reach its handler, a handler in a system DLL, a
  context left with hardware breakpoints set. Tested on both targets with
  a vectored handler, an SEH handler, a filter after RaiseException, and
  on x86-64 a __try around a division by zero and around a null read with
  a filter, written as MSVC lays them out.
- M5.1. *Done 6 December (`modules.py`, `system.py`, `world.py`).* What
  M2-M5 still left silent, now answered. System calls: the numbers of
  the Windows the export lists came from, read from its ntdll's own
  stubs (export_names.py --windows), and ntdll's image holds those stubs
  byte for byte - x64's mov r10, rcx; mov eax, N; ...; syscall; ret,
  32 apart in number order with Nt and Zw one function; WOW64's mov eax,
  N; mov edx, <transition>; call edx; ret M. A system call made by the
  program's own syscall (direct), by a jump into ntdll's stub after
  reading the number from its bytes (Hell's Gate, indirect), or on 32-bit
  through WOW64's transition (TEB.WOW32Reserved, ntdll's stubs) is the
  function its number names, served by that function's stub or ending
  the run naming it. New Nt stubs: NtClose, NtAllocateVirtualMemory,
  NtFreeVirtualMemory, NtProtectVirtualMemory, NtDelayExecution,
  NtQueryPerformanceCounter, NtSetInformationThread (ThreadHideFromDebugger:
  from then on the debugger sees none of the thread's exceptions).
  Closing a handle no fresh process can hold is an error, and under a
  debugger EXCEPTION_INVALID_HANDLE. KUSER_SHARED_DATA at 0x7FFE0000,
  read-only, its clock the run's one clock. The export tables carry that
  Windows's ordinals: GetProcAddress by ordinal finds the function, and a
  name the DLL does not export is NULL and ERROR_PROC_NOT_FOUND rather
  than declined. What is on disk under C:\\Windows is a stock Windows's,
  listed from a real one (Microsoft's files only) as each width sees it,
  WOW64's redirection included: GetFileAttributes answers from it, and
  LoadLibrary of a DLL that is not there is NULL - a sandbox's DLL, a
  VM's - and of one that is there but not modelled, declined.
- M5.2. *Done 6 December (`unwind.py`, `exceptions.py`, `system.py`).*
  On x86-64 an exception is looked for frame by frame, as
  RtlDispatchException does: each function's unwind data (.pdata,
  UNWIND_INFO, chained info; a leaf's return address on top; an epilog
  finished by interpreting it) undoes its frame, so an exception in a
  callee reaches a __try in its caller, and the __except resumes there
  with the registers the unwind restores. A __finally the unwind would run,
  or another frame's own unwind handler, is declined. The same unwinder
  serves RtlCaptureContext, RtlLookupFunctionEntry and RtlVirtualUnwind,
  so a program walking its own stack gets its real frames. On x86
  RtlUnwind calls each SEH frame above its target with the record marked
  unwinding (MSVC's handlers run their __finally blocks so), unlinks
  them, and returns. Hardware breakpoints: Dr0-Dr3 and Dr7, set with
  SetThreadContext (NtSetContextThread) or in a handler's context, fire
  as the processor's do - EXCEPTION_SINGLE_STEP before an instruction at
  an execute breakpoint, after one that wrote (or read) a data
  breakpoint's bytes - and RF lets the instruction run once: the
  patchless hook (a vectored handler on a breakpoint at a function) and
  the variable watch both run. GetThreadContext reads them back, none set
  in any world. Declined: an I/O breakpoint, and a program's own
  breakpoint under a debugger, whose passing it on is the debugger's own
  setting. Still silent, on purpose: int 2d (what Windows does with the
  instruction pointer after it is not documented), Heaven's Gate (64-bit
  code in a 32-bit process: the emulator runs one width per run).
- M5.3. *Done 6 December.* An x86-64 unwind now runs the termination
  handlers (__finally) it leaves, innermost first, as __C_specific_handler
  runs them, before the __except block. The process parameters
  (RTL_USER_PROCESS_PARAMETERS: the image path and the command line, the
  program started from Explorer) with GetCommandLineA/W and
  GetModuleFileNameA/W (the loader list's paths; a short buffer cut as
  documented). GetAdaptersAddresses: the Ethernet card and the loopback
  pseudo-interface, with unicast, multicast, DNS, gateway and prefix
  lists as the flags ask, IPv4 only (IPv6 off in the world). VirtualBox's
  traces absent in every world (its tray window; its keys, files and
  processes already were). The measuring kit
  (`experiments/measure_windows/`): one program per width, run on a real
  Windows on its own and under x64dbg, measuring what no document settles
  - int 2d, a program's own hardware breakpoint under the debugger, an
  I/O breakpoint, the debug registers at start, an invalid handle closed
  under the debugger, kernel32's path in a 32-bit process, and the
  debugger's window class and title. Its results become the worlds' data
  in the next step, and any user can measure their own machine.
- M5.3.1. *Done 6 December: measured.* The kit was run on Windows build
  26300, alone and under x64dbg/x32dbg (default settings, Run at each
  stop); `experiments/measure_windows/digest.py` turns its results
  (`results/`) into `exports/measured.json`, which the worlds read. What
  it settled: int 2d raises EXCEPTION_BREAKPOINT with the instruction
  pointer past the instruction and the address one past that, under the
  debugger as alone; x64dbg passes the program's own int3, int 2d and
  hardware breakpoint on to its handlers - so the debugged world no
  longer takes them, and an int3 check does not see x64dbg; an I/O
  breakpoint is kept and never fires; Dr6 reads 0 at the start, Dr7
  reads back with bit 10 set on x64; closing an invalid handle under the
  debugger raises EXCEPTION_INVALID_HANDLE on both widths, and a handler
  that continues gets the error on x64 but success on 32-bit; the
  loader's paths are under C:\\WINDOWS\\System32 for both widths; the
  kernel's build (26300) is past ntdll's file version (26100), and the
  worlds report the kernel's; x64dbg's windows are Qt5QWindowIcon and
  Qt5QWindowPopupDropShadowSaveBits, titled x64dbg (x32dbg for 32-bit),
  which FindWindow now finds in the debugged world. Still declined under
  the debugger: what the kit did not measure (icebp, the trap flag).
- M5.4. Heaven's Gate: 64-bit code in a 32-bit process, on a second engine
  sharing the memory.
- P. Patches proved: from where the worlds part, the smallest patch that
  makes a function behave as on a clean machine, proved so in every
  world; a user's patch checked against a claim; a patched copy written,
  the original untouched.
- M6. A memory dump as the binary: a packed program's code exists only
  once it has unpacked itself, so the analyst's dump (x64dbg, Scylla) is
  loaded at its base.
- M7. Obfuscation recognised and named: a flattened function's dispatcher
  and state variable, a virtualised function's VM entry (VMProtect,
  Themida) - which still runs, as a black box, the interpreter and all;
  how far the budget takes it is measured, not assumed.

**D. Proof**

10. Two examples, solved end to end from the command line and written up
    (after C9: a crackme and a malware sample call the Windows API on
    nearly every path), and a third: an obfuscated function (MBA,
    flattened control flow) proved equal to its plain C:
    a crackme - its key check claimed in C, verified, then used to make a
    key - and a malware string decoder - claimed in C, verified, then run
    over every encoded string. A harmless decoder of our own first, a
    public sample by hash after; no sample in the repository.

**S. Silence** (added 4 December)

12. Fewer inconclusive verdicts, never at the price of a wrong one. A
    census first: for every silent true claim of V0-E, on both targets,
    the input-by-input reason that silenced it, counted - not the union
    of reasons the report gives now. Then the largest causes, one at a
    time, each with V0-E 0 refuted and R0-E before and after. Known
    already: a string argument is all but empty (EQ20); in a sample of
    80 claims silent on a fault, the binary faulted on a pointer it read
    from a buffer or from memory nobody gave it (about 20 of 30), or on a
    boundary integer used as an address (9) - type-aware buffers, whose
    pointer fields point at further buffers, and small values for an
    integer used as an index are the first candidates; and the imports
    still without a stub, which C9 starts on.

**N. .NET** (added 5 December)

14. N0, before v0.9.0: the design of a second engine and its first
    measurement. A .NET assembly's code is IL, not machine code: nothing
    of Unicorn, the stubs or the register conventions carries over, and
    inputs are objects. But the census found four in five of the 32-bit
    binaries of a Windows installation to be .NET, its malware (AgentTesla,
    AsyncRAT) is common and nearly always obfuscated (ConfuserEx, .NET
    Reactor), and the question Elenchus answers - does this decompiled C#
    do what the method does? - is as open there. N0 surveys how the tools
    that do this work run IL - dnlib's reader, de4dot's emulator, ILSpy's
    decompiler, the published work on obfuscators - measures how often a
    decompiler's C# is wrong on obfuscated methods, and chooses between
    running IL in the real runtime, isolated, and interpreting it, by what
    keeps silence and time low. The engine itself follows v0.9.0, with
    its own V0-E and R0-E from zero.

**E. Release**

15. V0-E and R0-E on the full sample for both targets, the hand reading,
    the README brought up to date. Release **v0.9.0**.

Worth adding on the way: `pip install elenchus` from PyPI, and the smoke
test in CI. Anything met along the way that earns a place goes here, with
the measurement that earned it.

*Done when:* both examples work from the command line, V0-E passes on
both targets, and D0 is measured and written down. Release **v0.9.0**.

### Stage 3 - The engine talks

- A local service: the engine behind a JSON API on the reader's machine,
  the same contract as the certificates and the command line's exit codes.
- An MCP server over it (`run_function`, `verify_claim`), usable from any
  model-driven reverse-engineering setup, including REA-style agents.
- The model-with-a-judge loop, with its own measurement: how often the
  final claim survives, and how often a surviving claim is wrong (R0-E's
  question, asked of the loop).

*Done when:* a model, given only a binary and an address, produces a
surviving claim for a share of V0-E's functions that is measured and
written down. Release **v0.10.0**.

### Stage 4 - The workbench

- A desktop application in Rust (Tauri), talking to the local service.
- Functions, disassembly and Ghidra's decompilation side by side; the
  sandbox panel; the claims panel; a mark on every function for its
  strongest verdict.
- Stepping through a refuting input: both functions, instruction by
  instruction, registers and memory, up to where they part.

*Done when:* the stage 2 examples can be done entirely in the workbench.
Release **v1.0.0**, with a "what it cannot do" document.

### After v1

ELF and Linux (`elf-x86_64-sysv` first, by the same V0-E), ARM and AArch64
firmware, MSVC builds as references, identity claims at scale with a
reference library, and a model of our own trained on the final corpus -
when the rest is solid and a model is what is missing.

## Rules carried over

- A verification capability enters only with a V0/R0 counterpart, no new
  trust assumption in the verifier's core, replay, and its place in "what
  it cannot do".
- A new target enters only with its own V0 and R0.
- Protocol and expected effect before code; thresholds are not relaxed
  afterwards; a change that moves expectations carries its measurement.
- Measure, don't guess - and when a guess is made, say it is one.
