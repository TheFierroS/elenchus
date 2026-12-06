# Elenchus

**Check a claim about a binary before you trust it.**

You are reversing a Windows x64 binary and you have a guess about what
one of its functions does: a decompiler's output, a reimplementation you
wrote by hand, a suggestion from a language model. Elenchus turns that
guess into a test. Write the claim as C, point Elenchus at the function's
address, and it runs both - the binary's code and your C, compiled - in
an emulator on the same inputs, looking for one where they differ.

- If it finds one, the claim is **refuted**, and you get the input and the
  two different results.
- If it finds none, the claim **survived**: not proven, but tested, and the
  certificate says on what.
- If it cannot tell - the code called something it cannot run, read memory
  whose value it does not know, or the claim itself is undefined on an
  input - it says **inconclusive**, and why. It never guesses.

The rule it is built around: **a true claim is never refuted.** On 6899
functions from AnghaBench, compiled at four optimisation levels and each
claimed by its own source, it refuted none.

Every verdict comes with a **certificate**, a JSON file with everything
needed to run the test again: the binary's hash, the claim, the compiler,
the inputs, every result. `elenchus replay` reruns it and checks that
nothing changed.

## Install

Linux or WSL, Python 3.11 or newer, and the MinGW-w64 cross compiler,
which builds your claim into the same kind of binary:

```sh
sudo apt install gcc-mingw-w64-x86-64
git clone https://github.com/TheFierroS/elenchus
cd elenchus
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[verify]"
```

## A first claim

A DLL with a `clamp` function in it, stripped of its symbols. The claim:

```c
/* claim.c */
int clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
```

```console
$ elenchus verify lib.dll 0x2f0ce1390 --source claim.c --function clamp --out clamp.cert.json
claim      0x2f0ce1390 in lib.dll  behaves as  clamp
signature  int clamp(int, int, int)
verdict    SURVIVED: agreed
compared   the return value on 12 input(s)
certificate written to clamp.cert.json
```

A wrong one - returning `lo` where it should return `hi`:

```console
$ elenchus verify lib.dll 0x2f0ce1390 --source wrong.c --function clamp
claim      0x2f0ce1390 in lib.dll  behaves as  clamp
signature  int clamp(int, int, int)
verdict    REFUTED: return value differs
input      #10 (0x3, 0x2, 0x1)
           binary returned 0x1, claim returned 0x2
```

And the certificate, tested again:

```console
$ elenchus replay clamp.cert.json lib.dll
REPRODUCED: survived, 12 input(s), every field the same
```

The exit status says the verdict: 0 survived, 1 refuted, 3 inconclusive,
2 an error.

## What it compares

The return value; every byte the function wrote into the memory its
pointer arguments point at; whether a returned pointer is null, or the
string it points at; the calls into the C runtime that no compiler may add
or drop (locks, writes to a stream); and, when you say which of the binary's variables your claim's
globals stand for, those variables before and after:

```sh
elenchus verify lib.dll 0x140001230 --source claim.c --function bump \
    --variable counter=0x140003010 --variable limit=0x140003014
```

A decompiler already names globals by address (`DAT_140003010`), so the
map is usually at hand.

## A decompiler's output as the claim

Pseudocode from Ghidra or Hex-Rays can be the claim as it stands, pasted
without a single edit: `--dialect` puts a header in front of it that
defines the decompiler's types and helpers (`undefined4`, `CONCAT44`,
`SUB41`; `_DWORD`, `LODWORD`, `__ROL4__`), and reads its arithmetic as the
machine's - an `int` that overflows wraps, as it did in the binary:

```sh
elenchus verify lib.dll 0x140001450 --source fun.c \
    --function FUN_140001450 --dialect ghidra
```

A refutation then says the decompiler got this function wrong, with the
input that shows it. Declare the globals it uses as it names them
(`undefined4 DAT_140003010;`): a name that gives an address in the binary
is that variable, with no `--variable` needed. A function the pseudocode
calls by address (`FUN_140001450`, `sub_140001450`) and does not define
is the binary's own, run where it is (`docs/equivalence.md`, EQ15-EQ19).

## Before a claim: running a function

`elenchus run` calls one function with the arguments you give it and shows
what it did - no claim, no verdict:

```sh
elenchus run lib.dll 0x1400013a0 str:hello,World --returns void
```
```
function   0x1400013a0 in lib.dll
arguments  str:hello,World
status     completed, 108 instructions
argument 1 at 0x200000100000
  before   68 65 6c 6c 6f 2c 57 6f 72 6c 64 00  hello,World.
  after    48 45 4c 4c 4f 2c 57 4f 52 4c 44 00  HELLO,WORLD.
```

Arguments are integers (`5`, `-1`, `0x10`), floats (`f64:1.5`,
`f32:1.5`) and buffers (`str:TEXT`, `hex:00ff10`, `buf:64`); `--global
ADDRESS=HEX` sets a global first. It shows the return and where a returned
pointer leads, what changed in the buffers and the globals, the C runtime
calls and allocations. Each function runs twice, with the stack and any
memory nobody gave it filled differently; if the two runs disagree it
says UNSTABLE, because the answer rests on bytes that were never given.
`--json` gives everything.

It also says what the function did to look at its process and machine,
and where - the anti-analysis checks of protected code and malware:

```
status     completed, 32 instructions
returns    0x5e88 (24200; as int32 24200)
calls      IsDebuggerPresent
seen       what it did to look at its process and machine:
  process block
    0x140001486  reads TEB.ProcessEnvironmentBlock
  debugger check
    0x14000148f  reads PEB.BeingDebugged
    0x140001497  calls IsDebuggerPresent
  timing
    0x1400014a1  rdtsc
    0x1400014be  rdtsc
  cpu probe
    0x1400014b2  cpuid leaf 0x1 (features, and the hypervisor bit)
```

The function runs on an undebugged, bare-metal Windows machine, so it
gets past its checks to what it does after them (`docs/verifier.md`, the
world). Then, for each thing it looked for, it runs again on a machine
where the answer differs, and says what changed and where its path left
the clean one:

```
worlds     the same input on the machines it looked for:
  debugged         returns 0xffffffff (4294967295; as int32 -1) - a different result
                   parts after the block at 0x140001480: clean goes to 0x140001497, debugged to 0x1400014e8
  slow clock       returns 0xfffffffd (4294967293; as int32 -3) - a different result
                   on the same path: the difference is computed from what it read, not branched on
  virtual machine  returns 0xfffffffe (4294967294; as int32 -2) - a different result
                   parts after the block at 0x1400014a1: clean goes to 0x1400014b8, virtual machine to 0x1400014ef
```

And it says what text the function built while it ran - decoded,
assembled on the stack, formatted - with the instruction that wrote it:

```
strings    built while it ran (not in the binary or its input):
    0x1400014b1  'http://example.test/gate.php' (stack, passed to lstrlenA)
    0x140001520  'Software\\Run' (stack, UTF-16, passed to lstrlenW)
    0x1400014da  'kernel32.dll' (stack)
    0x1400014fd  'Software\\Run' (stack)
```

A string decoded, used and wiped is caught before it goes, and said with
the call it was handed to: `'evil.dll' (stack, passed to LoadLibraryA,
wiped after use)`.

`elenchus verify` judges a claim on those machines too: a decompilation
that dropped a check agrees on a clean machine and is refuted on the one
the check was for, and the certificate names it. Its system DLLs are in memory with their export tables, so code
that hides its imports - walking the module list and an export table to
a name by its hash - finds them, and Elenchus says which it found:

```
status     import without a stub: CreateRemoteThread, 43562 instructions
seen       what it did to look at its process and machine:
  process block
    0x22d4013ca  reads TEB.ProcessEnvironmentBlock
    0x22d4013d3  reads PEB.Ldr
  module list
    0x22d4013d7  walks the loaded-module list (PEB.Ldr) (x23, at 7 places)
    0x22d401491  takes KERNEL32.DLL's base from the module list
  dynamic import
    0x22d4014a8  reads KERNEL32.DLL's PE header (x2, at 2 places)
    0x22d4014bb  reads KERNEL32.DLL's export directory (x4, at 4 places)
    0x22d4014d0  walks KERNEL32.DLL's export names (x5534, at 4 places)
    0x22d401525  finds KERNEL32.DLL!CreateRemoteThread in the export table
```

(A djb2 resolver of our own, from `tests/test_modules.py`.) The run stops
there, because CreateRemoteThread has no stub - but it says what was
found, where, and how.

## What "survived" means, and what it does not

A survival means no input Elenchus tried showed a difference. It tries
boundary values, small numbers, unequal arguments and seeded random ones,
two different fillings of every buffer and of the claim's uninitialised
locals; but a difference that only one value shows - a
`case 129:` label, an exact boundary - can slip past. Read by hand, most of
the wrong claims that survived in the measurements were of that kind
(`docs/equivalence.md`, "The full sample").

What it will not do: judge code it cannot run faithfully. Calls into
functions it has no model of, values it would have to invent, undefined
behaviour in the claim - each makes that input inconclusive, never a
verdict.

Today it handles 64-bit and 32-bit Windows PE (`pe-x86_64-win64`,
`pe-x86-win32`, read from the binary's header),
claims written in C or in Ghidra's or Hex-Rays' C, and one function at a
time.

## How it is measured

Two experiments, both on the AnghaBench corpus and both rerun before a
release (`docs/equivalence.md`):

- **V0-E - true claims must survive.** Every function is compiled at -O0
  to -O3 and claimed by its own source. Requirement: zero refuted in at
  least 3000 functions.
- **R0-E - false claims should fall.** Each function is claimed by mutants
  of its source (a changed operator, constant or type) and by other
  functions with the same signature.

The latest full run is in `docs/equivalence.md`; the plan is in
`docs/roadmap.md`.

## Background

Elenchus started as a refutation-driven agent for reverse engineering: a
model proposes claims about a binary, and only the ones that cannot be
refuted are kept. The verifier - the judge - came first, because a model
is only as good as what checks it. The repository still holds the earlier
pieces (a Ghidra-based scanner, a corpus builder, an encoder); they are
described in `docs/verifier.md` and `docs/experiments.md`.

The name is Socrates' method: test a claim by trying to refute it.

## Use

Elenchus is made for security research, malware analysis, teaching, and
understanding your own programs: verifying what a decompiler or a person
says a function does, and how it behaves on a clean machine, under a
debugger or in a virtual machine. Like any reverse-engineering tool it can
be pointed at anything; what you do with it, and whether you may do it
with a given program, is yours to answer for. Never put a malware sample
in this repository.

## License

MIT.
