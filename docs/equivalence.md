# Equivalence claims - design and protocol

Written 2 December, before any equivalence code exists. As with
`docs/verifier.md`, what is decided here is decided before it is built, so
the building can be measured against it. Thresholds written here are not
relaxed afterwards.

## Why this claim, and why now

Until now a claim had one source: the encoder's ranking of reference
functions. That made the verifier's value hostage to a long chain - a corpus,
a trained model, a database of reference builds - and none of it reached a
user until all of it worked. The chain also broke: the trained model and the
corpus database were lost with the machine they lived on (1 December), and
only the code, the recipes and the measurements in these documents survive.

The verifier itself never depended on where a claim came from. Its whole
discipline - run both, compare only what both define, never refute on a
difference we caused - is about two functions, `Q` and `K`, and an input.
So the centre moves: Elenchus is first **a verifier of behavioural claims
about functions in a binary**, and the first claim it serves is the one the
field now produces at scale and cannot check:

> *"This C code does what that function does."*

Decompilers and language models write such code every day. Research that
checks it (DecompileBench, PCodeTrans, CODEFUSE-DeBench) swaps the function
back into the whole program and runs the program's own tests or a fuzzing
campaign; it needs a runnable program, tests, and usually Linux. Elenchus
checks one function, with no tests, on a Windows binary, and when it says
*refuted* it hands back the input that proves it.

Naming does not go away. Identity claims (`docs/verifier.md`) remain a mode
of the same verifier, and a name proposal is itself testable as soon as a
proposer supplies the reference: a language model over MCP proposes, the
verifier judges. The project's own encoder returns after the corpus is
rebuilt at a larger scale (the data, not the model, was its limit:
`docs/experiments.md`, F11 and the 11M run).

## The claim

> **Q ≡ S:f.** The function at address `a` in binary `B` behaves as the
> function `f` defined in the C source `S`.

- `Q` is the function in the user's binary. Nothing is known about it but
  its address.
- `S` is C source supplied with the claim. It may hold more than `f`: types,
  helpers, constant tables. It must be **self-contained**: it compiles and
  links with nothing but the C runtime, whose imports the stubs serve.
- `K` is `f` compiled by Elenchus from `S`, with a pinned toolchain (below).
  `K`'s debug information gives its **signature**, and the signature defines
  the experiment, exactly as the reference's did for identity: how many
  arguments, which are pointers, which are floating point, how wide the
  return is. The claim therefore carries its own signature; there is one,
  and it is recorded with the verdict.

A claim that does not compile or link is **inconclusive** ("the claim does
not build"), never refuted. A claim is a statement about `Q`; a typo in `S`
says nothing about `Q`.

### How K is built

- Toolchain: the corpus toolchain, MinGW-w64 GCC 13, `x86_64-w64-mingw32`.
  Its exact version is recorded with every verdict.
- Flags: the corpus flags (`-g -fno-omit-frame-pointer -fno-stack-protector
  -fno-PIE`), `-shared -Wl,--exclude-all-symbols`, the claim's own rules -
  `-Werror=return-type` (E5), `-fsanitize=undefined -fsanitize-trap=undefined`
  (E6), `-Werror=pointer-to-int-cast` (E8) - K's shape
  (`-fno-reorder-blocks-and-partition -fkeep-static-functions`), one of
  `-ftrivial-auto-var-init=zero|pattern` (E9), and **`-O0`**. Two checks no
  flag states run on every build of `K`: E7's reading of GCC's warnings, and
  E9's lint at `-O1`.
  Anything that stands for a binary's code (V0-E's `Q`) is built with the
  corpus flags alone.
- Why `-O0`: the claim is a statement about C semantics. At `-O0` the
  compiler takes the code most literally and exploits the least undefined
  behaviour, so `K` is the closest executable reading of what the claim
  says. The opposite choice would let the optimiser decide the meaning of a
  claim with undefined behaviour in it. V0-E measures that the verdict does
  not depend on this choice for true claims (K at `-O2` as a control).
- Builds are cached by the hash of (source, toolchain version, flags).

### What compiling K adds to the risks

`docs/verifier.md` lists nine ways two compilations of one function can
look different. All nine still hold, and their answers are unchanged:
the same harness, the same `compare`, the same stubs. Compiling `K` from a
claim adds four that identity did not have.

- **E1 - The claim's signature can be wrong.** The claimant wrote `f`'s
  types; nobody checked them against `Q`. If `f` says `long long` and `Q`
  returns `int`, the upper half of `Q`'s RAX is whatever was last computed
  there, and it differs from `K`'s. That is a real difference between `Q`
  and the claim as written, so it may refute - but the report must say
  **which observation** refuted (return, and which bytes; written memory,
  and where; an effect), so a refutation on the upper bits of a return reads
  as "your signature is wrong", not "your code is wrong". Tested on true
  claims by construction: V0-E's claims carry the right signature, so any
  refutation there is a false refutation whatever its cause.
- **E2 - Globals belong to different binaries.** For identity, `Q` and `K`
  were built from the same source, so their initialised data agreed. A
  claim's globals are the claimant's: `S` may declare a table that `B` holds
  with other contents, or a variable that `B`'s program sets at run time.
  V0-E cannot see this risk, because its `Q` and `K` come from one source.
  So it is closed by a rule written now, before measurement: **an input on
  which `K` reads its own writable data (`.data`, `.bss`) is inconclusive**.
  Read-only data (`.rdata`: string literals, `const` tables) is part of what
  the claim states and stays observable. The census counts how often the
  rule fires on V0-E, so its cost is measured, not guessed.
  *Built 2 December.* The Loader knows the image's `.data` and `.bss` (not
  the import table, `.CRT` or `.tls`, which the runtime reads on every
  call); `run` flags a read inside ranges it is asked to watch
  (`watch_reads`, `Outcome.read_watched`); `compare(k_own_data=True)`
  watches K's runs only, makes an input on which K read one inconclusive,
  and counts no forced agreement where it did. The identity verifier sets
  nothing and is unchanged. On the first 5000 files, against E7-E10: V0-E's
  funnel the same, 0 refuted, feasible survivals 2126 -> 1385 (-35%, in 154
  of 853 functions); R0-E's neighbours surviving 95 -> 51 of 768 (12.4% ->
  6.6%) and refuted 206 -> 138; mutants refuted 256 -> 200 and surviving
  304 -> 188. Most of the cost is AnghaBench's: it declares every constant
  it cannot resolve as a zeroed global, so reading `EINVAL` is reading a
  variable. A claim written by a person or a model names such constants as
  constants (`#define`, an enum, a literal), and a decompiler's `DAT_`
  references do not build at all; how often E2 fires on such claims is
  measured when there are some (EQ3's measurement).
  *Narrowed 3 December (EQ7).* A variable the claim shares with the binary
  through a map is no longer the claim's alone: it is set alike in both
  and compared, and E2 watches only the claim's variables left unmatched.
- **E3 - Q calls functions the claim does not have.** `Q` may call helpers
  in `B`; `S` must carry its own copies or the claim does not link
  (inconclusive). Binding `S`'s declarations to `B`'s functions is v2.
- **E4 - K's runtime is not Q's.** `K` links MinGW's C runtime; `Q` may have
  been built by MSVC with the UCRT. Every runtime call goes through the same
  stubs on both sides, so the two runtimes never run. What remains is code
  the compiler emits inline (struct copies, intrinsics), which is behaviour
  of `Q` and `K` themselves and is compared as such. The cross-compiler case
  is measured when MSVC builds exist (v1.x); until then the report says
  that `Q` was not built by the toolchain the measurements cover.
- **E5 - The claim can leave its return undefined.** Found by the smoke
  test below, before this protocol was committed. A non-void `f` that can
  reach its closing brace without a `return` returns whatever is in RAX: in
  C, nothing. `K` at `-O0` and `Q` at `-O3` then leave different values
  there, and the comparison of a pointer return's null-ness (F40) refutes a
  claim built from the very source `Q` was compiled from. Answer: `K` is
  built with **`-Werror=return-type`**, so such a claim does not build and
  is inconclusive ("the claim does not define its return"). The flag must
  not be combined with `-w`, which silences it. Not the seed rule (F33): the
  value Q leaves is the harness's entry RAX, the same for both seeds.
- **E6 - The claim's code can be undefined on an input.** Found by V0-E's
  first run over 5000 files (2 December): 17 true claims refuted, in 6
  functions, every one with `Q` at `-O1` or above against `K` at `-O0` and
  none in the `-O3`/`-O2` control. jsdtoa's `multiply` is the clearest:
  AnghaBench declares `uint64_t` an `int`, so `x.f >> 32` shifts by the
  type's width, which C leaves undefined; x86 masks the count, so `-O0`
  does not shift at all, while `-O1` folds the expression another way. The
  value differs in the bits of `f` and agrees in `e`. This is item 3 of
  `docs/verifier.md` in a new form: the undefined behaviour is in the code,
  not only in the inputs. Answer: `K` is built with
  **`-fsanitize=undefined -fsanitize-trap=undefined`**. Where the claim's
  own code would commit undefined behaviour - a shift by the width or
  more, a signed overflow, a division by zero, a `bool` load of neither 0
  nor 1 - `K` executes `ud2` instead (no runtime library is needed), the
  run faults, and the input is inconclusive; the harness labels such a
  fault, and the certificate says "the claim's code has undefined behaviour
  on this input". Only `K` carries the traps: the binary does whatever it
  does. Note: from `-O2` GCC moves the unlikely trap paths into a separate
  `.cold` part, whose debug information has address ranges and no start
  address, so `K` is also built with `-fno-reorder-blocks-and-partition`.
  Measured on the same 5000 files, before and after: refuted 17 -> 0;
  feasible survivals 2194 -> 2146 (-2.2%), the loss being inputs on which
  the claim's C was undefined; survivals on forced paths only 96 -> 22,
  since a path forced on invented data reaches undefined behaviour easily;
  time unchanged.

The full V0-E (40,000 files, 6884 functions, 2 December) refuted 21 true
claims in 6 functions, none of them in the first 5000 files. They are four
more kinds, each something C leaves undefined or a real machine would not
do, and each now has its rule:

- **E7 - A floating-point library function declared with another type.**
  RetroArch's `easing_in_out_sine` and PHP's `php_asinh`, as AnghaBench
  declares them: `int cos(float)`, `double log(long)`. The call passes its
  value through `RAX` where `cos` reads `XMM0`, and from `-O1` GCC uses its
  own knowledge of `cos` instead; the two builds disagree. GCC warns
  (`-Wbuiltin-declaration-mismatch`, with the expected type); when that
  type is floating-point the claim does not build. Other library functions
  declared loosely - `memcpy`, `strlen`, `printf`, `malloc`, 114 of the
  first 853 functions declare at least one - are served by the stubs by
  the real calling convention and refuted nothing in 6884 functions, so
  they pass: refusing them all would have cost 240 feasible survivals of
  2146 to remove no false refutation.
- **E8 - A pointer made an integer of another width.** FreeBSD amd's
  `amqproc_null_1_svc` and `nfsproc_root_2_svc` return `(voidp)&res`, a
  static's address truncated to an `int` (AnghaBench makes `voidp` an
  `int`). Two builds place the static differently, so even `-O0` against
  `-O0` disagreed. `-Werror=pointer-to-int-cast`: the claim does not build.
  E9's two builds of `K` catch the same thing when their layouts differ,
  which is likely but not certain, so the rule stays.
- **E9 - A local read before it is written.** ReactOS's
  `DeltaTimeToSeconds` reads half of a local struct it never wrote. The
  seed rule (F33) missed it: both seeds' garbage took the same branch. Two
  mechanisms, because each misses what the other catches. Statically, the
  claim is also compiled at `-O1` for GCC's analysis alone, and a read it
  reports (`-Werror=uninitialized -Werror=maybe-uninitialized`) makes the
  claim not build; GCC reports `DeltaTimeToSeconds` but misses reads it
  folds away (`int x; if (a) x = 1; return x;`). Dynamically, `K` is built
  twice, its unwritten locals filled with zeros
  (`-ftrivial-auto-var-init=zero`) for `SEED_A` and with a pattern for
  `SEED_B`, and `compare` runs the second build at `SEED_B`
  (`k_at_seed_b`); behaviour resting on an unwritten local moves with the
  seed and decides nothing. That half misses `DeltaTimeToSeconds` itself
  by coincidence: both of its branches return 0 there, since AnghaBench's
  `TIMEQ_FOREVER` is a zeroed global. The identity verifier passes no
  second build and is unchanged.
- **E10 - A privileged instruction.** os-tutorial's `port_byte_in` reads a
  hardware port with `in`. A user-mode Windows process cannot: the CPU
  raises a privileged-instruction exception. Unicorn ran it and made a
  value up, and two builds disagreed about the bits around it. The harness
  now hooks `in` and `out` and faults, saying why (F48's principle: the
  harness does nothing a real process could not).

On the six functions, after: 0 refuted, every claim inconclusive with its
reason. On the first 5000 files, against the run before these rules: the
funnel the same, 0 refuted before and after, feasible survivals 2146 ->
2126 (-0.9%, in 4 functions: 10 to E8, 5 to E9's lint, 5 to E7 over
`fabs`); E9's two builds cost no survival. They cost time: V0-E 6.9 ->
8.4 min on two workers, `K` being built twice and linted once. The full
V0-E is to be run again at this code.

## Verdicts and the certificate

The verdicts are those of `docs/verifier.md`: refuted, survived (feasible
paths), survived on forced paths only, inconclusive. Each verdict is written
as a **certificate**, a JSON document that is also the contract of the CLI,
the GUI and the MCP server:

- the claim: binary hash and address, source hash and the source itself,
  function name, the signature `K`'s debug information gave;
- the target (below), the toolchain and flags, Elenchus's version and commit;
- the seed, the budget, the inputs;
- for a refutation: the refuting input, what `Q` and `K` each produced, and
  the observation that differed (return - with the differing bits; memory -
  with buffer, offset and bytes; effect - with its name);
- for a survival: its mass (bytes compared, whether a return was compared)
  and whether it rests on forced paths or on invented memory;
- the map of the claim's variables to the binary's, when one was given,
  and which of them were shared (EQ7);
- for inconclusive: the reason, per input;
- a schema version.

`elenchus replay certificate.json BINARY` rebuilds `K`, reruns every
input and must reproduce the certificate exactly. The certificate keeps the
binary's hash and not its path, which differs between machines, so the
binary is named again and its hash must match. Who ran the test (the
`elenchus` block: version, commit) is a record, not a result, and is not
compared; a replay on other code says so. The 2-second wall clock is the one
recorded exception, as before.

## Targets: one format today, more by design

A **target** is everything that ties the verifier to one kind of binary:

| part | today (`pe-x86_64-win64`) | what changes for another target |
|---|---|---|
| format | PE loader (`harness.Loader`, F47) | ELF loader, raw firmware image |
| architecture | x86-64, Unicorn `UC_ARCH_X86` | AArch64, ARM, MIPS: another Unicorn mode and decoder |
| calling convention | Win64 (`abi.py`) | System V AMD64, AAPCS64 |
| address-space policy | user space ends at `0x8000_0000_0000` (F48) | the target OS's own limit |
| runtime | MinGW/MSVC C runtime imports, by name (`stubs.py`) | glibc/musl through the PLT |
| K's toolchain | `x86_64-w64-mingw32-gcc` | `gcc`, `aarch64-linux-gnu-gcc` |
| debug information | DWARF in PE (`dwarf.py`) | DWARF in ELF (`pyelftools`, already a dependency) |

Rules, decided now so that no later migration is needed (the lesson of
`event_links.entity_kind`, whose CHECK constraint can only be widened by
rebuilding the table):

1. Every claim, verdict and certificate carries a `target` field from the
   first version, and a `kind` field (`identity`, `equivalence`, later
   `patch`, `algorithm`).
2. The harness's target-specific parts move behind one interface, one
   module per target; `compare`, the inputs and the census stay
   target-free. The refactor changes no verdict: it is checked by V0/R0
   before/after, byte for byte, as F47 was. *Done 3 December
   (`elenchus/targets`): 117 certificates byte for byte, 1000 files of
   V0-E and R0-E row for row.*
3. **A target enters only with its own V0 and R0.** A new target is a new
   calling convention, a new loader and new stubs - every one a way to
   refute a true claim - so it is measured from zero, never assumed from
   another target's numbers.
4. v1 ships `pe-x86_64-win64`. The first addition is `elf-x86_64-sysv`
   (v1.x): its V0-E needs nothing but the host `gcc`, because the same
   source corpus (below) compiles natively.
5. *The second target came first: `pe-x86-win32`, 4 December (C8).*
   Measured from zero, as rule 3 says. Everything the harness lays out
   moved into one `Arch` per architecture (`elenchus/emulation/arch.py`):
   x86-64's values unchanged and pinned by a test, 32-bit's all below
   2 GiB, clear of where MinGW puts a DLL (0x6xxx_xxxx) or an executable
   (0x40_0000); an image that would overlap the run's own memory is
   declined, never run over. The run itself: Unicorn's 32-bit mode, the
   PE32 machine picking the arch; cdecl (`abi.placement_cdecl`),
   every argument on the stack; the return in EAX, EDX:EAX for a 64-bit
   integer, x87's ST0 for a float - read from the physical register at
   the FPU stack's TOP and rounded to the declared width; the fill in
   4-byte words, so a dword read as a pointer is one whole fill word; the
   C runtime's stubs reading their arguments from the stack; F35's scan
   for addresses in written memory over 4-byte words. Declined, for now:
   aggregates by value or returned, long double, and stdcall, fastcall
   and thiscall - a function declared so would pop arguments the harness
   never pushed; stdcall comes with the Windows API layer (C9). Q and K
   are built with `-msse2 -mfpmath=sse`: x87's 80-bit intermediates are
   rounded where each build chooses, so two builds of one source can
   differ in a float's last bit - not a difference of the functions -
   and MSVC has built 32-bit code for SSE2 by default since 2012.
   One fault was found on the way: DWARF's `DW_OP_addr` was read as 8
   bytes only, so a 32-bit build had no variables at all, and E2 made
   250 claims of the first 1000 files silent; it now takes the unit's
   address size. With it, on the smoke test's 1000 files:

   | | `pe-x86_64-win64` | `pe-x86-win32` |
   |---|---|---|
   | functions judged | 172 | 165 |
   | true claims refuted | **0** | **0** |
   | true claims surviving | 570 of 860 (66%) | 600 of 825 (73%) |
   | mutants refuted | 58 of 275 | 57 of 260 |
   | neighbours surviving, plain | 9 of 132 | 10 of 129 |

   x86-64's counts did not move: the smoke test and every test before
   C8 pass unchanged. `--target` is read from the binary's header when
   not given (`elenchus verify`, `elenchus run`); `verify-v0e`,
   `verify-r0e` and `experiments/smoke_equivalence.sh` take it.

## V0-E - true claims must not be refuted

The source: **AnghaBench** (github.com/brenocfg/AnghaBench), about a million
C functions taken from GitHub projects, each made compilable alone by
synthesised type declarations. It is used for measurement only: nothing from
it is committed or shipped, and the repository commit it was taken from is
recorded with every measurement.

The population: functions that compile and link alone at all four levels
(that is, call nothing but the C runtime), appear in the debug information of
every build, and have a signature `placement` accepts. The funnel from
sampled to judged is reported every time.

Each function gives these true claims:

- `Q` at `-O0`, `-O1`, `-O2`, `-O3`; `K` at `-O0` from the same source.
- Control: `Q` at `-O3`, `K` at `-O2`.

Requirement: **zero refutations**, on at least 3000 functions (12000 claims
plus controls), so the 95% upper bound on the false-refutation rate is
below 0.1% per function. A refutation stops the protocol: it is a finding,
read with the recipe of `docs/verifier.md` before anything else changes.

Also reported: the verdicts by level, the inconclusive reasons, the census
(E2's rule included), and the survival mass, as for identity.

## R0-E - false claims, and how often they fall

Two families of false claim, each with its own numbers:

1. **Mutants.** `S` with exactly one change, from a fixed list of operators
   chosen to imitate the mistakes decompilers and language models make:
   a relational operator replaced (`<` / `<=` / `>` / `>=` / `==` / `!=`),
   an arithmetic operator replaced (`+` / `-`, `*` / `/`, `<<` / `>>`),
   `&&` / `||` swapped, a constant changed by ±1, a signed type made
   unsigned. Changes are made on the syntax tree (pycparser), never by text
   substitution, so a `-` inside `->` or a string cannot be hit. Up to three
   mutants per function, drawn from a recorded seed. `Q` is the original at
   `-O3`, `K` the mutant at `-O0`.
2. **Neighbours.** `K` is a different function from the sample with the
   same signature - the R0 of identity, rebuilt for this population. A
   pair is left out as a true claim when the sources are the same once the
   names are swapped, and, from 3 December (EQ8), when both compile at
   `-O3` to the same straight-line code: no branch, no call, no
   RIP-relative operand, at most 32 instructions through the first `ret`.
   Two empty functions are the same function; counting them as a false
   claim that survived made the verifier look worse for being right.

Some mutants are **equivalent**: the change sits in dead code, or cannot be
observed on any input. Their survival is not a miss. So every survival of a
mutant is counted, and a random sample of 50 survivals is read by hand and
classified (equivalent / not equivalent / unclear); the rate of real misses
is reported with that sample's interval.

R0-E has no pass threshold. Its numbers are what v1 states about itself in
"what it cannot do": how often a wrong claim of each kind is refuted,
survives, or is left undecided.

## The first smoke test (2 December)

Before this protocol was fixed, one question: does the existing verifier,
unchanged, run claims built this way? A throwaway script (not in the repo)
sampled AnghaBench files at random, built `Q` at `-O3` and `K` at `-O0`
from each, and a crude text-substituted mutant, and called `compare` with
the stubs.

- 300 sampled (seed 0): 212 do not build alone (calls to functions the file
  only declares), 53 have no debug entry in one of the builds, **35
  judged**. True claims: **0 refuted**, 21 survived, 14 inconclusive.
  Mutants built for 10 of them: 9 refuted, 1 survived.
- 3000 sampled (seed 1, 230 s, one process): 2257 do not build alone, 516
  have no debug entry, **227 judged**. True claims: 119 survived, 2
  survived on forced paths only, 105 inconclusive, and **1 refuted** -
  a false refutation. Mutants built for 77: 41 refuted, 14 survived, 22
  inconclusive.

The false refutation was `tls_arr_push` (from kphp-kdb), declared
`void *` with no `return` statement. The `-O3` build is one store and a
`ret`; the `-O0` build leaves the incremented argument in RAX. One returned
null and the other did not, and F40 compares a pointer return's
null-ness. This is E5 above. Measured on the same 227: with
`-Werror=return-type`, 4 claims no longer build - the refuted one and three
that were inconclusive anyway - so the rule removes the false refutation
and costs no survival.

Two things the funnel says. Most of AnghaBench calls functions it only
declares, so the V0-E population is the leaf end of real code (about one
file in thirteen here); V0-E reports it as such. And 516 had no debug entry:
`static` functions the optimiser folded away, which V0-E's builder must keep
(by compiling the function with external linkage), not drop.

The smoke says the pipeline runs and that nothing broke at first contact. It
does not replace V0-E: the sample is small, the mutants were made by text
substitution, and `Q` was built only at `-O3`.

## V0-E and R0-E, measured (2 December)

The first 5000 files of the sample (seed 0), at AnghaBench d8034ac, two
workers on a cloud machine. The full run is the next step; these numbers
are what the code was checked against before it was handed over, and what
the smoke test's expected counts come from.

**V0-E.** 853 functions in the population (4132 do not build alone, 14 are
missing from some level's debug information, one name and one signature
declined), 4265 true claims, **0 refuted**. 11 minutes.

| claim | survived | on forced paths only | inconclusive | refuted |
|---|---|---|---|---|
| Q-O0 vs K-O0 | 429 | 3 | 421 | 0 |
| Q-O1 vs K-O0 | 429 | 3 | 421 | 0 |
| Q-O2 vs K-O0 | 429 | 3 | 421 | 0 |
| Q-O3 vs K-O0 | 429 | 3 | 421 | 0 |
| Q-O3 vs K-O2 | 430 | 10 | 413 | 0 |

The inconclusive reasons are the identity verifier's familiar ones:
nothing observable (843), Q faulting on invented data (786), an import
without a stub (176), and E6's undefined behaviour (69). A true claim
survives on a feasible path in half the cases (2146 of 4265).

**R0-E.** 7 minutes.

| family | claims | refuted | survived | inconclusive |
|---|---|---|---|---|
| mutants | 1373 | 256 (18.6%) | 311 (22.7%) | 806 |
| neighbours | 768 | 206 (26.8%) | 96 (12.5%) | 466 |

By operator, mutants are refuted: arithmetic 36 of 159, constant 147 of
632, relational 64 of 437, logical 6 of 48, signedness 3 of 97. A mutant's
survival may be an equivalent mutant; the hand reading of fifty waits for
the full run.

**Why the neighbours survive.** A survived neighbour is a false claim the
verifier did not catch, and 12.5% is far above identity's 3%. Reading a
sample: AnghaBench declares every constant it cannot resolve - `EINVAL`, a
register's mask and shift - as a zero-initialised global, so a great many
of its functions reduce to returning 0, and two such functions agree:
`return 0;` and `return -EINVAL;` return the same thing. 89 of the 96
survivals rest on a return alone, no byte compared. This is a property of
the corpus, not of the verifier, and it is exactly the case E2's rule
covers: an input on which K reads its own writable data is inconclusive,
because that data is the claim's and not the binary's. E2 will remove these
survivals and some of V0-E's too; it is measured on both sides when built,
and until then R0-E's neighbour figure is read with this in mind.

**Time.** Two workers judged about 450 files a minute in V0-E and 700 in
R0-E. The estimate written here for eight workers on the full sample, 20
minutes, was a guess from a cloud machine and was wrong by three times on
a laptop under WSL; see the full runs below.

### The full sample (2 December)

All 40,000 files of the sample, AnghaBench d8034ac, on a laptop under WSL
2 (20 logical cores), the same machine for every run.

**V0-E.** 6884 functions in the population: 32,993 files do not build
alone, 111 are missing from some level's debug information (EQ2), 9
signatures and 3 names declined. 34,420 true claims.

| commit | workers | outcome | time |
|---|---|---|---|
| 2e83a9b (E6) | 8 | FAIL: 21 refuted in 6 functions | 62.2 min |
| fd245c2 (E7-E10) | 16 | **PASS: 0 refuted in 6884 functions** | 37.8 min |
| 02fcb33 (no Windows PATH) | 16 | **PASS: 0 refuted in 6884 functions** | 22.4 min |

The first run's 21 refutations are E7 to E10. The second and third agree
row for row: the PATH change moved no verdict. The first 3000 files on
eight workers agree row for row with the same files of the sixteen-worker
run, so the worker count is free to fit the machine. Zero in 6884
functions puts the false refutation rate, at 95% confidence, below 3 in
6884 per function (0.044%), on this population.

**Where the time went.** On that machine 20 compiles of a small file took
0.19 s and 20 links 3.0 s, the processor busy for 0.3 s of them; writing
the DLL to RAM or linking without libraries changed nothing, and strace
showed the linker driver probing 389 paths, 341 of them missing. WSL
appends Windows's PATH to Linux's, 68 directories under /mnt/, each slow
to look in; without them the 20 links took 0.17 s. The compiler now runs
without them (`compiler_env`). Before that, reading only the claim's own
debug unit and loading each DLL once had taken 22% off on the cloud
machine. The smoke test went from about four minutes to one.

**R0-E**, at 2e83a9b (before E7-E10 and the speed work; to be run again):

| family | claims | refuted | survived | forced only | inconclusive |
|---|---|---|---|---|---|
| mutants | 11,663 | 2244 (19.2%) | 2495 (21.4%) | 72 | 6852 |
| neighbours | 6556 | 2002 (30.5%) | 733 (11.2%) | 17 | 3804 |

By operator, mutants refuted: constant 1361 of 5153, relational 598 of
4029, arithmetic 210 of 1275, logical 60 of 512, signedness 15 of 694. 34
neighbour pairs were left out as the same source; 0 errors; 68.5 minutes
on eight workers.

### The full sample (3 December)

The same 40,000 files and machine, at 80df719 (EQ1-EQ9, crash isolation,
targets), sixteen workers.

**V0-E: PASS, 0 refuted in 6899 functions** (34,495 true claims), 0
errors, 0 crashes, 34.7 minutes. Plain survival 22,506 (65.2%),
inconclusive 10,045 (29.1%) - what the first 5000 files predicted (65.3%,
28.5%). 0 in 6899 puts the false refutation rate, at 95% confidence,
below 3 in 6899 per function (0.043%). The run took 55% longer than on 2
December: the shared variables, EQ8's reads and Q's watched reads; it moved
no verdict of the earlier rules, and a pass on speed comes later.

**R0-E**, 22.9 minutes, 0 errors, 0 crashes:

| family | claims | refuted | survived | invented | forced | inconclusive |
|---|---|---|---|---|---|---|
| mutants | 11,707 | 2563 (21.9%) | 2557 (21.8%) | 460 | 120 | 6007 |
| neighbours | 6284 | 1410 (22.4%) | 325 (5.2%) | 98 | 14 | 4437 |

28 neighbour pairs were left out as the same source and 292 as the same
code (EQ8). Plain survival's likelihood ratio, true claims against
neighbours: 65.2% / 5.2% = 12.6. Fewer neighbours are refuted than on 2
December (30.5%): E2 and the rules since make a claim reading its own
variables silent where it used to differ.

**The 50 survived mutants, read by hand.** R0-E keeps a seeded sample of
the mutants that survived plainly. Each was read against the function it
mutates, and the doubtful ones run again input by input:

| what it is | mutants |
|---|---|
| equivalent: no input can tell them apart (`int` -> `unsigned` loop counters, `p > NULL` for `p != NULL`, `0.0 >= x` before `pow(x, ...)`) | 9 |
| wrong, but only a value our inputs never give shows it: a `case` label, an exact boundary, two equal strings, a zero word, a branch never reached | 26 |
| wrong, but what shows it lies behind a pointer we invented - a write through it (F30), a call through it, or undefined behaviour first | 8 |
| wrong, but it differs only where a pointer argument is NULL, which no input is | 3 |
| wrong, and it differed, but under one of the two input fills only (F24) | 2 |
| wrong, and the function's arguments were all pointers: one input in all | 2 |

None is a verifier error: no rule let a difference it saw pass. All 41
wrong ones are the inputs' reach, which is what a survival means here - no
counterexample on these inputs, not a proof. Two lessons were acted on or
recorded: a function of pointers alone, or of no arguments, got one input,
so its shared variables only ever held the fill (EQ10, done); and no
pointer argument is ever NULL (EQ11, open).

**Again with EQ10**, at e044aee, the same night: V0-E **PASS, 0 refuted in
6899 functions**, plain survival 23,147 (67.1%), inconclusive 9543
(27.7%), 34.9 minutes. R0-E, 22.3 minutes:

| family | claims | refuted | survived | invented | forced | inconclusive |
|---|---|---|---|---|---|---|
| mutants | 11,707 | 2696 (23.0%) | 2724 (23.3%) | 487 | 70 | 5730 |
| neighbours | 6284 | 1410 (22.4%) | 325 (5.2%) | 98 | 14 | 4437 |

Likelihood ratio of a plain survival, 67.1% / 5.2% = 13.0. 0 errors and 0
crashes in both.

## Open questions

- **EQ1 - No input makes a loop bound a small number above one.** Found
  while writing V0-E's tests (2 December). For an integer parameter the
  generator tries 0, 1, -1, the type's limits and seeded random values. A
  function like `rev(p, n)`, reversing `n` bytes, never loops at 0, 1 or a
  negative, and at the limits or a large random value it exhausts the
  budget: every true claim about it survived on forced paths only, with no
  byte compared. `docs/verifier.md` intended "small positives"; the
  generator does not have them. Changing the inputs changes measured
  identity verdicts too, so it waits for its own protocol and a census on
  V0-E: how many claims gain a feasible survival, and that none is refuted.
  *Done 3 December.* `input_vectors(small=...)` adds, after the ordinary
  vectors and leaving them as they were, one vector per value in which
  every integer parameter takes it; equivalence claims use 2, 3 and 8 (a
  loop of two, an odd count, a word's bytes), recorded in the
  certificate's experiment. The identity verifier passes none and sees the
  same vectors. On the first 5000 files, against E2: V0-E 0 refuted,
  funnel the same, feasible survivals 1385 -> 1390 (one function), but
  bytes compared across all claims 8942 -> 13057 (+46%): the survivals
  rest on more. R0-E: mutants refuted 200 -> 206, surviving 188 -> 185;
  neighbours refuted 138 -> 139. A small gain on this corpus, where most
  inconclusive claims are so for other reasons; `rev(p, n)` itself now
  survives on a feasible path comparing bytes, and a claim one byte short
  is refuted at n = 2.
- **EQ2 - A function split into hot and cold parts is not found.** GCC can
  move a function's unlikely paths into a `.cold` part from `-O2`; its
  debug information then gives address ranges and no `DW_AT_low_pc`, and
  `dwarf.py` reads only the latter. For `K` the split is turned off (E6's
  note); for `Q`, which stands for a real binary, it must be read instead:
  3 of V0-E's first 5000 files were lost to it at `-O2`/`-O3`. The same
  gap is in the identity corpus's ground truth.
  *Done 3 December.* `dwarf.py` takes a subprogram with `DW_AT_ranges` and
  no `DW_AT_low_pc` as entered at the start of its first range: built and
  checked against the symbol table, the first range starts at the
  function's symbol and the second at its `.cold` one. On the first 5000
  files: 2 more functions judged, all ten of their claims surviving; the
  853 judged before give identical rows; 0 refuted. One function is still
  missing at `-O3`, for another reason (EQ4).
- **EQ4 - An out-of-line copy names itself through its abstract origin.**
  genpeep's recursive `print_path` at `-O3`: GCC gives the function an
  abstract entry and a concrete out-of-line one, which carries the address
  and only `DW_AT_abstract_origin` for a name; `dwarf.py` does not follow
  it (as for `.isra` and `.constprop` clones, which must stay out: they
  are not the declared function). Following the origin only when the
  concrete entry's symbol is the function's own name would read it. 1 file
  in 5000.
- **EQ5 - Why so many claims are silent, and a fill a pointer can follow.**
  A census of V0-E's first 5000 files (3 December, after EQ2): of 4275
  true claims, 2854 were inconclusive. Per input, the reasons were K
  reading its own variables (E2, 1250), nothing observable (779), Q
  faulting (565) and an import without a stub (110). Of the faults read
  back to their first wild access, 339 of 381 were one thing: a word of our
  own fill, read as a pointer, lay above the end of user space (F48),
  because fill words spread over all 64 bits.
  *Done 3 December, in two parts.* The fill now keeps its words below
  2**47 (`FILL_BITS`), so a pointer read out of it lands where a process
  could map memory and the run goes on there - on invented data, which can
  never refute (F32); the census inverts a fill word modulo 2**47. Measured
  alone, that raised true claims' feasible survival 32.7% -> 35.4% but
  false neighbours' 6.6% -> 8.2%: the likelihood ratio between them fell
  4.94 -> 4.32, against the threshold set before the run that it must not
  fall. The new neighbour survivals all rested on a return alone, both
  functions taking a "not found" path through our pattern. So, second part:
  a claim whose every agreeing input had a run read invented memory is
  `survived (invented)`, a tier beside `survived (forced)`: reported, said
  to be weaker, and not counted as a plain survival. With both parts and
  EQ6, against EQ2's numbers on the same 5000 files (the identity
  verifier shares the fill; its recorded numbers predate it and are
  measured again with the corpus rebuild):

  | | before | after |
  |---|---|---|
  | V0-E true claims refuted | 0 | 0 |
  | survived (plain) | 1400 (32.7%) | 1380 (32.3%) |
  | survived (invented) | - | 147 |
  | inconclusive | 2854 | 2732 |
  | R0-E neighbours survived | 51 (6.6%) | 46 (6.0%) |
  | neighbours survived (invented) | - | 17 |
  | neighbours refuted | 140 | 144 |
  | mutants refuted | 206 | 206 |
  | likelihood ratio, plain survival | 4.94 | **5.40** |

  The invented tier separates true from false claims barely (3.4% against
  2.2%), which is why it is kept apart. The smoke test's counts did not
  move. The honest summary: a plain survival now means more, the silence
  fell a little (67% -> 64% of true claims), and what remains silent is
  mostly the claim's own variables (E2) and functions whose only effect is
  on them. That is the next lever, and a different kind of work: matching
  a claim's globals to the binary's.
- **EQ6 - A returned pointer into the input buffers is compared.** F18
  leaves every returned pointer uncompared, since the image, the stack and
  the arena are laid out differently by the two builds. The input buffers
  are not: the harness puts them at the same address for both, so where in
  them a function points - `strchr` finding the third byte or the fifth -
  is its answer, and is compared like an integer. The arena stays out: -O3
  may drop a malloc/free pair before the block it returns, shifting every
  later address. *Done 3 December.* On the 5000 files, on top of EQ5's
  first part: 15 more true claims survived, 0 refuted; 2 more neighbours
  and 3 more mutants refuted, no more neighbours survived.
- **EQ7 - A claim's variables, matched to the binary's.** After EQ5, what
  kept true claims silent was E2 (an input on which K reads its own
  variable) and functions whose only effect is on variables, which nothing
  compared. Both go if the claim's variable `counter` is known to stand for
  the binary's variable at 0x140003010: then it is an input both versions
  share, like an argument's buffer. Rules, fixed before measuring:
  - A variable is shared only through a **map**, name to address, given
    with the claim and written into the certificate (`claim.variables`).
    For a corpus binary the map is its debug information, by name; for a
    stripped one it is the analyst's (`elenchus verify --variable
    counter=0x140003010`) - a decompiler already names a variable by its
    address, `DAT_140003010`.
  - Only a **plain** variable is shared: one whose every byte is a value -
    an integer, a float, a pointer, an enumeration, or an array of those,
    with a known size the same as the binary's when that is known. A
    structure or union may hold padding, which two correct builds may leave
    different (F31), so it stays the claim's.
  - Before the call both versions' copies get the same bytes; on each input
    another set (`VARIABLE_VALUES`): the fill, and small values, equal,
    rising and falling in name order - the fill alone makes two variables
    almost never equal, and `counter < limit` against `counter <= limit`
    part only where they are. After the call they are compared byte by
    byte under the gates every observation passes: a byte must be stable
    under both seeds in each version (F22); a variable nobody changed is no
    observation (F34); an address into either image is not data (F35); a
    difference where a run read invented memory cannot refute (F32).
  - E2's watch covers the claim's variables minus the shared ones.
  - Thresholds: V0-E 0 refuted; true claims' plain survival up; mutants
    refuted not down; plain survival's likelihood ratio against neighbours
    not down.

  *Done 3 December.* On the first 5000 files, against EQ5/EQ6:

  | | before | after |
  |---|---|---|
  | V0-E true claims refuted | 0 | 0 |
  | survived (plain) | 1380 (32.3%) | 2106 (49.3%) |
  | inconclusive | 2732 (63.9%) | 1938 (45.3%) |
  | R0-E mutants refuted | 206 | 290 |
  | mutants survived | 182 | 263 |
  | neighbours survived | 46 (6.0%) | 47 (6.1%) |
  | likelihood ratio, plain survival | 5.40 | **8.06** |
  | V0-E time, 2 workers | 8.3 min | 9.9 min |

  The neighbours hardly move, and that is a limit of the measurement, not
  a property of the rule: a neighbour's variables have other names than
  `Q`'s, so the map by name matches almost none of them. A wrong claim met
  in use would have its variables matched - its author names them by the
  binary's addresses - and the family that measures that is the mutants:
  wrong claims with the right names. They are refuted 41% more often. Of
  what stays silent, nothing observable is now first (781 inputs), then Q
  faulting on invented data (318), E6 (204) and imports without a stub
  (169); E2 is down from 1261 to 115.
- **EQ8 - What a returned pointer points at, and doing nothing.** After
  EQ7 the first reason for silence was "nothing observable" (781 inputs):
  functions that return void and do nothing on our inputs, and functions
  whose returned pointer is never compared (F18). Three rules, agreement
  being all two of them can give:
  - A returned pointer into a **shared variable** (EQ7) is read as the
    variable's name and the offset into it, the same object in both
    versions by the map; agreeing is an observation, pointing at another
    variable or offset refutes.
  - A returned pointer into **read-only data** (`.rdata`: a string literal,
    a const table) is read through its first NUL, up to 64 bytes. The same
    bytes are an observation; different bytes are not held against the
    claim, because a const table without a NUL is read past its end, into
    whatever each build put next.
  - **Doing nothing** is an observation when it is all there is to see: in
    both versions, under both seeds, no store anywhere outside the stack
    (compared or not), no call, no read of a variable of its own left
    unmatched (the binary's as well as the claim's, so a flag we never set
    cannot be why it did nothing), and a return that is void, agreed on,
    both null, or a pointer read as above. A pointer we cannot read leaves
    room for a difference and does not count. F34 still holds for what it
    was about: two runs that wrote only where nothing is compared have not
    agreed on anything.
  - Threshold as for EQ7: V0-E 0 refuted, plain survival's likelihood
    ratio against neighbours not down.

  *Done 3 December.* The first measurement doubled the neighbours that
  survived, 47 -> 102, and the ratio fell. Read one by one, two things.
  Doing nothing was missing stores into the image, which the harness does
  not record as comparable; every store now counts (`Outcome.stored`).
  And 39 of the 43 that remained compiled to the same code as the
  function they were paired with - mostly two empty functions: true claims
  that R0-E counted as false. The neighbour family now leaves such pairs
  out (above), and the numbers before and after are both given with them
  left out (57 of 769):

  | | before (EQ7) | after |
  |---|---|---|
  | V0-E true claims refuted | 0 | 0 |
  | survived (plain) | 2106 (49.3%) | 2791 (65.3%) |
  | inconclusive | 1938 (45.3%) | 1219 (28.5%) |
  | R0-E mutants refuted | 290 | 290 |
  | mutants survived | 263 | 303 |
  | neighbours survived, of 712 | 35 (4.9%) | 38 (5.3%) |
  | likelihood ratio, plain survival | 10.0 | **12.2** |
  | V0-E time, 2 workers | 9.9 min | 9.8 min |

  "Nothing observable" fell from 781 inputs to 178. What stays silent now:
  Q faulting on invented data (300), E6's undefined behaviour (204), an
  import without a stub (164), E2 (110).
- **EQ9 - What is left silent after EQ8.** A census on the same 5000 files
  (3 December): 22 functions still meet E2, 16 of them through a structure
  or union, which EQ7 leaves unshared for its padding; reading DWARF's
  member layout would let a structure be shared byte for byte where a
  member is, and padding left out. 74 functions have Q faulting: on a
  pointer read out of the input fill (109 runs) - mostly a fill pointer
  plus a fill word used as an index, which lands above user space again -
  on null (84; a null in a buffer or a variable set to 0 is a real input),
  on a function pointer out of invented data (28), and elsewhere (50). Each
  is a few percent of claims at most; they wait behind stage 1's other
  work.
  *Structures done 4 December.* DWARF's member layout lists a structure
  as its values - (offset, size) for every member, nested structures and
  arrays of them flattened - and such a structure is shared like any other
  variable: each member takes the input's value, its padding takes the
  fill and is never compared, and stability is judged member by member
  (EQ13). A union, a bit-field, or a structure of more than 4096 values
  stays the claim's own. On the first 5000 files, against EQ11: V0-E 0
  refuted; true claims surviving 66.9% -> 68.4%, inconclusive 26.9% ->
  25.2%; mutants refuted 307 -> 312; neighbours unchanged; likelihood ratio
  12.5 -> 12.8.
- **EQ10 - One input for a function of pointers alone.** Read by hand in
  the full R0-E (3 December): `rng_dev_open(inode, filp)` and its mutant
  `(f_mode & FMODE_READ) == 1` for `== 0` survived. Both arguments are
  pointers, so `input_vectors` gives one vector - the same buffers every
  time - and a function of no arguments gets one call; the shared
  variables, set by an input's place in the list (EQ7), only ever held the
  fill. *Done 3 December.* With shared variables, the vectors are
  repeated in turn up to the usual count (six and EQ1's three), so the
  variables take every value of `VARIABLE_VALUES`. On the first 5000
  files, against EQ8: V0-E 0 refuted; true claims surviving 65.3% ->
  66.9%, inconclusive 28.5% -> 26.9%; mutants refuted 290 -> 302;
  neighbours unchanged (38 of 712 survived); likelihood ratio 12.2 ->
  12.5. A pointer-only function with no shared variable still gets one
  input: its buffers' contents vary only with the input fill.
- **EQ11 - No pointer argument is ever NULL.** Read by hand in the same
  sample: three wrong mutants differ only where a pointer argument is
  NULL - `if (zip == NULL && cd_stream == NULL)` for `||` - and every
  pointer argument is a buffer. A vector with NULL pointers would reach
  them; most functions would fault on it, in both versions alike, which is
  inconclusive and costs a run. Open: measure the gain against the time.
  *Done 4 December.* After every other input, EQ10's repeats included,
  come vectors with NULL pointers: all of them at once, and, with two or
  more, each of the first three alone; a hidden return slot or a by-value
  copy is never NULL. The certificate records `experiment.nulls`. Two
  things the first measurement taught:
  - A NULL input refutes a wrong *answer* for NULL (`return 0` where the
    binary returns -1), not a wrong *check*: a claim that reads through
    the NULL it should have caught is undefined there (E6), and says
    nothing either way.
  - Counted as a survival on their own, NULL agreements let 10 more
    neighbours survive - functions alike only in returning an error for
    NULL - and the likelihood ratio fell 12.5 -> 10.2. So they are weak
    inputs: they may refute, and may add to a survival, but a claim that
    agreed only there is inconclusive ("agreed only where a pointer
    argument was NULL"), and the forced tier is decided as if they had not
    agreed.
  On the first 5000 files, against the speed work: V0-E 0 refuted,
  survival unchanged (66.9%); mutants refuted 303 -> 307, neighbours
  refuted 144 -> 147, the likelihood ratio unchanged; V0-E and R0-E each
  10% slower. A small gain on AnghaBench, kept for the code an analyst
  brings, where a NULL check guards most entry points.
- **EQ12 - Integer arguments were never unequal.** Found writing the
  README's example (4 December): a wrong `clamp(v, lo, hi)`, returning
  `lo` where `v > hi`, survived. Every vector but the random one gives all
  integer parameters one value - the boundaries (0, 0, 0), (1, 1, 1) and
  EQ1's (2, 2, 2) alike - so `v > hi` with `lo < hi` was never tried.
  *Done 4 December.* With two integer parameters or more, three vectors
  follow EQ1's in which they differ: rising (1, 2, 3, ...), falling
  (..., 3, 2, 1), and the first above the rest (n + 2, 1, 2, ...). The
  wrong clamp is refuted on (3, 2, 1). The certificate records
  `experiment.mixed`; one written before replays without it. On the first
  5000 files: V0-E 0 refuted, survival and silence unchanged, one more
  mutant refuted (302 -> 303) - only 78 of the 855 functions there take two
  integers or more; most take pointers. It matters more for the code an
  analyst brings than for AnghaBench.
- **EQ13 - An address into K's two images, half compared.** The full
  V0-E at the would-be release commit 262d877 (4 December) **failed**: one
  true claim refuted in 6899 functions, `GetPrompt` at -O1 against K at
  -O0, "a shared variable differs". The function is `if (prompt == NULL)
  prompt = ""; return prompt;`, and `prompt` is shared (EQ7). On the input
  that sets it to NULL, both versions store the address of their own `""`.
  That address is not data (F35), and the blanking that says so looked
  only at bytes each version's two seeds agreed on. But K's two seeds are
  K's two builds (E9), two images: their addresses for `""` agreed in some
  bytes and not in others, the agreeing ones were compared with Q's, and
  where the image bases fell right they differed. Built three times, the
  same claim survived everywhere once and was refuted at every level once.
  EQ12 had nothing to do with it; the earlier passes were the bases'
  luck. *Done 4 December*, twice over: addresses are looked for in every
  run's whole bytes, not only the stable ones; and a variable's stable
  bytes are taken an element at a time, so a value with one byte that moved
  is garbage whole - as a store in written memory already was
  (`_garbage_bytes`), which is why only variables had the hole. The same
  claim, built six times at four levels, survived all 24. On the first
  5000 files nothing moved: 0 refuted, every count the same.
- **EQ14 - Writes through a pointer we invented, in the narrow case:
  tried, and closed.** The roadmap's item: compare what a function writes
  through a pointer outside the memory we handed out, where all four runs
  - both versions, both seeds - wrote the same page, so the pointer came
  from the input and not from a layout or a seed; and let a write alone
  into such a page stop counting as reading invented memory (F32). Tried
  4 December, with the threshold set before: V0-E 0 refuted. It refuted
  **three** true claims in the first 5000 files, all `changeport(code,
  port, offset)` - `ptr = code + offset; *ptr++ = ...; *ptr++ = ...` -
  at -O2 and -O3 against -O0, on "a different set of argument buffers
  changed". With `offset` from the boundaries, the two stores land outside
  the buffer, or one outside and one in it, and which depends on how each
  build computes the address. F32's gate had covered this without saying
  so: a run that wrote where we never gave it memory had left the model,
  and every other observation of that run is the less to be trusted - not
  only what it read there. Survival rose 68.4% -> 69.8% and five more
  mutants fell, but V0-E's rule comes first; the change is reverted and
  F30's rule stands as it was. What would be needed is a reason to trust
  the pointer - that it was read, whole and unchanged, out of an input
  buffer - which is taint tracking, and not for this stage.
- **EQ3 - E6 and claims from decompilers.** A decompiler writes `int`
  arithmetic where the binary simply wraps; E6 makes every input on which
  that C overflows inconclusive, though the binary's behaviour there is
  defined. Building `K` with `-fwrapv` would define it instead, but then a
  claim is no longer read as the C standard reads it. The choice waits for
  a measurement on decompiled claims (S16), with its own protocol.
  *Settled 4 December (EQ15)* by not choosing: how a claim is read is part
  of the claim. A claim in C is read as C, E6 and all, as before; a claim
  in a decompiler's dialect is read as the decompiler means it, which is
  the machine's arithmetic - `-fwrapv`, and `-fno-strict-aliasing` for its
  reads of one type through another's pointer. The dialect is written
  into the certificate, so a replay reads the claim the same way.
- **EQ15 - A decompiler's output as the claim.** What an analyst holds,
  before anything they wrote themselves, is a decompiler's pseudocode; and
  "is this decompilation right?" is a question no other tool answers with
  a counterexample. Neither decompiler's C compiles as C. *Done 4
  December*, as dialects (`elenchus/claims/dialects/`): `--dialect ghidra`
  or `--dialect hexrays` puts a header in front of the claim - written for
  Elenchus from the decompilers' documented behaviour, copying neither's
  files - that defines their types (`undefined4`, `ulong` at 4 bytes as on
  Windows, `_DWORD`, `__int64`) and helpers (`CONCATxy`, `SUBxy`, `ZEXTxy`,
  `SEXTxy`, `CARRYx`, `SCARRYx`, `SBORROWx`; `LODWORD` and its kin as
  lvalues, `__PAIR64__`, `__ROL4__`, `__CFADD__`, `__OFADD__`), then
  `#line 1 "claim.c"`, so a compiler message still points into the claim.
  K is built with EQ3's two flags on top of its own. Plain C is untouched:
  no header, no flags, and its keys - so every certificate before this -
  the same. The helpers' meanings are tested by compiling them natively,
  and the end-to-end tests paste what each decompiler prints for a handful
  of functions: each survives as it stands, a swapped `CONCAT44` or a
  rotation the other way is refuted, and an overflowing input that is
  inconclusive read as C is compared read as Ghidra's.
  What does not build yet: functions the pseudocode calls (`FUN_...`) and
  globals it names without declaring (`DAT_...`). The second is the
  roadmap's next item; the first is E3's, unchanged.
  **D0 - the measurement.** `elenchus verify-d0` builds each sampled
  function as V0-E builds Q, strips the copy of its debug information and
  symbols - what an analyst is handed - decompiles it with Ghidra at its
  address, and tests that C, as it stands, against the stripped binary.
  It has **no pass threshold**: it measures a decompiler, not Elenchus.
  But every refutation is read by hand before anything is said about it,
  because each is one of two things - Ghidra wrong, or Elenchus wrong about
  a true claim - and the second is a V0-E finding wherever it turns up.
  The report keeps each refuted claim's C beside the function's source, and
  the stripped binary and certificate for `elenchus replay`; and it counts
  the first build error of the claims that do not build, by kind, which is
  what says what to build next.
  *First run, 4 December* (67ddc85, Ghidra 12.2, 500 files, 4 workers,
  4.5 minutes): 89 functions eligible, 178 claims (-O0 and -O2). **0
  refuted**, 0 errors, 0 crashes. Of the 82 claims that built, 71
  survived (2 of them on invented memory alone) and 11 were inconclusive:
  every decompilation Elenchus could judge, it judged right, and none of
  Ghidra's was shown wrong. 96 did not build, and their first errors say
  why: a global named but not declared (`DAT_`, 65; `_DAT_`, 6), a call
  through Ghidra's `code` (9: the header had `code` as `void`, where it is
  a function type), and library or Windows types the header lacked
  (`FILE` 8, `size_t`, `UINT`, `DWORD`, `sbyte` 2 each).
  *The first fixes, the same day:* `code` is a function of any arguments;
  both headers bring the C library's headers and the common Windows types,
  at windows.h's sizes; and `verify-d0` declares each global the C names
  with the type Ghidra's decompiler gave it (its HighFunction's global
  symbols), whose name then gives its address (item 6 of the roadmap,
  below). Also: pyghidra's failed property customizations - a traceback
  per Java class on Python 3.14, nothing else affected - no longer flood
  the log.
- **EQ17 - D0's two refutations: Elenchus wrong, not Ghidra.** D0 run
  again with EQ16 and the header fixes (64d03d3, the same 500 files, 4.5
  minutes): of 178 claims, 147 built, against 82 before. 119 survived (10
  on invented memory alone), 26 were inconclusive, and **2 were refuted -
  both true**. Read by hand: `print_kmsqheader` (-O0) and
  `OutputHeader_asmstub` (-O2), each a row of `printf`/`fprintf` calls
  behind tests of globals, Ghidra's C faithful line for line. The
  counterexamples differed only in the calls: the binary wrote to its
  stream 2 or 3 times, K took `_lock`/`_unlock` (or
  `EnterCriticalSection`) and wrote 24 or 59 times. The cause was the
  header: EQ15's first fix had it include `<stdio.h>`, and with it MinGW
  maps `printf` to its own implementation, built into K - gdtoa, locks,
  a character at a time - where the binary, whose source only declared
  `printf`, imports the library's. Seen in K's import table: `printf`
  imported without the include, absent with it. **Fixed 4 December**: the
  headers bring only types (`<stddef.h>`, `<stdint.h>`, `FILE` as MinGW
  declares it), so a library function the C calls stays undeclared and is
  called as the binary calls it; a test checks that K imports `printf`,
  `puts` and `putchar`. V0-E never saw this: a plain C claim has no
  header. It is the reason D0's refutations are read before anything is
  said about them. (MinGW is GCC 13 here, which only warns about an
  undeclared function; from GCC 14 it is an error, and the headers will
  have to declare the library's functions plainly instead.)
  Also from this run: `code` now returns a value (8 claims used one:
  "void value not ignored"), `LPCWSTR` and `LPWSTR` join the Windows
  types (2), and a failed link is counted by the symbol it lacked - a
  function the C calls, E3 - rather than "ld returned 1" (5). Still not
  building: `_DAT_` names (14), Ghidra's way of reading a declared global
  as another type; declaring them would give one address two variables
  in K, set apart, so they are left as they are for now. And 2 claims use
  a type that exists only in Ghidra's program (`_union_552`).
- **EQ18 - A claim that calls the binary's own functions.** A
  decompiler's C calls the binary's other functions by their address
  (`FUN_140001450`, Hex-Rays' `sub_140001450`) and does not define them:
  what it claims is this function, calling those as they are. D0's third
  run had 5 such claims not link. *Done 4 December*: in a dialect, each
  such name the claim calls and neither defines nor declares becomes a
  call to that address, and K's runs map the binary's image beside K's
  own (`WithCallees`), its imports on trap addresses after K's, so a stub
  serves either. The binary's code and read-only data are the same in
  both versions' runs; its other data is not - in Q's run a shared
  variable was set or an earlier call wrote it, in K's it is as loaded -
  so a K run that touches it is weak (F32): it may agree, never refute.
  A callee outside the image, or a build of K that overlaps the binary,
  is inconclusive. The certificate names the callees
  (`reference.callees`). Tested on a callee that is pure (survives,
  refuted when the claim around it is wrong, replays) and one that adds
  to a global (never refuted, right or wrong). Plain C claims are
  untouched; the trap pages now cover every import, which changed none
  of the smoke test's counts.
- **EQ19 - `_DAT_`: a global read as another type.** Ghidra writes
  `_DAT_140003010` where it reads `DAT_140003010` as a type other than
  its own; 14 of D0's claims did not build on it. Declared as a second
  variable, the same address would be two variables in K, laid out apart
  and set apart. *Done 4 December*, as an alias over the same bytes:
  `#define _DAT_140003010 (*(T *)&DAT_140003010)`, T the type of the
  decompiler's read (its token's variable, or `undefinedN` by the read's
  size). A DAT_ the C never names itself is declared as its bytes; one
  declared smaller than the read is left undeclared - the claim does not
  build, which is safe. Tested end to end with an alias written by hand
  (a `uint` read of an 8-byte global survives; a `ushort` read is
  refuted); the token reading itself needs Ghidra, and D0's next run is
  its test. D0's report now also names the imports no stub served and
  the kinds of fault, for C9.
- **EQ16 - The map from the claim's own names.** A decompiler names a
  global by its address: `DAT_140003010`, or `_DAT_140003010` where it
  reads it as another type; `g_140003010` is the habit of hand-written
  claims. *Done 4 December*: a variable of the claim so named, whose
  address falls in the binary's image and that the map does not name
  already, is matched to the binary's variable there, as `--variable`
  would match it (EQ7), and written into the certificate's map, so a
  replay takes it as given. AnghaBench's own names never take this form,
  and V0-E and R0-E pass the map by name: the smoke test's counts are
  unchanged.

- **EQ20 - A string argument is all but empty.** Found writing C8's
  tests, on both targets alike: an input buffer's first fill word is the
  fill's seed itself - 0, or 1 - so read as a string the buffer is empty
  or one byte long. A function that walks a string argument (`upper`,
  a tokenizer, a checksum to the NUL) is barely exercised, and a wrong
  claim about it survives: `*s -= 31` for `*s -= 32` survived on 32-bit
  and was "differs under one input fill only" on x86-64. Moving the fill
  changes what every measurement saw, so it is not changed in passing;
  it is the first item of the silence work (S, docs/roadmap.md), with
  V0-E and R0-E before and after.

## Order of work

1. This protocol. *Done.*
2. `elenchus/claims/`: building `K`, the certificate, `elenchus verify` and
   `elenchus replay`. *Done.*
3. V0-E and R0-E runners (`elenchus verify-v0e`, `verify-r0e`) and
   `experiments/smoke_equivalence.sh`. *Done; E6 found by their first run.*
4. V0-E on the full sample (40,000 files, about 6,800 functions judged) and
   R0-E; recorded below under "Measured".
5. E2's rule - an input on which `K` reads its own writable data is
   inconclusive. *Done, with tests of its own (V0-E cannot show its need);
   its cost on V0-E and R0-E is recorded under E2.*
6. EQ1, the inputs' missing small positives. *Done; recorded under EQ1.*
6a. EQ5 and EQ6, the silent claims: a fill a pointer can follow, the
   invented tier, returned pointers into the inputs. *Done; recorded under
   EQ5 and EQ6.*
6b. EQ7, the claim's variables matched to the binary's. *Done; recorded
   under EQ7.*
6c. EQ8, returned pointers read and doing nothing. *Done; recorded under
   EQ8.*
6d. The full sample again, and 50 survived mutants read by hand. *Done 3
   December; recorded under "The full sample (3 December)".* EQ10 came
   out of the reading and is done; the full sample was run once more with
   it, and passed.
6e. EQ12, unequal integer arguments. *Done; recorded under EQ12.* V0-E
   on the full sample at the release commit before v0.8.0: it failed, one
   true claim refuted, which gave EQ13.
6f. EQ13. *Done; recorded under EQ13.* V0-E on the full sample again,
   at 2fc5cc6: **PASS, 0 refuted in 6899 functions**, 0 errors, 0 crashes,
   33.3 minutes. Released as v0.8.0.
6g. EQ15, a decompiler's output as the claim: the dialects, and D0's
   runner. *Done; recorded under EQ15,* with D0's first run: 0 refuted,
   71 of 82 built claims survived, 96 claims did not build.
6h. EQ16, variables named by address, and the fixes D0's first run
   asked for. *Done; recorded under EQ15 and EQ16.* D0 again: 147 of 178
   claims built, 2 true ones refuted - EQ17.
6j. EQ18 and EQ19: the binary's callees, and `_DAT_` aliases. *Done;
   recorded under each.* D0 again (56ec307, the same 500 files, 4.6
   minutes): **0 refuted**, 0 errors; **176 of 178 claims built** (against
   157), 133 survived (11 on invented memory alone), 43 inconclusive. The
   two that did not build name `_union_552`, a type of Ghidra's program
   alone. The imports no stub served, two claims each: `tolower`, `rand`,
   `fopen`, `ftell`, `feof`, `_close`, `_vsnprintf`, `_vscprintf` - the
   start of C9's list. Q's faults were a NULL argument (97 inputs) or a
   pointer above user space (21): the binary's own behaviour on the
   inputs, not the decompiler's.
6i. EQ17, the library's calls kept as the binary's. *Done; recorded under
   EQ17.* D0 again (e53deec, the same 500 files, 4.6 minutes): **0
   refuted**, 0 errors; 157 of 178 claims built, 122 survived (9 on
   invented memory alone), 35 inconclusive. Of the 21 that did not build,
   14 are `_DAT_` names, 5 call a function the C does not define (E3), 2
   name a type that exists only in Ghidra's program.
7. The local GUI on top of certificates: function list, the two listings
   side by side, the verdict, and stepping through the refuting input.
8. The MCP server (`verify_claim`) and an example of use beside an RE agent.
