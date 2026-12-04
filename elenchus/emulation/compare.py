"""Turn two functions' behaviour into a verdict on the claim that they match.

The harness runs one function and records an Outcome. This compares the two
sides of a claim - Q against reference K - on the same inputs, and returns
one of three verdicts (docs/verifier.md): REFUTED if they disagree
reproducibly, SURVIVED if every input that could be judged agreed, or
INCONCLUSIVE if no input could be judged either way.

The whole design turns on one rule: never refute a true claim. So a
difference counts against the claim only when it is *real* - present in both
seeds - and every way two compilations of one function can differ without
being different functions is handled here or excluded:

- The return value is compared masked to the reference type's width, and not
  at all for a void return (risk 1).
- Each version is run twice, with two fill seeds for uninitialised memory. A
  return value or a written byte that changes between the seeds *within one
  version* depends on garbage that version read, and is excluded from the
  comparison for that input (risk 2). Only observations stable across both
  seeds are compared across the two versions.
- Pointer values are never compared; memory is compared by content, and a
  page written by one version but not the other, or written differently, is
  a real effect only if it is stable across seeds.
- A float return is compared by its bits; if a calibration later shows -O0
  and -O3 differ in the last bits, a tolerance goes here, recorded with the
  verdict (risk 6). For now bit-equality is the assumption, to be tested.
- Anything that stops a clean pair of runs - an unsupported instruction, an
  unstubbed import, an exhausted budget, a fault in one version - makes that
  input inconclusive, never refuted.

Comparing is pure given the harness's Outcomes, so it is tested on
hand-built Outcomes as well as end to end through the harness.
"""

from __future__ import annotations

import zlib
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from elenchus.emulation.abi import Placement
from elenchus.emulation.arch import X64, X86
from elenchus.emulation.census import changed_buffers, trace
from elenchus.emulation.harness import (
    GOLDEN,
    PAGE,
    Loader,
    Status,
    run,
)
from elenchus.emulation.stubs import LOCKS, STREAM_OUTPUT

# The two fill seeds. Different, both non-zero (zero means input memory, which
# is filled from the address alone); a value that depends on garbage will
# differ between them, a real one will not.
SEED_A = 0x1111_1111
SEED_B = 0x2222_2222

# The two input-buffer fills. A pointer argument's buffer is data we invented,
# and some functions - a hash finaliser given a context, a parser given a
# header - branch on it, taking a different path for different bytes. Running
# the whole comparison under two fills tells that apart: if a version writes
# different places under the two, its behaviour turns on data we made up, the
# claim cannot be judged on this input, and it is inconclusive (F24). Never
# refuted: a difference we caused is not the function's.
VARIANT_A = 0
VARIANT_B = 0xA5A5_A5A5


class Verdict(Enum):
    REFUTED = "refuted"
    SURVIVED = "survived"
    INCONCLUSIVE = "inconclusive"


@dataclass
class InputResult:
    """What one input vector settled, and why."""
    verdict: Verdict
    reason: str = ""                 # what disagreed, or why undecidable
    detail: dict = field(default_factory=dict)
    status: object = None            # the harness Status when inconclusive,
    #                                  carried exactly so the caller need not
    #                                  parse `reason`; None otherwise
    # How much a survival actually compared - its bytes, and whether a return.
    # Read by the census as a survival's mass, BSim's significance in our
    # terms; never by the verdict.
    compared_bytes: int = 0
    saw_return: bool = False
    # What else the agreement rested on (EQ8): a returned pointer whose
    # target both versions agree on, or both doing nothing at all.
    saw_pointer: bool = False
    saw_nothing: bool = False
    # Whether a run read memory only our invented data could address (F32):
    # agreement there is partly agreement on our own fill. It never decides
    # a verdict alone; see Comparison.invented_only (EQ5).
    invented: bool = False


@dataclass(frozen=True)
class SharedVariable:
    """A variable of the claim matched to one of the binary's (EQ7).

    Both are set to the same bytes before the call, as an input is, and
    their bytes after it are compared, as written memory is. k_b is its
    address in K's second build (E9), which lays variables out alike but
    is a separate image.
    """
    name: str
    size: int
    q: int
    k: int
    k_b: int
    element: int = 0       # element size; every element is set alike
    leaves: tuple = ()     # a structure's values, (offset, size), EQ9
    word: int = 8          # the binary's pointer width; the fill's word


# What the shared variables hold, by input: None is the fill; (value, step)
# sets every element of the j-th variable, in name order, to value + j *
# step. The fill alone makes two variables almost never equal, so
# `counter < limit` and `counter <= limit` would never part; small values,
# equal, rising and falling, are where such claims differ, as EQ1 found for
# arguments. Nine inputs (six, and EQ1's three) take the first nine.
VARIABLE_VALUES = (None, (0, 0), (0, 1), None, (1, 0), (1, -1), None,
                   (2, 1), (8, 0), (3, -1), (-1, 0))


def variable_fill(variable, variant: int, index: int = 0,
                  position: int = 0) -> bytes:
    """The bytes a shared variable starts with on one input: the same in
    both versions. A fill differs under the two input fills (F24) and is
    made of words that stay in user space when read as a pointer, like the
    rest of the fill. position is the variable's place in name order."""
    chosen = VARIABLE_VALUES[index % len(VARIABLE_VALUES)]
    if chosen is not None and variable.element:
        value, step = chosen
        width = variable.element
        number = (value + position * step) & ((1 << (8 * width)) - 1)
        element = number.to_bytes(width, "little")
        return (element * (variable.size // width + 1))[:variable.size]
    key = zlib.crc32(variable.name.encode()) ^ variant ^ index
    word = variable.word
    mask = X64.fill_mask if word == 8 else X86.fill_mask
    words = ((i * GOLDEN + key) & mask
             for i in range(variable.size // word + 1))
    filled = b"".join(w.to_bytes(word, "little") for w in words)[:variable.size]
    if chosen is not None and variable.leaves:
        # A structure: each member takes the value, its padding the fill,
        # which is the same in both versions and never compared (EQ9).
        value, step = chosen
        out = bytearray(filled)
        for offset, width in variable.leaves:
            number = (value + position * step) & ((1 << (8 * width)) - 1)
            out[offset:offset + width] = number.to_bytes(width, "little")
        return bytes(out)
    return filled


def _variables(shared, side: str, variant: int, index: int = 0) -> dict:
    """run()'s globals_in and globals_out for one side: q, k or k_b."""
    return {"globals_in": tuple((getattr(v, side),
                                 variable_fill(v, variant, index, j))
                                for j, v in enumerate(shared)),
            "globals_out": tuple((getattr(v, side), v.size) for v in shared)}


def _stable_elements(one, other, element, leaves=()) -> dict:
    """The bytes of a variable two seeds agree on, offset -> byte, an element
    at a time: an element with one byte that moved is garbage whole, as a
    store is (_garbage_bytes). A value is not half the function's answer.
    A structure goes by its leaves, and its padding is never kept (EQ9)."""
    chunks = (leaves if leaves else
              [(start, element or 1)
               for start in range(0, len(one), element or 1)])
    kept = {}
    for start, width in chunks:
        chunk = range(start, min(start + width, len(one)))
        if all(one[j] == other[j] for j in chunk):
            kept.update((j, one[j]) for j in chunk)
    return kept


def _variables_difference(q_a, q_b, k_a, k_b, shared, variant, index,
                          foreign):
    """(bytes compared, names that differ) over the shared variables.

    A byte counts only where each version's two seeds agree on it (F22),
    and only where at least one version changed it from what it was given:
    a variable nobody wrote agrees with itself, and that is not an
    observation (F34). An address into either image is not data (F35).
    """
    compared, differing = 0, []
    for i, variable in enumerate(shared):
        before = variable_fill(variable, variant, index, i)
        q, q_other, k, k_other = (o.globals[i] for o in (q_a, q_b, k_a, k_b))
        mine = _stable_elements(q, q_other, variable.element, variable.leaves)
        theirs = _stable_elements(k, k_other, variable.element,
                                  variable.leaves)
        common = {j for j in set(mine) & set(theirs)
                  if mine[j] != before[j] or theirs[j] != before[j]}
        if foreign:
            # Read for addresses in every run's whole bytes, not only the
            # stable ones: K's two builds are two images, so a pointer K
            # stores to its own string differs between its seeds in some
            # bytes and agrees in others, and the agreeing ones alone were
            # compared against Q's - a true claim refuted, as the image
            # bases fell (GetPrompt's `prompt = ""`, EQ13). Taking stable
            # bytes an element at a time, above, closes the same hole for a
            # value that is not an address.
            for run in (q, q_other, k, k_other):
                whole = dict(enumerate(run))
                common -= _foreign_pointer_bytes(whole, whole, foreign,
                                                 _arch(q_a).word)
        compared += len(common)
        if any(mine[j] != theirs[j] for j in common):
            differing.append(variable.name)
    return compared, differing


# How far a returned pointer into read-only data is read: a string literal
# or the start of a const table (EQ8).
POINTEE_LIMIT = 64


def _arch(outcome):
    """The address space a run (or a loader) laid out; a hand-built one, as
    tests make them, is x86-64's."""
    return getattr(outcome, "arch", X64)


def _variable_at(address, shared, side):
    """(name, offset) of the shared variable holding address, or None."""
    for variable in shared:
        start = getattr(variable, side)
        if start <= address < start + variable.size:
            return variable.name, address - start
    return None


def _pointer_target(q_a, q_b, k_a, k_b, shared):
    """What a returned pointer points at, when both versions can say.

    Returns (kind, Q's, K's) or None. kind is "null"; "variable", a shared
    variable and the offset into it, which the map makes the same object in
    both (EQ7); or "string", the bytes of read-only data through the first
    NUL. A string is only ever agreement: a const table without a NUL is
    read past its end, into whatever the build put next, so a difference
    there may not be the function's (EQ8).
    """
    if all(o.ret_int == 0 for o in (q_a, q_b, k_a, k_b)):
        return "null", 0, 0
    q = _variable_at(q_a.ret_int, shared, "q")
    k = _variable_at(k_a.ret_int, shared, "k")
    if (q is not None and k is not None
            and q == _variable_at(q_b.ret_int, shared, "q")
            and k == _variable_at(k_b.ret_int, shared, "k_b")):
        return "variable", q, k
    strings = [o.ret_pointee for o in (q_a, q_b, k_a, k_b)]
    if (all(t is not None and t.endswith(b"\0") for t in strings)
            and strings[0] == strings[1] and strings[2] == strings[3]):
        return "string", strings[0], strings[2]
    return None


def _did_nothing(outcome) -> bool:
    """Whether a run stored nothing outside its own stack, called nothing and
    read none of the variables it was watched on.

    Every store counts, compared or not: one into the image is not compared
    but is not nothing. A read of an unmatched variable means the nothing
    may be the variable's value, which we did not choose."""
    return (not outcome.calls and not outcome.calls_overflow
            and not outcome.stored and outcome.read_watched is None)


def _stable_return(a, b, placement: Placement):
    """The return value both seeds of one version agree on, or None.

    None means the return depended on the fill seed - garbage - so it cannot
    be compared. For a void return there is nothing to compare, which is not
    garbage: that is reported separately.
    """
    ret = placement.ret
    if ret.kind == "void":
        return "void"
    if ret.kind == "pointer":
        # A returned pointer into the input buffers is at the same address in
        # both versions - the harness put the buffers there - so where it
        # points is the function's answer and is compared, like an integer
        # (EQ6): `strchr` returning the third byte against the fifth is a
        # real difference. Every other returned pointer is an address that
        # differs between -O0 and -O3 (F18) and is never compared; that
        # includes the arena, whose addresses shift when -O3 drops a
        # malloc/free pair before the returned block is allocated.
        arch = _arch(a)
        if (a.ret_int == b.ret_int
                and arch.input_base <= a.ret_int < arch.arena_base):
            return ("buffer", a.ret_int - arch.input_base)
        return "pointer"
    if ret.kind == "float":
        # XMM0 is 128 bits; a float defines its low 32, a double its low 64.
        # -O0 and -O3 leave the upper bits however they happen to, so the
        # return is compared masked to the type's width, the float analogue of
        # masking RAX for a narrow integer (F21). Without this a float return
        # that agrees in value refutes on the undefined upper bits.
        mask = (1 << (ret.size * 8)) - 1
        if (a.ret_float_bits & mask) != (b.ret_float_bits & mask):
            return None
        return ("float", a.ret_float_bits & mask)
    masked_a = a.ret_int & ret.mask
    masked_b = b.ret_int & ret.mask
    if masked_a != masked_b:
        return None
    return ("int", masked_a)


def foreign_ranges(q_loader, k_loader):
    """The regions whose layout does not correspond between the two builds.

    Only two things sit at the same address in both versions: the input
    buffers and the arena, which the harness hands out itself. Everything
    else a pointer can point at is somewhere the two builds lay out
    differently - each binary's own image, and the stack, whose frames -O0
    and -O3 size differently. An address into one of those is not data and
    cannot be compared (F35).
    """
    return (
        (q_loader.base, q_loader.base + q_loader.size),
        (k_loader.base, k_loader.base + k_loader.size),
        (_arch(q_loader).stack_top - _arch(q_loader).stack_size,
         _arch(q_loader).stack_top),
    )


def _foreign_pointer_bytes(mine, theirs, ranges, word: int = 8) -> set:
    """The byte offsets holding an address the harness did not hand out.

    A function that writes a pointer to one of its own globals writes an
    address, and that address differs between -O0 and -O3 exactly as a
    global's does (F15) and a returned pointer's does (F18). The same is true
    of a pointer into the stack: zlib's `deflateInit` stores `s->strm = strm`,
    a back-pointer to the `z_stream` in its caller's frame, and -O0 and -O3
    place that frame differently, so one byte of the stored address differs
    and a true claim was refuted (F35).

    A pointer into an input buffer or the arena still compares: those are at
    the same address in both versions, which is what makes them comparable
    memory in the first place.

    Both versions' bytes are needed, because the value is only recognisable
    as a pointer when the eight bytes are all there - and they are checked
    unaligned as well, since a compiler is free to store one anywhere (F31).

    It is handed one page at a time, so an unaligned pointer straddling two
    pages - at offset 4089 or later - is whole on neither and is compared. An
    aligned one never straddles, 4096 being a multiple of 8. Not met in 3,000
    pairs; if a false refutation ever lands on such an offset, look here.
    """
    blanked = set()
    for start in sorted(set(mine) | set(theirs)):
        window = range(start, start + word)
        if not all(offset in mine and offset in theirs for offset in window):
            continue
        for content in (mine, theirs):
            value = int.from_bytes(bytes(content[o] for o in window), "little")
            if any(low <= value < high for low, high in ranges):
                blanked.update(window)
                break
    return blanked


def _touched(outcome) -> dict:
    """Which bytes of which pages a run actually wrote: page -> set of offsets.

    A recorded page holds 4096 bytes, but a function may have written four of
    them. The rest is the fill it never touched, and comparing that is
    comparing our own pattern - which is how -O0 zeroing a struct's padding
    while -O3 leaves it alone came out as the two functions disagreeing
    (F31).
    """
    touched = {}
    for address, size in outcome.write_ranges:
        for offset in range(address, address + size):
            page = offset & ~(PAGE - 1)
            if page in outcome.writes:
                touched.setdefault(page, set()).add(offset - page)
    return touched


def _garbage_bytes(a, b) -> dict:
    """The bytes one version could not settle on, page -> set of offsets.

    A byte that differs between the two seeds came from memory the function
    read but never wrote. And a *store* with any such byte in it is garbage
    whole: one machine instruction writes one value, so half of it being
    garbage makes the value garbage - which is what page-granular detection
    missed when an eight-byte store straddled a page and only its low half
    landed on the page that got dropped (F31).
    """
    garbage = {}
    for page, content in a.writes.items():
        other = b.writes.get(page)
        if other is None:
            garbage.setdefault(page, set()).update(range(PAGE))
            continue
        differing = {i for i in range(PAGE) if content[i] != other[i]}
        if differing:
            garbage.setdefault(page, set()).update(differing)
    for page in b.writes:
        if page not in a.writes:
            garbage.setdefault(page, set()).update(range(PAGE))

    # A store only half of which we can see is not judgeable at all.
    for outcome in (a, b):
        for address, size in outcome.partial_writes:
            for offset in range(address, address + size):
                garbage.setdefault(offset & ~(PAGE - 1), set()).add(
                    offset & (PAGE - 1))

    # Spread each tainted byte over the whole store that wrote it.
    for outcome in (a, b):
        for address, size in outcome.write_ranges:
            span = [(offset & ~(PAGE - 1), offset & (PAGE - 1))
                    for offset in range(address, address + size)]
            if any(within in garbage.get(page, ()) for page, within in span):
                for page, within in span:
                    garbage.setdefault(page, set()).add(within)
    return garbage


def _stable_writes(a, b):
    """What one version wrote and can stand behind, page -> {offset: byte}.

    Only bytes the function actually wrote, and only those the two seeds
    agreed on, byte by byte and store by store.
    """
    touched = _touched(a)
    garbage = _garbage_bytes(a, b)
    stable = {}
    for page, offsets in touched.items():
        content = a.writes[page]
        bad = garbage.get(page, ())
        kept = {offset: content[offset] for offset in offsets
                if offset not in bad}
        if kept:
            stable[page] = kept
    return stable


def _invented(*outcomes) -> bool:
    """Whether any run reached memory only our invented data could address.

    A page outside the input buffers and the arena is at an address the
    function computed from the bytes we made up, and what it reads there is
    our fill. A difference that follows from that is ours, not the
    functions' - so it cannot refute (F32). Agreement is unaffected: two
    builds agreeing, even while reading our pattern, is still two builds
    agreeing.
    """
    return any(getattr(outcome, "read_invented", False) for outcome in outcomes)


# Stream output is counted as one family rather than by name: a compiler
# rewrites one into another - GCC turns fprintf(f, "%s", s) into fputs(s, f)
# - and not every compiler alike, so across compilers the names differ where
# the count does not (F40).
STREAM = "stream output"


def _effects(outcome):
    """The calls a run made that a compiler can neither add nor remove.

    Locks by name, stream output as one count. Everything else - memcpy,
    strlen, malloc - a compiler can inline, invent or delete, and is left
    out (docs/verifier.md, risk 4 and F40). None if the list overflowed: a
    truncated multiset misleads as much as a truncated sequence.
    """
    if outcome.calls_overflow:
        return None
    counted = Counter()
    for name in outcome.calls:
        if name in LOCKS:
            counted[name] += 1
        elif name in STREAM_OUTPUT:
            counted[STREAM] += 1
    return tuple(sorted(counted.items()))


def _is_null(outcome):
    return outcome.ret_int == 0


def _effect_difference(q_a, q_b, k_a, k_b, placement: Placement,
                       variant=None, copies=frozenset()):
    """A difference in what the runs did beyond the memory they wrote, or None.

    Returns (reason, detail). An observation is compared only where each
    version's two seeds agree on it - one that moves with the seed came out
    of garbage (F22, F33). The caller asks only where no run read invented
    memory (F32), and both fills are asked (F24), so these pass the gates
    every other observation passes.
    """
    observed = [("calls a compiler cannot add or remove differ", _effects)]
    if placement.ret.kind == "pointer":
        # A returned pointer's value is never compared (F18); whether it was
        # null is the function's answer, not an address.
        observed.append(("a returned pointer is null in one version only",
                         _is_null))
    if variant is not None:
        # Which argument buffers hold something other than the fill we put
        # there - not which were written, since a compiler may drop a store
        # of the value already in place (F41). A by-value aggregate's copy
        # is the callee's own and is left out (F43).
        def changed(outcome):
            return tuple(sorted(changed_buffers(outcome, variant) - copies))
        observed.append(("a different set of argument buffers changed",
                         changed))
    for reason, read in observed:
        q, q_other, k, k_other = (read(o) for o in (q_a, q_b, k_a, k_b))
        if q is None or k is None or q != q_other or k != k_other:
            continue
        if q != k:
            return reason, {"Q": q, "K": k}
    return None


def _copies(placement: Placement, args, arch=None) -> frozenset:
    """The buffers that are copies of a by-value aggregate, by index.

    The placement marks the argument and the argument's value is its
    buffer's address; buffers sit a stride apart from the base, in the
    order input_vectors hands them out (F43).
    """
    arch = arch or X64
    return frozenset((value - arch.input_base) // arch.buffer_stride
                     for arg, value in zip(placement.args, args)
                     if getattr(arg, "by_reference", False))


def _judge(q_a, q_b, k_a, k_b, placement: Placement,
           foreign=(), effects: bool = True, variant=None,
           copies=frozenset(), variables=(), index=0) -> InputResult:
    """Compare the two versions on one input, each already run twice.

    `effects` False leaves out what the runs did beyond their memory - the
    second tier's setting, which only counts agreements (F40).
    """
    # Any run that did not complete makes the input inconclusive. Carry the
    # first non-completed status exactly, so the caller buckets on the enum
    # rather than on the wording of `reason`.
    for outcome, who in ((q_a, "Q"), (q_b, "Q"), (k_a, "K"), (k_b, "K")):
        if outcome.status is not Status.COMPLETED:
            return InputResult(Verdict.INCONCLUSIVE,
                               f"{who} {outcome.status.value}",
                               {"detail": outcome.detail},
                               status=outcome.status)

    invented = _invented(q_a, q_b, k_a, k_b)
    q_ret = _stable_return(q_a, q_b, placement)
    k_ret = _stable_return(k_a, k_b, placement)
    if q_ret is None or k_ret is None:
        # The return depended on the fill in at least one version, which is
        # proof that run read memory it never wrote. Garbage-dependence is a
        # property of the *run*, not of one output: what it wrote came out of
        # the same computation, so a difference there is no more the
        # functions' than the return was (F33). It cannot refute; agreement
        # still counts.
        ret_verdict = None
        invented = True
    elif q_ret != k_ret:
        if invented:
            return InputResult(Verdict.INCONCLUSIVE,
                               "differs, but a run read invented memory",
                               {"Q": q_ret, "K": k_ret})
        return InputResult(Verdict.REFUTED, "return value differs",
                           {"Q": q_ret, "K": k_ret})
    else:
        ret_verdict = "agree"

    q_writes = _stable_writes(q_a, q_b)
    k_writes = _stable_writes(k_a, k_b)
    # Only bytes *both* versions wrote and both could stand behind are
    # evidence. A byte one wrote and the other never touched is that other's
    # padding, and padding is indeterminate in C - comparing it made -O0
    # zeroing a struct disagree with -O3 leaving it alone (F31).
    differing = []
    compared_bytes = 0
    for page in set(q_writes) & set(k_writes):
        mine, theirs = q_writes[page], k_writes[page]
        shared = set(mine) & set(theirs)
        if foreign:
            shared -= _foreign_pointer_bytes(mine, theirs, foreign,
                                             _arch(q_a).word)
        compared_bytes += len(shared)
        if any(mine[offset] != theirs[offset] for offset in shared):
            differing.append(hex(page))
    if differing:
        if invented:
            return InputResult(Verdict.INCONCLUSIVE,
                               "differs, but a run read invented memory",
                               {"pages": differing})
        return InputResult(Verdict.REFUTED, "written memory differs",
                           {"pages": differing})

    if variables:
        seen, names = _variables_difference(
            q_a, q_b, k_a, k_b, variables,
            VARIANT_A if variant is None else variant, index, foreign)
        compared_bytes += seen
        if names:
            if invented:
                return InputResult(Verdict.INCONCLUSIVE,
                                   "differs, but a run read invented memory",
                                   {"variables": names})
            return InputResult(Verdict.REFUTED, "a shared variable differs",
                               {"variables": names})

    # What the runs did beyond the memory they wrote (F40). Only a refutation
    # is drawn from it. Where a run read invented memory the difference may
    # be ours and is passed over, so an agreement elsewhere still stands -
    # the asymmetry of F32 and F33.
    effect = None
    if effects:
        effect = None if invented else _effect_difference(
            q_a, q_b, k_a, k_b, placement, variant, copies)
    if effect is not None:
        reason, detail = effect
        return InputResult(Verdict.REFUTED, reason, detail)

    if ret_verdict is None and placement.ret.kind != "void":
        # Nothing could be compared: the return was garbage-dependent and no
        # memory was written. This input decides nothing.
        return InputResult(Verdict.INCONCLUSIVE, "return depended on the fill")

    # A returned pointer the map or read-only data lets us read (EQ8).
    saw_pointer = False
    accounted = placement.ret.kind == "void" or (
        ret_verdict == "agree" and isinstance(q_ret, tuple))
    if (placement.ret.kind == "pointer" and q_ret == "pointer"
            and k_ret == "pointer"):
        target = _pointer_target(q_a, q_b, k_a, k_b, variables)
        if target is not None:
            kind, q_target, k_target = target
            if q_target == k_target:
                saw_pointer = kind != "null"
                accounted = True
            elif kind == "variable":
                if invented:
                    return InputResult(Verdict.INCONCLUSIVE,
                                       "differs, but a run read invented memory",
                                       {"Q": q_target, "K": k_target})
                return InputResult(Verdict.REFUTED,
                                   "a returned pointer points at another variable",
                                   {"Q": list(q_target), "K": list(k_target)})
    # Both versions doing nothing at all is an observation when nothing else
    # is left to see: no store outside the stack, no call, and a return that
    # is void or agreed on. A pointer return we cannot read leaves room for
    # a difference, so it does not count (EQ8).
    saw_nothing = (accounted and compared_bytes == 0
                   and all(_did_nothing(o) for o in (q_a, q_b, k_a, k_b)))

    # A return that is never compared - void, or a pointer (F18) - is not an
    # observation. Neither is a page nobody wrote a comparable byte into. Two
    # functions that both did nothing we can see have not agreed on anything:
    # they have each declined to show us anything, which is what inconclusive
    # is for. Measured on deliberately wrong pairs, this was a sixth of the
    # ones the verifier called survived (F34).
    saw_return = (ret_verdict == "agree"
                  and isinstance(q_ret, tuple))
    if (not saw_return and compared_bytes == 0 and not saw_pointer
            and not saw_nothing):
        return InputResult(Verdict.INCONCLUSIVE,
                           "neither produced anything observable")

    return InputResult(Verdict.SURVIVED, "agreed on this input",
                       compared_bytes=compared_bytes, saw_return=saw_return,
                       saw_pointer=saw_pointer, saw_nothing=saw_nothing,
                       invented=invented)


@dataclass
class Comparison:
    """The verdict on a claim, and the per-input results behind it."""
    verdict: Verdict
    inputs: list = field(default_factory=list)   # InputResult per vector
    refuting_input: int | None = None            # index of the first refutation
    max_instructions: int = 0                    # the longest run behind it,
    #                                              so V0 can see where the real
    #                                              budget sits
    # The second tier (docs/verifier.md): agreements seen on paths reached by
    # forcing a branch. Such a path is infeasible, so it can corroborate but
    # never refute, and a survival that rests only on it is weaker and says so.
    forced_attempts: int = 0
    forced_agreements: int = 0
    forced_only: bool = False
    # Survived, but every input that agreed had a run read memory only our
    # invented data could address (F32). Like forced_only, weaker, and said
    # so: on V0-E and R0-E's first 5000 files such survivals were 3.4% of
    # true claims and 2.2% of false neighbours - barely evidence - where the
    # others were 32.3% against 6.0% (EQ5).
    invented_only: bool = False
    # Per input, per input fill, the census's trace of the four first-tier
    # runs (Q seed A, Q seed B, K seed A, K seed B). Never compared.
    traces: list = field(default_factory=list)
    # What the binary's function did to look at its process and machine,
    # over every input's first run (world.Observation). Never compared.
    q_observations: tuple = ()


def _combine_variants(per_variant) -> InputResult:
    """One verdict for an input from its judgement under both fills.

    The rule is asymmetric, like everything else here:

    - Both fills refuted: the difference is there whatever we put in the
      buffers, so it is the functions' own. REFUTED.
    - One refuted, the other did not: the difference turns on bytes we
      invented, so the claim cannot be judged on this input. INCONCLUSIVE,
      never refuted - a difference we caused is not evidence.
    - Neither refuted and at least one survived: SURVIVED.
    - Neither could be judged: INCONCLUSIVE, carrying the first reason.
    """
    verdicts = [r.verdict for r in per_variant]
    if all(v is Verdict.REFUTED for v in verdicts):
        return per_variant[0]
    if any(v is Verdict.REFUTED for v in verdicts):
        refuting = next(r for r in per_variant if r.verdict is Verdict.REFUTED)
        return InputResult(Verdict.INCONCLUSIVE,
                           "differs under one input fill only",
                           refuting.detail)
    if any(v is Verdict.SURVIVED for v in verdicts):
        return next(r for r in per_variant if r.verdict is Verdict.SURVIVED)
    return per_variant[0]


# What the second tier is allowed to spend, measured rather than chosen
# (F29). Each attempt costs four runs, and each input two recording runs on
# top, so a pair the first tier could not judge costs
# FORCED_INPUTS * (2 + 4 * FORCED_ATTEMPTS) runs. Scanned over 150 pairs:
#
#   attempts  1 -> 4.0% forced agreement, 2 -> 5.3%, 4 -> 5.3%
#   inputs    1 -> 5.3%,                  2 -> 5.3%, 6 -> 5.3%
#
# Two attempts is where the gain stops. And the number of inputs changes it
# not at all: if forcing is going to work on a pair, it works on the first
# input, and the other five only cost time - 477 s against 319 s for exactly
# the same result. The first version spent 6 inputs and 4 attempts, and the
# 500-pair run took 27 minutes, nineteen of them in the kernel mapping images
# for runs that changed nothing.
FORCED_ATTEMPTS = 2
FORCED_INPUTS = 1


OWN_DATA = "K read its own variables"


def _without(ranges, shared, side: str) -> tuple:
    """ranges with every shared variable's bytes on one side taken out."""
    holes = sorted((getattr(v, side), getattr(v, side) + v.size)
                   for v in shared)
    pieces = []
    for start, end in ranges:
        at = start
        for low, high in holes:
            if high <= at or low >= end:
                continue
            if low > at:
                pieces.append((at, low))
            at = max(at, high)
        if at < end:
            pieces.append((at, end))
    return tuple(pieces)


def _own_data_read(k_a, k_b):
    """An inconclusive result if either K run read its own .data or .bss (E2)."""
    for r in (k_a, k_b):
        if r.read_watched is not None:
            return InputResult(Verdict.INCONCLUSIVE, OWN_DATA,
                               {"address": r.read_watched})
    return None


def _forced_agreement(q_loader, q_address, k_loader, k_address, placement,
                      args, budget, stub_resolver, q_prepare, k_prepare,
                      foreign, seed, k_watch=(), shared=()) -> tuple[int, int]:
    """Run both versions with corresponding branches forced, and count.

    Returns (attempts, agreements). A difference here is discarded: the path
    does not exist for any real input, so a difference on it is not the
    functions' and cannot refute. An agreement is evidence, collected from
    code the first tier could not reach.
    """
    from elenchus.emulation.forced import corresponding_flips

    q_vars = _variables(shared, "q", VARIANT_A)
    k_vars = _variables(shared, "k", VARIANT_A)

    def record(loader, address, prepare, variables):
        return run(loader, address, placement, args, seed=SEED_A,
                   budget=budget, stub_resolver=stub_resolver,
                   input_variant=VARIANT_A, prepare=prepare,
                   record_predicates=True, **variables)

    q_seen = record(q_loader, q_address, q_prepare, q_vars)
    k_seen = record(k_loader, k_address, k_prepare, k_vars)

    attempts = agreements = 0
    for q_force, k_force in corresponding_flips(
            q_seen.predicates, k_seen.predicates, FORCED_ATTEMPTS, seed):
        attempts += 1
        runs = [
            run(loader, address, placement, args, seed=run_seed, budget=budget,
                stub_resolver=stub_resolver, input_variant=variant,
                prepare=prepare, force=force, watch_reads=watch, **variables)
            for loader, address, prepare, force, watch, variables in (
                (q_loader, q_address, q_prepare, q_force, (), q_vars),
                (k_loader, k_address, k_prepare, k_force, k_watch, k_vars))
            for run_seed in (SEED_A, SEED_B)
            for variant in (VARIANT_A,)
        ]
        if _own_data_read(runs[2], runs[3]) is not None:
            continue
        judged = _judge(runs[0], runs[1], runs[2], runs[3], placement,
                        foreign, effects=False, variables=shared)
        if judged.verdict is Verdict.SURVIVED:
            agreements += 1
    return attempts, agreements


def compare(*args, **kwargs) -> Comparison:
    """_compare, and what Q was seen doing on the way (world.py)."""
    seen: dict = {}
    result = _compare(*args, seen=seen, **kwargs)
    result.q_observations = tuple(seen.values())
    return result


def _gather(seen: dict, outcome) -> None:
    for o in outcome.observations:
        key = (o.address, o.what)
        if key not in seen or seen[key].count < o.count:
            seen[key] = o


def _compare(q_loader: Loader, q_address: int,
            k_loader: Loader, k_address: int,
            placement: Placement, input_vectors,
            budget: int = 5_000_000, stub_resolver=None,
            q_prepare=None, k_prepare=None,
            force_when_unjudged: bool = True,
            forcing_seed: int = 1,
            k_at_seed_b: tuple | None = None,
            k_own_data: bool = False,
            shared: tuple = (),
            weak: frozenset = frozenset(),
            seen: dict | None = None) -> Comparison:
    """Test whether Q behaves as K across the given inputs.

    Each side is run twice per input, at SEED_A and SEED_B, so a
    garbage-dependent observation can be told from a real one. The first
    input that refutes ends the comparison (there is no stronger evidence
    than one counterexample); with no refutation, the verdict is SURVIVED if
    at least one input was judged and INCONCLUSIVE if none could be.

    stub_resolver serves the two sides' import calls; both sides get the same
    resolver, so a claim is judged against one set of stubs. Passed None -
    the default - every import is inconclusive, which is layer A of V0.

    k_at_seed_b, if given, is a second build of K as (loader, address), run
    in K's place at SEED_B in the first tier. An equivalence claim's K is
    built twice, its uninitialised locals filled with zeros for SEED_A and
    with a pattern for SEED_B (docs/equivalence.md, E9), so behaviour that
    rests on a local never written moves with the seed and is not held
    against the claim (F33). Left out, K is run at both seeds, as always.

    k_own_data, if set, watches K's reads of its own variables (.data and
    .bss). An input on which K read one is inconclusive: an equivalence
    claim's variables are the claim's, holding what its author wrote, while
    the binary's hold whatever its program put there (docs/equivalence.md,
    E2). An agreement on a forced path counts only if K read none either.
    Left unset, nothing is watched, as always.

    shared, SharedVariables, are the claim's variables matched to the
    binary's (EQ7): set alike before the call and compared after it, and
    taken out of what k_own_data watches, since their value is no longer
    unknown.

    weak are the indices of inputs whose agreement adds to a survival but
    cannot make one: a survival needs an agreement elsewhere, and the
    forced tier runs as if they had not agreed (EQ11's NULL vectors).
    """
    k_b_loader, k_b_address = k_at_seed_b or (k_loader, k_address)
    # The regions the two builds lay out differently, so a written pointer
    # into any of them is recognised as an address rather than compared as
    # data (F23, F35).
    foreign = foreign_ranges(q_loader, k_loader)
    if k_b_loader is not k_loader:
        foreign += ((k_b_loader.base, k_b_loader.base + k_b_loader.size),)
    k_watch = _without(k_loader.data_ranges, shared, "k") if k_own_data else ()
    # Q's own unmatched variables are watched too, though reading them is
    # Q's right: a run that did so did not do nothing, it did nothing given
    # values we never set, and is not credited with doing nothing (EQ8).
    q_watch = (_without(q_loader.data_ranges, shared, "q")
               if k_own_data else ())
    k_b_watch = (_without(k_b_loader.data_ranges, shared, "k_b")
                 if k_own_data else ())
    results = []
    traces = []
    judged_any = False
    invented_any = False
    peak = 0
    for index, args in enumerate(input_vectors):
        # Each input is judged twice, once per input-buffer fill. A refutation
        # counts only if both fills refute: a difference that appears under
        # one fill and not the other came from the bytes we invented, not from
        # the functions (F24).
        per_variant = []
        variant_traces = []
        copies = _copies(placement, args, _arch(q_loader))
        for variant in (VARIANT_A, VARIANT_B):
            runs = [
                run(loader, address, placement, args, seed=seed, budget=budget,
                    stub_resolver=stub_resolver, input_variant=variant,
                    prepare=prepare, watch_reads=watch,
                    read_return=(POINTEE_LIMIT
                                 if placement.ret.kind == "pointer" else 0),
                    **_variables(shared, side, variant, index))
                for loader, address, prepare, seed, watch, side in (
                    (q_loader, q_address, q_prepare, SEED_A, q_watch, "q"),
                    (q_loader, q_address, q_prepare, SEED_B, q_watch, "q"),
                    (k_loader, k_address, k_prepare, SEED_A, k_watch, "k"),
                    (k_b_loader, k_b_address, k_prepare, SEED_B, k_b_watch,
                     "k_b"))
            ]
            q_a, q_b, k_a, k_b = runs[0], runs[1], runs[2], runs[3]
            if seen is not None:
                _gather(seen, q_a)
            peak = max(peak, *(r.instructions for r in runs))
            # What the census keeps of these four runs; never compared. A
            # return that moved with the seed taints the whole input for the
            # verdict (F33), so the census is told, and measures only what a
            # rule behind the verifier's own gates could see.
            garbage = (_stable_return(q_a, q_b, placement) is None
                       or _stable_return(k_a, k_b, placement) is None)
            variant_traces.append(tuple(
                trace(r, run_seed, variant, garbage_return=garbage)
                for r, run_seed in zip(runs, (SEED_A, SEED_B, SEED_A, SEED_B))))
            own = _own_data_read(k_a, k_b)
            per_variant.append(
                own if own is not None else
                _judge(q_a, q_b, k_a, k_b, placement, foreign,
                       variant=variant, copies=copies, variables=shared,
                       index=index))

        result = _combine_variants(per_variant)
        results.append(result)
        traces.append(tuple(variant_traces))
        if result.verdict is Verdict.REFUTED:
            return Comparison(Verdict.REFUTED, results, refuting_input=index,
                              max_instructions=peak, traces=traces)
        if result.verdict is Verdict.SURVIVED and index not in weak:
            if result.invented:
                invented_any = True
            else:
                judged_any = True

    if judged_any:
        return Comparison(Verdict.SURVIVED, results, max_instructions=peak,
                          traces=traces)
    if invented_any:
        return Comparison(Verdict.SURVIVED, results, max_instructions=peak,
                          invented_only=True, traces=traces)

    # The first tier could judge nothing: the function faulted on the data we
    # invented, or ran out of budget in a loop that data sent it round, or
    # refused to work at all on a context it did not build. That is where the
    # unjudged pairs are, and it is what the second tier is for - run it again
    # with a branch forced, and count the agreements (docs/verifier.md).
    attempts = agreements = 0
    for args in (input_vectors[:FORCED_INPUTS] if force_when_unjudged else ()):
        made, agreed = _forced_agreement(
            q_loader, q_address, k_loader, k_address, placement, args, budget,
            stub_resolver, q_prepare, k_prepare, foreign, forcing_seed,
            k_watch, shared)
        attempts += made
        agreements += agreed
        if agreements:
            break              # one corroborated input is enough to report

    if agreements:
        # Survived, but only on paths no real input takes. Weaker than a
        # feasible survival, and the flag is how a caller says so rather than
        # quietly treating the two as the same thing.
        return Comparison(Verdict.SURVIVED, results, max_instructions=peak,
                          forced_attempts=attempts,
                          forced_agreements=agreements, forced_only=True,
                          traces=traces)
    return Comparison(Verdict.INCONCLUSIVE, results, max_instructions=peak,
                      forced_attempts=attempts, traces=traces)
