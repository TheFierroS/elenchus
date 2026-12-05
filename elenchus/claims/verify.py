"""Testing an equivalence claim, and the certificate that records it.

docs/equivalence.md ("Verdicts and the certificate"). A claim says the
function at `address` in `binary` behaves as `function` in `source`. This
module builds K from the source (reference.py), runs Q and K side by side
through the unchanged verifier (elenchus.emulation.compare), and writes
everything that decided the verdict into a certificate: a plain JSON-ready
dict that is also the contract of the CLI, the GUI and the MCP server.

Every outcome is a certificate, including the ones that test nothing: a
claim that does not build, or whose signature the verifier declines, is
*inconclusive* with its reason, never an exception and never refuted.
Exceptions are kept for what is not a claim at all: a binary that is not
there, an address outside it.

The certificate holds no wall-clock time, so the same claim tested twice
gives the same certificate, byte for byte; that is what replay checks.
"""

import functools
import hashlib
import os
import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from elenchus import targets
from elenchus.claims import dialects
from elenchus.claims.reference import (
    DEFAULT_LEVEL,
    FILLS,
    UNIT,
    ClaimDoesNotBuild,
    build_reference,
    k_flags,
)
from elenchus.db import code_version

SCHEMA = "elenchus.certificate/1"

# E6 (docs/equivalence.md): K traps where the claim's own C is undefined.
UB_REASON = "the claim's code has undefined behaviour on this input"
# E2: K read a variable of its own, whose value in the binary is unknown.
OWN_DATA_REASON = ("the claim reads a variable of its own, "
                   "whose value in the binary is unknown")
KIND = "equivalence"
TARGET = targets.DEFAULT     # the only target v1 implements (elenchus/targets)

DEFAULT_SEED = 0
DEFAULT_BUDGET = 5_000       # instructions per run, as V0 and R0 measured it
# What a claim gets when every input ran out of DEFAULT_BUDGET and a probe
# shows both versions finish within this (M2). A decoder, a key check, a
# walk of a DLL's 1600 export names hashing each - real code - takes 10^5
# instructions, twenty times what the corpus's functions do; a loop that
# never ends is told from one by a probe of a single input, so silence
# costs two runs more, not a comparison more.
ESCALATED_BUDGET = 1_000_000
DEFAULT_INPUTS = 6
# EQ1 (docs/equivalence.md): after the ordinary vectors, one each in which
# every integer parameter is 2, 3 and 8 - a loop of two, an odd count, a
# word's bytes. The ordinary vectors are unchanged.
SMALL_INTS = (2, 3, 8)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@functools.lru_cache(maxsize=16)
def _loader(path: str, size: int, mtime_ns: int, target: str):
    return targets.get(target).load(path)


def loader(path, target: str = TARGET):
    """A binary's Loader, built once per process for as long as the file stays.

    V0-E tests five claims per function against six distinct DLLs, and
    loading each anew was a fifth of its time. A Loader is read only after
    it is built (the identity verifier's V0 and R0 cache theirs the same
    way), so sharing it changes nothing a run sees.
    """
    stat = os.stat(path)
    return _loader(str(path), stat.st_size, stat.st_mtime_ns, target)


def _elenchus_version() -> str:
    try:
        return package_version("elenchus")
    except PackageNotFoundError:
        return "unknown"


def _plain(value):
    """A detail value as JSON can hold it: tuples become lists, enums values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "value") and not isinstance(value, (int, float, str)):
        return value.value
    return value


def _reason(result) -> str:
    """The input's reason, in the claim's terms where a rule decided it."""
    from elenchus.emulation.compare import OWN_DATA
    from elenchus.emulation.harness import UB_TRAP

    if result.reason == OWN_DATA:
        return OWN_DATA_REASON

    detail = result.detail.get("detail") if isinstance(result.detail, dict) else None
    if (result.reason == "K fault" and isinstance(detail, str)
            and detail.startswith(UB_TRAP)):
        return UB_REASON
    return result.reason


def _input_record(index, args, result) -> dict:
    return {
        "input": index,
        "args": list(args),
        "verdict": result.verdict.value,
        "reason": _reason(result),
        "detail": _plain(result.detail),
        "compared_bytes": result.compared_bytes,
        "saw_return": result.saw_return,
    }


def _address_of(target) -> int:
    return target[0] if isinstance(target, tuple) else int(target)


def _record_variables(certificate, variables) -> None:
    certificate["claim"]["variables"] = {
        name: {"address": f"{_address_of(target):#x}",
               "size": target[1] if isinstance(target, tuple) else None}
        for name, target in sorted(variables.items())}


# DAT_140003010 (Ghidra), _DAT_140003010 (Ghidra, read as another type),
# g_140003010: the name says the address.
_ADDRESS_NAME = re.compile(r"_?(?:DAT|g)_([0-9A-Fa-f]{6,16})")


def variables_named_by_address(claim_variables, variables, q_loader) -> dict:
    """The claim's variables whose names give an address in the binary's
    image, and that the map does not already name: {name: address}.

    The roadmap's item 6. An analyst pastes a decompiler's function with
    its globals declared, and the names are the map; nothing to type."""
    given = variables or {}
    found = {}
    for name in claim_variables:
        m = _ADDRESS_NAME.fullmatch(name)
        if m is None or name in given:
            continue
        address = int(m.group(1), 16)
        if q_loader.base <= address < q_loader.base + q_loader.size:
            found[name] = address
    return found


def shared_variables(variables, k_path, k_b_path,
                     target: str = TARGET) -> tuple:
    """The claim's variables matched to the binary's, as SharedVariables.

    A variable is shared only if the claim defines it with a known size,
    every byte of it a value (GlobalVariable.plain: a structure's padding
    could differ between two correct builds), it is in both builds of K,
    and the binary's size, when given, is the same.
    """
    from elenchus.emulation.compare import SharedVariable

    if not variables:
        return ()
    word = targets.get(target).arch.word
    mine = targets.get(target).variables(k_path, UNIT)
    mine_b = targets.get(target).variables(k_b_path, UNIT)
    shared = []
    for name, target in sorted(variables.items()):
        k, k_b = mine.get(name), mine_b.get(name)
        if (k is None or k_b is None or not k.plain or k.size != k_b.size
                or k.leaves != k_b.leaves):
            continue
        if isinstance(target, tuple) and target[1] != k.size:
            continue
        shared.append(SharedVariable(name, k.size, _address_of(target),
                                     k.address, k_b.address, k.element,
                                     k.leaves, word))
    return tuple(shared)


NULL_ONLY_REASON = "agreed only where a pointer argument was NULL"


def _null_only(result, vectors, null_vectors) -> bool:
    """Whether every input that agreed had a NULL pointer argument (EQ11),
    which compare does not count as a survival on its own (weak).

    Measured on the first 5000 files, counting such agreements as a
    survival let 10 more neighbours survive - functions alike only in
    returning an error for NULL - and the likelihood ratio fell 12.5 ->
    10.2. A forced-path survival is judged by its own tier."""
    if result.forced_only or not null_vectors:
        return False
    agreed = [i for i, r in enumerate(result.inputs)
              if r.verdict.value == "survived"]
    return bool(agreed) and all(vectors[i] in null_vectors for i in agreed)


def repeated_for_variables(vectors: list, wanted: int) -> list:
    """The input vectors, repeated in turn until there are wanted of them.

    A function whose parameters are all pointers, or that has none, gets one
    vector: its arguments are the same buffers every time. With shared
    variables that left them one set of values, the fill, so `x < limit`
    against `x <= limit` never met an equal pair. Each input sets the shared
    variables by its place in the list (VARIABLE_VALUES), so a repeated
    vector is a new input (EQ10). Read by hand, 3 of the 50 survived
    mutants of the full R0-E were wrong claims let through this way.
    """
    if not vectors:
        return vectors
    out = list(vectors)
    while len(out) < wanted:
        out.append(list(vectors[len(out) % len(vectors)]))
    return out


def _built_strings(q_loader, address, place, args, stubs, budget) -> tuple:
    """What the binary's function builds on the first input, both seeds
    agreeing (strings.agreed)."""
    from elenchus.emulation.harness import run
    from elenchus.emulation.strings import agreed
    def built(seed):
        return run(q_loader, address, place, args, seed=seed, budget=budget,
                   stub_resolver=stubs).strings
    first = built(1)
    # Most functions build none: the second seed is asked only when the
    # first found some.
    return agreed(first, built(2)) if first else ()


def _string(built, arch) -> dict:
    from elenchus.emulation.strings import region
    return {"text": built.text, "address": f"{built.address:#x}",
            "writer": f"{built.writer:#x}", "wide": built.wide,
            "where": region(arch, built.address), "wiped": built.wiped,
            "passed_to": built.passed_to}


def _ran_out(result) -> bool:
    """Whether no input was judged on its own path, and some ran out of
    budget. A survival on forced paths alone counts as unjudged here: it
    is the second tier's weaker evidence (docs/verifier.md), and the real
    path, run to its end, is better - in the test that found this, a wrong
    claim survived on a forced exit from the loop it never finished."""
    from elenchus.emulation.harness import Status
    if result.verdict.value == "refuted":
        return False
    if any(r.verdict.value == "survived" for r in result.inputs):
        return False
    return any(r.status is Status.BUDGET_EXHAUSTED for r in result.inputs)


def _finishes(q_loader, q_address, k_loader, k_address, place, args,
              stubs) -> bool:
    """Whether both versions finish one input within ESCALATED_BUDGET."""
    from elenchus.emulation.harness import Status, run
    for image, at in ((q_loader, q_address), (k_loader, k_address)):
        outcome = run(image, at, place, args, budget=ESCALATED_BUDGET,
                      stub_resolver=stubs)
        if outcome.status is Status.BUDGET_EXHAUSTED or \
                outcome.status is Status.TIMED_OUT:
            return False
    return True


def verify_equivalence(binary, address: int, source: str, function: str, *,
                       level: str = DEFAULT_LEVEL, seed: int = DEFAULT_SEED,
                       budget: int = DEFAULT_BUDGET,
                       inputs: int = DEFAULT_INPUTS, cache=None,
                       variables: dict | None = None,
                       target: str = TARGET, mixed: bool = True,
                       nulls: bool = True,
                       dialect: str = dialects.DEFAULT,
                       escalate: bool = True) -> dict:
    """Test the claim and return its certificate.

    variables maps a variable of the claim, by name, to the address of the
    binary's variable it stands for - an int, or (address, size) when the
    binary's size is known and must match (docs/equivalence.md, EQ7). A
    matched variable is an input both versions share; one left unmatched
    keeps E2's rule.

    target names the kind of binary (elenchus/targets); an unknown name
    raises UnknownTarget before anything is built.

    dialect is the C the claim is written in (elenchus/claims/dialects,
    EQ15): "c", or a decompiler's - "ghidra", "hexrays" - so its output
    is a claim as it stands. An unknown name raises UnknownDialect, also
    before anything is built.
    """
    kind = targets.get(target)
    dialects.header(dialect)                  # UnknownDialect, before any work

    from elenchus.emulation import world
    from elenchus.emulation.abi import Undecidable
    from elenchus.emulation.compare import compare
    from elenchus.emulation.harness import WORLD, Elsewhere, WithCallees
    from elenchus.emulation.inputs import input_vectors

    binary = Path(binary)
    if not binary.is_file():
        raise FileNotFoundError(f"no binary at {binary}")
    q_loader = loader(binary, kind.name)
    if q_loader.arch is not kind.arch:
        raise ValueError(
            f"{binary.name} is {q_loader.arch.bits}-bit; the target "
            f"{kind.name} is {kind.arch.bits}-bit "
            f"(--target {targets.for_binary(binary)})")
    if not q_loader.base <= address < q_loader.base + q_loader.size:
        raise ValueError(
            f"address {address:#x} is outside the image "
            f"({q_loader.base:#x}-{q_loader.base + q_loader.size:#x})")

    certificate = {
        "schema": SCHEMA,
        "kind": KIND,
        "target": kind.name,
        "verdict": None,
        "reason": None,
        "claim": {
            "binary": {"name": binary.name, "sha256": sha256_file(binary)},
            "address": f"{address:#x}",
            "function": function,
            "source": source,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "signature": None,
        },
        "reference": {"level": level,
                      "flags": list(k_flags(kind.name)
                                    + dialects.FLAGS[dialect]),
                      "compiler": None,
                      "toolchain": None, "key": None, "fills": None,
                      "key_seed_b": None},
        "experiment": {"seed": seed, "budget": budget, "inputs": inputs,
                       "small": list(SMALL_INTS)},
        "results": [],
        "refutation": None,
        "survival": None,
        "elenchus": {"version": _elenchus_version(), "commit": code_version()},
    }
    if mixed:
        # Written only when on, so a certificate from before EQ12 replays
        # with the inputs it was judged on.
        certificate["experiment"]["mixed"] = True
    if nulls:
        certificate["experiment"]["nulls"] = True          # EQ11, likewise
    if dialect != dialects.DEFAULT:
        # Written only when not plain C, so every certificate from before
        # EQ15 replays unchanged; the dialect is how the claim is read.
        certificate["claim"]["dialect"] = dialect
    if variables:
        # Written only when given, so a certificate without them replays
        # unchanged; the map is part of the claim, not of the experiment.
        _record_variables(certificate, variables)

    def inconclusive(reason, **extra):
        certificate.update(verdict="inconclusive", reason=reason, **extra)
        return certificate

    try:
        # K twice, its unwritten locals zeroed for SEED_A and patterned for
        # SEED_B (E9); the same source, so the same function and signature.
        k = build_reference(source, function, level=level, cache=cache,
                            fill=FILLS[0], dialect=dialect, target=kind.name)
        k_b = build_reference(source, function, level=level, cache=cache,
                              fill=FILLS[1], dialect=dialect, target=kind.name)
    except ClaimDoesNotBuild as e:
        return inconclusive(e.reason, build_log=e.log)
    certificate["claim"]["signature"] = k.signature
    certificate["reference"].update(compiler=k.toolchain.compiler,
                                    toolchain=k.toolchain.version, key=k.key,
                                    fills=list(FILLS), key_seed_b=k_b.key)

    if k.abi is None:
        return inconclusive("the signature has a type the verifier cannot place")
    try:
        place = kind.placement(k.abi)
    except Undecidable as e:
        return inconclusive(f"the verifier declines this signature: {e}")
    k_loader, k_b_loader = loader(k.path, kind.name), loader(k_b.path, kind.name)
    for image in (q_loader, k_loader, k_b_loader):
        if kind.arch.clashes(image.base, image.size):
            # Never run over memory the run lays out for itself.
            return inconclusive("an image overlaps the memory the verifier "
                                "lays out for the run")

    # A variable the claim names by the binary's address - DAT_140003010,
    # as a decompiler names it - is that variable, unless the map says
    # otherwise. Written into the map, so a replay takes it as given.
    named = variables_named_by_address(kind.variables(k.path, UNIT),
                                       variables, q_loader)
    if named:
        variables = {**named, **(variables or {})}
        _record_variables(certificate, variables)
    # The binary's functions the claim calls by address (EQ18): K's runs
    # map the binary beside K, so K calls them as the binary does.
    called = dialects.callees(source, dialect, function)
    if called:
        outside = sorted(n for n, a in called.items()
                         if not q_loader.base <= a < q_loader.base + q_loader.size)
        if outside:
            return inconclusive(f"the claim calls {', '.join(outside)}, "
                                "which is outside the binary")
        try:
            k_loader = WithCallees(k_loader, q_loader)
            k_b_loader = WithCallees(k_b_loader, q_loader)
        except ValueError as e:
            return inconclusive(str(e))
        certificate["reference"]["callees"] = {
            n: f"{a:#x}" for n, a in sorted(called.items())}
    else:
        # K's runs are the binary's process too (M2.1): its image beside
        # K's, its base where the PEB and the module list say the program
        # is - so a function that looks at where it was loaded, or at its
        # own headers or code, is compared, not excused. Where the two
        # images overlap, K's run is its own process, and such a look is
        # weak instead.
        try:
            k_loader = WithCallees(k_loader, q_loader)
            k_b_loader = WithCallees(k_b_loader, q_loader)
        except ValueError:
            k_loader, k_b_loader = Elsewhere(k_loader), Elsewhere(k_b_loader)

    shared = shared_variables(variables, k.path, k_b.path, kind.name)
    if shared:
        certificate["reference"]["shared"] = [v.name for v in shared]
    vectors = input_vectors(k.abi, count=inputs, seed=seed, small=SMALL_INTS,
                            mixed=mixed, arch=kind.arch)
    if shared:
        vectors = repeated_for_variables(vectors, inputs + len(SMALL_INTS))
    # The vectors with a NULL pointer (EQ11) come after all the others, the
    # repeats of EQ10 included, so they take no input's place. They may
    # refute, and may add to a survival, but never make one alone - many
    # functions answer NULL the same way, an error code, whatever else they
    # do.
    null_vectors = []
    if nulls:
        null_vectors = [v for v in input_vectors(
            k.abi, count=inputs, seed=seed, small=SMALL_INTS, mixed=mixed,
            nulls=True, arch=kind.arch) if v not in vectors]
        vectors = vectors + null_vectors
    def judged(at_budget):
        return compare(q_loader, address, k_loader, k.address,
                       place, vectors, budget=at_budget, stub_resolver=kind.stubs,
                       k_at_seed_b=(k_b_loader, k_b.address),
                       k_own_data=True, shared=shared,
                       weak=frozenset(i for i, v in enumerate(vectors)
                                      if v in null_vectors))

    result = judged(budget)

    if escalate and budget < ESCALATED_BUDGET and _ran_out(result) and \
            _finishes(q_loader, address, k_loader, k.address, place,
                      vectors[0], kind.stubs):
        # Every input ran out of budget, and with more both versions
        # finish: the claim is judged with more, and the certificate says
        # how much, so a replay runs it so at once.
        budget = ESCALATED_BUDGET
        certificate["experiment"]["budget"] = budget
        result = judged(budget)

    # The other worlds (M3): where the binary's function looked for a
    # debugger, at the clock or at the CPU, the claim is judged on those
    # machines too. A decompiler that dropped the check's branch writes a
    # claim that agrees on a clean machine and differs on a debugged one -
    # a real difference, refuted, and the certificate names the world.
    worlds = world.worth(result.q_observations) \
        if result.verdict.value != "refuted" else ()
    if worlds:
        certificate["experiment"]["worlds"] = list(worlds)
        for name in worlds:
            token = WORLD.set(name)
            try:
                there = judged(budget)
            finally:
                WORLD.reset(token)
            if there.verdict.value == "refuted":
                certificate["world"] = name
                result = there
                break

    certificate["results"] = [_input_record(i, vectors[i], r)
                              for i, r in enumerate(result.inputs)]
    certificate["verdict"] = result.verdict.value
    if result.q_observations:
        # What the binary's function did to look at its process and machine
        # - written only when it did something, so a certificate without
        # any replays unchanged (world.py).
        certificate["observations"] = [
            {"address": f"{o.address:#x}", "kind": o.kind, "what": o.what,
             "count": o.count} for o in result.q_observations]
    built = _built_strings(q_loader, address, place, vectors[0], kind.stubs,
                           budget)
    if built:
        # The strings the binary's function built (strings.py, M4), from a
        # run of its own with its own data - the comparison gives its
        # globals invented contents, and a decoder decoding invented bytes
        # builds nothing worth reading. Written only when there are any.
        certificate["strings"] = [_string(s, q_loader.arch) for s in built]

    if result.verdict.value == "refuted":
        at = result.refuting_input
        refuting = result.inputs[at]
        certificate["reason"] = refuting.reason + (
            f" (on a {certificate['world']} machine)"
            if "world" in certificate else "")
        certificate["refutation"] = {"input": at, "args": list(vectors[at]),
                                     "observation": refuting.reason,
                                     "detail": _plain(refuting.detail)}
    elif result.verdict.value == "survived":
        survived = [r for r in result.inputs if r.verdict.value == "survived"]
        certificate["reason"] = (
            "agreed only on forced paths" if result.forced_only else
            "agreed only where a run read invented memory"
            if result.invented_only else "agreed")
        certificate["survival"] = {
            "inputs": len(survived),
            "forced_only": result.forced_only,
            "forced_agreements": result.forced_agreements,
            "compared_bytes": sum(r.compared_bytes for r in survived),
            "saw_return": any(r.saw_return for r in survived),
        }
        if result.invented_only:
            # Written only when true, so a certificate issued before this
            # tier existed replays unchanged (EQ5).
            certificate["survival"]["invented_only"] = True
    elif _null_only(result, vectors, null_vectors):
        certificate["reason"] = NULL_ONLY_REASON
    else:
        reasons = sorted({_reason(r) for r in result.inputs})
        certificate["reason"] = "; ".join(reasons) or "no input could be judged"
    return certificate
