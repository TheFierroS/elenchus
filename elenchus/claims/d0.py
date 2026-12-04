"""D0: a decompiler's output as the claim (docs/equivalence.md, EQ15).

`elenchus verify-d0` asks what EQ15 makes askable: given a function of a
stripped binary, does the decompiler's C behave as the function does?
Each sampled AnghaBench function is built as V0-E builds Q, stripped of its
debug information and symbols - what an analyst is handed - and decompiled
at its address. That C, as it stands, is the claim, read in the
decompiler's dialect, and is tested against the stripped Q.

D0 has no pass threshold: it measures a decompiler, not Elenchus. But its
refutations are read by hand, because each is one of two things - the
decompiler wrong, or Elenchus wrong about a true claim - and the second is
a V0-E finding wherever it is found. The report keeps each refuted claim's
C and the function's source side by side, and the stripped binary and
certificate beside it, so `elenchus replay` reproduces it.

Most claims are expected not to build at first: a decompiler names the
functions a function calls and the variables it reads (FUN_..., DAT_...)
without defining them. The report counts the first error of each by kind,
which is what says what to build next.

Ghidra is reached through pyghidra (GHIDRA_INSTALL_DIR), one JVM per
worker. The decompiler is a module-level function, so tests replace it.
"""

import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from elenchus import targets
from elenchus.claims import anghabench
from elenchus.claims.measure import (
    EXIT_CLEAN,
    EXIT_ERRORS,
    _crashed,
    _crashes,
    _error,
    _finish,
    _keep,
    _meta,
    _not_eligible_bucket,
    _progress,
    _tally,
    _tier,
    _workers,
    prepare_sample,
)
from elenchus.claims.v0e import NotEligible, build_q

DEFAULT_SIZE = 500                # Ghidra analyses every binary: slower
DEFAULT_LEVELS = ("O0", "O2")
DEFAULT_WORKERS = 2               # a JVM each
DECOMPILE_TIMEOUT = 60            # seconds, per function
HAND_SAMPLE = 20                  # survived claims listed for reading


class CannotDecompile(Exception):
    """The decompiler gave no C for the function."""


@dataclass(frozen=True)
class Decompiled:
    name: str          # the function's name in the C, e.g. FUN_6fe01450
    c: str             # the decompiler's C for it, as printed


def strip_tool(target: str = targets.DEFAULT) -> str:
    """The binutils strip of the target's toolchain."""
    compiler = targets.get(target).compiler
    return compiler.removesuffix("gcc") + "strip"


def stripped(path, out) -> Path:
    """A copy of the binary without debug information or symbols.

    Only sections the image does not load are removed, so every address -
    the function's included - is the same in the copy.
    """
    out = Path(out)
    result = subprocess.run([strip_tool(), "--strip-all", "-o", str(out),
                             str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"strip failed: {result.stderr.strip()}")
    return out


def ghidra_decompile(path, address: int) -> Decompiled:
    """Ghidra's C for the function at address, after its full analysis."""
    import pyghidra

    from elenchus.extract.ghidra import (
        open_fresh,
        pdata_entry_points,
        quiet_pyghidra,
        seed_functions_from_pdata,
    )

    quiet_pyghidra()
    if not pyghidra.started():
        pyghidra.start()
    with open_fresh(path) as api:
        program = api.getCurrentProgram()
        # A function reached only through a pointer has no call to follow;
        # .pdata names it, as in every scan (elenchus/extract/ghidra.py).
        seed_functions_from_pdata(program, pdata_entry_points(path))

        from ghidra.app.decompiler import DecompInterface
        from ghidra.util.task import ConsoleTaskMonitor

        where = program.getAddressFactory().getDefaultAddressSpace() \
            .getAddress(address)
        function = program.getFunctionManager().getFunctionAt(where)
        if function is None:
            raise CannotDecompile(f"Ghidra has no function at {address:#x}")
        decompiler = DecompInterface()
        try:
            decompiler.openProgram(program)
            result = decompiler.decompileFunction(
                function, DECOMPILE_TIMEOUT, ConsoleTaskMonitor())
            if result is None or not result.decompileCompleted():
                message = result.getErrorMessage() if result else "no result"
                raise CannotDecompile(f"Ghidra did not decompile it: "
                                      f"{str(message).strip()}")
            c = str(result.getDecompiledFunction().getC())
            named = _globals(result.getHighFunction(), c)
            lines = [d for d, _ in named.values()]
            if "_DAT_" in c:
                try:
                    tokens = _variable_tokens(result.getCCodeMarkup())
                except Exception:          # noqa: BLE001 - an API that moved
                    tokens = []
                lines += access_aliases(
                    tokens, c, {n: size for n, (_, size) in named.items()})
            if lines:
                c = "\n".join(lines) + "\n\n" + c
            return Decompiled(name=str(function.getName()), c=c)
        finally:
            decompiler.dispose()


def declaration(name: str, data_type) -> str:
    """A C declaration of a global Ghidra typed as data_type.

    Ghidra's own types are the header's (undefined4, pointer, char *); an
    array is its element's, n times. A structure, union, string or enum
    exists only in Ghidra's program, so it is declared as its bytes: a
    claim that reads its members still does not build, which is counted."""
    from ghidra.program.model.data import (
        AbstractStringDataType,
        Array,
        Composite,
        Enum,
    )

    if isinstance(data_type, Array):
        inner = declaration(name, data_type.getDataType()).rstrip(";")
        return f"{inner}[{data_type.getNumElements()}];"
    if isinstance(data_type, (Composite, AbstractStringDataType, Enum)):
        return f"undefined1 {name}[{max(1, data_type.getLength())}];"
    return f"{data_type.getDisplayName()} {name};"


def global_declarations(high_function, c: str) -> list[str]:
    """Declarations of the globals the decompiled C names, typed as the
    decompiler typed them. Their names give their addresses (DAT_...), so
    each is matched to the binary's variable with nothing more said
    (elenchus/claims/verify.py, variables_named_by_address)."""
    return [d for d, _ in _globals(high_function, c).values()]


def _globals(high_function, c: str) -> dict:
    """{name: (declaration, size)} of the globals the C names."""
    if high_function is None:
        return {}
    out = {}
    for symbol in high_function.getGlobalSymbolMap().getSymbols():
        name = str(symbol.getName())
        if name in out or not re.search(rf"\b{re.escape(name)}\b", c):
            continue
        storage = symbol.getStorage()
        if storage is None or not storage.isMemoryStorage():
            continue
        data_type = symbol.getDataType()
        out[name] = (declaration(name, data_type), max(1, data_type.getLength()))
    return out


_UNDEFINED = {1: "undefined1", 2: "undefined2", 4: "undefined4",
              8: "undefined8"}


def access_aliases(tokens, c: str, declared: dict) -> list[str]:
    """Ghidra writes _DAT_140003010 where it reads the global DAT_140003010
    as a type other than its own. Each becomes an alias over the same
    bytes - never a second variable at one address, which K would lay out
    apart from the first (EQ19):

        #define _DAT_140003010 (*(undefined8 *)&DAT_140003010)

    tokens is ((text, size, type name or None), ...) for every variable
    token of the C. A DAT_ the C never names itself is declared as its
    bytes; one declared smaller than the read is left undeclared, and the
    claim does not build."""
    found = {}
    for text, size, type_name in tokens:
        m = re.fullmatch(r"_(DAT_[0-9A-Fa-f]{6,16})", text)
        if m is None or text in found or not re.search(rf"\b{text}\b", c):
            continue
        typed = type_name if type_name else _UNDEFINED.get(size)
        if typed is None or not size:
            continue
        base = m.group(1)
        if base in declared and declared[base] < size:
            continue
        lines = []
        if base not in declared:
            lines.append(f"undefined1 {base}[{size}];")
        lines.append(f"#define {text} (*({typed} *)&{base})")
        found[text] = lines
    return [line for lines in found.values() for line in lines]


def _variable_tokens(markup) -> list:
    """(text, size, type name) of every variable token under markup."""
    from ghidra.app.decompiler import ClangVariableToken

    out, stack = [], [markup]
    while stack:
        node = stack.pop()
        if isinstance(node, ClangVariableToken):
            text = str(node.getText())
            varnode = node.getVarnode()
            high = node.getHighVariable()
            size = varnode.getSize() if varnode is not None else 0
            type_name = None
            if high is not None and high.getDataType() is not None:
                data_type = high.getDataType()
                if data_type.getLength() == size:
                    type_name = str(data_type.getDisplayName())
            out.append((text, size, type_name))
            continue
        for i in range(node.numChildren()):
            stack.append(node.Child(i))
    return out


# The decompiler, by dialect; a test puts its own in.
DECOMPILERS = {"ghidra": ghidra_decompile}


# The decompiler's own names, which say what kind of thing is missing, not
# which: one bucket for every FUN_ a claim calls.
_NAMES = re.compile(r"\b(FUN|_DAT|DAT|PTR|LAB|thunk_FUN|switchD|caseD|s|u|uRam|"
                    r"pcVar|iVar|uVar|lVar|bVar|cVar|sVar|param|local|"
                    r"in|extraout|unaff|auVar|abStack|auStack|ppVar|pvVar)_\w+")


def first_error(log: str) -> str | None:
    """The kind of the compiler's first error, names put in buckets.

    A link that failed says only "ld returned 1 exit status" as its error;
    the symbol it could not find, a function the C calls (E3), is the
    kind."""
    for line in (log or "").splitlines():
        if "undefined reference to" in line:
            message = "undefined reference to " + line.split(
                "undefined reference to", 1)[1].strip()
            return _NAMES.sub(lambda m: f"{m.group(1)}_*", message)
    for line in (log or "").splitlines():
        if " error: " in line:
            message = line.split(" error: ", 1)[1].strip()
            return _NAMES.sub(lambda m: f"{m.group(1)}_*", message)
    return None


def d0_work(task) -> dict:
    """Decompile one file's function at each level and test the C."""
    repo, path, seed, budget, inputs, levels, dialect, keep_dir = task
    from elenchus.claims.verify import verify_equivalence
    from elenchus.emulation.abi import Undecidable, placement

    function = anghabench.function_of(path)
    if function is None:
        return {"path": path, "not_eligible": "the file name names no function"}
    source = anghabench.read(repo, path)
    decompile = DECOMPILERS[dialect]
    with tempfile.TemporaryDirectory(prefix="elenchus-d0-") as cache:
        try:
            q = build_q(source, function, cache)
            abi = q["O0"][3]
            if abi is None:
                raise NotEligible("signature has a type that cannot be placed")
            try:
                placement(abi)
            except Undecidable as e:
                raise NotEligible(f"signature declined: {e}") from e
            row = {"path": path, "function": function, "source": source,
                   "claims": []}
            for level in levels:
                q_path, address = q[level][0], q[level][1]
                bare = stripped(q_path, Path(cache) / f"q_{level}_stripped.dll")
                try:
                    out = decompile(bare, address)
                except CannotDecompile as e:
                    row["claims"].append({"level": level,
                                          "not_decompiled": str(e)})
                    continue
                cert = verify_equivalence(bare, address, out.c, out.name,
                                          seed=seed, budget=budget,
                                          inputs=inputs, cache=cache,
                                          dialect=dialect)
                survival = cert["survival"] or {}
                claim = {"level": level, "name": out.name, "c": out.c,
                         "verdict": cert["verdict"], "reason": cert["reason"],
                         "forced_only": survival.get("forced_only", False),
                         "invented_only": survival.get("invented_only", False)}
                if cert.get("build_log"):
                    claim["first_error"] = first_error(cert["build_log"])
                missing, faults = _unrunnable(cert)
                if missing:
                    claim["missing_stubs"] = missing
                if faults:
                    claim["faults"] = faults
                if cert["verdict"] == "refuted":
                    claim["refutation"] = cert["refutation"]
                    _keep(keep_dir, f"{path}__{level}", cert, bare)
                row["claims"].append(claim)
            return row
        except NotEligible as e:
            return {"path": path, "function": function, "not_eligible": e.reason}
        except Exception as e:     # recorded and counted, never dropped
            return _error(path, e)


def _unrunnable(cert) -> tuple[list, list]:
    """The imports no stub served, and the kinds of fault, over the
    certificate's inputs: what the next stubs and fixes are for."""
    missing, faults = set(), set()
    for r in cert.get("results") or ():
        detail = (r.get("detail") or {}).get("detail") or ""
        if r["reason"].endswith("import without a stub"):
            missing.add(f"{r['reason'][0]}: {detail}")
        elif r["reason"].endswith("fault"):
            kind = re.sub(r"0x[0-9a-f]+", "ADDR", detail.split(" in ")[0])
            faults.add(f"{r['reason'][0]}: {kind}")
    return sorted(missing), sorted(faults)


def d0_report(rows, meta, seed) -> dict:
    funnel = Counter()
    by_level = {}
    every = []
    for row in rows:
        if "error" in row:
            funnel["error"] += 1
        elif "crashed" in row:
            funnel["crashed"] += 1
        elif "not_eligible" in row:
            funnel[_not_eligible_bucket(row["not_eligible"])] += 1
        else:
            funnel["eligible"] += 1
            for c in row["claims"]:
                c = {"path": row["path"], "function": row["function"], **c}
                every.append(c)
                by_level.setdefault(c["level"], []).append(c)

    def outcome(c):
        if "not_decompiled" in c:
            return "not decompiled"
        if c.get("first_error"):
            return "does not build"
        return c["verdict"] + _tier(c)

    decompiled = [c for c in every if "not_decompiled" not in c]
    errors = Counter(c["first_error"] for c in decompiled if c.get("first_error"))
    refuted = [{**c, "source": _source(rows, c["path"])}
               for c in decompiled if c["verdict"] == "refuted"]
    survived = [c for c in decompiled if c["verdict"] == "survived"]
    hand = random.Random(f"elenchus-d0-hand-{seed}").sample(
        survived, min(HAND_SAMPLE, len(survived)))
    return {
        "protocol": "D0",
        **meta,
        "funnel": dict(funnel.most_common()),
        "claims": {level: dict(Counter(outcome(c) for c in claims).most_common())
                   for level, claims in sorted(by_level.items())},
        "verdicts": _tally(decompiled),
        "first_errors": dict(errors.most_common(25)),
        "inconclusive_reasons": dict(Counter(
            c["reason"] for c in decompiled
            if c["verdict"] == "inconclusive" and not c.get("first_error")
        ).most_common(15)),
        "missing_stubs": dict(Counter(
            m for c in decompiled for m in c.get("missing_stubs", ())
        ).most_common(20)),
        "faults": dict(Counter(
            f for c in decompiled for f in c.get("faults", ())
        ).most_common(15)),
        "refuted_to_read": refuted,
        "survived_to_read": [{**c, "source": _source(rows, c["path"])}
                             for c in hand],
        "errors": [r for r in rows if "error" in r],
        "crashes": _crashes(rows),
        "rows": rows,
    }


def _source(rows, path):
    return next((r.get("source") for r in rows if r.get("path") == path), None)


def cmd_verify_d0(args) -> int:
    from elenchus.emulation.parallel import mapped

    if args.dialect == "ghidra" and not shutil.which(strip_tool()):
        print(f"elenchus verify-d0: {strip_tool()} is not installed",
              file=sys.stderr)
        return EXIT_ERRORS
    started = time.monotonic()
    args.workers = args.workers or min(DEFAULT_WORKERS, _workers(args))
    commit, paths = prepare_sample(args.repo, args.size, args.sample_seed)
    keep = args.keep or (str(Path(args.out).with_suffix("")) + "_refuted"
                         if args.out else None)
    tasks = [(args.repo, p, args.seed, args.budget, args.inputs,
              tuple(args.levels), args.dialect, keep) for p in paths]
    print(f"D0: {len(tasks)} files, {args.workers} workers, {args.dialect}, "
          f"AnghaBench {commit[:7]}", file=sys.stderr, flush=True)
    rows = mapped(d0_work, tasks, workers=args.workers,
                  on_result=_progress("D0"), on_crash=_crashed)
    report = d0_report(rows, _meta(args, commit, started), args.sample_seed)
    _finish(report, args.out, ("funnel", "claims", "verdicts", "first_errors",
                               "missing_stubs", "faults"))
    return EXIT_ERRORS if report["errors"] else EXIT_CLEAN


def add_parser(sub):
    from elenchus.claims.measure import DEFAULT_REPO
    from elenchus.claims.v0e import LEVELS
    from elenchus.claims.verify import DEFAULT_BUDGET, DEFAULT_INPUTS, DEFAULT_SEED

    about = ("D0: a decompiler's C for each function of a stripped binary, "
             "tested as the claim")
    p = sub.add_parser("verify-d0", help=about,
                       description=about + ". Exit status: 0 clean, 2 errors. "
                       "Needs Ghidra (GHIDRA_INSTALL_DIR) and pyghidra.")
    p.add_argument("--repo", default=DEFAULT_REPO,
                   help=f"the AnghaBench clone (default: {DEFAULT_REPO})")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE,
                   help=f"files in the sample (default: {DEFAULT_SIZE})")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    p.add_argument("--inputs", type=int, default=DEFAULT_INPUTS)
    p.add_argument("--levels", nargs="+", choices=LEVELS,
                   default=list(DEFAULT_LEVELS),
                   help="Q's levels (default: O0 O2)")
    p.add_argument("--dialect", choices=sorted(DECOMPILERS), default="ghidra")
    p.add_argument("--workers", type=int, default=None,
                   help=f"processes, a JVM each (default: {DEFAULT_WORKERS})")
    p.add_argument("--out", default=None, help="write the report to this JSON file")
    p.add_argument("--keep", default=None,
                   help="where each refuted claim's binary and certificate "
                        "are kept (default: next to --out)")
    p.set_defaults(func=cmd_verify_d0)
