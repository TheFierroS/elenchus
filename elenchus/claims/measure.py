"""V0-E and R0-E: measuring equivalence claims on AnghaBench (docs/equivalence.md).

`elenchus verify-v0e` asks the question that comes first: does the verifier
ever refute a true claim? Every function of the sample that is in the
population gives five true claims (elenchus/claims/v0e.py), and the
requirement is zero refutations over at least 3000 functions.

`elenchus verify-r0e` asks the other half: how often is a false claim
refuted? Two families, reported apart - mutants (the function's source with
one change, elenchus/claims/mutants.py) and neighbours (another function of
the sample with the same signature). R0-E has no pass threshold; its
numbers are what v1 says about itself.

Both walk the same deterministic sample of AnghaBench files (seed and size
recorded), judge files in parallel (elenchus/emulation/parallel.py), and
write one JSON report. Each file is built in its own temporary directory,
removed when it is judged: a full run makes tens of thousands of small
DLLs. The exception is a refuted true claim - a finding - whose binary and
certificate are kept, so `elenchus replay` reproduces it.

A file whose judgement raises an unexpected exception is recorded as an
error with its traceback, counted, and makes the run exit 2: an error is
never dropped and never mistaken for a verdict.
"""

import json
import random
import shutil
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

from elenchus import targets
from elenchus.claims import anghabench
from elenchus.claims.mutants import CannotMutate, mutants
from elenchus.claims.reference import compile_source, functions_in
from elenchus.claims.v0e import (
    CLAIMS,
    NotEligible,
    build_q,
    judge_true_claims,
    q_flags,
    variables_by_name,
)
from elenchus.claims.verify import (
    DEFAULT_BUDGET,
    DEFAULT_INPUTS,
    DEFAULT_SEED,
    sha256_file,
    verify_equivalence,
)

DEFAULT_REPO = "data/anghabench"
DEFAULT_SIZE = 40_000
REQUIRED_FUNCTIONS = 3000      # V0-E's floor (docs/equivalence.md)
MUTANTS_PER_FUNCTION = 3
HAND_SAMPLE = 50               # survived mutants listed for reading by hand

EXIT_CLEAN = 0
EXIT_REFUTED = 1               # V0-E: a true claim refuted - a finding
EXIT_ERRORS = 2                # some file raised; see "errors" in the report


# --- the sample ---------------------------------------------------------------

def prepare_sample(repo, size: int, seed: int) -> tuple[str, list[str]]:
    """The AnghaBench commit and the sampled paths, checked out if not yet."""
    repo = Path(repo)
    if not (repo / ".git").exists():
        raise FileNotFoundError(
            f"no AnghaBench clone at {repo}; make one with "
            "python -c \"from elenchus.claims import anghabench as a; "
            f"a.clone('{repo}')\"")
    paths = anghabench.sample(anghabench.files(repo), size, seed)
    if not all((repo / p).exists() for p in paths):
        anghabench.check_out(repo, paths)
    return anghabench.commit(repo), paths


def _not_eligible_bucket(reason: str) -> str:
    # "signature declined: variadic" and the like: one bucket per kind of
    # reason, so the funnel has a handful of rows rather than one per detail.
    return reason.split(":")[0]


def _crashed(task, reason) -> dict:
    """A task whose worker process died: recorded, and the run goes on.

    Every task's second element is its file (the neighbour family's first
    file), which is what the row is about."""
    return {"path": task[1], "crashed": reason}


def _crashes(rows) -> list:
    return [r for r in rows if "crashed" in r]


def _error(path, e) -> dict:
    return {"path": path, "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()}


def _keep(keep_dir, path, cert, q_binary) -> None:
    """Keep a finding: its certificate and the binary it was made against."""
    if keep_dir is None:
        return
    where = Path(keep_dir) / path.replace("/", "__")
    where.mkdir(parents=True, exist_ok=True)
    shutil.copy(q_binary, where / f"q_{cert['claim']['binary']['sha256'][:16]}.dll")
    n = len(list(where.glob("certificate_*.json")))
    (where / f"certificate_{n}.json").write_text(json.dumps(cert, indent=1))


# --- V0-E ---------------------------------------------------------------------

def v0e_work(task) -> dict:
    """Judge one file's true claims. Module-level, so it can cross processes."""
    repo, path, seed, budget, inputs, keep_dir, *rest = task
    target = rest[0] if rest else targets.DEFAULT
    function = anghabench.function_of(path)
    if function is None:
        return {"path": path, "not_eligible": "the file name names no function"}
    source = anghabench.read(repo, path)
    with tempfile.TemporaryDirectory(prefix="elenchus-v0e-") as cache:
        try:
            result = judge_true_claims(source, function, cache=cache, seed=seed,
                                       budget=budget, inputs=inputs,
                                       target=target)
        except NotEligible as e:
            return {"path": path, "function": function, "not_eligible": e.reason}
        except Exception as e:     # recorded and counted, never dropped
            return _error(path, e)
        if result.refutations:
            # Each certificate names its binary by hash; find that build
            # among Q's levels (already in this cache, so nothing is rebuilt).
            builds = [b[0] for b in build_q(source, function, cache,
                                            target).values()]
            by_hash = {sha256_file(b): b for b in builds}
            for cert in result.refutations:
                _keep(keep_dir, path, cert, by_hash[cert["claim"]["binary"]["sha256"]])
    return {"path": path, "function": function, "signature": result.signature,
            "claims": result.claims, "refuted": result.refuted}


def v0e_report(rows, meta) -> dict:
    funnel = Counter()
    by_claim = {f"Q-{q} vs K-{k}": Counter() for q, k in CLAIMS}
    inconclusive = Counter()
    refuted = []
    errors = []
    for row in rows:
        if "error" in row:
            funnel["error"] += 1
            errors.append(row)
        elif "crashed" in row:
            funnel["crashed"] += 1
        elif "not_eligible" in row:
            funnel[_not_eligible_bucket(row["not_eligible"])] += 1
        else:
            funnel["judged"] += 1
            for c in row["claims"]:
                verdict = c["verdict"] + _tier(c)
                by_claim[f"Q-{c['q']} vs K-{c['k']}"][verdict] += 1
                if c["verdict"] == "inconclusive":
                    inconclusive[c["reason"]] += 1
                if c["verdict"] == "refuted":
                    refuted.append({"path": row["path"], **c})
    judged = funnel["judged"]
    if refuted:
        outcome = "FAIL: a true claim was refuted"
    elif judged < REQUIRED_FUNCTIONS:
        outcome = (f"INSUFFICIENT: {judged} functions judged, "
                   f"{REQUIRED_FUNCTIONS} required")
    else:
        outcome = f"PASS: 0 refuted in {judged} functions"
    return {
        "protocol": "V0-E",
        **meta,
        "outcome": outcome,
        "funnel": dict(funnel.most_common()),
        "claims": {k: dict(v.most_common()) for k, v in by_claim.items()},
        "inconclusive_reasons": dict(inconclusive.most_common(20)),
        "refuted": refuted,
        "errors": errors,
        "crashes": _crashes(rows),
        "rows": rows,
    }


# --- R0-E ---------------------------------------------------------------------

def _q_at_o3(source, function, cache, target=targets.DEFAULT):
    path, _, _ = compile_source(source, "O3", cache,
                                compiler=targets.get(target).compiler,
                                flags=q_flags(target))
    found = [f for f in functions_in(path) if f.name == function]
    if len(found) != 1:
        raise NotEligible("not in the debug information at -O3")
    return path, found[0].address, found[0].abi


# Straight-line code this long or shorter is compared instruction by
# instruction; longer, or with a branch, a call or a RIP-relative operand,
# it is not (EQ8).
SAME_CODE_LIMIT = 32


def straight_line_code(path, address):
    """A function's instructions through its first ret, as bytes, if they
    are straight-line and refer to nothing in the image; else None.

    Two functions with the same such bytes behave alike on every input:
    no branch, so no layout-dependent target; no call; no RIP-relative
    operand, so no address into either image. `void f(void) {}` is `ret`.
    """
    from capstone import CS_ARCH_X86, CS_MODE_64, Cs

    from elenchus.emulation.harness import Loader

    loader = Loader(path)
    image = bytearray(loader.size)
    for virtual, data in loader._sections:
        image[virtual:virtual + len(data)] = data
    offset = address - loader.base
    code = bytes(image[offset:offset + 16 * SAME_CODE_LIMIT])
    taken = b""
    for count, insn in enumerate(Cs(CS_ARCH_X86, CS_MODE_64).disasm(code, address)):
        if count >= SAME_CODE_LIMIT:
            return None
        if (insn.mnemonic.startswith(("j", "call", "loop"))
                or "rip" in insn.op_str):
            return None
        taken += bytes(insn.bytes)
        if insn.mnemonic == "ret":
            return taken
    return None


def _false_claim(q_path, q_address, source, function, cache, settings) -> dict:
    seed, budget, inputs, *rest = settings
    target = rest[0] if rest else targets.DEFAULT
    cert = verify_equivalence(q_path, q_address, source, function, cache=cache,
                              seed=seed, budget=budget, inputs=inputs,
                              variables=variables_by_name(q_path, target),
                              target=target)
    survival = cert["survival"] or {}
    return {"verdict": cert["verdict"], "reason": cert["reason"],
            "forced_only": survival.get("forced_only", False),
            "invented_only": survival.get("invented_only", False),
            "compared_bytes": survival.get("compared_bytes", 0),
            "saw_return": survival.get("saw_return", False)}


def r0e_mutant_work(task) -> dict:
    """Eligibility, then each mutant of one file against its -O3 build."""
    repo, path, seed, budget, inputs, mutant_seed, *rest = task
    target = rest[0] if rest else targets.DEFAULT
    function = anghabench.function_of(path)
    if function is None:
        return {"path": path, "not_eligible": "the file name names no function"}
    source = anghabench.read(repo, path)
    with tempfile.TemporaryDirectory(prefix="elenchus-r0e-") as cache:
        try:
            builds = build_q(source, function, cache, target)
            abi = builds["O0"][3]
            from elenchus.emulation.abi import Undecidable
            if abi is None:
                raise NotEligible("signature has a type that cannot be placed")
            try:
                targets.get(target).placement(abi)
            except Undecidable as e:
                raise NotEligible(f"signature declined: {e}") from e
            q_path, q_address = builds["O3"][0], builds["O3"][1]
            row = {"path": path, "function": function,
                   "abi": json.dumps(abi, sort_keys=True), "mutants": []}
            try:
                made = mutants(source, function, MUTANTS_PER_FUNCTION, mutant_seed)
            except CannotMutate as e:
                row["no_mutants"] = e.reason
                return row
            for m in made:
                judged = _false_claim(q_path, q_address, m.source, function, cache,
                                      (seed, budget, inputs, target))
                judged.update(operator=m.operator, change=m.change)
                if judged["verdict"] == "survived":
                    judged["source"] = m.source       # kept for reading by hand
                row["mutants"].append(judged)
            return row
        except NotEligible as e:
            return {"path": path, "function": function, "not_eligible": e.reason}
        except Exception as e:
            return _error(path, e)


def neighbours(rows, seed: int) -> list[tuple]:
    """(f, g) pairs: g is another eligible function with f's signature.

    Within one signature, functions are put in a seeded order and each is
    paired with the next, round the end. A pair whose sources are the same
    once the names are swapped is a true claim, not a false one, and is left
    out (AnghaBench holds forks of the same code).
    """
    groups = {}
    for row in rows:
        if "abi" in row:
            groups.setdefault(row["abi"], []).append(row)
    pairs = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r["path"])
        if len(group) < 2:
            continue
        random.Random(f"elenchus-neighbour-{seed}-{key}").shuffle(group)
        for i, f in enumerate(group):
            pairs.append((f["path"], f["function"],
                          group[(i + 1) % len(group)]["path"],
                          group[(i + 1) % len(group)]["function"]))
    return pairs


def r0e_neighbour_work(task) -> dict:
    repo, f_path, f_name, g_path, g_name, seed, budget, inputs, *rest = task
    target = rest[0] if rest else targets.DEFAULT
    f_source = anghabench.read(repo, f_path)
    g_source = anghabench.read(repo, g_path)
    if g_source.replace(g_name, f_name) == f_source:
        return {"path": f_path, "neighbour": g_path, "same_source": True}
    with tempfile.TemporaryDirectory(prefix="elenchus-r0e-") as cache:
        try:
            q_path, q_address, _ = _q_at_o3(f_source, f_name, cache, target)
            # Two functions compiled to the same straight-line code are the
            # same function: a true claim, left out as the same source is.
            # 39 of the 43 neighbours EQ8 made survive were such pairs, most
            # of them two empty functions (EQ8).
            mine = straight_line_code(q_path, q_address)
            if mine is not None:
                g_path_o3, g_address, _ = _q_at_o3(g_source, g_name, cache,
                                                   target)
                if straight_line_code(g_path_o3, g_address) == mine:
                    return {"path": f_path, "neighbour": g_path,
                            "same_code": True}
            judged = _false_claim(q_path, q_address, g_source, g_name, cache,
                                  (seed, budget, inputs, target))
        except Exception as e:
            return _error(f_path, e)
    return {"path": f_path, "neighbour": g_path, **judged}


def _tier(claim) -> str:
    """How a survival is qualified in a tally: forced paths, invented memory,
    or neither."""
    if claim.get("forced_only"):
        return " (forced)"
    if claim.get("invented_only"):
        return " (invented)"
    return ""


def _tally(claims) -> dict:
    count = Counter(c["verdict"] + _tier(c) for c in claims)
    return dict(count.most_common())


def r0e_report(rows, neighbour_rows, meta, seed) -> dict:
    funnel = Counter()
    every_mutant = []
    errors = [r for r in rows + neighbour_rows if "error" in r]
    for row in rows:
        if "error" in row:
            funnel["error"] += 1
        elif "crashed" in row:
            funnel["crashed"] += 1
        elif "not_eligible" in row:
            funnel[_not_eligible_bucket(row["not_eligible"])] += 1
        elif "no_mutants" in row:
            funnel[f"eligible, no mutant: {row['no_mutants']}"] += 1
        else:
            funnel["eligible, with mutants"] += 1
            every_mutant += [{"path": row["path"], **m} for m in row["mutants"]]
    by_operator = {}
    for m in every_mutant:
        by_operator.setdefault(m["operator"], []).append(m)
    survived = [m for m in every_mutant if m["verdict"] == "survived"]
    hand = random.Random(f"elenchus-hand-{seed}").sample(
        survived, min(HAND_SAMPLE, len(survived)))
    judged_neighbours = [r for r in neighbour_rows
                         if "verdict" in r]
    return {
        "protocol": "R0-E",
        **meta,
        "funnel": dict(funnel.most_common()),
        "mutants": {"total": len(every_mutant), "verdicts": _tally(every_mutant),
                    "by_operator": {k: _tally(v) for k, v in sorted(by_operator.items())},
                    "inconclusive_reasons": dict(Counter(
                        m["reason"] for m in every_mutant
                        if m["verdict"] == "inconclusive").most_common(10))},
        "neighbours": {"total": len(judged_neighbours),
                       "same_source_left_out": sum(1 for r in neighbour_rows
                                                   if r.get("same_source")),
                       "same_code_left_out": sum(1 for r in neighbour_rows
                                                 if r.get("same_code")),
                       "verdicts": _tally(judged_neighbours)},
        "survived_mutants_to_read": hand,
        "errors": errors,
        "crashes": _crashes(rows + neighbour_rows),
        "rows": rows,
        "neighbour_rows": neighbour_rows,
    }


# --- running ------------------------------------------------------------------

def _progress(label):
    start = time.monotonic()
    step = {"every": 1}

    def report(done, total):
        if done == 1:
            step["every"] = max(1, total // 100)
        if done % step["every"] and done != total:
            return
        elapsed = time.monotonic() - start
        left = elapsed / done * (total - done)
        print(f"{label} {done}/{total}  {elapsed / 60:.1f} min elapsed, "
              f"~{left / 60:.1f} min left", file=sys.stderr, flush=True)
    return report


def _meta(args, commit, started):
    from elenchus.claims.verify import _elenchus_version
    from elenchus.db import code_version
    return {
        "anghabench": {"commit": commit, "sample_seed": args.sample_seed,
                       "size": args.size},
        "settings": {"seed": args.seed, "budget": args.budget,
                     "inputs": args.inputs, "workers": args.workers},
        "target": getattr(args, "target", targets.DEFAULT),
        "elenchus": {"version": _elenchus_version(), "commit": code_version()},
        "elapsed": round(time.monotonic() - started, 1),
    }


def _workers(args):
    from elenchus.emulation.parallel import default_workers
    return args.workers or default_workers()


def cmd_verify_v0e(args) -> int:
    from elenchus.emulation.parallel import mapped
    started = time.monotonic()
    args.workers = _workers(args)
    commit, paths = prepare_sample(args.repo, args.size, args.sample_seed)
    keep = args.keep or (str(Path(args.out).with_suffix("")) + "_refuted"
                         if args.out else None)
    tasks = [(args.repo, p, args.seed, args.budget, args.inputs, keep,
              args.target) for p in paths]
    print(f"V0-E ({args.target}): {len(tasks)} files, {args.workers} workers, AnghaBench "
          f"{commit[:7]}", file=sys.stderr, flush=True)
    rows = mapped(v0e_work, tasks, workers=args.workers,
                  on_result=_progress("V0-E"), on_crash=_crashed)
    report = v0e_report(rows, _meta(args, commit, started))
    _finish(report, args.out, ("outcome", "funnel", "claims", "inconclusive_reasons"))
    if report["errors"]:
        return EXIT_ERRORS
    return EXIT_REFUTED if report["refuted"] else EXIT_CLEAN


def cmd_verify_r0e(args) -> int:
    from elenchus.emulation.parallel import mapped
    started = time.monotonic()
    args.workers = _workers(args)
    commit, paths = prepare_sample(args.repo, args.size, args.sample_seed)
    tasks = [(args.repo, p, args.seed, args.budget, args.inputs, args.sample_seed,
              args.target) for p in paths]
    print(f"R0-E ({args.target}): {len(tasks)} files, {args.workers} workers, AnghaBench "
          f"{commit[:7]}", file=sys.stderr, flush=True)
    rows = mapped(r0e_mutant_work, tasks, workers=args.workers,
                  on_result=_progress("R0-E mutants"), on_crash=_crashed)
    pairs = neighbours(rows, args.sample_seed)
    neighbour_rows = mapped(
        r0e_neighbour_work,
        [(args.repo, *pair, args.seed, args.budget, args.inputs, args.target)
         for pair in pairs],
        workers=args.workers, on_result=_progress("R0-E neighbours"),
        on_crash=_crashed)
    report = r0e_report(rows, neighbour_rows, _meta(args, commit, started),
                        args.sample_seed)
    _finish(report, args.out, ("funnel", "mutants", "neighbours"))
    return EXIT_ERRORS if report["errors"] else EXIT_CLEAN


def _finish(report, out, shown):
    if out:
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    summary = {k: report[k] for k in shown}
    summary["errors"] = len(report["errors"])
    summary["crashes"] = len(report["crashes"])
    summary["elapsed_min"] = round(report["elapsed"] / 60, 1)
    print(json.dumps(summary, indent=1))
    if out:
        print(f"report written to {out}")


def add_parsers(sub):
    for name, func, about in (
            ("verify-v0e", cmd_verify_v0e,
             "V0-E: true equivalence claims from AnghaBench must not be refuted"),
            ("verify-r0e", cmd_verify_r0e,
             "R0-E: how often false equivalence claims (mutants, neighbours) fall")):
        p = sub.add_parser(name, help=about, description=about + ". Exit status: "
                           "0 clean, 1 a true claim refuted (V0-E), 2 errors.")
        p.add_argument("--repo", default=DEFAULT_REPO,
                       help=f"the AnghaBench clone (default: {DEFAULT_REPO})")
        p.add_argument("--size", type=int, default=DEFAULT_SIZE,
                       help=f"files in the sample (default: {DEFAULT_SIZE})")
        p.add_argument("--sample-seed", type=int, default=0,
                       help="the sample's seed (default: 0)")
        p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                       help="the input seed (default: 0)")
        p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
        p.add_argument("--inputs", type=int, default=DEFAULT_INPUTS)
        p.add_argument("--workers", type=int, default=None,
                       help="processes (default: half the cores, at most 8)")
        p.add_argument("--target", default=targets.DEFAULT, choices=targets.NAMES,
                       help=f"the kind of binary (default: {targets.DEFAULT})")
        p.add_argument("--out", default=None, help="write the report to this JSON file")
        if name == "verify-v0e":
            p.add_argument("--keep", default=None,
                           help="where a refuted true claim's binary and certificate "
                                "are kept (default: next to --out)")
        p.set_defaults(func=func)
