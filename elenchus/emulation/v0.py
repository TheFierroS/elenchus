"""V0 - how much of a real library the verifier can run.

The one number the project does not have (docs/verifier.md, V0 protocol):
across a sample of true pairs - the same function at -O0 and -O3, known the
same from debug information - how many run to completion, and of those, how
many the harness wrongly refutes. Everything after V0 - the real instruction
budget, which stubs to write next, whether the approach is worth building -
is set by what this measures.

Two layers on the same sample: bare (no stubs) and with the base stubs. The
gap between them is the value of those stubs. Every pair falls in one bucket,
and among the completed pairs the disagreements are counted and their causes
named, because those are the false refutations the design exists to drive to
zero.

This module builds the sample and buckets a pair; running it needs the corpus
binaries on disk, so the command lives here and the measurement is taken on
the machine that has them. The bucketing is tested on the fixtures.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

from elenchus.emulation.abi import Undecidable, placement
from elenchus.emulation.census import aggregate, census_lines, summarise
from elenchus.emulation.compare import Verdict, compare
from elenchus.emulation.harness import Status
from elenchus.emulation.inputs import BUFFER_BASE, input_vectors
from elenchus.emulation.parallel import mapped

# The instruction budget, per run. Measured, not guessed: it started at the
# design's 5M ceiling, came down to 500k after the first pass, and then to 5k,
# which left coverage unchanged (30%/32% either way) while halving the time -
# a run that reaches 5k is a garbage-fed loop, caught sooner as
# budget-exhausted. At the time, completed runs finished with a p90 near 300.
# The report's "instructions of finishers" is a different figure - the longest
# of a pair's many runs - and its p90 sits at this budget; the census reports
# the per-run distribution beside it.
V0_BUDGET = 5_000

# How many input vectors per pair. Generated from the reference signature by
# inputs.input_vectors - real buffers for pointers, boundary values for
# integers - so a function is exercised where it can refute rather than
# crashed on a pointer argument given a small integer.
V0_INPUT_COUNT = 6


class Bucket:
    COMPLETED = "completed"
    COMPLETED_FORCED = "completed only on forced paths"
    UNSUPPORTED = "unsupported instruction"
    IMPORT_MISSING = "import without a stub"
    STUB_DECLINED = "stub declined the call"
    CHAIN_FAILED = "the initialiser did not complete"
    BUDGET = "budget exhausted"
    TIMED_OUT = "timed out"
    TOO_MUCH_MEMORY = "mapped too much memory"
    FAULT = "fault (bad memory access)"
    EXCEPTION = "raised an exception for a handler"
    SYSTEM_CALL = "direct system call"
    SIGNATURE_DECLINED = "signature declined"
    LOAD_FAILED = "load failed"
    UNJUDGED = "ran but nothing to compare"
    # among completed pairs:
    AGREED = "agreed"
    DISAGREED = "disagreed"


# Each harness Status maps to exactly one bucket. No string matching: the
# comparison carries the Status enum, and this is the whole translation.
_STATUS_BUCKET = {
    Status.UNSUPPORTED_INSTRUCTION: Bucket.UNSUPPORTED,
    Status.IMPORT_WITHOUT_STUB: Bucket.IMPORT_MISSING,
    Status.STUB_DECLINED: Bucket.STUB_DECLINED,
    Status.CHAIN_FAILED: Bucket.CHAIN_FAILED,
    Status.BUDGET_EXHAUSTED: Bucket.BUDGET,
    Status.TIMED_OUT: Bucket.TIMED_OUT,
    Status.TOO_MUCH_MEMORY: Bucket.TOO_MUCH_MEMORY,
    Status.FAULT: Bucket.FAULT,
    Status.EXCEPTION: Bucket.EXCEPTION,
    Status.SYSTEM_CALL: Bucket.SYSTEM_CALL,
}


@dataclass
class PairResult:
    package: str
    name: str
    bucket: str
    agreement: str | None = None        # AGREED / DISAGREED, if completed
    detail: str = ""
    instructions: int = 0               # the longest run, when completed
    census: object = None               # census.PairCensus, stubbed layer only


@dataclass
class V0Report:
    layer: str                          # "bare" or "stubbed"
    buckets: Counter = field(default_factory=Counter)
    agreement: Counter = field(default_factory=Counter)
    imports_missing: Counter = field(default_factory=Counter)
    stubs_declined: Counter = field(default_factory=Counter)
    disagreements: list = field(default_factory=list)   # PairResult, for reading
    completed_instructions: list = field(default_factory=list)  # per completed pair
    chains_found: int = 0               # pairs where both sides had an initialiser
    chains_abandoned: int = 0           # chains that failed and fell back
    census: list = field(default_factory=list)  # (bucket, PairCensus)

    def add(self, result: PairResult):
        if result.census is not None:
            self.census.append((result.bucket, result.census))
        self.buckets[result.bucket] += 1
        if result.bucket == Bucket.COMPLETED:
            self.agreement[result.agreement] += 1
            self.completed_instructions.append(result.instructions)
            if result.agreement == Bucket.DISAGREED:
                self.disagreements.append(result)
        elif result.bucket == Bucket.IMPORT_MISSING:
            self.imports_missing[result.detail] += 1
        elif result.bucket == Bucket.STUB_DECLINED:
            self.stubs_declined[result.detail] += 1

    @property
    def total(self):
        return sum(self.buckets.values())

    def instruction_percentiles(self):
        """Where completed pairs' longest runs fall: (median, p90, p99, max).

        This is what sets the real budget - if every finisher is under some
        number, the budget comes down to fit and a spin is caught far sooner.
        """
        counts = sorted(self.completed_instructions)
        if not counts:
            return None

        def pct(p):
            return counts[min(len(counts) - 1, int(len(counts) * p))]

        return pct(0.50), pct(0.90), pct(0.99), counts[-1]


def sample_pairs(conn, split="train", count=3000, seed=0):
    """Return `count` true pairs from `split`, drawn by `seed`.

    A pair is one identity - (package, decl_file, name) - present in both the
    -O0 and -O3 stripped binary, each with an address, a binary path and a
    resolved signature. Only identities the placement can be built for are
    eligible; the rest are counted as signature-declined without running.
    """
    rows = conn.execute("""
        SELECT cb.package        AS package,
               gt.decl_file      AS decl_file,
               gt.name           AS name,
               cb.opt_level      AS opt_level,
               gt.address        AS address,
               gt.abi            AS abi,
               b.path            AS path
        FROM ground_truth gt
        JOIN corpus_binaries cb ON cb.binary_id = gt.binary_id
        JOIN binaries b         ON b.id = gt.binary_id
        JOIN dataset_split ds   ON ds.package = cb.package
        WHERE cb.stripped = 1
          AND ds.split = ?
          AND cb.opt_level IN ('O0', 'O3')
          AND gt.decl_file IS NOT NULL
          AND gt.abi IS NOT NULL
    """, (split,)).fetchall()

    sides = {}
    for row in rows:
        key = (row["package"], row["decl_file"], row["name"])
        sides.setdefault(key, {})[row["opt_level"]] = row

    identities = [(key, s["O0"], s["O3"]) for key, s in sides.items()
                  if "O0" in s and "O3" in s]
    identities.sort()                    # deterministic before the seeded shuffle
    random.Random(seed).shuffle(identities)
    return identities[:count]


def siblings_by_file(conn, split="train"):
    """Every function's neighbours, keyed by (package, decl_file, opt_level).

    The constructor chain needs to know what else lives in a function's own
    source file, with its address and signature, so an initialiser can be
    found and called. One query, indexed in memory, rather than a query per
    pair.
    """
    index = {}
    for row in conn.execute("""
        SELECT cb.package   AS package,
               cb.opt_level AS opt_level,
               gt.decl_file AS decl_file,
               gt.name      AS name,
               gt.address   AS address,
               gt.abi       AS abi
        FROM ground_truth gt
        JOIN corpus_binaries cb ON cb.binary_id = gt.binary_id
        JOIN dataset_split ds   ON ds.package = cb.package
        WHERE cb.stripped = 1
          AND ds.split = ?
          AND cb.opt_level IN ('O0', 'O3')
          AND gt.decl_file IS NOT NULL
          AND gt.abi IS NOT NULL
    """, (split,)):
        key = (row["package"], row["decl_file"], row["opt_level"])
        index.setdefault(key, []).append(
            (row["name"], row["address"], row["abi"]))
    return index


def chain_for(name, abi_json, siblings):
    """The (address, placement, args) to run before a function, or None.

    Finds the initialiser among the function's siblings (chain.py, which
    refuses anything it is not sure of), and builds the call: the context
    pointer the function itself will receive, then zeros for any trailing
    integers - a size or a flag an initialiser takes, where zero is the
    plainest choice and the same on both sides.
    """
    from elenchus.emulation.chain import RETURNS, find_initialiser

    abi = json.loads(abi_json)
    lookup = [(n, a) for n, _addr, a in siblings]
    found = find_initialiser(name, abi, lookup)
    if found is None:
        return None
    init_name, init_abi, shape = found
    address = next(addr for n, addr, _a in siblings if n == init_name)
    try:
        init_place = placement(init_abi)
    except Undecidable:
        return None

    params = init_abi.get("params") or []
    if shape is RETURNS:
        # A constructor that hands the context back takes no pointer of its
        # own; any integers it takes get zero, the plainest value and the
        # same on both sides. The harness takes its return as the context.
        return (address, init_place, [0] * len(params), True)
    # An in-place initialiser fills the buffer the function will be given,
    # which is the first input vector's first argument.
    return (address, init_place, [BUFFER_BASE] + [0] * (len(params) - 1))


def bucket_pair(o0_loader, o0_addr, o3_loader, o3_addr, abi_json,
                resolver=None, budget=V0_BUDGET, inputs=None,
                o0_chain=None, o3_chain=None, census=False):
    """Run one pair and return its bucket and, if completed, whether it agreed.

    resolver None is the bare layer; a resolver is the stubbed layer. The
    comparison already runs each side twice per seed, so a disagreement here is
    a real one - a false refutation to investigate, since the pair is true.

    inputs, if given, overrides the generated vectors (the tests use this);
    otherwise they are built from the signature by inputs.input_vectors, so a
    pointer argument gets a real buffer rather than a small integer.
    """
    abi = json.loads(abi_json)
    try:
        place = placement(abi)
    except Undecidable as exc:
        return PairResult("", "", Bucket.SIGNATURE_DECLINED, detail=str(exc))

    vectors = inputs if inputs is not None else input_vectors(
        abi, count=V0_INPUT_COUNT)
    result = compare(o0_loader, o0_addr, o3_loader, o3_addr, place, vectors,
                     budget=budget, stub_resolver=resolver,
                     q_prepare=o0_chain, k_prepare=o3_chain)
    # The census reads the stubbed layer only - the configuration R0 runs, so
    # the two halves compare like with like (docs/verifier.md, the census).
    summary = (summarise(result.verdict.value, result.forced_only,
                         result.inputs, result.traces, place.ret.kind)
               if census else None)
    pair = _classify(result)
    pair.census = summary
    return pair


def _classify(result):
    """The bucket a comparison falls in, and whether it agreed."""
    if result.verdict is Verdict.SURVIVED and result.forced_only:
        # Agreed, but only where a branch was forced: real evidence, from
        # code the first tier could not reach, and weaker than a feasible
        # survival - so it is counted apart rather than folded in
        # (docs/verifier.md, two tiers).
        return PairResult("", "", Bucket.COMPLETED_FORCED, Bucket.AGREED)
    if result.verdict is Verdict.REFUTED:
        return PairResult("", "", Bucket.COMPLETED, Bucket.DISAGREED,
                          detail=_first_refute_reason(result),
                          instructions=result.max_instructions)
    if result.verdict is Verdict.SURVIVED:
        return PairResult("", "", Bucket.COMPLETED, Bucket.AGREED,
                          instructions=result.max_instructions)

    # Inconclusive: nothing could be judged. Name the commonest reason, which
    # is the bucket V0 reports - a missing stub, the budget, an instruction.
    return _inconclusive_bucket(result)


# The binaries this process has parsed, most recently used last. Bounded
# because a worker now lives for the whole run: parsing a PE costs real time,
# so a cache is worth having, but one that grew with the run would hold every
# binary in the sample. The pairs are handed out grouped by binary
# (parallel.mapped's order_by), so a handful is all that is ever live, and the
# retained pefile objects of F20 cannot come back through the side door.
LOADER_CACHE = 4
_LOADERS: OrderedDict[str, object] = OrderedDict()


def _loader_for(path):
    from elenchus.emulation.harness import Loader
    loader = _LOADERS.get(path)
    if loader is None:
        loader = Loader(path)
        _LOADERS[path] = loader
        while len(_LOADERS) > LOADER_CACHE:
            _LOADERS.popitem(last=False)
    else:
        _LOADERS.move_to_end(path)
    return loader


def judge_true_pair(task):
    """One true pair through all three layers, as (chains_found, results).

    Module-level and taking only plain data, so it can be handed to a worker
    process. Returns a PairResult per layer in the order bare, stubbed,
    chained, plus whether a chain was found and how many layers abandoned one.
    """
    from elenchus.emulation.stubs import resolver

    (package, name, o0_path, o0_address, o0_abi, o3_path, o3_address,
     o0_chain, o3_chain, budget) = task

    try:
        o0_loader = _loader_for(o0_path)
        o3_loader = _loader_for(o3_path)
    except Exception as exc:                           # noqa: BLE001
        failed = PairResult(package, name, Bucket.LOAD_FAILED, detail=str(exc))
        return False, 0, [failed, failed, failed]

    both_chains = o0_chain is not None and o3_chain is not None
    abandoned = 0
    results = []
    for layer, (res, chains) in enumerate((
            (None, (None, None)),
            (resolver, (None, None)),
            (resolver, (o0_chain, o3_chain) if both_chains
             else (None, None)))):
        result = bucket_pair(o0_loader, o0_address, o3_loader, o3_address,
                             o0_abi, resolver=res, budget=budget,
                             o0_chain=chains[0], o3_chain=chains[1],
                             census=layer == 1)
        if result.bucket == Bucket.CHAIN_FAILED and chains[0] is not None:
            # A chain is an attempt to improve, not a precondition. If the
            # initialiser cannot run, fall back to testing the function
            # unchained rather than losing a pair that was judged before:
            # the first run of the chained layer cost 0.8 points by turning
            # completed pairs into chain failures.
            result = bucket_pair(o0_loader, o0_address, o3_loader,
                                 o3_address, o0_abi, resolver=res,
                                 budget=budget)
            abandoned += 1
        result.package, result.name = package, name
        if result.census is not None:
            result.census.label = f"{package}/{name}"
        results.append(result)
    return both_chains, abandoned, results


def _progress(done, total, started):
    """A line that is overwritten, so a long run shows it is still moving.

    V0 prints nothing until it is finished, which on 3000 pairs is half an
    hour of not knowing whether it is working or wedged.
    """
    elapsed = time.time() - started
    rate = done / elapsed if elapsed else 0
    left = (total - done) / rate if rate else 0
    print(f"\r  {done}/{total} pairs  {elapsed / 60:.1f} min elapsed  "
          f"{rate:.1f} pairs/s  ~{left / 60:.0f} min left   ",
          end="", file=sys.stderr, flush=True)
    if done == total:
        print(file=sys.stderr)


def run_v0(conn, count=3000, seed=0, budget=V0_BUDGET, split="train",
           workers=1):
    """Run V0's three layers on a sample and return (bare, stubbed, chained).

    Needs the corpus binaries on disk; this is the command's body. Each
    process keeps its own cache of parsed binaries, so a package's -O0 and
    -O3 files are opened once per worker rather than once per pair.

    workers > 1 spreads the pairs over processes. The buckets and their order
    do not change with it: each pair is judged from its own task and the
    results come back in the tasks' order (parallel.mapped).
    """
    print("  sampling pairs...", file=sys.stderr, flush=True)
    pairs = sample_pairs(conn, split=split, count=count, seed=seed)
    print("  indexing siblings for the constructor chain...",
          file=sys.stderr, flush=True)
    siblings = siblings_by_file(conn, split=split)

    tasks = []
    for (package, decl, name), o0, o3 in pairs:
        # Each side's chain comes from its own binary's siblings, so a
        # context holding a pointer into the binary that built it stays valid
        # (docs/verifier.md, constructor chains). Resolved here rather than in
        # the worker, because the sibling index is one large object and the
        # chain it yields is a few values.
        tasks.append((
            package, name,
            o0["path"], o0["address"], o0["abi"],
            o3["path"], o3["address"],
            chain_for(name, o0["abi"], siblings.get((package, decl, "O0"), [])),
            chain_for(name, o3["abi"], siblings.get((package, decl, "O3"), [])),
            budget,
        ))

    bare = V0Report(layer="bare")
    stubbed = V0Report(layer="stubbed")
    chained = V0Report(layer="chained")
    print(f"  {len(tasks)} pairs x 3 layers over {workers} worker(s)",
          file=sys.stderr, flush=True)
    started = time.time()

    def tick(done, total):
        if done <= 5 or done % 25 == 0 or done == total:
            _progress(done, total, started)

    for found, abandoned, results in mapped(judge_true_pair, tasks, workers,
                                            order_by=lambda task: task[2],
                                            on_result=tick):
        if found:
            chained.chains_found += 1
        chained.chains_abandoned += abandoned
        for report, result in zip((bare, stubbed, chained), results):
            report.add(result)
    return bare, stubbed, chained


def _print_report(report: V0Report):
    print(f"\n=== layer: {report.layer}   ({report.total} pairs)")
    for bucket, n in report.buckets.most_common():
        print(f"  {bucket:24} {n:6}  {100 * n / report.total:5.1f}%")
    completed = report.buckets.get(Bucket.COMPLETED, 0)
    if completed:
        agreed = report.agreement.get(Bucket.AGREED, 0)
        disagreed = report.agreement.get(Bucket.DISAGREED, 0)
        print(f"  of completed: {agreed} agreed, {disagreed} DISAGREED "
              f"(false refutations to investigate)")
        pcts = report.instruction_percentiles()
        if pcts:
            median, p90, p99, top = pcts
            print(f"  instructions of finishers: median {median}, p90 {p90}, "
                  f"p99 {p99}, max {top}")
    if report.imports_missing:
        print("  imports to stub next (top 15):")
        for name, n in report.imports_missing.most_common(15):
            print(f"      {name:24} {n:6}")
    if report.stubs_declined:
        print("  stubs that declined (top 10) - a stub exists but could not"
              " serve the call:")
        for name, n in report.stubs_declined.most_common(10):
            print(f"      {name:40} {n:6}")
    for d in report.disagreements[:20]:
        print(f"      DISAGREED {d.package}/{d.name}: {d.detail}")


def _report_dict(report):
    return {
        "layer": report.layer,
        "total": report.total,
        "buckets": dict(report.buckets),
        "agreement": dict(report.agreement),
        "imports_missing": dict(report.imports_missing.most_common()),
        "stubs_declined": dict(report.stubs_declined.most_common()),
        "instruction_percentiles": report.instruction_percentiles(),
        "chains_found": report.chains_found,
        "chains_abandoned": report.chains_abandoned,
        "disagreements": [
            {"package": d.package, "name": d.name, "detail": d.detail}
            for d in report.disagreements
        ],
    }


def cmd_verify_v0(args):
    import json as _json

    from elenchus.db import connect
    from elenchus.emulation.parallel import default_workers

    # The flag is left unset by default so the number is chosen from the
    # machine rather than written into the command line; 1 is the serial
    # path and gives the same report.
    if getattr(args, "workers", None) is None:
        args.workers = default_workers()
    print(f"[workers: {args.workers}]")

    conn = connect(args.db)
    bare, stubbed, chained = run_v0(conn, count=args.count, seed=args.seed,
                                    budget=args.budget, workers=args.workers)
    _print_report(bare)
    _print_report(stubbed)
    _print_report(chained)
    census = aggregate(stubbed.census, args.budget) if stubbed.census else None
    if census:
        for line in census_lines(census, "V0"):
            print(line)

    bare_done = bare.buckets.get(Bucket.COMPLETED, 0)
    stub_done = stubbed.buckets.get(Bucket.COMPLETED, 0)
    chain_done = chained.buckets.get(Bucket.COMPLETED, 0)
    forced_done = chained.buckets.get(Bucket.COMPLETED_FORCED, 0)
    total = bare.total or 1
    print(f"\ncoverage: bare {100 * bare_done / total:.1f}%, "
          f"stubbed {100 * stub_done / total:.1f}%, "
          f"chained {100 * chain_done / total:.1f}%")
    print(f"  the stubs are worth {100 * (stub_done - bare_done) / total:.1f} "
          f"points, the chains {100 * (chain_done - stub_done) / total:.1f} "
          f"({chained.chains_found} pairs had an initialiser on both sides, "
          f"{chained.chains_abandoned} of those fell back when it failed)")
    if forced_done:
        print(f"  a further {100 * forced_done / total:.1f}% agreed only where "
              f"a branch was forced - real evidence from code the first tier "
              f"cannot reach, and weaker than a feasible survival")

    if args.out:
        payload = {
            "count": args.count, "seed": args.seed, "budget": args.budget,
            "workers": args.workers,
            "bare": _report_dict(bare), "stubbed": _report_dict(stubbed),
            "chained": _report_dict(chained),
            "census": census,
        }
        with open(args.out, "w") as f:
            _json.dump(payload, f, indent=1)
        print(f"\nwritten to {args.out}")
    return 0


def _first_refute_reason(comparison):
    for r in comparison.inputs:
        if r.verdict is Verdict.REFUTED:
            return r.reason
    return ""


def _inconclusive_bucket(comparison):
    """Map an all-inconclusive comparison to a bucket, by the exact Status.

    Every input that stopped a run carries the harness Status that stopped it
    (compare.InputResult.status). The bucket is the most common such status
    across the inputs, translated through _STATUS_BUCKET - no string matching,
    so the count of, say, faults is exactly the count of faults. An import is
    named from its detail so the histogram can point at the next stub.

    An input with no status is one that ran but had nothing to compare (a
    garbage-dependent return, no memory written); if that is all there is, the
    pair is UNJUDGED - it ran, it just decided nothing.
    """
    statuses = Counter()
    import_names = Counter()
    declined = Counter()
    for r in comparison.inputs:
        if r.status is None:
            statuses[None] += 1
            continue
        statuses[r.status] += 1
        if r.status is Status.IMPORT_WITHOUT_STUB:
            name = r.detail.get("detail", "")
            import_names[name.split(":")[0].strip()] += 1
        elif r.status is Status.STUB_DECLINED:
            # Keep the whole "name: reason" so the histogram says which stub
            # refused and why - free of an unknown pointer is a different
            # thing to fix from a size past the sanity bound.
            declined[r.detail.get("detail", "")] += 1

    ranked = [s for s in statuses if s is not None]
    if not ranked:
        return PairResult("", "", Bucket.UNJUDGED)

    status = max(ranked, key=lambda s: (statuses[s], s.value))
    bucket = _STATUS_BUCKET[status]
    detail = ""
    if status is Status.IMPORT_WITHOUT_STUB and import_names:
        detail = import_names.most_common(1)[0][0]
    elif status is Status.STUB_DECLINED and declined:
        detail = declined.most_common(1)[0][0]
    return PairResult("", "", bucket, detail=detail)
