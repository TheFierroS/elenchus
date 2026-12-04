"""Command line interface for Elenchus."""

import argparse
import os
import sys
import time
from pathlib import Path

import pyghidra

from elenchus.check import CHECKS, WARNINGS, close_stale_runs
from elenchus.claims.cli import add_parser as add_verify_parser
from elenchus.claims.cli import add_replay_parser
from elenchus.claims.d0 import add_parser as add_d0_parser
from elenchus.claims.measure import add_parsers as add_measure_parsers
from elenchus.corpus.build import load_manifest
from elenchus.corpus.cli import cmd_build_corpus
from elenchus.corpus.dataset import (
    assign_splits,
    candidate_rows,
    eligible_rows,
    leakage,
    load_splits,
    package_sizes,
    report,
    store_splits,
    training_runs,
)
from elenchus.corpus.gaps import cmd_corpus_gap, known_gaps
from elenchus.corpus.prune import cmd_prune_corpus
from elenchus.corpus.refresh import cmd_refresh_truth
from elenchus.db import connect, finish_run, set_run_tool_version, start_run
from elenchus.emulation.r0 import cmd_verify_r0
from elenchus.emulation.v0 import cmd_verify_v0
from elenchus.encoder.cli import cmd_train, cmd_vocab
from elenchus.evaluation.baselines import all_baselines
from elenchus.evaluation.metrics import evaluate, format_packages, format_table
from elenchus.evaluation.store import (
    format_history,
    history,
    record,
    task_params,
)
from elenchus.evaluation.task import retrieval_task
from elenchus.explore import add_parser as add_run_parser
from elenchus.extract.ghidra import (
    extract_blocks,
    extract_calls,
    extract_functions,
    extract_imports,
    extract_strings,
    ghidra_version,
    open_fresh,
    pdata_entry_points,
    register_binary,
    seed_functions_from_pdata,
)
from elenchus.extract.instructions import extract_code, function_index
from elenchus.inspect import find_functions, render, sample_functions, summarise
from elenchus.transfer import cmd_export_training, cmd_import_runs


def cmd_scan(args):
    """Analyse a binary with Ghidra and record what it finds."""
    started = time.time()
    from elenchus.extract.ghidra import quiet_pyghidra
    quiet_pyghidra()
    pyghidra.start()
    conn = connect(args.db)

    run_id = start_run(
        conn,
        "extract",
        tool="ghidra",
        params={
            "binary": args.binary,
            "min_string_length": args.min_string_length,
            "keep_unreferenced_strings": args.keep_unreferenced_strings,
        },
    )

    try:
        with pyghidra.open_program(args.binary) as api:
            program = api.getCurrentProgram()
            arch = str(program.getLanguageID())
            set_run_tool_version(conn, run_id, ghidra_version(program))
            seeded = seed_functions_from_pdata(
                program, pdata_entry_points(args.binary))

            binary_id = register_binary(conn, args.binary, arch)
            functions = extract_functions(conn, binary_id, run_id, program)
            imports = extract_imports(conn, binary_id, run_id, program)
            calls = extract_calls(conn, binary_id, run_id, program, functions)
            blocks = extract_blocks(conn, binary_id, run_id, program, functions)
            coded = extract_code(conn, binary_id, run_id, program, functions)
            strings = extract_strings(
                conn,
                binary_id,
                run_id,
                program,
                functions,
                args.min_string_length,
                args.keep_unreferenced_strings,
            )
    except Exception:
        finish_run(conn, run_id, "failed")
        raise

    finish_run(conn, run_id, "ok")

    print(f"binary   : {args.binary}")
    print(f"arch     : {arch}")
    print(f"run      : {run_id}")
    print(f"id       : {binary_id}")
    print(f"functions: {len(functions)} ({seeded} recovered from .pdata)")
    print(f"imports  : {len(imports)}")
    print(f"calls    : {calls}")
    print(f"blocks   : {blocks}")
    print(f"code     : {coded} functions")
    print(f"strings  : {strings}")
    print(f"elapsed  : {time.time() - started:.1f}s")
    return 0


def cmd_extract_code(args):
    """Add instruction listings to binaries already in the database.

    Week 4 introduced function_code, so every binary scanned before it has
    functions, blocks and calls but no code. Rescanning through build-corpus
    would recompile everything for nothing; this walks the binaries already
    recorded and extracts only what is missing. Ghidra reuses its cached
    analysis, so the second pass over a binary is cheap.
    """
    pyghidra.start()
    conn = connect(args.db)

    # The debug twin of a corpus binary is never an analysis target - it
    # exists to be read for DWARF - and its code is the stripped twin's code
    # stored twice, so it is left out whatever else is asked for.
    conditions = [
        "id NOT IN (SELECT binary_id FROM corpus_binaries WHERE stripped = 0)"
    ]
    if args.only_corpus:
        conditions.append("id IN (SELECT binary_id FROM corpus_binaries)")

    rows = conn.execute(
        "SELECT id, path FROM binaries WHERE "
        + " AND ".join(conditions)
        + " ORDER BY id"
    ).fetchall()

    done = 0
    skipped = []
    for row in rows:
        path = Path(row["path"])

        if args.skip_existing and conn.execute(
            "SELECT 1 FROM function_code WHERE binary_id = ? LIMIT 1",
            (row["id"],),
        ).fetchone():
            continue

        if not path.exists():
            skipped.append((row["id"], "file is gone"))
            continue

        run_id = start_run(
            conn, "extract", tool="ghidra", params={"binary": str(path),
                                                    "stage": "instructions"}
        )
        try:
            with open_fresh(path) as api:
                program = api.getCurrentProgram()
                set_run_tool_version(conn, run_id, ghidra_version(program))
                count = extract_code(
                    conn, row["id"], run_id,
                    program, function_index(conn, row["id"]),
                )
        except Exception as exc:
            finish_run(conn, run_id, "failed")
            skipped.append((row["id"], str(exc)[:120]))
            print(f"  {path.name:34} FAILED")
            continue

        finish_run(conn, run_id, "ok")
        done += 1
        print(f"  {path.name:34} {count} functions", flush=True)

    print()
    print(f"binaries done   : {done}/{len(rows)}")
    for binary_id, reason in skipped:
        print(f"  skipped {binary_id}: {reason}")
    return 0


def cmd_inspect(args):
    """Show functions with their ground truth, instructions, and tokens.

    Without arguments this is a filter over the corpus; with --sample it is
    the hand-check the week's exit criterion asks for, drawn reproducibly so
    the same fifty functions can be pulled up again.
    """
    conn = connect(args.db)

    truth = None
    if args.with_truth:
        truth = True
    if args.without_truth:
        truth = False

    rows = find_functions(
        conn,
        function_id=args.function_id,
        package=args.package,
        opt=args.opt,
        name=args.name,
        truth=truth,
        eligible=args.eligible,
    )

    if not rows:
        print("no function matched")
        return 1

    if args.sample:
        rows = sample_functions(rows, args.sample, args.seed)

    if args.list:
        print(f"{len(rows)} functions")
        for row in rows:
            print(summarise(row))
        return 0

    for index, row in enumerate(rows):
        if index:
            print()
            print("=" * 72)
            print()
        limit = args.max_instructions or None
        for line in render(conn, row, limit=limit):
            print(line)

    return 0


def cmd_dataset(args):
    """Report the trainable dataset, and assign or verify its split.

    Running this without --assign is a read: it says what would be excluded
    and what the current split looks like. With --assign it writes the
    assignment. Either way it ends with the leakage check, because a split
    that has never been checked is a split that cannot be trusted.
    """
    conn = connect(args.db)

    # Normalising every function is the expensive part, so it happens once
    # here and the candidates are handed to each step that needs them.
    rows = candidate_rows(conn)
    assignment = load_splits(conn)

    if args.assign or not assignment:
        sizes = package_sizes(eligible_rows(conn, rows))
        if not sizes:
            print("no eligible functions - run refresh-truth and extract-code first")
            return 1

        domains = {pkg.name: pkg.domain for pkg in load_manifest(args.manifest)}
        unlabelled = sorted(p for p in sizes if not domains.get(p))
        if unlabelled:
            print(f"warning: no domain in the manifest for {', '.join(unlabelled)}; "
                  "they are split as their own group")
        proposed = assign_splits(sizes, domains=domains)
        if args.assign and proposed != assignment and assignment:
            trained = training_runs(conn)
            if trained and not getattr(args, "force", False):
                moved = sorted(
                    p for p in set(proposed) | set(assignment)
                    if proposed.get(p) != assignment.get(p)
                )
                print(f"refused: {len(trained)} training run(s) already learnt from "
                      "the recorded split, and this assignment would change "
                      f"{len(moved)} package(s): {', '.join(moved[:8])}"
                      f"{' ...' if len(moved) > 8 else ''}")
                print("A model's test packages must stay unseen. Pass --force only "
                      "if every trained model will be discarded.")
                return 1
        assignment = proposed
        if args.assign:
            store_splits(conn, assignment)
        else:
            print("(no split recorded yet - showing what would be assigned)")

    for line in report(conn, assignment, rows):
        print(line)

    domains = {pkg.name: pkg.domain for pkg in load_manifest(args.manifest)}
    coverage = {}
    for package, split in assignment.items():
        coverage.setdefault(domains.get(package) or "unlabelled", set()).add(split)
    thin = sorted(d for d, splits in coverage.items() if len(splits) < 3)
    print()
    print(f"domains          : {len(coverage)}, "
          + ("every one in train, val and test" if not thin
             else f"missing a split: {', '.join(thin)}"))

    print()
    violations = leakage(conn, assignment, rows)
    if not violations:
        print("leakage check    : ok, no function appears in two splits")
        return 0

    print(f"leakage check    : {len(violations)} FAILED")
    for key, where in violations[:15]:
        print(f"    {key}  {' = '.join(where)}")
    if len(violations) > 15:
        print(f"    ... and {len(violations) - 15} more")
    return 1


def cmd_baselines(args):
    """Measure the model-free baselines on cross-optimisation retrieval.

    This is the bar. Run before any encoder exists, so that whatever the
    encoder scores later can be read as better or worse than something,
    rather than as a number on its own.
    """
    conn = connect(args.db)

    queries, pool, gold = retrieval_task(
        conn,
        split=args.split,
        query_opt=args.query_opt,
        pool_opt=args.pool_opt,
    )

    if not queries:
        print(f"no queries for split={args.split} "
              f"{args.query_opt} -> {args.pool_opt}; run dataset --assign first")
        return 1

    params = task_params(
        conn, args.split, args.query_opt, args.pool_opt, args.seed
    )

    print(f"task    : {args.split} split, -{args.query_opt} query "
          f"-> -{args.pool_opt} pool")
    print(f"queries : {len(queries)}   pool: {len(pool)}")
    print(f"corpus  : {params['dataset']}")
    print()

    run_id = start_run(conn, "eval", tool="baselines", params=params,
                       seed=args.seed)

    try:
        scorers = list(all_baselines(args.seed))
        for path in getattr(args, "encoder", None) or []:
            from elenchus.encoder.scorer import EncoderScorer
            from elenchus.encoder.train import encoder_label, load_checkpoint

            model, vocab, meta = load_checkpoint(path)
            scorers.append(EncoderScorer(
                model, vocab, max_len=model.config.max_len,
                name=encoder_label(conn, path, model, vocab, meta)))

        results = {}
        for scorer in scorers:
            started = time.time()
            results[scorer.name] = evaluate(scorer, queries, pool, gold)
            print(f"  {scorer.name:<24} {time.time() - started:6.1f}s",
                  flush=True)
    except Exception:
        finish_run(conn, run_id, "failed")
        raise

    if not args.no_record:
        record(conn, run_id, params, results)
    finish_run(conn, run_id, "ok")

    print()
    for line in format_table(results):
        print(line)
    for metric in ("mrr", "recall@10"):
        lines = format_packages(results, metric)
        if lines:
            print()
            for line in lines:
                print(line)

    return 0


def cmd_measurements(args):
    """Show what has been measured before, newest first."""
    conn = connect(args.db)
    for line in format_history(
        history(conn, split=args.split, method=args.method, limit=args.limit)
    ):
        print(line)
    return 0


def cmd_check(args):
    """Run every consistency check and report.

    Exits non-zero on a defect, not on a warning: an interrupted run is
    worth seeing but does not mean the database is broken, and a command
    that goes red for something harmless gets ignored when it goes red for
    something real.
    """
    conn = connect(args.db)

    if args.close_stale:
        closed = close_stale_runs(conn, args.stale_minutes)
        print(f"closed {closed} run(s) open for over "
              f"{args.stale_minutes} minutes")
        print()

    defects = 0
    warnings = 0

    for label, check in CHECKS:
        violations = check(conn)
        count = len(violations)

        if count == 0:
            status = "ok"
        elif label in WARNINGS:
            status = f"{count} warning"
            warnings += count
        else:
            status = f"{count} FAILED"
            defects += count

        print(f"{label:22} {status}")

        for violation in violations[:10]:
            print(f"    {violation}")
        if count > 10:
            print(f"    ... and {count - 10} more")

    gaps = known_gaps(conn)
    if gaps:
        print()
        print("known gaps (recorded, not warned about):")
        for package, levels in gaps.items():
            for level, reason in levels.items():
                print(f"    {package} -{level}: {reason}")

    if warnings and not defects:
        print()
        print("warnings only: nothing is corrupt, but some run was cut short")

    return 1 if defects else 0


DEFAULT_DB = "data/elenchus.db"


def default_database():
    """Where to work, unless --db says otherwise.

    ELENCHUS_DB exists because a project ends up with more than one database
    - one for a corpus, one for a scratch scan - and typing --db on every
    command is the kind of repetition that eventually gets skipped. An hour
    was lost to reading an empty database while the real one sat next to it.
    """
    return os.environ.get("ELENCHUS_DB", DEFAULT_DB)


def build_parser():
    parser = argparse.ArgumentParser(prog="elenchus")
    parser.add_argument(
        "--db",
        default=default_database(),
        help="path to the database file "
             "(default: $ELENCHUS_DB, or data/elenchus.db)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="analyse a binary and record observations")
    scan.add_argument("binary", help="path to the binary to analyse")
    scan.add_argument(
        "--min-string-length",
        type=int,
        default=4,
        help="ignore strings shorter than this (default: 4)",
    )
    scan.add_argument(
        "--keep-unreferenced-strings",
        action="store_true",
        help="also record strings that no function references",
    )
    scan.set_defaults(func=cmd_scan)

    # The user's command: test one claim (docs/equivalence.md).
    add_verify_parser(sub)
    add_replay_parser(sub)
    add_measure_parsers(sub)
    add_d0_parser(sub)
    add_run_parser(sub)

    v0 = sub.add_parser(
        "verify-v0",
        help="measure how much of the corpus the verifier can run (V0)",
    )
    v0.add_argument("--count", type=int, default=3000,
                    help="how many true pairs to sample")
    v0.add_argument("--seed", type=int, default=0,
                    help="the sample seed, recorded with the result")
    v0.add_argument("--budget", type=int, default=5_000,
                    help="instruction budget per run")
    v0.add_argument("--out", default=None,
                    help="write the full result to this JSON file")
    v0.add_argument(
        "--workers", type=int, default=None,
        help="judge pairs in this many processes (default: half the cores, "
             "capped at 8; 1 is the serial path and gives identical results)",
    )

    v0.set_defaults(func=cmd_verify_v0)

    # R0 is V0's other half: V0 asks whether the verifier ever refutes a
    # claim that is true, R0 whether it can refute one that is false. A
    # verifier that refuses to refute anything passes V0 perfectly and is
    # useless, so the two are read together (elenchus/emulation/r0.py).
    r0 = sub.add_parser(
        "verify-r0",
        help="measure how well the verifier catches a false claim (R0)",
    )
    r0.add_argument("--count", type=int, default=300,
                    help="how many deliberately wrong pairs to sample")
    r0.add_argument("--seed", type=int, default=0,
                    help="the sample seed, recorded with the result")
    r0.add_argument("--budget", type=int, default=5_000,
                    help="instruction budget per run")
    r0.add_argument("--out", default=None,
                    help="write the full result to this JSON file")
    r0.add_argument(
        "--workers", type=int, default=None,
        help="judge pairs in this many processes (default: half the cores, "
             "capped at 8; 1 is the serial path and gives identical results)",
    )
    r0.set_defaults(func=cmd_verify_r0)

    check = sub.add_parser("check", help="run consistency checks on the database")
    check.add_argument(
        "--close-stale",
        action="store_true",
        help="mark long-open runs as failed before checking",
    )
    check.add_argument(
        "--stale-minutes",
        type=int,
        default=60,
        help="how old an open run must be to count as abandoned (default: 60)",
    )
    check.set_defaults(func=cmd_check)

    code = sub.add_parser(
        "extract-code",
        help="add instruction listings to binaries already in the database",
    )
    code.add_argument(
        "--only-corpus",
        action="store_true",
        help="restrict to corpus binaries, leaving one-off scans alone",
    )
    code.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip binaries that already have listings",
    )
    code.set_defaults(func=cmd_extract_code)

    inspect = sub.add_parser(
        "inspect",
        help="show a function's ground truth, instructions, and tokens",
    )
    inspect.add_argument(
        "--function-id", type=int, help="inspect one function by its id"
    )
    inspect.add_argument("--package", help="restrict to one corpus package")
    inspect.add_argument("--opt", help="restrict to one optimisation level, e.g. O0")
    inspect.add_argument("--name", help="restrict to one ground-truth name")
    inspect.add_argument(
        "--with-truth",
        action="store_true",
        help="only functions the compiler named",
    )
    inspect.add_argument(
        "--without-truth",
        action="store_true",
        help="only functions with no ground truth, i.e. runtime glue",
    )
    inspect.add_argument(
        "--eligible",
        action="store_true",
        help="only functions the dataset actually keeps",
    )
    inspect.add_argument(
        "--sample", type=int, help="draw this many at random instead of all"
    )
    inspect.add_argument(
        "--seed", type=int, default=1, help="seed for --sample (default: 1)"
    )
    inspect.add_argument(
        "--list",
        action="store_true",
        help="one line per function instead of the full listing",
    )
    inspect.add_argument(
        "--max-instructions",
        type=int,
        default=40,
        help="truncate long listings (default: 40, 0 for all)",
    )
    inspect.set_defaults(func=cmd_inspect)

    corpus = sub.add_parser(
        "build-corpus", help="compile, scan, and store ground truth for packages"
    )
    corpus.add_argument(
        "--force",
        action="store_true",
        help="start even if another run looks active on this database",
    )
    corpus.add_argument(
        "--rebuild",
        action="store_true",
        help="compile and scan every level again, even stored ones and known gaps",
    )
    corpus.add_argument(
        "--rescan",
        action="store_true",
        help="scan stored packages again from their compiled binaries, "
             "after extraction has changed",
    )
    corpus.add_argument(
        "--only",
        nargs="+",
        metavar="PACKAGE",
        help="work only on these manifest packages",
    )
    corpus.add_argument(
        "--manifest",
        default="elenchus/corpus/manifest.toml",
        help="path to the package manifest",
    )
    corpus.add_argument(
        "--work-dir",
        default="data/corpus",
        help="where to download sources and write built binaries",
    )
    corpus.set_defaults(func=cmd_build_corpus)

    refresh = sub.add_parser(
        "refresh-truth",
        help="re-read ground truth from the debug twins, no Ghidra needed",
    )
    refresh.set_defaults(func=cmd_refresh_truth)

    prune = sub.add_parser(
        "prune-corpus",
        help="unregister duplicate corpus binaries left by a repeated build",
    )
    prune.add_argument(
        "--apply",
        action="store_true",
        help="actually unregister them (otherwise only report)",
    )
    prune.set_defaults(func=cmd_prune_corpus)

    export = sub.add_parser(
        "export-training",
        help="write a small database holding only what training reads",
    )
    export.add_argument(
        "--out",
        required=True,
        help="path for the new database (refuses to overwrite)",
    )
    export.set_defaults(func=cmd_export_training)

    bring = sub.add_parser(
        "import-runs",
        help="record the runs an exported database collected elsewhere",
    )
    bring.add_argument("path", help="the exported database, after it came back")
    bring.add_argument(
        "--apply",
        action="store_true",
        help="actually record them (otherwise only report)",
    )
    bring.set_defaults(func=cmd_import_runs)

    gap = sub.add_parser(
        "corpus-gap",
        help="record, remove or list corpus levels missing on purpose",
    )
    gap_actions = gap.add_subparsers(dest="action", required=True)
    gap_add = gap_actions.add_parser("add", help="record a level as a known gap")
    gap_add.add_argument("package")
    gap_add.add_argument("level", choices=["O0", "O1", "O2", "O3"])
    gap_add.add_argument("--reason", required=True,
                         help="why the level is missing; kept with the record")
    gap_remove = gap_actions.add_parser(
        "remove", help="delete a gap record, so the level is retried and warned about")
    gap_remove.add_argument("package")
    gap_remove.add_argument("level", choices=["O0", "O1", "O2", "O3"])
    gap_actions.add_parser("list", help="show every recorded gap")
    gap.set_defaults(func=cmd_corpus_gap)

    dataset = sub.add_parser(
        "dataset",
        help="report the trainable dataset and check its split for leakage",
    )
    dataset.add_argument(
        "--assign",
        action="store_true",
        help="recompute and store the package split",
    )
    dataset.add_argument(
        "--manifest",
        default="elenchus/corpus/manifest.toml",
        help="where package domains are read from",
    )
    dataset.add_argument(
        "--force",
        action="store_true",
        help="with --assign, change the split even though a model was trained on it",
    )
    dataset.set_defaults(func=cmd_dataset)

    vocab = sub.add_parser(
        "vocab", help="build the encoder vocabulary from the train split")
    vocab.add_argument("--out", default="models/vocab.json",
                       help="where to write it (default: models/vocab.json)")
    vocab.add_argument("--min-functions", type=int, default=5,
                       help="keep tokens seen in at least this many train functions")
    vocab.set_defaults(func=cmd_vocab)

    training = sub.add_parser("train", help="train the encoder (mlm, then contrastive)")
    training.add_argument("stage", choices=["mlm", "contrastive"])
    training.add_argument("--out", required=True, help="directory for checkpoints")
    training.add_argument("--vocab", default="models/vocab.json")
    training.add_argument("--init", help="start from this checkpoint (e.g. the mlm one)")
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--per-package", type=int, default=8)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--temperature", type=float, default=0.07)
    training.add_argument("--queue-size", type=int, default=4096)
    training.add_argument("--momentum", type=float, default=0.999)
    training.add_argument("--max-len", type=int, default=None,
                          help="longest function read, in tokens (default: the "
                               "model's, 1024 for a new one)")
    training.add_argument("--patience", type=int, default=3)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--device", default="auto")
    training.add_argument("--max-steps", type=int, default=None,
                          help="stop after this many steps (for a quick check); "
                               "0 measures the untrained start and trains nothing")
    training.add_argument("--eval-every", type=int, default=None,
                          help="validate every N steps instead of after each epoch; "
                               "--patience then counts validations")
    training.add_argument("--checkpoint-activations", action="store_true",
                          help="recompute each layer in the backward pass instead of "
                               "storing its activations: less GPU memory, slower, "
                               "the same gradients")
    # Experiments on the data a run sees (docs/experiments.md: learning curve, E3).
    data = training.add_argument_group("data")
    data.add_argument("--train-fraction", type=float, default=None,
                      help="train on this share of train, for a learning curve")
    data.add_argument("--train-unit", choices=["identity", "package"],
                      default="identity",
                      help="what --train-fraction counts: functions or whole packages")
    data.add_argument("--eval-pair-share", type=float, default=None,
                      help="contrastive: draw the O0-O3 pair this often, where a "
                           "function has both (unset: uniform level pairs)")
    # Model size. Left unset, a new model takes EncoderConfig's defaults and a
    # model started with --init keeps its checkpoint's. Shape flags that
    # disagree with --init are refused; --dropout and --pooling may differ.
    size = training.add_argument_group(
        "model size", "unset: EncoderConfig defaults, or the --init checkpoint's")
    size.add_argument("--d-model", type=int, help="width of each token's vector (256)")
    size.add_argument("--layers", type=int, help="Transformer layers (4)")
    size.add_argument("--heads", type=int,
                      help="attention heads; must divide --d-model (4)")
    size.add_argument("--d-ff", type=int, help="feed-forward width in each layer (1024)")
    size.add_argument("--embed-dim", type=int, help="length of a function's vector (128)")
    size.add_argument("--dropout", type=float, help="dropout rate while training (0.1)")
    size.add_argument("--pooling", choices=["mean", "cls"],
                      help="how a function's vector is read off: mean or [CLS] (mean)")
    training.set_defaults(func=cmd_train)

    bases = sub.add_parser(
        "baselines",
        help="measure model-free retrieval baselines (the week 6 bar)",
    )
    bases.add_argument("--split", default="test", help="which split to score")
    bases.add_argument("--encoder", action="append",
                       help="also score this trained checkpoint (repeatable)")
    bases.add_argument("--query-opt", default="O0", help="query side, e.g. O0")
    bases.add_argument("--pool-opt", default="O3", help="pool side, e.g. O3")
    bases.add_argument("--seed", type=int, default=1)
    bases.add_argument(
        "--no-record",
        action="store_true",
        help="print the numbers without storing them",
    )
    bases.set_defaults(func=cmd_baselines)

    hist = sub.add_parser(
        "measurements", help="show past evaluation results"
    )
    hist.add_argument("--split", help="restrict to one split")
    hist.add_argument("--method", help="restrict to one method")
    hist.add_argument("--limit", type=int, default=40)
    hist.set_defaults(func=cmd_measurements)

    return parser


# The CUDA caching allocator, unless the user chose one. Validation embeds
# batches of many lengths, and the default allocator cannot reuse blocks
# across them: embedding the val pool and queries held 6.52 GiB for 2.40 GiB
# of tensors, and a contrastive epoch 9.00 GiB on an 8 GiB card, spilling
# into shared memory. Expandable segments held 2.67 GiB for the same work,
# with the same vectors. PyTorch reads the setting when CUDA first allocates,
# so it is set here, before any command imports torch.
CUDA_ALLOCATOR = "expandable_segments:True"


def default_cuda_allocator(environ=os.environ):
    """Set PYTORCH_CUDA_ALLOC_CONF if unset; return the value in force."""
    environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", CUDA_ALLOCATOR)
    return environ["PYTORCH_CUDA_ALLOC_CONF"]


def main(argv=None):
    default_cuda_allocator()
    args = build_parser().parse_args(argv)

    # Say which database is being used whenever it was not spelled out, so a
    # surprising result is traceable to the file it came from.
    if os.environ.get("ELENCHUS_DB") and "--db" not in (argv or sys.argv):
        print(f"[database: {args.db}]", file=sys.stderr)

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
