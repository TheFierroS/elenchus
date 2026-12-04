"""`elenchus verify`: test one equivalence claim from the command line.

Exit codes are part of the contract - scripts and the MCP server branch on
them - and follow diff's convention, with one code added for what diff
never has to say:

    0  survived      no input refuted the claim
    1  refuted       a counterexample was found
    2  error         a usage or environment problem: no claim was tested
    3  inconclusive  the claim could not be put to a test either way

argparse already exits 2 on a usage error, which is why "error" is 2.

`elenchus replay` tests a certificate's claim again: 0 when the new
certificate is the old one, 1 when anything differs, 2 on an error.
"""

import argparse
import json
import sys
from pathlib import Path

from elenchus import targets
from elenchus.claims import dialects
from elenchus.claims.reference import LEVELS, ToolchainMissing
from elenchus.claims.replay import CannotReplay, replay
from elenchus.claims.verify import (
    DEFAULT_BUDGET,
    DEFAULT_INPUTS,
    DEFAULT_SEED,
    verify_equivalence,
)

EXIT_SURVIVED = 0
EXIT_REFUTED = 1
EXIT_ERROR = 2
EXIT_INCONCLUSIVE = 3

EXIT_REPRODUCED = 0
EXIT_DIFFERS = 1

EXIT_CODES = {"survived": EXIT_SURVIVED, "refuted": EXIT_REFUTED,
              "inconclusive": EXIT_INCONCLUSIVE}

BUILD_LOG_LINES = 12  # of the compiler's output, shown when a claim does not build


def add_parser(sub):
    verify = sub.add_parser(
        "verify",
        help="test whether a function in a binary behaves as a C function",
        description="Test the claim that the function at ADDRESS in BINARY "
                    "behaves as FUNCTION in SOURCE. Exit status: 0 survived, "
                    "1 refuted, 2 error, 3 inconclusive.")
    verify.add_argument("binary", help="the PE binary holding the function")
    verify.add_argument("address", type=lambda s: int(s, 0),
                        help="the function's address in the image, e.g. 0x140012340")
    verify.add_argument("--source", required=True,
                        help="the C file the claim is written in")
    verify.add_argument("--function", required=True,
                        help="the function in SOURCE the claim is about")
    verify.add_argument("--out", default=None,
                        help="write the certificate to this JSON file")
    verify.add_argument("--json", action="store_true",
                        help="print the certificate instead of a summary")
    verify.add_argument("--level", choices=LEVELS, default="O0",
                        help="optimisation level K is built at (default: O0)")
    verify.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"input seed (default: {DEFAULT_SEED})")
    verify.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                        help=f"instructions per run (default: {DEFAULT_BUDGET})")
    verify.add_argument("--inputs", type=int, default=DEFAULT_INPUTS,
                        help=f"input vectors (default: {DEFAULT_INPUTS})")
    verify.add_argument("--target", default=None, choices=targets.NAMES,
                        help="the kind of binary (default: read from its "
                             "header - 64- or 32-bit PE)")
    verify.add_argument("--dialect", default=dialects.DEFAULT,
                        choices=dialects.NAMES,
                        help="the C the claim is written in: plain C, or a "
                             "decompiler's pseudocode pasted as it stands "
                             f"(default: {dialects.DEFAULT}; "
                             "docs/equivalence.md, EQ15)")
    verify.add_argument("--variable", action="append", default=[],
                        type=_variable, metavar="NAME=ADDRESS",
                        help="a variable of the claim is the binary's variable "
                             "at ADDRESS, e.g. counter=0x140003010; repeat "
                             "for each (docs/equivalence.md, EQ7)")
    verify.set_defaults(func=cmd_verify)
    return verify


def _variable(text):
    """NAME=ADDRESS, as --variable takes it."""
    name, sep, address = text.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=ADDRESS, got {text!r}")
    try:
        return name.strip(), int(address, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{address!r} is not an address") from None


def _value(detail_value):
    """A recorded return as a person reads it: ["int", 7] -> 0x7."""
    if isinstance(detail_value, list) and len(detail_value) == 2:
        kind, value = detail_value
        return f"{value:#x}" if kind == "int" else f"{kind} bits {value:#x}"
    return str(detail_value)


def summary(cert: dict) -> str:
    claim = cert["claim"]
    lines = [
        f"claim      {claim['address']} in {claim['binary']['name']}"
        f"  behaves as  {claim['function']}",
        f"signature  {claim['signature'] or '-'}",
    ]
    if claim.get("dialect"):
        lines.append(f"dialect    {claim['dialect']}")
    lines += [
        f"verdict    {cert['verdict'].upper()}: {cert['reason']}",
    ]
    if cert["refutation"]:
        r = cert["refutation"]
        args = ", ".join(f"{a:#x}" for a in r["args"])
        lines.append(f"input      #{r['input']} ({args})")
        detail = r["detail"]
        if "Q" in detail and "K" in detail:
            lines.append(f"           binary returned {_value(detail['Q'])}, "
                         f"claim returned {_value(detail['K'])}")
        elif detail:
            lines.append(f"           {json.dumps(detail)}")
    elif cert["survival"]:
        s = cert["survival"]
        what = []
        if s["saw_return"]:
            what.append("the return value")
        if s["compared_bytes"]:
            what.append(f"{s['compared_bytes']} written bytes")
        lines.append(f"compared   {' and '.join(what) or 'nothing'} "
                     f"on {s['inputs']} input(s)")
        if s["forced_only"]:
            lines.append("           only on forced paths: weaker evidence")
        elif s.get("invented_only"):
            lines.append("           only where a run read memory we invented:"
                         " weaker evidence")
    elif cert.get("build_log"):
        log = cert["build_log"].strip().splitlines()[:BUILD_LOG_LINES]
        lines += ["compiler   " + line for line in log]
    from elenchus.explore import _seen
    lines += _seen(cert.get("observations", ()))
    return "\n".join(lines)


def cmd_verify(args) -> int:
    try:
        source = Path(args.source).read_text()
        cert = verify_equivalence(args.binary, args.address, source,
                                  args.function, level=args.level,
                                  seed=args.seed, budget=args.budget,
                                  inputs=args.inputs,
                                  variables=dict(args.variable) or None,
                                  target=(args.target or
                                          targets.for_binary(args.binary)),
                                  dialect=args.dialect)
    except (OSError, ValueError, ToolchainMissing) as e:
        print(f"elenchus verify: {e}", file=sys.stderr)
        return EXIT_ERROR

    if args.out:
        Path(args.out).write_text(json.dumps(cert, indent=1) + "\n")
    print(json.dumps(cert, indent=1) if args.json else summary(cert))
    if args.out and not args.json:
        print(f"certificate written to {args.out}")
    return EXIT_CODES[cert["verdict"]]


def add_replay_parser(sub):
    again = sub.add_parser(
        "replay",
        help="test a certificate's claim again and check the result is the same",
        description="Rebuild K from the certificate's source, rerun every input "
                    "against BINARY, and compare the new certificate with the old. "
                    "Exit status: 0 reproduced, 1 differs, 2 error.")
    again.add_argument("certificate", help="a certificate written by elenchus verify")
    again.add_argument("binary", help="the binary the certificate is about "
                                      "(its sha256 must match)")
    again.set_defaults(func=cmd_replay)
    return again


def cmd_replay(args) -> int:
    try:
        old = json.loads(Path(args.certificate).read_text())
        new, found = replay(old, args.binary)
    except (OSError, ValueError, KeyError, ToolchainMissing) as e:
        # CannotReplay and a malformed JSON file are ValueErrors; a
        # certificate missing a field is a KeyError.
        kind = "" if isinstance(e, CannotReplay) else f"{type(e).__name__}: "
        print(f"elenchus replay: {kind}{e}", file=sys.stderr)
        return EXIT_ERROR

    then, now = old.get("elenchus", {}), new["elenchus"]
    if then.get("commit") != now["commit"]:
        print(f"recorded by elenchus {then.get('version')} ({then.get('commit')}), "
              f"replayed by {now['version']} ({now['commit']})")
    if not found:
        print(f"REPRODUCED: {new['verdict']}, {len(new['results'])} input(s), "
              f"every field the same")
        return EXIT_REPRODUCED
    print(f"DIFFERS in {len(found)} place(s):")
    for line in found:
        print(f"  {line}")
    return EXIT_DIFFERS
