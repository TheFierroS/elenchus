"""`elenchus run`: one function, run once, and what it did (exploration).

Before there is a claim to test there is a question: what does this
function do with these arguments? `elenchus run` calls the function at an
address with the arguments given - integers, floats, and buffers whose
bytes are given - in the same emulator the verifier uses, with the same C
runtime stubs, and reports what it produced: the return value, what it
wrote into the buffers and the image's globals, the runtime calls it made,
the memory it allocated. Nothing is compared and nothing is judged; this
is the exploration mode, kept apart from verification (docs/roadmap.md).

The run is made twice, with the stack's garbage and every byte nobody gave
filled from two seeds, as the verifier's two seeds are. Where the two runs
differ, the result rests on memory the function was never given - an
uninitialised local, a buffer read past its end - and the report says so
rather than show one of them as the answer.
"""

import hashlib
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

from elenchus import targets

SCHEMA = "elenchus.run/1"
SEEDS = (1, 2)
DEFAULT_BUDGET = 5_000_000
POINTEE_LIMIT = 256       # bytes shown of what a returned pointer points at
SHOWN = 64                # bytes of a buffer shown in the text summary

EXIT_COMPLETED = 0
EXIT_NOT_COMPLETED = 1    # the run faulted, ran out, or met an import it
#                           has no stub for
EXIT_ERROR = 2


class BadArgument(ValueError):
    """An argument the command line cannot turn into a value."""


@dataclass
class Argument:
    text: str             # as given
    kind: str             # int, float, buffer
    value: int = 0        # the register's value: the integer, the float's
    #                       bits, or the buffer's address
    size: int = 8         # float: 4 or 8
    given: bytes = b""    # a buffer's bytes before the call


@dataclass
class Report:
    binary: Path
    address: int
    arguments: list
    returns: str
    target: str = targets.DEFAULT
    runs: list = field(default_factory=list)      # one Outcome per seed
    # (world, Outcome, parting) for every other world the function looked
    # for (M3): its first seed's run there, and where its path left the
    # clean run's (world.parting).
    worlds: list = field(default_factory=list)


def parse_argument(text: str, index: int, arch=None) -> Argument:
    """One argument as the command line gives it.

    5, -1, 0x10        an integer, in a register or stack slot
    f64:1.5, f32:1.5   a double or a float, in an XMM register or a slot
    str:hello          a buffer holding the text and its NUL
    hex:00ff10         a buffer holding these bytes
    buf:64             a buffer of 64 zero bytes
    """
    from elenchus.emulation.arch import X64

    arch = arch or X64
    prefix, sep, rest = text.partition(":")
    address = arch.input_base + (index + 1) * arch.buffer_stride
    try:
        if not sep:
            return Argument(text, "int", int(text, 0))
        if prefix in ("f64", "double"):
            bits = struct.unpack("<Q", struct.pack("<d", float(rest)))[0]
            return Argument(text, "float", bits, 8)
        if prefix in ("f32", "float"):
            bits = struct.unpack("<I", struct.pack("<f", float(rest)))[0]
            return Argument(text, "float", bits, 4)
        if prefix == "str":
            return Argument(text, "buffer", address,
                            given=rest.encode("utf-8") + b"\0")
        if prefix == "hex":
            return Argument(text, "buffer", address,
                            given=bytes.fromhex(rest.replace(" ", "")))
        if prefix == "buf":
            size = int(rest, 0)
            if not 0 < size <= arch.buffer_stride:
                raise ValueError(f"a buffer of 1 to {arch.buffer_stride} bytes")
            return Argument(text, "buffer", address, given=bytes(size))
    except ValueError as e:
        raise BadArgument(f"argument {index + 1} ({text!r}): {e}") from e
    raise BadArgument(f"argument {index + 1} ({text!r}): unknown kind "
                      f"{prefix!r}; use an integer, f64:, f32:, str:, hex: "
                      "or buf:")


RETURNS = {"int": {"kind": "int", "size": 8, "signed": True},
           "double": {"kind": "float", "size": 8},
           "float": {"kind": "float", "size": 4},
           "void": {"kind": "void", "size": 0}}


def _abi(arguments, returns: str, word: int = 8) -> dict:
    """The signature the arguments make: an integer or a pointer as wide as
    the architecture's word, so each takes one slot."""
    params = []
    for a in arguments:
        if a.kind == "float":
            params.append({"kind": "float", "size": a.size})
        elif a.kind == "buffer":
            params.append({"kind": "pointer", "size": word})
        else:
            params.append({"kind": "int", "size": word, "signed": True})
    return {"params": params, "return": RETURNS[returns]}


def run_function(binary, address: int, texts, returns: str = "int",
                 budget: int = DEFAULT_BUDGET, globals_in=(),
                 target: str | None = None) -> Report:
    """Run the function once per seed and keep what each run produced.

    target, if not given, is the binary's own: 32- or 64-bit, by its
    header."""
    from elenchus.claims.verify import loader
    from elenchus.emulation.harness import run

    binary = Path(binary)
    if not binary.is_file():
        raise FileNotFoundError(f"no binary at {binary}")
    kind = targets.get(target or targets.for_binary(binary))
    image = loader(binary, kind.name)
    if not image.base <= address < image.base + image.size:
        raise ValueError(f"address {address:#x} is outside the image "
                         f"({image.base:#x}-{image.base + image.size:#x})")
    if kind.arch.clashes(image.base, image.size):
        raise ValueError("the image overlaps the memory a run lays out")
    arguments = [parse_argument(t, i, kind.arch) for i, t in enumerate(texts)]
    place = kind.placement(_abi(arguments, returns, kind.arch.word))
    memory = tuple((a.value, a.given) for a in arguments if a.kind == "buffer")
    report = Report(binary, address, arguments, returns, kind.name)
    for seed in SEEDS:
        report.runs.append(run(
            image, address, place, [a.value for a in arguments], seed=seed,
            budget=budget, stub_resolver=kind.stubs, memory_in=memory,
            globals_in=tuple(globals_in),
            # The whole image back, to see every global it wrote, the
            # stubs' writes included.
            globals_out=((image.base, image.size),),
            read_return=POINTEE_LIMIT))
    _other_worlds(report, run, image, address, place, arguments, budget,
                  kind, memory, globals_in)
    return report


def _other_worlds(report, run, image, address, place, arguments, budget,
                  kind, memory, globals_in) -> None:
    """Run the first seed again in each world the function looked for -
    debugged, slow clock, virtual machine - and the clean world once more,
    keeping each run's path, so where they part can be said (M3)."""
    from elenchus.emulation import world
    from elenchus.emulation.harness import TRACE_BLOCKS, WORLD
    worlds = world.worth(report.runs[0].observations)
    if not worlds:
        return

    def again():
        return run(image, address, place, [a.value for a in arguments],
                   seed=SEEDS[0], budget=budget, stub_resolver=kind.stubs,
                   memory_in=memory, globals_in=tuple(globals_in),
                   globals_out=((image.base, image.size),),
                   read_return=POINTEE_LIMIT)

    tracing = TRACE_BLOCKS.set(True)
    try:
        clean = again()
        for name in worlds:
            token = WORLD.set(name)
            try:
                other = again()
            finally:
                WORLD.reset(token)
            report.worlds.append(
                (name, other, world.parting(clean.blocks, other.blocks)))
    finally:
        TRACE_BLOCKS.reset(tracing)


# --- what a run produced -------------------------------------------------------

def _changed(before: bytes, after: bytes) -> list:
    """[start, end) ranges where the two differ."""
    ranges, start = [], None
    for i, (x, y) in enumerate(zip(before, after)):
        if x != y and start is None:
            start = i
        elif x == y and start is not None:
            ranges.append([start, i])
            start = None
    if start is not None:
        ranges.append([start, len(before)])
    return ranges


def _page_bytes(outcome, start: int, size: int, initial: bytes) -> bytes:
    """What [start, start+size) held when the function returned: the
    written pages where it wrote, what it was given elsewhere."""
    from elenchus.emulation.harness import PAGE
    out = bytearray(initial)
    for offset in range(size):
        page = (start + offset) & ~(PAGE - 1)
        if page in outcome.writes:
            out[offset] = outcome.writes[page][(start + offset) - page]
    return bytes(out)


def _buffers(report, outcome) -> list:
    out = []
    for i, a in enumerate(report.arguments):
        if a.kind != "buffer":
            continue
        after = _page_bytes(outcome, a.value, len(a.given), a.given)
        end = a.value + len(a.given)
        beyond = [[addr - a.value, addr - a.value + size]
                  for addr, size in outcome.write_ranges
                  if a.value <= addr < a.value + 0x10_0000 and addr + size > end]
        out.append({"argument": i + 1, "address": f"{a.value:#x}",
                    "given": a.given.hex(), "after": after.hex(),
                    "changed": _changed(a.given, after),
                    "written_past_the_end": beyond})
    return out


def _globals(report, outcome, image) -> list:
    """The image's bytes it changed, run together."""
    before = image.image()
    after = outcome.globals[0] if outcome.globals else before
    out = []
    for start, end in _changed(before, after):
        out.append({"address": f"{image.base + start:#x}",
                    "before": before[start:end].hex(),
                    "after": after[start:end].hex()})
    return out


def _points_to(report, outcome, image) -> dict | None:
    rax = outcome.ret_int
    for i, a in enumerate(report.arguments):
        if a.kind == "buffer" and a.value <= rax < a.value + max(1, len(a.given)):
            return {"argument": i + 1, "offset": rax - a.value}
    if outcome.ret_pointee is not None:
        return {"read_only_data": outcome.ret_pointee.decode("latin-1")}
    from elenchus.emulation.harness import PAGE
    if image.arch.arena_base <= rax < image.arch.arena_end:
        # A block it allocated: what it wrote there, through the first NUL.
        page = outcome.writes.get(rax & ~(PAGE - 1))
        held = page[rax & (PAGE - 1):][:POINTEE_LIMIT] if page else b""
        nul = held.find(b"\0")
        return {"allocated": (held[:nul + 1] if nul >= 0 else held).hex()}
    if image.base <= rax < image.base + image.size:
        return {"image_offset": rax - image.base}
    return None


def _return(report, outcome, image) -> dict:
    if report.returns == "void":
        return {}
    if report.returns in ("double", "float"):
        bits = outcome.ret_float_bits
        value = (struct.unpack("<d", struct.pack("<Q", bits))[0]
                 if report.returns == "double" else
                 struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])
        return {"xmm0": value}
    rax = outcome.ret_int & 0xFFFF_FFFF_FFFF_FFFF
    low = rax & 0xFFFF_FFFF
    # On 32-bit, an int is EAX alone; --returns int reads it as 64 bits
    # only on x86-64.
    if image.arch.bits == 32:
        rax = low
    return {"rax": f"{rax:#x}",
            "int64": rax - (1 << 64) if rax >> 63 else rax,
            "int32": low - (1 << 32) if low >> 31 else low,
            "points_to": _points_to(report, outcome, image)}


def _one(report, outcome, image) -> dict:
    run = {"status": outcome.status.value, "detail": outcome.detail,
           "instructions": outcome.instructions,
           # What it did to look at its process and machine (world.py).
           "observations": [{"address": f"{o.address:#x}", "kind": o.kind,
                             "what": o.what, "count": o.count}
                            for o in outcome.observations]}
    if outcome.status.value != "completed":
        run["calls"] = list(outcome.calls)
        return run
    run.update(returns=_return(report, outcome, image),
               buffers=_buffers(report, outcome),
               globals=_globals(report, outcome, image),
               calls=list(outcome.calls),
               allocations=list(outcome.allocations),
               read_memory_never_given=outcome.read_invented)
    return run


def as_json(report: Report) -> dict:
    from elenchus.claims.verify import loader
    image = loader(report.binary, report.target)
    runs = [_one(report, o, image) for o in report.runs]
    # What both seeds agree on is the function's; what they do not, rests
    # on bytes nobody gave it.
    stable = all(r == runs[0] for r in runs[1:])
    digest = hashlib.sha256(report.binary.read_bytes()).hexdigest()
    return {
        "schema": SCHEMA,
        "binary": {"name": report.binary.name, "sha256": digest},
        "target": report.target,
        "address": f"{report.address:#x}",
        "arguments": [{"given": a.text, "kind": a.kind,
                       **({"address": f"{a.value:#x}", "bytes": a.given.hex()}
                          if a.kind == "buffer" else {"value": a.value})}
                      for a in report.arguments],
        "seeds": list(SEEDS),
        "stable": stable,
        "result": runs[0],
        **({} if stable else {"other_seed": runs[1:]}),
        **({"worlds": [_world(report, name, outcome, part, runs[0], image)
                       for name, outcome, part in report.worlds]}
           if report.worlds else {}),
        **({"strings": built} if (built := _built(report)) else {}),
    }


def _built(report) -> list:
    """The strings the function built in both seeds' runs (strings.py)."""
    from elenchus.claims.verify import _string
    from elenchus.emulation.strings import agreed
    if not report.runs:
        return []
    first = report.runs[0].strings
    if len(report.runs) > 1:
        first = agreed(first, report.runs[1].strings)
    return [_string(s, targets.get(report.target).arch) for s in first]


# What a run produced, for telling two worlds' runs apart.
_EFFECTS = ("status", "detail", "returns", "buffers", "globals", "calls")


def _world(report, name, outcome, part, clean, image) -> dict:
    run = _one(report, outcome, image)
    same = all(run.get(k) == clean.get(k) for k in _EFFECTS)
    entry = {"world": name, "same_result": same, "same_path": part is None,
             "status": run["status"], "detail": run["detail"]}
    if "returns" in run:
        entry["returns"] = run["returns"]
    if run.get("calls"):
        entry["calls"] = run["calls"]
    if part is not None:
        after, here, there = part
        entry["parts"] = {"after_block": _hex(after), "clean_goes_to": _hex(here),
                          "this_goes_to": _hex(there)}
    return entry


def _hex(value):
    return None if value is None else f"{value:#x}"


# --- the command ---------------------------------------------------------------

def _shown(data: bytes) -> str:
    part = data[:SHOWN]
    text = "".join(chr(b) if 32 <= b < 127 else "." for b in part)
    more = f" (+{len(data) - SHOWN} bytes)" if len(data) > SHOWN else ""
    return f"{part.hex(' ')}  {text}{more}"


def _seen(observations) -> list:
    """The observations, grouped by kind, each with where it happened."""
    if not observations:
        return []
    lines = ["seen       what it did to look at its process and machine:"]
    kinds: dict = {}
    for o in observations:
        kinds.setdefault(o["kind"], []).append(o)
    for kind, items in kinds.items():
        lines.append(f"  {kind}")
        # One line per thing seen, at the first place it was seen; how many
        # times, and at how many places, after it. --json has every place.
        merged: dict = {}
        for o in items:
            entry = merged.setdefault(o["what"], [o["address"], 0, 0])
            entry[1] += o["count"]
            entry[2] += 1
        for what, (address, count, places) in merged.items():
            more = []
            if count > 1:
                more.append(f"x{count}")
            if places > 1:
                more.append(f"at {places} places")
            times = f" ({', '.join(more)})" if more else ""
            lines.append(f"    {address}  {what}{times}")
    return lines


def _strings(built) -> list:
    """The strings the function built, with the instruction that wrote each."""
    if not built:
        return []
    lines = ["strings    built while it ran (not in the binary or its input):"]
    for s in built:
        said = [s["where"]] + (["UTF-16"] if s["wide"] else []) + (
            [f"passed to {s['passed_to']}"] if s.get("passed_to") else []) + (
            ["wiped after use"] if s.get("wiped") else [])
        lines.append(f"    {s['writer']}  {s['text']!r} ({', '.join(said)})")
    return lines


def _worlds(worlds) -> list:
    """Each other world's result, and where its path left the clean one's."""
    if not worlds:
        return []
    lines = ["worlds     the same input on the machines it looked for:"]
    for w in worlds:
        if w["same_result"] and w["same_path"]:
            lines.append(f"  {w['world']:<16} the same: same result, same path")
            continue
        if w["status"] != "completed":
            said = w["status"] + (f": {w['detail']}" if w.get("detail") else "")
        elif "returns" in w and "rax" in w["returns"]:
            ret = w["returns"]
            said = f"returns {ret['rax']} ({ret['int64']}; as int32 {ret['int32']})"
        else:
            said = "completed"
        tag = "the same result" if w["same_result"] else "a different result"
        lines.append(f"  {w['world']:<16} {said} - {tag}")
        part = w.get("parts")
        if part:
            where = part["after_block"] or "the start"
            clean = part["clean_goes_to"] or "its end"
            other = part["this_goes_to"] or "its end"
            lines.append(f"  {'':<16} parts after the block at {where}: "
                         f"clean goes to {clean}, {w['world']} to {other}")
        elif not w["same_result"]:
            lines.append(f"  {'':<16} on the same path: the difference is "
                         "computed from what it read, not branched on")
    return lines


def summary(result: dict) -> str:
    r = result["result"]
    args = ", ".join(a["given"] for a in result["arguments"]) or "none"
    lines = [f"function   {result['address']} in {result['binary']['name']}",
             f"arguments  {args}",
             f"status     {r['status']}"
             + (f": {r['detail']}" if r.get("detail") else "")
             + f", {r['instructions']} instructions"]
    if r["status"] == "completed":
        ret = r["returns"]
        if "rax" in ret:
            line = f"returns    {ret['rax']} ({ret['int64']}; as int32 {ret['int32']})"
            points = ret.get("points_to")
            if points and "argument" in points:
                line += f" -> argument {points['argument']} + {points['offset']}"
            elif points and "read_only_data" in points:
                line += f" -> {points['read_only_data'].rstrip(chr(0))!r}"
            elif points and "allocated" in points:
                held = bytes.fromhex(points["allocated"]).rstrip(b"\0")
                line += f" -> a block it allocated: {_shown(held)}"
            elif points:
                line += f" -> the image + {points['image_offset']:#x}"
            lines.append(line)
        elif "xmm0" in ret:
            lines.append(f"returns    {ret['xmm0']!r}")
        for b in r["buffers"]:
            lines.append(f"argument {b['argument']} at {b['address']}")
            before, after = bytes.fromhex(b["given"]), bytes.fromhex(b["after"])
            if b["changed"]:
                lines.append(f"  before   {_shown(before)}")
                lines.append(f"  after    {_shown(after)}")
            else:
                lines.append("  unchanged")
            if b["written_past_the_end"]:
                lines.append(f"  written past the bytes given: "
                             f"{b['written_past_the_end']}")
        for g in r["globals"]:
            lines.append(f"global     {g['address']}: {g['before']} -> {g['after']}")
        if r["calls"]:
            lines.append(f"calls      {', '.join(r['calls'])}")
        if r["allocations"]:
            lines.append(f"allocated  {r['allocations']} bytes")
        if r["read_memory_never_given"]:
            lines.append("note       it read memory it was never given; what "
                         "it read there was invented")
    elif r.get("calls"):
        lines.append(f"calls      {', '.join(r['calls'])}")
    lines += _seen(r.get("observations", ()))
    lines += _strings(result.get("strings", ()))
    lines += _worlds(result.get("worlds", ()))
    if not result["stable"]:
        lines.append("UNSTABLE   the two seeds gave different results: it "
                     "depends on memory nobody gave it (an uninitialised "
                     "local, a read past a buffer); --json shows both")
    return "\n".join(lines)


def _address(text):
    try:
        return int(text, 0)
    except ValueError as e:
        raise ValueError(f"not an address: {text!r}") from e


def _global(text):
    import argparse
    where, sep, data = text.partition("=")
    try:
        return int(where, 0), bytes.fromhex(data)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected ADDRESS=HEX, got {text!r}") from None


def cmd_run(args) -> int:
    try:
        report = run_function(args.binary, _address(args.address), args.args,
                              returns=args.returns, budget=args.budget,
                              globals_in=args.set_global, target=args.target)
        result = as_json(report)
    except (OSError, ValueError) as e:
        print(f"elenchus run: {e}", file=sys.stderr)
        return EXIT_ERROR
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1) if args.json else summary(result))
    return (EXIT_COMPLETED if result["result"]["status"] == "completed"
            else EXIT_NOT_COMPLETED)


def add_parser(sub):
    about = "run one function with given arguments and show what it did"
    p = sub.add_parser(
        "run", help=about,
        description=about.capitalize() + ". Arguments: an integer (5, -1, "
        "0x10), f64:1.5 or f32:1.5, str:TEXT (a buffer with the text and "
        "its NUL), hex:00ff10 (a buffer with these bytes), buf:64 (64 zero "
        "bytes). Exit status: 0 the run completed, 1 it did not, 2 error.")
    p.add_argument("binary", help="the binary (a PE DLL or EXE)")
    p.add_argument("address", help="the function's address, e.g. 0x140001230")
    p.add_argument("args", nargs="*", metavar="ARG",
                   help="the arguments, in order")
    p.add_argument("--returns", choices=sorted(RETURNS), default="int",
                   help="how to read the return: RAX (int, the default), "
                        "XMM0 (double, float), or nothing (void)")
    p.add_argument("--global", dest="set_global", action="append", default=[],
                   type=_global, metavar="ADDRESS=HEX",
                   help="set the image's bytes at ADDRESS before the call; "
                        "repeat for each")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                   help=f"instructions at most (default: {DEFAULT_BUDGET})")
    p.add_argument("--target", default=None, choices=targets.NAMES,
                   help="the kind of binary (default: read from its header)")
    p.add_argument("--json", action="store_true",
                   help="print the full result as JSON")
    p.add_argument("--out", default=None, help="also write the JSON here")
    p.set_defaults(func=cmd_run)
