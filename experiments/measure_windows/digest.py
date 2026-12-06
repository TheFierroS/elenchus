"""Turn the measuring kit's results (measure-results.txt, four runs: each
width alone and under x64dbg/x32dbg) into the data the worlds read,
elenchus/emulation/exports/measured.json.

    python experiments/measure_windows/digest.py measure-results.txt

Every value comes from a line of the results; a probe whose runs disagree
where the model needs them to agree stops the digest, naming it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "elenchus" / "emulation" / \
    "exports" / "measured.json"


def _runs(path: Path) -> dict:
    runs = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        runs.setdefault((row["bits"], row["debugged"]), []).append(row)
    missing = [key for key in ((64, 0), (32, 0), (64, 1), (32, 1))
               if key not in runs]
    if missing:
        raise SystemExit(f"runs missing (bits, debugged): {missing}")
    return runs


def _probe(rows: list, name: str) -> dict:
    found = [row for row in rows if row["probe"] == name]
    if not found:
        raise SystemExit(f"no {name} probe in a run")
    return found[-1]


def digest(path: Path) -> dict:
    runs = _runs(path)
    builds = {_probe(rows, "version")["build"] for rows in runs.values()}
    if len(builds) != 1:
        raise SystemExit(f"runs on different builds: {sorted(builds)}")
    int2d = {(row["address_offset"], row["ip_offset"])
             for rows in runs.values() for row in [_probe(rows, "int2d")]
             if row["handled"]}
    if len(int2d) != 1:
        raise SystemExit(f"int 2d differs between runs: {sorted(int2d)}")
    address, ip = int2d.pop()
    passes = []
    for probe, field in (("int3", "handled"), ("int2d", "handled"),
                         ("hardware_breakpoint", "single_steps")):
        if all(_probe(runs[(bits, 1)], probe)[field] for bits in (64, 32)):
            passes.append(probe)
    dr7_or, io = {}, {}
    for bits in (64, 32):
        row = _probe(runs[(bits, 0)], "io_breakpoint")
        set_to = 1 | (2 << 16)
        dr7_or[str(bits)] = int(row["dr7"], 16) & ~set_to
        io[str(bits)] = "kept" if row["set"] and int(row["dr0"], 16) == 0x80 \
            else "refused"
    start = {int(_probe(rows, "debug_registers")["dr6"], 16)
             for rows in runs.values()}
    handles = {}
    for bits in (64, 32):
        row = _probe(runs[(bits, 1)], "invalid_handle")
        raised = int(row["exception"], 16) == 0xC000_0008
        handles[str(bits)] = dict(
            raised=raised,
            close_handle=row["close_handle"], error=row["error"],
            nt_close=int(row["nt_close"], 16))
    paths = {_probe(rows, "module_paths")["kernel32"] for rows in runs.values()}
    if len(paths) != 1:
        raise SystemExit(f"kernel32's path differs between runs: {paths}")
    system32 = paths.pop().replace("/", "\\").rsplit("\\", 1)[0] + "\\"
    windows = {}
    for bits in (64, 32):
        found = []
        for row in runs[(bits, 1)]:
            if row["probe"] == "window" and row["title"].endswith("dbg") \
                    and " - " not in row["title"]:
                found.append([row["class"], row["title"]])
        windows[str(bits)] = sorted(found)
    return {
        "source": f"experiments/measure_windows on Windows build "
                  f"{builds.copy().pop()}, alone and under x64dbg/x32dbg "
                  f"(default settings, Run at each stop)",
        "windows_build": builds.pop(),
        "int2d": {"address_offset": address, "ip_offset": ip},
        "debugger_passes": passes,
        "dr6_at_start": start.pop() if len(start) == 1 else None,
        "dr7_read_or": dr7_or,
        "io_breakpoint": io,
        "invalid_handle_under_debugger": handles,
        "system32": system32,
        "debugger_windows": windows,
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    data = digest(Path(sys.argv[1]))
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
