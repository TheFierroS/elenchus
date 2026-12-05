#!/usr/bin/env bash
# A quick pulse of the equivalence verifier, run before a long run or after a
# change: V0-E and R0-E on the first files of the AnghaBench sample
# (docs/equivalence.md). A few minutes on eight workers.
#
# Exit status:
#   0  every rule held and the counts are the expected ones
#   1  STOP: a true claim was refuted, a file raised an error, or a run failed
#   2  the counts moved: read the difference before going on; if the change
#      was meant, update the expected counts in the same commit as its
#      measurement
#
# Usage: experiments/smoke_equivalence.sh [size] [target]
#        (default 1000 files, pe-x86_64-win64; pe-x86-win32 for 32-bit)
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"

SIZE="${1:-1000}"
TARGET="${2:-pe-x86_64-win64}"
OUT=data/smoke_equivalence/$TARGET
mkdir -p "$OUT"
DIRTY=""; [ -n "$(git status --porcelain)" ] && DIRTY=" (dirty)"
echo "smoke: $(git rev-parse --short HEAD)$DIRTY, $SIZE files, $TARGET"

elenchus verify-v0e --target "$TARGET" --size "$SIZE" --out "$OUT/v0e.json" > "$OUT/v0e.out" 2> "$OUT/v0e.log"
V0E=$?
elenchus verify-r0e --target "$TARGET" --size "$SIZE" --out "$OUT/r0e.json" > "$OUT/r0e.out" 2> "$OUT/r0e.log"
R0E=$?

python3 - "$OUT" "$SIZE" "$V0E" "$R0E" "$TARGET" <<'EOF'
import json, sys
out, size, v0e_code, r0e_code = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
target = sys.argv[5]

# Measured at the commit that last changed what a verdict can be; see
# docs/equivalence.md, "V0-E and R0-E, measured". Only for the default size.
EXPECTED = {
    ("pe-x86_64-win64", 1000): {"judged": 172, "survived": 585, "mutants refuted": 63},
    ("pe-x86-win32", 1000): {"judged": 165, "survived": 620, "mutants refuted": 62},
}

stop = []
if v0e_code not in (0, 1) or r0e_code != 0:
    stop.append(f"a run failed (exit V0-E {v0e_code}, R0-E {r0e_code}); see {out}/*.log")
try:
    v0e = json.load(open(f"{out}/v0e.json"))
    r0e = json.load(open(f"{out}/r0e.json"))
except (OSError, ValueError) as e:
    print(f"STOP: no report ({e})"); sys.exit(1)

refuted = len(v0e["refuted"])
errors = len(v0e["errors"]) + len(r0e["errors"])
if refuted:
    stop.append(f"{refuted} true claim(s) refuted: {sorted({r['path'] for r in v0e['refuted']})}")
if errors:
    stop.append(f"{errors} file(s) raised an error; see the reports' errors")

judged = v0e["funnel"].get("judged", 0)
survived = sum(n for counts in v0e["claims"].values()
               for verdict, n in counts.items() if verdict == "survived")
mutants = r0e["mutants"]["verdicts"].get("refuted", 0)
seen = {"judged": judged, "survived": survived, "mutants refuted": mutants}
print(f"V0-E  {judged} functions judged, {survived} claims survived, {refuted} refuted")
print(f"R0-E  {r0e['mutants']['total']} mutants: {r0e['mutants']['verdicts']}")
print(f"      {r0e['neighbours']['total']} neighbours: {r0e['neighbours']['verdicts']}")
crashes = v0e.get("crashes", []) + r0e.get("crashes", [])
if crashes:
    # A crash costs its file and is not a broken rule, but it is never
    # passed over in silence: say which, so it can be run alone and read.
    print(f"CRASHED: {len(crashes)} file(s): {sorted({c['path'] for c in crashes})}")

if stop:
    for line in stop:
        print("STOP:", line)
    sys.exit(1)
expected = EXPECTED.get((target, size))
if expected and None not in expected.values():
    moved = {k: (expected[k], seen[k]) for k in expected if expected[k] != seen[k]}
    if moved:
        for k, (want, got) in moved.items():
            print(f"MOVED: {k} expected {want}, got {got}")
        sys.exit(2)
    print("ok: every rule held, counts as expected")
else:
    print("ok: every rule held (no expected counts recorded for this size)")
EOF
