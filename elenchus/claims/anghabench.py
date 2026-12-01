"""AnghaBench, the source of V0-E's and R0-E's functions (docs/equivalence.md).

AnghaBench (github.com/brenocfg/AnghaBench) holds about a million C
functions taken from GitHub projects, one per file, each made compilable on
its own by synthesised declarations. It is used for measurement only:
nothing from it is committed or shipped, and the commit it was read at is
recorded with every measurement.

The repository is large, so it is cloned without file contents
(--filter=blob:none --sparse): the clone holds the list of files and
fetches a file's contents only when it is checked out. A sample is drawn
from the list - deterministically, from a seed - and only the sampled files
are checked out, through a sparse checkout. A larger sample with the same
seed begins with the smaller one, so a smoke run is a prefix of the full
run.

Each file is named extr_<source file>.<extension>_<function>.c. A function
name has no dot, so the split is unique; the few files named otherwise are
reported, not guessed at.
"""

import random
import re
import subprocess
from pathlib import Path

URL = "https://github.com/brenocfg/AnghaBench.git"

_NAME = re.compile(r"^extr_.*?\.[A-Za-z0-9]+_([A-Za-z_]\w*)\.c$")


def function_of(path: str) -> str | None:
    """The function a file holds, from its name; None if the name does not say."""
    m = _NAME.match(Path(path).name)
    return m.group(1) if m else None


def _git(repo, *args, stdin=None) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], input=stdin,
                          capture_output=True, text=True, check=True).stdout


def clone(dest, url: str = URL) -> Path:
    """Clone the list of files, without their contents."""
    dest = Path(dest)
    # --sparse checks out only the files at the root (a README); the sample
    # is added later by check_out.
    subprocess.run(["git", "clone", "--quiet", "--filter=blob:none",
                    "--sparse", "--depth", "1", url, str(dest)],
                   capture_output=True, text=True, check=True)
    return dest


def commit(repo) -> str:
    """The commit the clone is at, recorded with every measurement."""
    return _git(repo, "rev-parse", "HEAD").strip()


def files(repo) -> list[str]:
    """Every C file in the repository, sorted."""
    listed = _git(repo, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    return sorted(p for p in listed if p.endswith(".c"))


def sample(paths: list[str], count: int, seed: int = 0) -> list[str]:
    """count files drawn from paths by seed; a smaller count is a prefix."""
    order = sorted(paths)
    random.Random(f"elenchus-anghabench-{seed}").shuffle(order)
    return order[:count]


def check_out(repo, paths: list[str]) -> None:
    """Check out exactly these files (fetching their contents if needed)."""
    # Leading "/" anchors each pattern at the root, so a file is not also
    # matched by a same-named file deeper down.
    patterns = "".join(f"/{p}\n" for p in paths)
    _git(repo, "sparse-checkout", "set", "--no-cone", "--stdin", stdin=patterns)


def read(repo, path: str) -> str:
    return (Path(repo) / path).read_text(errors="replace")
