"""Building K from a claim's own C source (docs/equivalence.md, "How K is built").

An equivalence claim says that the function at an address in a binary
behaves as a function `f` of some C source. The verifier cannot run C; it
runs machine code. So the source is compiled - by a pinned toolchain, with
fixed flags, at -O0 - into a small DLL, and `f` in that DLL is K. K's debug
information gives the signature that defines the experiment, exactly as a
reference build's did for identity claims.

A claim that does not compile, does not link, or does not define `f` is not
evidence about Q, so it raises ClaimDoesNotBuild and the caller records the
claim as inconclusive - never refuted.

Builds are cached by the hash of everything that decides their bytes (the
source, the compiler's version, the flags), so the same claim tested twice
is compiled once.
"""

import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from elenchus import targets
from elenchus.claims import dialects

# The one target v1 implements (elenchus/targets). Its compiler and library
# flags are named there; they are spelled out here as they always were, so
# a build's key - and every certificate that records one - is unchanged.
_TARGET = targets.get()
COMPILER = _TARGET.compiler

# The corpus flags (elenchus/corpus/build.py) and the target's library
# flags (for pe-x86_64-win64, a DLL with nothing exported, so the function
# is found by its debug information). Anything built from C to stand for a
# binary's code is built with these.
_BASE_FLAGS = (
    "-g",
    "-fno-omit-frame-pointer",
    "-fno-stack-protector",
    "-fno-PIE",
)


def corpus_flags(target: str = targets.DEFAULT) -> tuple[str, ...]:
    """The corpus flags and the target's library flags."""
    return _BASE_FLAGS + tuple(targets.get(target).library_flags)


CORPUS_FLAGS = corpus_flags()

# Rules that belong to the claim alone (docs/equivalence.md). A claim is C,
# and where C leaves behaviour undefined two builds of the very source a
# binary came from disagree, so the verifier must not hold either against
# the other. Never add -w: it silences -Werror=.
#
# E5: a non-void function that can end without a return defines no return
#     value, so the claim does not build.
# E6: where the claim's own code commits undefined behaviour on an input -
#     a shift by the width or more, a signed overflow, a division by zero,
#     a load of a bool that is neither 0 nor 1 - K executes a trap (ud2,
#     with no runtime library) instead, so that input is inconclusive.
#     Only K is built with it: the binary does whatever it does.
#
# E8: a pointer converted to an integer of another width is no longer an
#     address and not yet a value two builds agree on.
CLAIM_RULES = (
    "-Werror=return-type",
    "-fsanitize=undefined",
    "-fsanitize-trap=undefined",
    "-Werror=pointer-to-int-cast",
)

# E7: a floating-point library function declared with another type is
# called through the wrong registers (XMM against RAX), and GCC's own
# knowledge of the function then disagrees with the call; such a claim does
# not build. Other library functions declared loosely (memcpy, strlen,
# printf: AnghaBench declares most of them so) are served by the stubs by
# the real calling convention and never refuted a claim in V0-E, so they
# pass. GCC states the expected type in its warning, which is read here.
_BUILTIN_MISMATCH = re.compile(
    r"conflicting types for built-in function '(\w+)'; expected '([^']*)'")

# E9: a read of a local that may never have been written. Two mechanisms,
# because each catches what the other misses (docs/equivalence.md):
# - statically, the claim is also compiled at -O1 for GCC's analysis alone,
#   and a read it finds makes the claim not build;
# - dynamically, K is built twice, its unwritten locals filled with zeros
#   for one seed and with a pattern for the other (FILLS), so a behaviour
#   that rests on one moves with the seed and decides nothing (F33).
LINT = ("-O1", "-c", "-Werror=uninitialized", "-Werror=maybe-uninitialized")
FILLS = ("zero", "pattern")     # K at SEED_A, K at SEED_B

# How K is laid out, never what it does. E6's traps sit on paths GCC thinks
# unlikely, and from -O2 it moves such paths into a separate .cold part of
# the function, whose debug information then has address ranges rather than
# one start address, so it is not found: K is kept in one piece. And a
# static function nothing in its file calls is dropped from -O2 unless kept.
K_SHAPE = ("-fno-reorder-blocks-and-partition", "-fkeep-static-functions")

FLAGS = CORPUS_FLAGS + CLAIM_RULES + K_SHAPE   # K's flags


def k_flags(target: str = targets.DEFAULT) -> tuple[str, ...]:
    """K's flags for a target; FLAGS for the default one."""
    return corpus_flags(target) + CLAIM_RULES + K_SHAPE

# -O0 by default: the most literal reading of the claim, with the least
# undefined behaviour exploited. Other levels exist for V0-E's control.
LEVELS = ("O0", "O1", "O2", "O3")
DEFAULT_LEVEL = "O0"

COMPILE_TIMEOUT = 60  # seconds; a claim that takes longer does not build


class ToolchainMissing(RuntimeError):
    """The compiler that builds K is not installed."""


class ClaimDoesNotBuild(Exception):
    """The claim's source gives no K to test, so the claim is inconclusive.

    reason is one line for the verdict; log is the compiler's output, kept
    so the person who wrote the claim can fix it.
    """

    def __init__(self, reason: str, log: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.log = log


@dataclass(frozen=True)
class Toolchain:
    compiler: str
    version: str  # the first line of `--version`, recorded with every verdict


@dataclass(frozen=True)
class Reference:
    """K: the claimed function, compiled, and what its debug information says."""

    path: Path
    function: str
    address: int
    signature: str
    abi: dict | None  # None when a type could not be resolved; the verifier
    #                   then declines the claim, as for any unknown signature
    level: str
    key: str          # the cache key, which is also the build's identity
    toolchain: Toolchain


@functools.cache
def toolchain(compiler: str = COMPILER) -> Toolchain:
    """The compiler that builds K, or ToolchainMissing if it is absent."""
    if shutil.which(compiler) is None:
        raise ToolchainMissing(
            f"{compiler} is not installed; on Ubuntu: "
            "sudo apt install gcc-mingw-w64-x86-64")
    out = subprocess.run([compiler, "--version"], capture_output=True, env=compiler_env(),
                         text=True, check=True).stdout
    return Toolchain(compiler, out.splitlines()[0].strip())


def cache_dir() -> Path:
    """Where built references are kept: ELENCHUS_CACHE, else the XDG cache."""
    if os.environ.get("ELENCHUS_CACHE"):
        root = Path(os.environ["ELENCHUS_CACHE"])
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        root = root / "elenchus"
    return root / "references"


def build_key(source: str, tools: Toolchain, level: str,
              flags: tuple[str, ...] = FLAGS) -> str:
    """The hash of everything that decides the build's bytes."""
    material = json.dumps({
        "source": source,
        "compiler": tools.compiler,
        "version": tools.version,
        "flags": list(flags),
        "level": level,
    }, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def compiler_env() -> dict:
    """The environment the compiler runs in.

    The C locale keeps the compiler's messages in English and its quotes
    plain, so E7 can read them.

    And PATH loses every directory under /mnt/. WSL appends Windows's own
    PATH there (68 directories on the machine this was found on), and the
    linker driver looks for its programs in each of them: through WSL's file
    system bridge every look is slow. Measured there, 20 links of one DLL
    took 3.0 s with them and 0.17 s without, with the compile step alone
    unaffected - and every file V0-E reads is linked at least once. Nothing
    of the toolchain lives under /mnt/, and the user's own PATH is left as
    it is.
    """
    path = os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep)
                           if d and not d.startswith("/mnt/"))
    return {**os.environ, "LC_ALL": "C", "PATH": path}


def _compile(tools: Toolchain, arguments: list) -> subprocess.CompletedProcess:
    try:
        return subprocess.run([tools.compiler, *arguments], capture_output=True,
                              text=True, timeout=COMPILE_TIMEOUT,
                              env=compiler_env())
    except subprocess.TimeoutExpired as e:
        raise ClaimDoesNotBuild(
            f"the compiler took longer than {COMPILE_TIMEOUT} s") from e


# A claim's own rule that stopped the build, said in a sentence.
_RULE_REASONS = {
    "-Werror=return-type": "the claim does not define its return",               # E5
    "-Werror=pointer-to-int-cast":
        "the claim converts a pointer to an integer of another width",          # E8
}


def _why_not(messages: str) -> str:
    """Name the rule only when every error the compiler gave is that rule's.

    A plain mistake - a syntax error, an undeclared name - often sets off a
    rule as well (a body that fails to parse has no return either), and is
    then the reason, not the rule.
    """
    errors = [line for line in messages.splitlines() if " error: " in line]
    for flag, reason in _RULE_REASONS.items():
        if errors and all(line.endswith(f"[{flag}]") for line in errors):
            return reason
    return "the claim does not build"


def _check_claim(tools: Toolchain, src: Path, work: Path, messages: str) -> None:
    """E7 and E9: raise ClaimDoesNotBuild where the claim is undefined C."""
    for name, expected in _BUILTIN_MISMATCH.findall(messages):
        if "double" in expected or "float" in expected:
            raise ClaimDoesNotBuild(
                f"the claim declares the floating-point library function "
                f"{name!r} with another type than {expected!r}", messages)
    passed, stderr = _lint(tools, src.read_text(), work)
    if not passed:
        raise ClaimDoesNotBuild(
            "the claim may read a variable before writing it", stderr)


# E9's lint depends on the source and the compiler alone - its flags and
# level are fixed - but ran for every build of K: four per claim in
# V0-E, three of them repeating the first. Kept per process.
_LINT_SEEN: dict = {}


def _lint(tools: Toolchain, source: str, work: Path) -> tuple[bool, str]:
    key = (tools.compiler, tools.version,
           hashlib.sha256(source.encode()).hexdigest())
    if key not in _LINT_SEEN:
        src = work / "lint.c"
        src.write_text(source)
        lint = _compile(tools, [*LINT, "-o", str(work / "lint.o"), str(src)])
        if len(_LINT_SEEN) > 4096:
            _LINT_SEEN.clear()
        _LINT_SEEN[key] = (lint.returncode == 0, lint.stderr)
    return _LINT_SEEN[key]


def compile_source(source: str, level: str = DEFAULT_LEVEL,
                   cache: Path | None = None,
                   compiler: str = COMPILER,
                   flags: tuple[str, ...] = FLAGS,
                   claim: bool = False) -> tuple[Path, str, Toolchain]:
    """Compile the source into a cached DLL; return its path, key and toolchain.

    flags default to K's. Measurement builds the binary side (Q) from the
    same source with other flags (elenchus/claims/v0e.py); they are part of
    the key, so the two never share a cache entry. claim applies the claim's
    rules that no flag can state (E7, E9's lint); only K is built with it,
    and a K that fails them is never cached.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown optimisation level {level!r}")
    tools = toolchain(compiler)
    key = build_key(source, tools, level, flags)
    cache = Path(cache) if cache else cache_dir()
    out = cache / f"{key}{_TARGET.library_suffix}"
    if out.exists():
        return out, key, tools

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as work:
        src = Path(work) / "claim.c"
        src.write_text(source)
        tmp = Path(work) / f"claim{_TARGET.library_suffix}"
        result = _compile(tools, [*flags, f"-{level}", "-o", str(tmp), str(src)])
        if result.returncode != 0:
            raise ClaimDoesNotBuild(_why_not(result.stderr),
                                    result.stdout + result.stderr)
        if claim:
            # The claim's own rules that a flag alone cannot state.
            _check_claim(tools, src, Path(work), result.stderr)
        # Atomic: a concurrent build of the same claim, or a crash midway,
        # never leaves a half-written DLL under the final name.
        os.replace(tmp, out)
    return out, key, tools


# Every claim, and every source measurement builds, is compiled as claim.c
# (compile_source), so its debug information names that one unit.
UNIT = "claim.c"


@functools.lru_cache(maxsize=256)
def _functions(path: str, size: int, mtime_ns: int) -> tuple:
    return tuple(_TARGET.functions(path, unit=UNIT))


def functions_in(path) -> tuple:
    """The functions of a DLL compile_source built, read once per process.

    Only the claim's own unit is read, not the C runtime's. The file's size
    and modification time are part of the key, so a rebuilt file is read
    again; a cached build is never rewritten in place (os.replace).
    """
    stat = os.stat(path)
    return _functions(str(path), stat.st_size, stat.st_mtime_ns)


def build_reference(source: str, function: str, level: str = DEFAULT_LEVEL,
                    cache: Path | None = None,
                    compiler: str = COMPILER, fill: str = FILLS[0],
                    dialect: str = dialects.DEFAULT,
                    target: str = targets.DEFAULT) -> Reference:
    """Compile the claim's source and find `function` in it: K.

    fill is how K's unwritten locals are filled (E9): one of FILLS.
    dialect is the C the claim is written in (EQ15): its header goes in
    front of the source and its flags after K's, and both are in the key,
    so the plain C claim's key - and its certificates - are unchanged.
    target is the kind of binary K stands beside: its compiler and its
    library flags (elenchus/targets); the default's are COMPILER and FLAGS.
    """
    if fill not in FILLS:
        raise ValueError(f"unknown fill {fill!r}")
    if target != targets.DEFAULT and compiler == COMPILER:
        compiler = targets.get(target).compiler
    path, key, tools = compile_source(
        dialects.prepare(source, dialect, function), level, cache, compiler,
        flags=k_flags(target) + dialects.FLAGS[dialect]
        + (f"-ftrivial-auto-var-init={fill}",), claim=True)
    found = [f for f in functions_in(path) if f.name == function]
    if not found:
        raise ClaimDoesNotBuild(
            f"the source defines no function named {function!r}")
    if len(found) > 1:
        # Two definitions of one name cannot both be K; guessing one would
        # be testing a claim nobody made.
        raise ClaimDoesNotBuild(
            f"the source defines {function!r} more than once")
    f = found[0]
    return Reference(path=path, function=function, address=f.address,
                     signature=f.signature, abi=f.abi, level=level, key=key,
                     toolchain=tools)
