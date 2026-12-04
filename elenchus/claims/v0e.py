"""V0-E: true equivalence claims must not be refuted (docs/equivalence.md).

One function of the population gives five true claims. Its source is built
as the binary would be - Q, at -O0, -O1, -O2 and -O3 - and the claim is the
same source, built as every claim is - K, at -O0. A control pairs Q at -O3
with K at -O2, to show the verdict does not hang on K's level.

Every one of them is a true claim, so a refutation is a false refutation:
the run keeps its whole certificate, so it can be replayed and read with
the recipe of docs/verifier.md before anything else changes.

Before any claim is tested the function must be in the population: it must
build alone at every level, be in every build's debug information, and have
a signature the verifier accepts. A function that is not is reported by
reason, never silently dropped, so the funnel from sampled to judged is
always known.
"""

from dataclasses import dataclass, field

from elenchus import targets
from elenchus.claims.reference import (
    CORPUS_FLAGS,
    LEVELS,
    UNIT,
    ClaimDoesNotBuild,
    compile_source,
    corpus_flags,
    functions_in,
)
from elenchus.claims.verify import DEFAULT_BUDGET, DEFAULT_INPUTS, DEFAULT_SEED

# Q is built as a real binary is: the corpus flags, none of the rules that
# are only the claim's (E5, E6), and keeping static functions the optimiser
# would fold away when nothing in the file calls them - the 516 of 3000 the
# smoke test lost (docs/equivalence.md).
Q_FLAGS = CORPUS_FLAGS + ("-fkeep-static-functions",)

# (Q level, K level) for every true claim one function gives.
CLAIMS = tuple((level, "O0") for level in LEVELS) + (("O3", "O2"),)


class NotEligible(Exception):
    """The function is outside V0-E's population; reason says why."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class TrueClaims:
    """What one function's true claims came to."""
    function: str
    signature: str
    claims: list = field(default_factory=list)      # one summary per claim
    refutations: list = field(default_factory=list)  # whole certificates

    @property
    def refuted(self) -> int:
        return len(self.refutations)


def q_flags(target: str = targets.DEFAULT) -> tuple[str, ...]:
    """Q's flags for a target; Q_FLAGS for the default one."""
    return corpus_flags(target) + ("-fkeep-static-functions",)


def build_q(source: str, function: str, cache=None,
            target: str = targets.DEFAULT) -> dict:
    """Q at every level: {level: (path, address, signature, abi)}, or NotEligible."""
    builds = {}
    kind = targets.get(target)
    for level in LEVELS:
        try:
            path, _, _ = compile_source(source, level, cache,
                                        compiler=kind.compiler,
                                        flags=q_flags(target))
        except ClaimDoesNotBuild as e:
            raise NotEligible("does not build alone") from e
        found = [f for f in functions_in(path) if f.name == function]
        if len(found) != 1:
            raise NotEligible(f"not in the debug information at -{level}")
        f = found[0]
        builds[level] = (path, f.address, f.signature, f.abi)
    return builds


def _summary(q_level, k_level, cert) -> dict:
    survival = cert["survival"] or {}
    return {
        "q": q_level,
        "k": k_level,
        "verdict": cert["verdict"],
        "reason": cert["reason"],
        "forced_only": survival.get("forced_only", False),
        "invented_only": survival.get("invented_only", False),
        "compared_bytes": survival.get("compared_bytes", 0),
        "saw_return": survival.get("saw_return", False),
    }


def variables_by_name(q_path, target: str = targets.DEFAULT) -> dict:
    """Q's variables, by name, as (address, size): the map a claim's
    variables are matched through when Q comes with debug information, as
    a corpus binary does (docs/equivalence.md, EQ7). For a stripped binary
    the map comes from the analyst - a decompiler names a variable by its
    address - and it is written into the certificate either way."""

    return {v.name: (v.address, v.size)
            for v in targets.get(target).variables(q_path, UNIT).values()}


def judge_true_claims(source: str, function: str, cache=None,
                      seed: int = DEFAULT_SEED, budget: int = DEFAULT_BUDGET,
                      inputs: int = DEFAULT_INPUTS,
                      target: str = targets.DEFAULT) -> TrueClaims:
    """Test the five true claims one function gives; NotEligible if it gives none."""
    from elenchus.claims.verify import verify_equivalence
    from elenchus.emulation.abi import Undecidable

    kind = targets.get(target)
    q = build_q(source, function, cache, target)
    _, _, signature, abi = q["O0"]
    if abi is None:
        raise NotEligible("signature has a type that cannot be placed")
    try:
        kind.placement(abi)
    except Undecidable as e:
        raise NotEligible(f"signature declined: {e}") from e

    result = TrueClaims(function=function, signature=signature)
    for q_level, k_level in CLAIMS:
        path, address, _, _ = q[q_level]
        cert = verify_equivalence(path, address, source, function,
                                  level=k_level, seed=seed, budget=budget,
                                  inputs=inputs, cache=cache,
                                  variables=variables_by_name(path, target),
                                  target=target)
        result.claims.append(_summary(q_level, k_level, cert))
        if cert["verdict"] == "refuted":
            result.refutations.append(cert)
    return result
