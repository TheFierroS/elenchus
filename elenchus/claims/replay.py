"""Replaying a certificate: test its claim again and compare, field by field.

docs/equivalence.md ("Verdicts and the certificate"). A verdict is only
worth something if anyone can reproduce it. The certificate holds the
claim's source, the binary's hash, and every setting the test used, so
replaying it is testing the same claim again and checking that the new
certificate is the old one.

Two things are not part of what must reproduce:

- the `elenchus` block - who ran the test, which version and commit - is a
  record of the past run, not a result; a replay on newer code says so,
  and the comparison is of everything else;
- nothing else. In particular a different toolchain gives K a different
  cache key and is reported as a difference, because it is one: K is not
  the same build.

The certificate keeps no path to the binary on purpose (paths differ
between machines), so the caller supplies it, and its hash must match.
"""

from elenchus import targets
from elenchus.claims import dialects
from elenchus.claims.verify import KIND, SCHEMA, sha256_file, verify_equivalence

NOT_REPRODUCED = ("elenchus",)   # recorded about the run, not by it


class CannotReplay(ValueError):
    """The certificate cannot be replayed against what was supplied."""


def differences(old, new, path="") -> list[str]:
    """Every place two certificates differ, as dotted paths."""
    if isinstance(old, dict) and isinstance(new, dict):
        found = []
        for key in sorted(set(old) | set(new), key=str):
            if not path and key in NOT_REPRODUCED:
                continue
            where = f"{path}.{key}" if path else str(key)
            if key not in old or key not in new:
                found.append(f"{where}: only in the "
                             f"{'replay' if key in new else 'certificate'}")
            else:
                found += differences(old[key], new[key], where)
        return found
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: {len(old)} entries, replay has {len(new)}"]
        found = []
        for i, (a, b) in enumerate(zip(old, new)):
            found += differences(a, b, f"{path}[{i}]")
        return found
    return [] if old == new else [f"{path}: {old!r} -> {new!r}"]


def _variables(recorded):
    """The certificate's variable map, as verify_equivalence takes it."""
    if not recorded:
        return None
    return {name: (int(v["address"], 16), v["size"]) if v["size"] is not None
            else int(v["address"], 16) for name, v in recorded.items()}


def replay(certificate: dict, binary, cache=None) -> tuple[dict, list[str]]:
    """Test the certificate's claim again; return the new one and the differences."""
    if certificate.get("schema") != SCHEMA:
        raise CannotReplay(f"schema {certificate.get('schema')!r} is not {SCHEMA!r}")
    if certificate.get("kind") != KIND:
        raise CannotReplay(f"kind {certificate.get('kind')!r} cannot be replayed")
    if certificate.get("target") not in targets.NAMES:
        raise CannotReplay(
            f"target {certificate.get('target')!r} is not one this version "
            f"implements ({', '.join(targets.NAMES)})")
    claim = certificate["claim"]
    if claim.get("dialect", dialects.DEFAULT) not in dialects.NAMES:
        raise CannotReplay(
            f"dialect {claim['dialect']!r} is not one this version "
            f"implements ({', '.join(dialects.NAMES)})")
    actual = sha256_file(binary)
    if actual != claim["binary"]["sha256"]:
        raise CannotReplay(
            f"{binary} is not the binary the certificate is about "
            f"(sha256 {actual[:16]}..., certificate {claim['binary']['sha256'][:16]}...)")
    experiment = certificate["experiment"]
    new = verify_equivalence(
        binary, int(claim["address"], 16), claim["source"], claim["function"],
        level=certificate["reference"]["level"], seed=experiment["seed"],
        budget=experiment["budget"], inputs=experiment["inputs"], cache=cache,
        variables=_variables(claim.get("variables")),
        target=certificate["target"],
        mixed=experiment.get("mixed", False),
        nulls=experiment.get("nulls", False),
        dialect=claim.get("dialect", dialects.DEFAULT))
    # The name is how the binary was called, not what it is; the hash is the
    # identity, and it was checked above.
    new["claim"]["binary"]["name"] = claim["binary"]["name"]
    return new, differences(certificate, new)
