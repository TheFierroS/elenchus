"""Tests for the V0-E and R0-E runners (elenchus/claims/measure.py).

A small AnghaBench-shaped repository is made locally and cloned as the real
one is; the commands run on it through main(), as a user runs them.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("unicorn")
pytest.importorskip("pycparser")

from elenchus.claims import anghabench, measure  # noqa: E402
from elenchus.claims.reference import COMPILER  # noqa: E402
from elenchus.claims.v0e import CLAIMS, TrueClaims  # noqa: E402
from elenchus.cli import main  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which(COMPILER) is None or shutil.which("git") is None,
    reason=f"{COMPILER} and git are needed")

FILES = {
    "a/extr_m.c_u_add.c": "unsigned u_add(unsigned a, unsigned b) { return a + b; }\n",
    "a/extr_m.c_u_xor.c": "unsigned u_xor(unsigned a, unsigned b) { return a ^ b; }\n",
    # u_add under another name: a neighbour claim that would be true
    "b/extr_n.c_u_add_copy.c":
        "unsigned u_add_copy(unsigned a, unsigned b) { return a + b; }\n",
    "b/extr_n.c_put.c": ("void put(unsigned char *p, unsigned x) {\n"
                         "    p[0] = x; p[1] = x >> 8; }\n"),
    "c/extr_o.c_calls.c": "int helper(int);\nint calls(int x) { return helper(x); }\n",
    "c/extr_o.c_var.c": "int var(int n, ...) { return n; }\n",
    "c/extr_softfloat-macros_nameless.c": "int nameless(void) { return 0; }\n",
}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "-q", "-b", "main")
    git(upstream, "config", "user.email", "t@t")
    git(upstream, "config", "user.name", "t")
    git(upstream, "config", "uploadpack.allowFilter", "true")
    for path, text in FILES.items():
        (upstream / path).parent.mkdir(parents=True, exist_ok=True)
        (upstream / path).write_text(text)
    git(upstream, "add", ".")
    git(upstream, "commit", "-q", "-m", "fixture")
    return anghabench.clone(tmp_path / "clone", url=upstream.as_uri())


def v0e(repo, out, *extra):
    return main(["verify-v0e", "--repo", str(repo), "--size", "100",
                 "--out", str(out), *extra])


def test_v0e_judges_the_population_and_reports_the_funnel(repo, tmp_path):
    out = tmp_path / "v0e.json"
    assert v0e(repo, out, "--workers", "1") == measure.EXIT_CLEAN
    report = json.loads(out.read_text())
    assert report["protocol"] == "V0-E"
    assert report["funnel"] == {"judged": 4, "does not build alone": 1,
                                "signature declined": 1,
                                "the file name names no function": 1}
    assert report["outcome"] == "INSUFFICIENT: 4 functions judged, 3000 required"
    assert report["refuted"] == [] and report["errors"] == []
    for counts in report["claims"].values():
        assert sum(counts.values()) == 4 and "refuted" not in counts
    assert report["anghabench"]["commit"] == anghabench.commit(repo)
    assert report["settings"]["workers"] == 1


def test_v0e_gives_the_same_rows_on_one_worker_and_two(repo, tmp_path):
    v0e(repo, tmp_path / "one.json", "--workers", "1")
    v0e(repo, tmp_path / "two.json", "--workers", "2")
    one = json.loads((tmp_path / "one.json").read_text())
    two = json.loads((tmp_path / "two.json").read_text())
    assert one["rows"] == two["rows"]


def test_an_unexpected_exception_is_recorded_and_exits_two(repo, tmp_path, monkeypatch):
    def broken(source, function, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(measure, "judge_true_claims", broken)
    out = tmp_path / "v0e.json"
    assert v0e(repo, out, "--workers", "1") == measure.EXIT_ERRORS
    report = json.loads(out.read_text())
    # Every file with a function name reaches judge_true_claims, the ones
    # that would have been ineligible too; only the nameless one does not.
    assert report["funnel"] == {"error": 6, "the file name names no function": 1}
    assert "RuntimeError: boom" in report["errors"][0]["error"]
    assert "Traceback" in report["errors"][0]["traceback"]


def test_a_refuted_true_claim_exits_one_and_is_kept_for_replay(repo, tmp_path,
                                                                monkeypatch):
    from elenchus.claims.v0e import build_q, judge_true_claims
    from elenchus.claims.verify import verify_equivalence

    def with_a_refutation(source, function, cache, **kwargs):
        # Real judgement, then one certificate written against Q at -O1 as if
        # it had refuted: what the runner must keep.
        result = judge_true_claims(source, function, cache=cache, **kwargs)
        q_path, q_address = build_q(source, function, cache)["O1"][:2]
        cert = verify_equivalence(q_path, q_address, source, function, cache=cache)
        cert["verdict"] = "refuted"
        result.claims[1] = dict(result.claims[1], verdict="refuted")
        result.refutations.append(cert)
        return result

    monkeypatch.setattr(measure, "judge_true_claims", with_a_refutation)
    out = tmp_path / "v0e.json"
    assert v0e(repo, out, "--workers", "1") == measure.EXIT_REFUTED
    report = json.loads(out.read_text())
    assert report["outcome"] == "FAIL: a true claim was refuted"
    kept = tmp_path / "v0e_refuted"
    certificates = sorted(kept.glob("*/certificate_*.json"))
    assert len(certificates) == 4                     # one per judged function
    first = json.loads(certificates[0].read_text())
    binaries = list(certificates[0].parent.glob("q_*.dll"))
    assert len(binaries) == 1
    assert binaries[0].name == f"q_{first['claim']['binary']['sha256'][:16]}.dll"


def test_the_outcome_passes_at_three_thousand_with_none_refuted():
    rows = [{"path": f"p{i}", "function": "f", "signature": "int f(int)",
             "claims": [{"q": q, "k": k, "verdict": "survived", "reason": "agreed",
                         "forced_only": False, "compared_bytes": 0,
                         "saw_return": True} for q, k in CLAIMS], "refuted": 0}
            for i in range(3000)]
    assert measure.v0e_report(rows, {})["outcome"] == "PASS: 0 refuted in 3000 functions"
    assert TrueClaims("f", "s").refuted == 0


def test_r0e_reports_mutants_and_neighbours(repo, tmp_path):
    out = tmp_path / "r0e.json"
    code = main(["verify-r0e", "--repo", str(repo), "--size", "100",
                 "--workers", "1", "--out", str(out)])
    assert code == measure.EXIT_CLEAN
    report = json.loads(out.read_text())
    assert report["protocol"] == "R0-E"
    # u_add, u_add_copy and put have sites; u_xor's ^ is not an operator
    # R0-E changes.
    assert report["funnel"]["eligible, with mutants"] == 3
    assert report["funnel"]["eligible, no mutant: no site to mutate"] == 1
    assert report["mutants"]["total"] == sum(report["mutants"]["verdicts"].values())
    # u_add, u_xor and u_add_copy share a signature: of the three pairs made,
    # the one between the two copies of u_add is left out as a true claim.
    assert report["neighbours"]["same_source_left_out"] == 1
    assert report["neighbours"]["total"] == 2
    assert report["neighbours"]["verdicts"] == {"refuted": 2}
    assert report["errors"] == []


def test_neighbours_pair_each_function_with_another_of_its_signature():
    rows = [{"path": p, "function": p, "abi": abi}
            for p, abi in (("a", "x"), ("b", "x"), ("c", "x"), ("d", "y"))]
    pairs = measure.neighbours(rows, seed=0)
    assert sorted(f for f, *_ in pairs) == ["a", "b", "c"]     # d is alone
    assert all(f != g for f, _, g, _ in pairs)
    assert pairs == measure.neighbours(rows, seed=0)


def test_survivals_are_tallied_by_tier():
    """A forced-path survival and an invented-memory one are counted apart
    from a plain survival, so the plain one keeps its meaning (EQ5)."""
    claims = [{"verdict": "survived"},
              {"verdict": "survived", "forced_only": True},
              {"verdict": "survived", "invented_only": True},
              {"verdict": "survived", "invented_only": True}]
    assert measure._tally(claims) == {"survived (invented)": 2, "survived": 1,
                                      "survived (forced)": 1}


def test_a_crashed_file_is_counted_and_listed_not_an_error():
    """A file whose worker died is recorded where it can be read, and the
    run's outcome is decided by the rest."""
    crashed = measure._crashed(("repo", "a/b.c", 0, 5000, 6, None),
                               "the worker process died")
    judged = {"path": "c.c", "function": "f", "signature": "int f(int)",
              "claims": [{"q": q, "k": k, "verdict": "survived",
                          "reason": "agreed", "forced_only": False,
                          "compared_bytes": 0, "saw_return": True}
                         for q, k in CLAIMS], "refuted": 0}
    report = measure.v0e_report([crashed, judged], {})
    assert report["funnel"] == {"crashed": 1, "judged": 1}
    assert report["crashes"] == [{"path": "a/b.c",
                                  "crashed": "the worker process died"}]
    assert report["errors"] == []
    r0e = measure.r0e_report([crashed], [], {}, 0)
    assert r0e["funnel"] == {"crashed": 1} and len(r0e["crashes"]) == 1
