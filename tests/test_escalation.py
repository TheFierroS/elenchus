"""verify's budget escalation (docs/verifier.md, escalation; M2).

A claim whose every input ran out of the default budget is probed on one
input at ESCALATED_BUDGET; if both versions finish it is judged at that,
and the certificate says so. A loop that never ends stays inconclusive,
at the default budget, for the price of the probe.
"""

import shutil

import pytest

from elenchus.claims.verify import DEFAULT_BUDGET, ESCALATED_BUDGET

SOURCE = r"""
unsigned spin(unsigned n)
{
    unsigned h = n;
    for (int i = 0; i < 20000; i++) h = h * 31 + (unsigned)i;
    return h;
}
unsigned forever(unsigned n)
{
    volatile unsigned h = n;
    for (;;) h = h * 31 + 1;
    return h;
}
"""


def _verify(tmp_path, function, source=SOURCE, escalate=True):
    pytest.importorskip("unicorn")
    if shutil.which("x86_64-w64-mingw32-gcc") is None:
        pytest.skip("MinGW is not installed")
    from elenchus.claims.v0e import build_q, variables_by_name
    from elenchus.claims.verify import verify_equivalence
    path, address, _, _ = build_q(SOURCE, function, tmp_path)["O2"]
    return verify_equivalence(path, address, source, function, cache=tmp_path,
                              variables=variables_by_name(path),
                              escalate=escalate)


def test_a_long_function_is_judged_at_the_larger_budget(tmp_path):
    held = _verify(tmp_path, "spin", escalate=False)
    assert held["verdict"] == "inconclusive"
    assert held["experiment"]["budget"] == DEFAULT_BUDGET
    true = _verify(tmp_path, "spin")
    assert true["verdict"] == "survived", true["reason"]
    assert true["experiment"]["budget"] == ESCALATED_BUDGET
    wrong = _verify(tmp_path, "spin", SOURCE.replace("h * 31", "h * 33", 1))
    assert wrong["verdict"] == "refuted"


def test_a_loop_that_never_ends_stays_silent(tmp_path):
    cert = _verify(tmp_path, "forever")
    assert cert["verdict"] == "inconclusive"
    assert cert["experiment"]["budget"] == DEFAULT_BUDGET
