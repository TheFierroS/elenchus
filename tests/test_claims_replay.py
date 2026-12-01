"""Tests for replaying a certificate (elenchus/claims/replay.py, `elenchus replay`)."""

import copy
import json
import shutil
from pathlib import Path

import pytest

from elenchus.claims.cli import EXIT_DIFFERS, EXIT_ERROR, EXIT_REPRODUCED
from elenchus.claims.reference import COMPILER
from elenchus.claims.replay import CannotReplay, differences, replay
from elenchus.claims.verify import verify_equivalence
from elenchus.cli import main
from elenchus.corpus.dwarf import ground_truth

FIXTURES = Path(__file__).parent / "fixtures" / "emulation"
Q = FIXTURES / "cases_O3.dll"

TRUE_ADD3 = "int add3(int a, int b, int c) { return 3 * a + b - c; }\n"
FALSE_ADD3 = "int add3(int a, int b, int c) { return 3 * a + b + c; }\n"


# --- differences: pure, no compiler needed ----------------------------------

def test_identical_certificates_have_no_differences():
    cert = {"verdict": "refuted", "results": [{"input": 0, "args": [1, 2]}]}
    assert differences(cert, copy.deepcopy(cert)) == []


def test_a_changed_value_is_reported_with_its_path():
    old = {"refutation": {"detail": {"K": ["int", 5]}}}
    new = {"refutation": {"detail": {"K": ["int", 6]}}}
    assert differences(old, new) == ["refutation.detail.K[1]: 5 -> 6"]


def test_missing_keys_and_list_lengths_are_differences():
    assert differences({"a": 1}, {"a": 1, "b": 2}) == ["b: only in the replay"]
    assert differences({"r": [1, 2]}, {"r": [1]}) == ["r: 2 entries, replay has 1"]


def test_who_ran_it_is_not_compared():
    old = {"verdict": "survived", "elenchus": {"commit": "aaa"}}
    new = {"verdict": "survived", "elenchus": {"commit": "bbb"}}
    assert differences(old, new) == []


# --- replaying real certificates ---------------------------------------------

needs_tools = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                 reason=f"{COMPILER} is not installed")


def address_of(path, name):
    return next(f.address for f in ground_truth(path) if f.name == name)


@pytest.fixture
def certificate(tmp_path, monkeypatch):
    pytest.importorskip("unicorn")
    monkeypatch.setenv("ELENCHUS_CACHE", str(tmp_path / "cache"))

    def make(source):
        return verify_equivalence(Q, address_of(Q, "add3"), source, "add3")
    return make


@needs_tools
def test_a_refutation_reproduces(certificate):
    cert = certificate(FALSE_ADD3)
    new, found = replay(cert, Q)
    assert found == []
    assert new["verdict"] == "refuted"


@needs_tools
def test_a_survival_reproduces(certificate):
    _, found = replay(certificate(TRUE_ADD3), Q)
    assert found == []


@needs_tools
def test_a_tampered_counterexample_is_caught(certificate):
    cert = certificate(FALSE_ADD3)
    cert["refutation"]["detail"]["K"][1] += 1
    _, found = replay(cert, Q)
    assert found == [f"refutation.detail.K[1]: {cert['refutation']['detail']['K'][1]}"
                     f" -> {cert['refutation']['detail']['K'][1] - 1}"]


@needs_tools
def test_a_tampered_verdict_is_caught(certificate):
    cert = certificate(FALSE_ADD3)
    cert["verdict"] = "survived"
    _, found = replay(cert, Q)
    assert "verdict: 'survived' -> 'refuted'" in found


@needs_tools
def test_a_renamed_binary_replays(certificate, tmp_path):
    cert = certificate(FALSE_ADD3)
    renamed = tmp_path / "renamed.dll"
    shutil.copy(Q, renamed)
    assert replay(cert, renamed)[1] == []


@needs_tools
def test_another_binary_cannot_replay(certificate):
    with pytest.raises(CannotReplay, match="not the binary"):
        replay(certificate(FALSE_ADD3), FIXTURES / "cases_O0.dll")


def test_an_unknown_schema_cannot_replay():
    with pytest.raises(CannotReplay, match="schema"):
        replay({"schema": "elenchus.certificate/999"}, Q)


# --- the command --------------------------------------------------------------

@needs_tools
def test_the_command_exits_zero_when_reproduced(certificate, tmp_path, capsys):
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(certificate(FALSE_ADD3)))
    assert main(["replay", str(path), str(Q)]) == EXIT_REPRODUCED
    assert "REPRODUCED: refuted" in capsys.readouterr().out


@needs_tools
def test_the_command_exits_one_and_lists_differences(certificate, tmp_path, capsys):
    cert = certificate(FALSE_ADD3)
    cert["experiment"]["budget"] = 4999     # replayed with this budget: same verdict,
    cert["refutation"]["input"] = 3         # but the recorded input is wrong
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(cert))
    assert main(["replay", str(path), str(Q)]) == EXIT_DIFFERS
    out = capsys.readouterr().out
    assert "DIFFERS" in out and "refutation.input: 3 -> 1" in out


def test_the_command_exits_two_on_a_file_that_is_not_json(tmp_path, capsys):
    path = tmp_path / "cert.json"
    path.write_text("not json")
    assert main(["replay", str(path), str(Q)]) == EXIT_ERROR
    assert "elenchus replay:" in capsys.readouterr().err
