"""Tests for `elenchus verify`, run through main() as a user would run it."""

import json
import shutil
from pathlib import Path

import pytest

from elenchus.claims.cli import (
    EXIT_ERROR,
    EXIT_INCONCLUSIVE,
    EXIT_REFUTED,
    EXIT_SURVIVED,
)
from elenchus.claims.reference import COMPILER
from elenchus.cli import main
from elenchus.corpus.dwarf import ground_truth

pytestmark = pytest.mark.skipif(shutil.which(COMPILER) is None,
                                reason=f"{COMPILER} is not installed")
pytest.importorskip("unicorn")

Q = Path(__file__).parent / "fixtures" / "emulation" / "cases_O3.dll"


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ELENCHUS_CACHE", str(tmp_path / "cache"))


def claim(tmp_path, text):
    path = tmp_path / "claim.c"
    path.write_text(text)
    return str(path)


def add3():
    return hex(next(f.address for f in ground_truth(Q) if f.name == "add3"))


def verify(*args):
    return main(["verify", str(Q), *args])


def test_a_surviving_claim_exits_zero_and_says_what_was_compared(tmp_path, capsys):
    source = claim(tmp_path, "int add3(int a, int b, int c) { return 3*a + b - c; }\n")
    assert verify(add3(), "--source", source, "--function", "add3") == EXIT_SURVIVED
    out = capsys.readouterr().out
    assert "SURVIVED" in out
    assert "int add3(int, int, int)" in out
    assert "the return value" in out


def test_a_refuted_claim_exits_one_and_shows_the_counterexample(tmp_path, capsys):
    source = claim(tmp_path, "int add3(int a, int b, int c) { return 3*a + b + c; }\n")
    assert verify(add3(), "--source", source, "--function", "add3") == EXIT_REFUTED
    out = capsys.readouterr().out
    assert "REFUTED: return value differs" in out
    assert "binary returned 0x" in out and "claim returned 0x" in out


def test_a_claim_that_does_not_build_exits_three_with_the_compiler_output(
        tmp_path, capsys):
    source = claim(tmp_path, "int add3(int a, int b, int c) { return a + ; }\n")
    code = verify(add3(), "--source", source, "--function", "add3")
    assert code == EXIT_INCONCLUSIVE
    out = capsys.readouterr().out
    assert "INCONCLUSIVE: the claim does not build" in out
    assert "compiler   " in out and "error" in out


def test_out_writes_the_certificate_and_json_prints_it(tmp_path, capsys):
    source = claim(tmp_path, "int add3(int a, int b, int c) { return 3*a + b + c; }\n")
    out_file = tmp_path / "cert.json"
    verify(add3(), "--source", source, "--function", "add3",
           "--out", str(out_file), "--json")
    printed = json.loads(capsys.readouterr().out)
    assert json.loads(out_file.read_text()) == printed
    assert printed["verdict"] == "refuted"


def test_options_reach_the_certificate(tmp_path, capsys):
    source = claim(tmp_path, "int add3(int a, int b, int c) { return 3*a + b - c; }\n")
    verify(add3(), "--source", source, "--function", "add3", "--json",
           "--seed", "5", "--budget", "3000", "--inputs", "3", "--level", "O2")
    cert = json.loads(capsys.readouterr().out)
    assert cert["experiment"] == {"seed": 5, "budget": 3000, "inputs": 3,
                                  "small": [2, 3, 8], "mixed": True,
                                  "nulls": True}
    assert cert["reference"]["level"] == "O2"


def test_a_missing_source_is_an_error(tmp_path, capsys):
    code = verify(add3(), "--source", str(tmp_path / "none.c"), "--function", "add3")
    assert code == EXIT_ERROR
    assert "elenchus verify:" in capsys.readouterr().err


def test_an_address_outside_the_binary_is_an_error(tmp_path, capsys):
    source = claim(tmp_path, "int add3(int a, int b, int c) { return 3*a + b - c; }\n")
    assert verify("0x10", "--source", source, "--function", "add3") == EXIT_ERROR
    assert "outside the image" in capsys.readouterr().err


def test_a_malformed_address_is_a_usage_error(tmp_path):
    source = claim(tmp_path, "int f(void) { return 0; }\n")
    with pytest.raises(SystemExit) as caught:
        verify("not-a-number", "--source", source, "--function", "f")
    assert caught.value.code == EXIT_ERROR


def test_a_survival_on_invented_memory_says_it_is_weaker():
    from elenchus.claims.cli import summary
    cert = {"claim": {"address": "0x1000", "binary": {"name": "q.dll"},
                      "function": "f", "signature": "int f(int*)"},
            "verdict": "survived",
            "reason": "agreed only where a run read invented memory",
            "refutation": None,
            "survival": {"inputs": 2, "forced_only": False,
                         "invented_only": True, "forced_agreements": 0,
                         "compared_bytes": 0, "saw_return": True}}
    text = summary(cert)
    assert "only where a run read memory we invented" in text
