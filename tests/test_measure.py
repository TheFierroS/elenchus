"""The measuring kit's digest (M5.3): the results in the repository give
exactly the data the worlds read."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "experiments" / "measure_windows"


def test_the_digest_of_the_results_is_the_measured_data():
    spec = importlib.util.spec_from_file_location("digest", KIT / "digest.py")
    digest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(digest)
    results = sorted((KIT / "results").glob("*.txt"))
    assert results
    data = json.loads((ROOT / "elenchus" / "emulation" / "exports" /
                       "measured.json").read_text())
    assert digest.digest(results[-1]) == data
