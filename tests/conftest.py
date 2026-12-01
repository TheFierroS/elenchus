"""Shared fixtures for the test suite."""

import importlib.util

import pytest

from elenchus.db import connect

# The encoder's tests need torch, an optional dependency (the [ml] extra), and
# import it before any test can skip. Without torch they are left out of
# collection - as the verifier's tests skip without unicorn - and the summary
# says so, so a short run is never mistaken for a full one.
ENCODER_TESTS = [
    "test_encoder_batching.py",
    "test_encoder_label.py",
    "test_encoder_model.py",
    "test_encoder_train.py",
]
HAVE_TORCH = importlib.util.find_spec("torch") is not None
collect_ignore = [] if HAVE_TORCH else ENCODER_TESTS


def pytest_terminal_summary(terminalreporter):
    if not HAVE_TORCH:
        n = len(ENCODER_TESTS)
        terminalreporter.write_line(
            f"torch is not installed: {n} encoder test files not collected")


@pytest.fixture
def db(tmp_path):
    """A fresh, migrated database in a temp directory, torn down after."""
    path = tmp_path / "test.db"
    conn = connect(path)
    yield conn
    conn.close()

