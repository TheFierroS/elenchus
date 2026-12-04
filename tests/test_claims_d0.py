"""Tests for D0 (elenchus/claims/d0.py): a decompiler's C as the claim.

The runner is tested with a decompiler of its own that answers with C
written here, in Ghidra's dialect, on a small AnghaBench-shaped repository.
Ghidra itself is tested only where GHIDRA_INSTALL_DIR names one.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("unicorn")
pytest.importorskip("pycparser")

from elenchus.claims import anghabench, d0  # noqa: E402
from elenchus.claims.reference import COMPILER, functions_in  # noqa: E402
from elenchus.cli import main  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which(COMPILER) is None or shutil.which("git") is None,
    reason=f"{COMPILER} and git are needed")

FILES = {
    "a/extr_m.c_u_add.c": "unsigned u_add(unsigned a, unsigned b) { return a + b; }\n",
    "a/extr_m.c_u_xor.c": "unsigned u_xor(unsigned a, unsigned b) { return a ^ b; }\n",
    "b/extr_n.c_get.c": "int table[4];\nint get(int i) { return table[i & 3]; }\n",
    "b/extr_n.c_get_bare.c":
        "int table[4];\nint get_bare(int i) { return table[i & 3]; }\n",
    "c/extr_o.c_calls.c": "int helper(int);\nint calls(int x) { return helper(x); }\n",
    "c/extr_o.c_var.c": "int var(int n, ...) { return n; }\n",
}

# What the decompiler "prints" for each: u_add right, u_xor wrong (a
# decompiler's mistake), get reading a global it declares by its address,
# as verify-d0 declares the globals Ghidra typed, and get_bare the same
# without the declaration.
DECOMPILED = {
    "u_add": "uint FUN_{a:x}(uint param_1,uint param_2)\n\n"
             "{{\n  return param_1 + param_2;\n}}\n",
    "u_xor": "uint FUN_{a:x}(uint param_1,uint param_2)\n\n"
             "{{\n  return param_1 | param_2;\n}}\n",
    "get": "undefined4 DAT_{t:x}[4];\n\n"
           "undefined4 FUN_{a:x}(uint param_1)\n\n"
           "{{\n  return DAT_{t:x}[param_1 & 3];\n}}\n",
    "get_bare": "undefined4 FUN_{a:x}(uint param_1)\n\n"
                "{{\n  return *(undefined4 *)(&DAT_{t:x} +\n"
                "                            (ulonglong)(param_1 & 3) * 4);\n}}\n",
}


def fake_decompile(path, address):
    """Name the function from Q's unstripped builds beside the stripped one,
    as only a test can, and answer with its C from DECOMPILED."""
    from elenchus.claims.v0e import variables_by_name
    for dll in Path(path).parent.glob("*.dll"):
        if "stripped" in dll.name:
            continue
        for f in functions_in(dll):
            if f.address == address and f.name in DECOMPILED:
                table = variables_by_name(dll).get("table", (0, 0))[0]
                text = DECOMPILED[f.name].format(a=address, t=table)
                return d0.Decompiled(name=f"FUN_{address:x}", c=text)
    raise d0.CannotDecompile("not one of the test's functions")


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


def test_d0_tests_the_decompilers_c_and_keeps_what_fell(repo, tmp_path,
                                                        monkeypatch):
    monkeypatch.setitem(d0.DECOMPILERS, "ghidra", fake_decompile)
    out = tmp_path / "d0.json"
    code = main(["verify-d0", "--repo", str(repo), "--size", "100",
                 "--workers", "1", "--out", str(out)])
    assert code == d0.EXIT_CLEAN
    report = json.loads(out.read_text())
    assert report["protocol"] == "D0"
    assert report["funnel"] == {"eligible": 4, "does not build alone": 1,
                                "signature declined": 1}
    for level in ("O0", "O2"):
        # get survives on its global, matched by its name's address alone.
        assert report["claims"][level] == {"survived": 2, "refuted": 1,
                                           "does not build": 1}
    # The decompiler's mistake, with its C and the true source to read.
    refuted = report["refuted_to_read"]
    assert {r["function"] for r in refuted} == {"u_xor"}
    assert "param_1 | param_2" in refuted[0]["c"]
    assert "a ^ b" in refuted[0]["source"]
    assert report["first_errors"] == {"'DAT_*' undeclared (first use in "
                                      "this function)": 2}
    kept = list((tmp_path / "d0_refuted").rglob("certificate_*.json"))
    assert len(kept) == 2
    cert = json.loads(kept[0].read_text())
    assert cert["claim"]["dialect"] == "ghidra"


def test_a_refuted_decompilation_replays_from_what_was_kept(repo, tmp_path,
                                                            monkeypatch):
    from elenchus.claims.replay import replay
    monkeypatch.setitem(d0.DECOMPILERS, "ghidra", fake_decompile)
    out = tmp_path / "d0.json"
    main(["verify-d0", "--repo", str(repo), "--size", "100", "--workers", "1",
          "--levels", "O2", "--out", str(out)])
    where = next((tmp_path / "d0_refuted").iterdir())
    cert = json.loads(next(where.glob("certificate_*.json")).read_text())
    binary = next(where.glob("q_*.dll"))
    _, differences = replay(cert, binary, cache=tmp_path / "again")
    assert differences == []


def test_stripping_keeps_every_address_and_drops_the_names(tmp_path):
    from elenchus.claims.v0e import build_q
    from elenchus.emulation.harness import Loader
    q = build_q(FILES["a/extr_m.c_u_add.c"], "u_add", tmp_path)
    path, address, _, _ = q["O2"]
    bare = d0.stripped(path, tmp_path / "bare.dll")
    assert functions_in(bare) == ()
    assert bare.stat().st_size < path.stat().st_size

    def code(p):
        loader = Loader(p)
        offset = address - loader.base
        return loader.image()[offset:offset + 32]
    assert code(bare) == code(path)
    assert Loader(bare).base == Loader(path).base


def test_a_first_error_is_named_by_kind_not_by_address():
    log = ("claim.c:3:12: error: 'DAT_6fe04040' undeclared (first use in this function)\n"
           "claim.c:4:3: error: implicit declaration of function 'FUN_6fe01000'\n")
    assert d0.first_error(log) == "'DAT_*' undeclared (first use in this function)"
    assert d0.first_error("claim.c:1:1: error: implicit declaration of function "
                          "'FUN_6fe01000'") == \
        "implicit declaration of function 'FUN_*'"
    assert d0.first_error("") is None
    assert d0.first_error(
        "/usr/bin/ld: claim.o:claim.c:(.text+0x1a): undefined reference to "
        "`FUN_6fe01000'\ncollect2: error: ld returned 1 exit status") == \
        "undefined reference to `FUN_*'"


@pytest.mark.skipif(not os.environ.get("GHIDRA_INSTALL_DIR"),
                    reason="GHIDRA_INSTALL_DIR names no Ghidra")
def test_ghidras_c_for_a_function_survives(tmp_path):
    """The real decompiler, on the smallest function there is to get right."""
    pytest.importorskip("pyghidra")
    from elenchus.claims.v0e import build_q
    from elenchus.claims.verify import verify_equivalence
    q = build_q(FILES["a/extr_m.c_u_add.c"], "u_add", tmp_path)
    path, address, _, _ = q["O2"]
    bare = d0.stripped(path, tmp_path / "bare.dll")
    out = d0.ghidra_decompile(bare, address)
    assert out.name in out.c
    cert = verify_equivalence(bare, address, out.c, out.name, cache=tmp_path,
                              dialect="ghidra")
    assert cert["verdict"] == "survived", (out.c, cert["reason"])


def test_an_access_alias_is_never_a_second_variable():
    """EQ19: one address, one variable in K; a read wider than the global
    it names is left undeclared rather than read past it."""
    c = "x = _DAT_140003010 + _DAT_140003020 + _DAT_140003030;"
    assert d0.access_aliases(
        [("_DAT_140003010", 8, None), ("_DAT_140003020", 4, "int"),
         ("_DAT_140003030", 8, None)], c,
        {"DAT_140003010": 8, "DAT_140003030": 4}) == [
        "#define _DAT_140003010 (*(undefined8 *)&DAT_140003010)",
        "undefined1 DAT_140003020[4];",
        "#define _DAT_140003020 (*(int *)&DAT_140003020)"]


def test_what_could_not_run_is_named():
    cert = {"results": [
        {"reason": "Q import without a stub", "detail": {"detail": "GetTickCount"}},
        {"reason": "Q fault", "detail": {"detail": "null dereference at 0x8"}},
        {"reason": "K fault", "detail": {"detail": "null dereference at 0x10 in strlen"}},
        {"reason": "agreed on this input", "detail": {}}]}
    assert d0._unrunnable(cert) == (["Q: GetTickCount"],
                                    ["K: null dereference at ADDR",
                                     "Q: null dereference at ADDR"])
