"""Tests for reading AnghaBench (elenchus/claims/anghabench.py).

No network: a small repository is made locally and cloned through file://,
without file contents, as the real one is.
"""

import shutil
import subprocess

import pytest

from elenchus.claims import anghabench
from elenchus.claims.anghabench import (
    check_out,
    clone,
    commit,
    files,
    function_of,
    read,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None,
                                reason="git is not installed")


@pytest.mark.parametrize("path, function", [
    ("8cc/extr_buffer.c_buf_append.c", "buf_append"),
    ("kphp-kdb/vkext/extr_vkext_schema_memcache.c_tls_arr_push.c", "tls_arr_push"),
    # dots in the source file's name
    ("x/extr_..get_bits.h_align_get_bits.c", "align_get_bits"),
    ("x/extr_tables.inc_lookup.c", "lookup"),
    # a function name has no dot, so this is source "a.c_b.c", function "c"
    ("x/extr_a.c_b.c_c.c", "c"),
    ("x/extr_softfloat-macros_countLeadingZeros32.c", None),   # says no extension
    ("x/README.md", None),
])
def test_the_function_comes_from_the_file_name(path, function):
    assert function_of(path) == function


def test_a_sample_is_deterministic_and_a_smaller_one_is_its_prefix():
    paths = [f"d/extr_f{i}.c_g{i}.c" for i in range(200)]
    big = anghabench.sample(paths, 50, seed=7)
    assert big == anghabench.sample(list(reversed(paths)), 50, seed=7)
    assert anghabench.sample(paths, 10, seed=7) == big[:10]
    assert anghabench.sample(paths, 50, seed=8) != big
    assert len(set(big)) == 50


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def upstream(tmp_path):
    repo = tmp_path / "upstream"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@t")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "uploadpack.allowFilter", "true")
    (repo / "README.md").write_text("readme\n")
    for d in ("a", "b/c"):
        (repo / d).mkdir(parents=True)
        for i in range(3):
            source = f"int f{i}(void) {{ return {i}; }}\n"
            (repo / d / f"extr_x.c_f{i}.c").write_text(source)
    (repo / "b" / "notes.txt").write_text("not c\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "fixture")
    return repo


def test_a_clone_lists_every_c_file_and_checks_out_only_what_is_asked(upstream, tmp_path):
    repo = clone(tmp_path / "clone", url=upstream.as_uri())
    listed = files(repo)
    assert len(listed) == 6 and all(p.endswith(".c") for p in listed)
    assert not (repo / "a").exists()            # contents not checked out yet
    assert commit(repo) == subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True).stdout.strip()

    chosen = ["a/extr_x.c_f1.c", "b/c/extr_x.c_f2.c"]
    check_out(repo, chosen)
    assert read(repo, "a/extr_x.c_f1.c") == "int f1(void) { return 1; }\n"
    assert read(repo, "b/c/extr_x.c_f2.c") == "int f2(void) { return 2; }\n"
    assert not (repo / "a" / "extr_x.c_f0.c").exists()


def test_checking_out_a_new_sample_replaces_the_old(upstream, tmp_path):
    repo = clone(tmp_path / "clone", url=upstream.as_uri())
    check_out(repo, ["a/extr_x.c_f0.c"])
    check_out(repo, ["b/c/extr_x.c_f0.c"])
    assert not (repo / "a" / "extr_x.c_f0.c").exists()
    assert (repo / "b" / "c" / "extr_x.c_f0.c").exists()
