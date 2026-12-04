"""Targets: the parts that tie the verifier to one kind of binary.

docs/equivalence.md, "Targets". v1 has one; these tests hold that its
parts are the ones the verifier always used, and that an unknown target is
refused before anything is built rather than judged with the wrong parts.
"""

import pytest

from elenchus import targets
from elenchus.claims import reference
from elenchus.claims.replay import CannotReplay, replay
from elenchus.claims.verify import TARGET, verify_equivalence


def test_the_default_target_is_the_one_v1_implements():
    assert targets.DEFAULT == TARGET == "pe-x86_64-win64"
    assert targets.NAMES == ("pe-x86_64-win64", "pe-x86-win32")
    assert targets.get().name == targets.DEFAULT
    assert targets.get("pe-x86-win32").name == "pe-x86-win32"


def test_an_unknown_target_is_refused_by_name():
    with pytest.raises(targets.UnknownTarget, match="elf-x86_64-sysv"):
        targets.get("elf-x86_64-sysv")


def test_the_pe_target_names_the_parts_the_verifier_always_used():
    """Moving the parts behind the target changed none of them: the build
    flags - part of every reference key a certificate records - included."""
    from elenchus.emulation import abi, harness
    pe = targets.get("pe-x86_64-win64")
    assert pe.compiler == reference.COMPILER == "x86_64-w64-mingw32-gcc"
    assert reference.CORPUS_FLAGS == (
        "-g", "-fno-omit-frame-pointer", "-fno-stack-protector", "-fno-PIE",
        "-shared", "-Wl,--exclude-all-symbols")
    assert pe.library_suffix == ".dll"
    assert pe.user_space_end == harness.USER_SPACE_END
    abi_of = {"params": [{"kind": "int", "size": 4, "signed": True}],
              "return": {"kind": "int", "size": 4, "signed": True},
              "variadic": False}
    assert pe.placement(abi_of) == abi.placement(abi_of)
    assert pe.stubs("strlen") is not None and pe.stubs("no_such") is None


def test_verify_refuses_an_unknown_target_before_building(tmp_path):
    binary = tmp_path / "q.dll"
    binary.write_bytes(b"MZ")
    with pytest.raises(targets.UnknownTarget):
        verify_equivalence(binary, 0x1000, "int f(void){return 0;}", "f",
                           cache=tmp_path, target="elf-x86_64-sysv")


def test_a_certificate_for_another_target_is_not_replayed(tmp_path):
    cert = {"schema": "elenchus.certificate/1", "kind": "equivalence",
            "target": "elf-x86_64-sysv", "claim": {}}
    with pytest.raises(CannotReplay, match="target"):
        replay(cert, tmp_path / "q", cache=tmp_path)
