"""Tests for experiments/export_names.py --windows (M2, M5.1): what it
reads from a Windows's own DLLs - exports with their ordinals, ntdll's
system-call numbers - and from its folders, on DLLs built here to look
like them."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

from elenchus.emulation import modules

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "export_names.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("export_names", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_system_call_stub_is_read_from_its_bytes(script):
    x64 = (modules.X64_SYSCALL_HEAD + (0x55).to_bytes(4, "little")
           + modules.X64_SYSCALL_TAIL)
    assert script.syscall_stub(x64, 64) == (0x55, 0)
    # Windows 10 and 11 on 32-bit: mov edx, Wow64SystemServiceCall; call edx.
    wow = b"\xb8\x0f\x00\x00\x00\xba\x00\x10\x30\x77\xff\xd2\xc2\x04\x00"
    assert script.syscall_stub(wow, 32) == (0xF, 4)
    # 8.1's call dword fs:[0xC0], and a ret that pops nothing.
    old = b"\xb8\x07\x00\x00\x00\x64\xff\x15\xc0\x00\x00\x00\xc3"
    assert script.syscall_stub(old, 32) == (7, 0)
    # A hooked stub (a jump first), or a function that is no system call.
    assert script.syscall_stub(b"\xe9" + x64[1:], 64) is None
    assert script.syscall_stub(b"\x8b\xff\x55\x8b\xec" + bytes(27), 32) is None


DEF = """LIBRARY ntdll.dll
EXPORTS
  NtClose @20
  ZwClose = NtClose @40
  RtlThing @30
  Hidden @9 NONAME
"""
ASM = """
.text
.globl NtClose
NtClose:
  .byte 0x4c, 0x8b, 0xd1          # mov r10, rcx, as ntdll encodes it
  mov $0xF, %eax
  testb $1, 0x7FFE0308
  jne 1f
  syscall
  ret
1:int $0x2e
  ret
.globl RtlThing
RtlThing: ret
.globl Hidden
Hidden: ret
"""


def test_windows_mode_reads_ordinals_and_system_calls(tmp_path, script):
    gcc = "x86_64-w64-mingw32-gcc"
    if shutil.which(gcc) is None:
        pytest.skip(f"{gcc} is not installed")
    (tmp_path / "stub.s").write_text(ASM)
    (tmp_path / "stub.def").write_text(DEF)
    dll = tmp_path / "ntdll.dll"
    subprocess.run([gcc, "-shared", "-nostdlib", "-o", str(dll),
                    str(tmp_path / "stub.s"), str(tmp_path / "stub.def")],
                   check=True)
    lines = script.windows_exports(dll)
    listed = modules.parse_list("# from Windows 10.0.1\n" + "\n".join(lines))
    assert listed.ordinals["NtClose"] == 20 and listed.ordinals["ZwClose"] == 40
    assert listed.ordinals["RtlThing"] == 30 and 9 in listed.unnamed
    assert listed.numbered and listed.complete
    calls = script.windows_syscalls(dll, 64)
    assert calls == ["NtClose\t0xf", "ZwClose\t0xf"]


def test_the_folders_are_listed_lowercased_without_others_programs(tmp_path,
                                                                    script):
    root = tmp_path / "Windows"
    (root / "System32" / "drivers").mkdir(parents=True)
    (root / "System32" / "Wbem").mkdir()
    (root / "explorer.exe").write_bytes(b"MZ not really")   # no version: out
    (root / "win.ini").write_text("[x]")
    (root / "System32" / "drivers" / "Thing.SYS").write_bytes(b"MZ")
    (root / "System32" / "notes.txt").write_text("x")
    listed = script.windows_files(root, "System32")
    assert "win.ini" in listed and "explorer.exe" not in listed
    assert "system32\\" in listed and "system32\\drivers\\" in listed
    assert "system32\\wbem\\" in listed and "system32\\notes.txt" in listed
    assert "system32\\drivers\\thing.sys" not in listed
