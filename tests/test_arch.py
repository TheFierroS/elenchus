"""The address space each architecture lays out (elenchus/emulation/arch.py).

X64's values are those the harness used before there was an Arch; every
measurement in docs/ was made with them, so they are pinned here.
"""

from elenchus.emulation import harness, inputs
from elenchus.emulation.arch import X64


def test_x64_is_the_layout_every_measurement_used():
    assert X64.stack_top == 0x0000_7FF0_0000_0000
    assert X64.stack_size == 0x0010_0000
    assert X64.sentinel == 0x1000
    assert X64.trap_base == 0x2000
    assert X64.null_guard == 0x1_0000
    assert X64.user_space_end == 0x0000_8000_0000_0000
    assert (X64.input_base, X64.input_end) == (0x0000_2000_0000_0000,
                                               0x0000_2000_1000_0000)
    assert X64.buffer_stride == 0x0010_0000
    assert (X64.arena_base, X64.arena_end) == (0x0000_3000_0000_0000,
                                               0x0000_3000_1000_0000)
    assert X64.fill_bits == 47
    assert (X64.word, X64.word_mask) == (8, (1 << 64) - 1)


def test_the_old_names_still_say_the_same():
    assert harness.STACK_TOP == X64.stack_top
    assert harness.INPUT_REGION_BASE == inputs.BUFFER_BASE == X64.input_base
    assert harness.ARENA_BASE == X64.arena_base
    assert harness.ARENA_LIMIT == X64.arena_end
    assert harness.FILL_MASK == X64.fill_mask
    assert harness.Loader.arch is X64


def test_the_regions_do_not_overlap_and_lie_in_user_space():
    regions = sorted([(X64.null_guard, X64.null_guard),
                      (X64.input_base, X64.input_end),
                      (X64.arena_base, X64.arena_end),
                      (X64.stack_top - X64.stack_size, X64.stack_top)])
    for (_, end), (start, _) in zip(regions, regions[1:]):
        assert end <= start
    assert regions[-1][1] <= X64.user_space_end
    assert X64.sentinel < X64.null_guard and X64.trap_base < X64.null_guard


def test_the_system_dlls_and_the_dynamic_traps_sit_apart_from_everything():
    """C9.2: where GetModuleHandle says a DLL is, and where GetProcAddress's
    traps are, overlap nothing a run maps for itself."""
    from elenchus.emulation.arch import X86
    from elenchus.emulation.winapi import MODULE_STRIDE, MODULES
    for arch in (X64, X86):
        top = arch.module_base + len(MODULES) * MODULE_STRIDE[arch.bits]
        assert top <= arch.user_space_end
        assert not any(start < top and arch.module_base < end
                       for start, end in arch.regions()[1:])
        assert arch.trap_base < arch.dynamic_trap_base < arch.null_guard
