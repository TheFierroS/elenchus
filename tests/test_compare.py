"""Turning two runs into a verdict, and never refuting a true claim.

Two layers of test. The first builds Outcomes by hand and feeds them to the
judging logic, so every branch - masked return, garbage exclusion, memory
difference, a version that did not complete - is checked without an emulator.
The second runs real fixture functions end to end: the same function at -O0
and -O3 must survive (it is the same function), and two genuinely different
functions must be refuted.
"""

import struct
from pathlib import Path

import pytest

from elenchus.corpus.dwarf import ground_truth
from elenchus.emulation.abi import placement
from elenchus.emulation.compare import (
    Verdict,
    _judge,
    _stable_return,
    _stable_writes,
    compare,
)
from elenchus.emulation.harness import Loader, Outcome, Status

# The verifier needs unicorn, an optional dependency; skip if it is absent.
pytest.importorskip("unicorn")

FIXTURES = Path(__file__).parent / "fixtures" / "emulation"
BUF = 0x0000_2000_0000_0000


# ------------------------------------------------------- hand-built outcomes


def done(ret_int=0, ret_float_bits=0, writes=None, ranges=None):
    """An Outcome for the judging tests.

    A page is 4096 bytes in a real run; these use short strings, so the page
    is padded and the write ranges default to covering exactly what the test
    put there - which is what a function that wrote those bytes would have
    produced.
    """
    from elenchus.emulation.harness import PAGE
    pages, spans = {}, list(ranges or [])
    for page, content in (writes or {}).items():
        pages[page] = bytes(content).ljust(PAGE, b"\x00")
        if ranges is None:
            spans.append((page, len(content)))
    from elenchus.emulation.harness import STACK_SIZE, STACK_TOP
    return Outcome(Status.COMPLETED, ret_int=ret_int,
                   ret_float_bits=ret_float_bits, writes=pages,
                   write_ranges=tuple(spans),
                   stored=any(not STACK_TOP - STACK_SIZE <= a < STACK_TOP
                              for a, _ in spans))


def place(kind="int", size=4):
    return placement({"return": {"kind": kind, "size": size, "signed": True},
                      "params": [], "variadic": False})


def test_a_stable_masked_return_is_read():
    """The upper bits of RAX differ but the low 4 are the same: the value is
    stable, because only the masked width is read."""
    a = done(ret_int=0xAAAA_AAAA_0000_0042)
    b = done(ret_int=0xBBBB_BBBB_0000_0042)
    assert _stable_return(a, b, place("int", 4)) == ("int", 0x42)


def test_a_return_that_changes_with_the_seed_is_garbage():
    """Different low bytes between the two seeds: the return depended on
    uninitialised memory, so it cannot be compared."""
    a = done(ret_int=0x0000_0001)
    b = done(ret_int=0x0000_0002)
    assert _stable_return(a, b, place("int", 4)) is None


def test_a_void_return_is_nothing_to_compare():
    assert _stable_return(done(), done(), place("void", 0)) == "void"


# A returned pointer into the input buffers is the function's answer (EQ6).


def test_a_pointer_into_an_input_buffer_is_read_as_its_offset():
    """The buffers are where the harness put them, the same address in both
    versions, so where in them a function points is comparable."""
    a = done(ret_int=BUF + 5)
    assert _stable_return(a, done(ret_int=BUF + 5), place("pointer", 8)) == (
        "buffer", 5)


def test_a_pointer_elsewhere_is_still_not_compared():
    """The image, the stack and the arena are laid out differently by the
    two builds (F18); a pointer there stays out of the comparison."""
    from elenchus.emulation.harness import ARENA_BASE
    for address in (0x1_4000_1000, ARENA_BASE, ARENA_BASE + 0x40, 0):
        a = done(ret_int=address)
        assert _stable_return(a, done(ret_int=address),
                              place("pointer", 8)) == "pointer"


def test_a_buffer_pointer_that_moves_with_the_seed_is_not_read():
    """A pointer that lands on a different byte under the two fills came out
    of the fill: not the function's answer."""
    a, b = done(ret_int=BUF + 5), done(ret_int=BUF + 9)
    assert _stable_return(a, b, place("pointer", 8)) == "pointer"


def test_pointers_to_different_buffer_bytes_refute():
    """strchr finding the third byte against the fifth is a real difference."""
    pointer = place("pointer", 8)
    q = done(ret_int=BUF + 2)
    k = done(ret_int=BUF + 4)
    result = _judge(q, q, k, k, pointer)
    assert result.verdict is Verdict.REFUTED
    assert result.reason == "return value differs"


def test_pointers_to_the_same_buffer_byte_are_an_observation():
    """Agreeing on where in its input a function points is something seen:
    the claim survives on it, where before it was silent (F34)."""
    pointer = place("pointer", 8)
    q = done(ret_int=BUF + 4)
    result = _judge(q, q, q, q, pointer)
    assert result.verdict is Verdict.SURVIVED and result.saw_return


def test_a_buffer_pointer_against_an_image_pointer_is_not_compared_as_equal():
    """One version answering into its input and the other into its own image
    point at different objects; that is a difference, not agreement."""
    pointer = place("pointer", 8)
    q = done(ret_int=BUF + 4)
    k = done(ret_int=0x1_4000_1000)
    assert _judge(q, q, k, k, pointer).verdict is Verdict.REFUTED


def test_only_bytes_the_function_wrote_are_kept():
    """A page holds 4096 bytes; a function may have written four. The rest is
    the fill it never touched, and comparing that compares our own pattern."""
    a = b = done(writes={0x1000: b"out"})
    stable = _stable_writes(a, b)
    assert set(stable[0x1000]) == {0, 1, 2}


def test_a_byte_the_two_seeds_disagree_on_is_dropped():
    """Three separate one-byte stores: only the one that disagrees goes."""
    ranges = [(0x1000, 1), (0x1001, 1), (0x1002, 1)]
    a = done(writes={0x1000: b"oNt"}, ranges=ranges)
    b = done(writes={0x1000: b"oXt"}, ranges=ranges)
    stable = _stable_writes(a, b)
    assert set(stable[0x1000]) == {0, 2}


def test_a_store_with_one_garbage_byte_is_garbage_whole():
    """One instruction writes one value; half of it being garbage makes the
    value garbage. Page-granular detection missed this when an eight-byte
    store straddled a page and only its low half landed on the dropped page
    (F31)."""
    a = done(writes={0x1000: b"12345678"}, ranges=[(0x1000, 8)])
    b = done(writes={0x1000: b"1234567X"}, ranges=[(0x1000, 8)])
    assert _stable_writes(a, b).get(0x1000, {}) == {}


def test_a_neighbouring_store_survives_its_neighbour_being_garbage():
    """The taint spreads over the store, not over the page."""
    a = done(writes={0x1000: b"AAAAZ"}, ranges=[(0x1000, 4), (0x1004, 1)])
    b = done(writes={0x1000: b"AAAAQ"}, ranges=[(0x1000, 4), (0x1004, 1)])
    stable = _stable_writes(a, b)
    assert set(stable[0x1000]) == {0, 1, 2, 3}


# ------------------------------------------------------- judging one input


def test_two_runs_that_agree_survive():
    q = (done(ret_int=7), done(ret_int=7))
    k = (done(ret_int=7), done(ret_int=7))
    assert _judge(*q, *k, place()).verdict is Verdict.SURVIVED


def test_a_stable_difference_refutes():
    q = (done(ret_int=7), done(ret_int=7))
    k = (done(ret_int=8), done(ret_int=8))
    result = _judge(*q, *k, place())
    assert result.verdict is Verdict.REFUTED
    assert "return" in result.reason


def test_a_difference_only_one_seed_shows_does_not_refute():
    """Q returns 7 then 8 - its own return is garbage-dependent - and K is a
    steady 7. The difference is not real, so this input cannot refute; with
    nothing else to compare it is inconclusive, not a refutation."""
    q = (done(ret_int=7), done(ret_int=8))
    k = (done(ret_int=7), done(ret_int=7))
    result = _judge(*q, *k, place())
    assert result.verdict is Verdict.INCONCLUSIVE


def test_a_version_that_did_not_complete_is_inconclusive():
    q = (Outcome(Status.BUDGET_EXHAUSTED), Outcome(Status.BUDGET_EXHAUSTED))
    k = (done(ret_int=7), done(ret_int=7))
    result = _judge(*q, *k, place())
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "budget" in result.reason


def test_a_stable_memory_difference_refutes():
    q = (done(writes={0x4000: b"AAAA"}), done(writes={0x4000: b"AAAA"}))
    k = (done(writes={0x4000: b"BBBB"}), done(writes={0x4000: b"BBBB"}))
    result = _judge(*q, *k, place("void", 0))
    assert result.verdict is Verdict.REFUTED
    assert "memory" in result.reason


def test_garbage_memory_does_not_refute():
    """Each version writes a page that differs between its own seeds: garbage,
    dropped from both, so the two versions are not compared on it."""
    q = (done(ret_int=1, writes={0x4000: b"qA"}), done(ret_int=1, writes={0x4000: b"qB"}))
    k = (done(ret_int=1, writes={0x4000: b"kA"}), done(ret_int=1, writes={0x4000: b"kB"}))
    assert _judge(*q, *k, place()).verdict is Verdict.SURVIVED


def test_a_float_return_compares_by_bits():
    bits = struct.unpack("<Q", struct.pack("<d", 3.5))[0]
    q = (done(ret_float_bits=bits), done(ret_float_bits=bits))
    k = (done(ret_float_bits=bits), done(ret_float_bits=bits))
    fplace = placement({"return": {"kind": "float", "size": 8}, "params": [],
                        "variadic": False})
    assert _judge(*q, *k, fplace).verdict is Verdict.SURVIVED


# ------------------------------------------------------- end to end


def loaders_and_sigs():
    o0 = Loader(FIXTURES / "cases_O0.dll")
    o3 = Loader(FIXTURES / "cases_O3.dll")
    s0 = {f.name: f for f in ground_truth(FIXTURES / "cases_O0.dll")}
    s3 = {f.name: f for f in ground_truth(FIXTURES / "cases_O3.dll")}
    return o0, o3, s0, s3


@pytest.fixture(scope="module")
def env():
    return loaders_and_sigs()


def compare_named(env, q_name, k_name, inputs, **options):
    o0, o3, s0, s3 = env
    return compare(o0, s0[q_name].address, o3, s3[k_name].address,
                   placement(s3[k_name].abi), inputs, **options)


def test_the_same_function_at_two_levels_survives(env):
    """add3 at -O0 against add3 at -O3: the same function, so it must never
    be refuted - the requirement the whole design rests on."""
    result = compare_named(env, "add3", "add3", [[1, 2, 3], [7, 5, 2], [-1, 0, 100]])
    assert result.verdict is Verdict.SURVIVED


def test_a_wide_function_survives_itself(env):
    result = compare_named(env, "mix64", "mix64",
                           [[1, 2], [0xDEADBEEF, 0xABCD], [0, 0]])
    assert result.verdict is Verdict.SURVIVED


def test_a_void_writer_survives_itself(env):
    result = compare_named(env, "fill", "fill", [[BUF, 16, 0x41], [BUF, 8, 0]])
    assert result.verdict is Verdict.SURVIVED


def test_a_double_function_survives_itself(env):
    d3 = struct.unpack("<Q", struct.pack("<d", 3.0))[0]
    d2 = struct.unpack("<Q", struct.pack("<d", 2.5))[0]
    result = compare_named(env, "scale", "scale", [[d3, 4], [d2, 7]])
    assert result.verdict is Verdict.SURVIVED


def test_two_different_functions_are_refuted(env):
    """add3 against mix64 under add3's signature: different functions, so
    some input must make them disagree."""
    o0, o3, s0, s3 = env
    result = compare(o0, s0["add3"].address, o3, s3["mix64"].address,
                     placement(s3["add3"].abi),
                     [[1, 2, 3], [7, 5, 2], [100, 200, 300], [0, 0, 0]])
    assert result.verdict is Verdict.REFUTED
    assert result.refuting_input is not None


def test_a_caller_survives_itself(env):
    """uses_helper calls into the binary; following those calls, -O0 and -O3
    still agree."""
    result = compare_named(env, "uses_helper", "uses_helper",
                           [[5, 3], [10, 10], [-2, 7]])
    assert result.verdict is Verdict.SURVIVED


def test_an_unstubbed_import_is_inconclusive(env):
    """duplicate calls malloc; with no stubs both sides stop the same way, so
    the claim cannot be judged - inconclusive, not refuted."""
    result = compare_named(env, "duplicate", "duplicate", [[BUF]])
    assert result.verdict is Verdict.INCONCLUSIVE


def test_the_first_refutation_stops_the_comparison(env):
    o0, o3, s0, s3 = env
    result = compare(o0, s0["add3"].address, o3, s3["mix64"].address,
                     placement(s3["add3"].abi),
                     [[5, 5, 5], [1, 1, 1], [2, 2, 2], [3, 3, 3]])
    assert result.verdict is Verdict.REFUTED
    # It stopped at the first refuting input, not run all four.
    assert len(result.inputs) == result.refuting_input + 1


def test_a_write_to_a_global_does_not_refute(env):
    """record(i, v) writes into a global array, which lives at a different
    address in the -O0 and -O3 binaries. That write is the function's own
    global state, not a comparable effect (docs/verifier.md, risk 9): the
    harness excludes writes into the image, so the pair survives. This is the
    false refutation V0 found on lua_upvaluejoin, in miniature."""
    result = compare_named(env, "record", "record", [[0, 42], [3, 7], [9, 100]])
    assert result.verdict is Verdict.SURVIVED


def test_a_pointer_return_does_not_refute(env):
    """banner() returns a pointer into .rdata, at a different address in the
    -O0 and -O3 binaries. The returned pointer is not compared by value (F18),
    so the pair survives - the return sibling of the global-write fix (F15).
    This is the class of false refutation V0 found (utf8proc_version,
    opus_strerror, and six more, all pointer returns)."""
    result = compare_named(env, "banner", "banner", [[], [], []])
    # Not refuted is the point. It is not *survived* either: a pointer return
    # is never compared and banner writes nothing, so there is nothing to have
    # agreed on (F34).
    assert result.verdict is not Verdict.REFUTED


def test_a_float_return_is_masked_to_its_width():
    """XMM0 is 128 bits; a 4-byte float defines only the low 32. Two runs
    whose low 32 bits agree but whose upper bits differ must not refute - the
    float analogue of masking a narrow integer return (F21). Built by hand so
    the upper bits differ exactly."""
    from elenchus.emulation.abi import placement
    from elenchus.emulation.compare import _stable_return
    from elenchus.emulation.harness import Outcome, Status

    fplace = placement({"return": {"kind": "float", "size": 4}, "params": [],
                        "variadic": False})
    low = 0x4F82A000
    a = Outcome(Status.COMPLETED, ret_float_bits=0x00000000_00000000 | low)
    b = Outcome(Status.COMPLETED, ret_float_bits=0x4F82A000_00000000 | low)
    # low 32 identical, upper differ: masked to 4 bytes they agree
    assert _stable_return(a, b, fplace) == ("float", low)


def test_a_double_return_uses_all_64_bits():
    """A double defines the low 64; masking must not throw those away."""
    from elenchus.emulation.abi import placement
    from elenchus.emulation.compare import _stable_return
    from elenchus.emulation.harness import Outcome, Status

    dplace = placement({"return": {"kind": "float", "size": 8}, "params": [],
                        "variadic": False})
    bits = 0x400921FB54442D18            # pi as a double
    a = Outcome(Status.COMPLETED, ret_float_bits=bits)
    b = Outcome(Status.COMPLETED, ret_float_bits=bits)
    assert _stable_return(a, b, dplace) == ("float", bits)

    c = Outcome(Status.COMPLETED, ret_float_bits=bits ^ 1)   # differ in a low bit
    assert _stable_return(a, c, dplace) is None              # a real difference


def test_a_written_pointer_into_the_image_does_not_refute(env):
    """publish(out, count) writes the address of a global string into the
    caller's buffer, and that address differs between the -O0 and -O3
    binaries. The written pointer value is an address, not data, so it is
    masked before comparison (F23) - the third sibling of F15 (global writes)
    and F18 (returned pointers). The count written beside it still compares.
    This is the class V0 found: rhash_ripemd160_final, FLAC cuesheet,
    lexbor style_mutation_init."""
    result = compare_named(env, "publish", "publish", [[BUF, BUF + 0x1000]])
    assert result.verdict is Verdict.SURVIVED


def test_masking_only_blanks_addresses_we_did_not_hand_out():
    """The mask must not blank ordinary data that happens to be large, nor a
    pointer into the input buffers, which is at the same address in both."""
    from elenchus.emulation.compare import _foreign_pointer_bytes
    image = [(0x140000000, 0x140100000)]
    inside = (0x140005000).to_bytes(8, "little")
    outside = (0x2000000000000).to_bytes(8, "little")
    content = {i: byte for i, byte in enumerate(inside + outside)}
    blanked = _foreign_pointer_bytes(content, content, image)
    assert blanked == set(range(8))               # the image pointer only


def test_the_stack_is_a_region_that_does_not_correspond():
    """A pointer into the stack is an address, like a pointer into the image.

    -O0 and -O3 size their frames differently, so a struct field holding a
    back-pointer to the caller's frame holds a different value in the two
    builds - for a reason that is the compiler's, not the function's (F35).
    """
    from elenchus.emulation.compare import (
        _foreign_pointer_bytes,
        foreign_ranges,
    )
    from elenchus.emulation.harness import ARENA_BASE, STACK_TOP

    class FakeLoader:
        def __init__(self, base, size):
            self.base, self.size = base, size

    ranges = foreign_ranges(FakeLoader(0x140000000, 0x100000),
                            FakeLoader(0x180000000, 0x100000))

    stack = (STACK_TOP - 0x2080).to_bytes(8, "little")
    arena = (ARENA_BASE + 0x1720).to_bytes(8, "little")
    content = {i: byte for i, byte in enumerate(stack + arena)}
    blanked = _foreign_pointer_bytes(content, content, ranges)
    assert blanked == set(range(8))     # the stack pointer, not the arena one


def test_a_written_stack_pointer_does_not_refute():
    """libspng/compress2, the last false refutation V0 found.

    zlib's deflateInit stores `s->strm = strm` into the deflate_state it
    allocated, a back-pointer to the z_stream in compress2's own frame. -O0
    put that frame at ...df80 and -O3 at ...df50, so one byte of the stored
    address differed and a true claim was refuted. The 4 bytes of real state
    beside it agree and must still be compared.
    """
    from elenchus.emulation.compare import foreign_ranges
    from elenchus.emulation.harness import ARENA_BASE, STACK_TOP

    class FakeLoader:
        def __init__(self, base, size):
            self.base, self.size = base, size

    images = ((0x140000000, 0x140100000), (0x180000000, 0x180100000))
    ranges = foreign_ranges(FakeLoader(0x140000000, 0x100000),
                            FakeLoader(0x180000000, 0x100000))

    def state(frame):
        return {ARENA_BASE: (STACK_TOP - frame).to_bytes(8, "little")
                + (0x2A).to_bytes(4, "little")}

    q = [done(writes=state(0x2080)), done(writes=state(0x2080))]
    k = [done(writes=state(0x20B0)), done(writes=state(0x20B0))]

    assert _judge(*q, *k, place(), ranges).verdict is Verdict.SURVIVED

    # Mutation: with the stack left out of the ranges, exactly this pair is
    # refuted again. The test fails if the rule is removed, which is the
    # point of writing it.
    assert _judge(*q, *k, place(), images).verdict is Verdict.REFUTED


# ------------------------------------------- the input-variant rule (F24)


def _input_result(verdict, reason="", detail=None):
    from elenchus.emulation.compare import InputResult
    return InputResult(verdict, reason, detail or {})


def test_a_difference_under_both_fills_refutes():
    """The difference is there whatever we put in the buffers, so it is the
    functions' own."""
    from elenchus.emulation.compare import _combine_variants
    both = [_input_result(Verdict.REFUTED, "return value differs"),
            _input_result(Verdict.REFUTED, "return value differs")]
    assert _combine_variants(both).verdict is Verdict.REFUTED


def test_a_difference_under_one_fill_only_is_inconclusive():
    """A function that branches on the invented buffer bytes - a hash
    finaliser given a garbage context - differs under one fill and not the
    other. That difference is ours, not the function's, so it cannot refute."""
    from elenchus.emulation.compare import _combine_variants
    mixed = [_input_result(Verdict.REFUTED, "written memory differs"),
             _input_result(Verdict.SURVIVED, "agreed on this input")]
    result = _combine_variants(mixed)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "one input fill" in result.reason


def test_agreement_under_either_fill_survives():
    from elenchus.emulation.compare import _combine_variants
    mixed = [_input_result(Verdict.INCONCLUSIVE, "Q budget exhausted"),
             _input_result(Verdict.SURVIVED, "agreed on this input")]
    assert _combine_variants(mixed).verdict is Verdict.SURVIVED


def test_two_unjudgeable_fills_stay_inconclusive():
    from elenchus.emulation.compare import _combine_variants
    neither = [_input_result(Verdict.INCONCLUSIVE, "Q import without a stub"),
               _input_result(Verdict.INCONCLUSIVE, "Q import without a stub")]
    assert _combine_variants(neither).verdict is Verdict.INCONCLUSIVE


def test_a_real_difference_still_refutes_through_both_fills(env):
    """The variant rule must not blunt the verifier: add3 against mix64 differ
    whatever fills the buffers, and are still refuted."""
    o0, o3, s0, s3 = env
    result = compare(o0, s0["add3"].address, o3, s3["mix64"].address,
                     placement(s3["add3"].abi),
                     [[1, 2, 3], [7, 5, 2], [100, 200, 300]])
    assert result.verdict is Verdict.REFUTED


def test_a_true_pair_still_survives_through_both_fills(env):
    result = compare_named(env, "sum", "sum", [[BUF, 9], [BUF, 3]])
    assert result.verdict is Verdict.SURVIVED


# ------------------------------------------- by-value aggregates (Win64)


def test_a_register_sized_struct_pair_survives(env):
    """pair_sum(struct pair) takes its 8 bytes in a register; the two builds
    compute the same sum from the same bytes."""
    result = compare_named(env, "pair_sum", "pair_sum", [[0], [0x2A0000001]])
    assert result.verdict is Verdict.SURVIVED


def test_a_by_reference_struct_pair_survives(env):
    """big_sum(struct big) receives a pointer to a 24-byte copy; both builds
    read the same buffer and agree."""
    result = compare_named(env, "big_sum", "big_sum", [[BUF]])
    assert result.verdict is Verdict.SURVIVED


def test_an_aggregate_return_is_compared_by_the_memory_it_wrote(env):
    """make_big(int) writes its 24 bytes into the caller's space, and that
    memory - not the address RAX hands back - is what is compared."""
    result = compare_named(env, "make_big", "make_big", [[BUF, 7], [BUF, 0]])
    assert result.verdict is Verdict.SURVIVED


def test_two_different_aggregate_functions_are_still_refuted(env):
    """The aggregate rules must not blunt anything: pair_sum against a
    different function under pair_sum's signature is refuted."""
    o0, o3, s0, s3 = env
    result = compare(o0, s0["pair_sum"].address, o3, s3["low_byte"].address,
                     placement(s3["pair_sum"].abi),
                     [[5], [0x100000007], [0x2A0000001]])
    assert result.verdict is Verdict.REFUTED


# ------------------------------------------------ the second tier (forced)


def test_forcing_rescues_a_pair_the_first_tier_cannot_judge(env):
    """guarded_store faults on a context we invented - the shape of the pairs
    the verifier cannot judge. The first tier sees two faults and gives up;
    forced past the check both builds do the same real work, and the pair
    survives on forced paths only, which the verdict says plainly."""
    pytest.importorskip("capstone")
    result = compare_named(env, "guarded_store", "guarded_store",
                           [[BUF, BUF + 0x1000]])
    assert result.verdict is Verdict.SURVIVED
    assert result.forced_only
    assert result.forced_agreements >= 1


def test_without_forcing_that_pair_stays_unjudged(env):
    """The same pair with the second tier switched off: this is what the
    forcing is worth, and the contrast is the measurement."""
    result = compare_named(env, "guarded_store", "guarded_store",
                           [[BUF, BUF + 0x1000]], force_when_unjudged=False)
    assert result.verdict is Verdict.INCONCLUSIVE


def test_a_forced_difference_never_refutes(env):
    """The rule the whole design rests on. Two genuinely different functions,
    both of which the first tier cannot judge, must not be refuted by what
    they do on a path no real input takes: a difference we caused by forcing
    is not the functions'."""
    pytest.importorskip("capstone")
    o0, o3, s0, s3 = env
    result = compare(o0, s0["guarded_store"].address, o3,
                     s3["accum_final"].address,
                     placement(s3["guarded_store"].abi), [[BUF, BUF + 0x1000]])
    assert result.verdict is not Verdict.REFUTED


def test_a_feasible_survival_is_not_marked_forced(env):
    """A pair the first tier judged must not be weakened by a flag meant for
    the second."""
    result = compare_named(env, "sum", "sum", [[BUF, 9]])
    assert result.verdict is Verdict.SURVIVED
    assert not result.forced_only
    assert result.forced_attempts == 0          # the second tier never ran


def test_a_real_difference_is_still_refuted_before_any_forcing(env):
    """The second tier only runs where the first gave up, so it cannot blunt
    a refutation."""
    o0, o3, s0, s3 = env
    result = compare(o0, s0["add3"].address, o3, s3["mix64"].address,
                     placement(s3["add3"].abi), [[1, 2, 3], [7, 5, 2]])
    assert result.verdict is Verdict.REFUTED
    assert result.forced_attempts == 0


def test_a_page_dropped_in_one_version_does_not_refute():
    """The whole of F30's second half: Q could not settle on a page and K
    could, and comparing the dictionaries whole made that look like the
    functions writing different things."""
    q_a = done(writes={0x1000: b"out", 0x2000: b"garbageA"})
    q_b = done(writes={0x1000: b"out", 0x2000: b"garbageB"})
    k_a = done(writes={0x1000: b"out", 0x2000: b"steady"})
    k_b = done(writes={0x1000: b"out", 0x2000: b"steady"})
    result = _judge(q_a, q_b, k_a, k_b, place())
    assert result.verdict is not Verdict.REFUTED


def test_a_real_difference_in_written_memory_still_refutes():
    """The exclusion must not blunt the rule it protects."""
    q_a = q_b = done(writes={0x1000: b"one"})
    k_a = k_b = done(writes={0x1000: b"two"})
    result = _judge(q_a, q_b, k_a, k_b, place())
    assert result.verdict is Verdict.REFUTED


def test_a_store_half_outside_comparable_memory_is_not_judged():
    """dtoa writes eight bytes four below a buffer: the low half lands on a
    page we never record, so we cannot see it is garbage, and the high half
    would refute on its own. Half of one value is not a value (F31)."""
    a = done(writes={0x1000: b"ABCD"}, ranges=[(0x0FFC, 8)])
    a.partial_writes = ((0x0FFC, 8),)
    b = done(writes={0x1000: b"ABCD"}, ranges=[(0x0FFC, 8)])
    b.partial_writes = ((0x0FFC, 8),)
    assert _stable_writes(a, b).get(0x1000, {}) == {}


def test_a_difference_after_reading_invented_memory_does_not_refute():
    """capstone's map_vregister(0) underflows its index and reads eight
    gigabytes past its table - into a page only our fill could have put
    anything in. The value it returns is ours, so the two builds differing
    over it is ours too (F32)."""
    q_a = q_b = done(ret_int=0xA835)
    k_a = k_b = done(ret_int=0x2A65)
    q_a.read_invented = True
    result = _judge(q_a, q_b, k_a, k_b, place())
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "invented" in result.reason


def test_agreement_still_counts_after_reading_invented_memory():
    """The asymmetry: agreeing is agreeing, whatever they read to get there."""
    q_a = q_b = done(ret_int=7)
    k_a = k_b = done(ret_int=7)
    for outcome in (q_a, k_a):
        outcome.read_invented = True
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


def test_a_difference_without_invented_memory_still_refutes():
    """The taint must not blunt the rule it protects."""
    q_a = q_b = done(ret_int=7)
    k_a = k_b = done(ret_int=8)
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.REFUTED


def test_a_write_difference_after_a_garbage_return_does_not_refute():
    """opus's quantiser returns a value that changes with the fill seed -
    proof it read memory it never wrote - and writes a byte that differs by
    one between the builds. Garbage-dependence belongs to the run, not to one
    output: what it wrote came out of the same computation (F33)."""
    q_a = done(ret_int=0xBC1659B2, writes={0x1000: b"\x00"})
    q_b = done(ret_int=0xB1A4B55B, writes={0x1000: b"\x00"})
    k_a = done(ret_int=0xD97E7710, writes={0x1000: b"\x01"})
    k_b = done(ret_int=0x82F473CF, writes={0x1000: b"\x01"})
    result = _judge(q_a, q_b, k_a, k_b, place())
    assert result.verdict is Verdict.INCONCLUSIVE


def test_a_write_difference_with_a_steady_return_still_refutes():
    """The taint follows the evidence: where nothing says the run read
    garbage, a difference in what was written is the functions'."""
    q_a = q_b = done(ret_int=7, writes={0x1000: b"\x00"})
    k_a = k_b = done(ret_int=7, writes={0x1000: b"\x01"})
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.REFUTED


def test_agreeing_on_nothing_is_not_agreeing():
    """Two runs that both returned void and wrote only where nothing is
    compared - their own image, here - have not agreed on anything: they
    have each declined to show us anything. Measured on deliberately wrong
    pairs, this was a sixth of what the verifier called survived (F34)."""
    from elenchus.emulation.abi import Placement, Return
    void = Placement(args=(), ret=Return("void", 0))
    q_a = q_b = done(ranges=[(0x1_4000_3000, 4)])
    k_a = k_b = done(ranges=[(0x2_1000_3000, 4)])
    result = _judge(q_a, q_b, k_a, k_b, void)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "observable" in result.reason


def test_doing_nothing_at_all_is_an_observation():
    """No store outside the stack, no call, a void return: that is the whole
    of what both did, and they agree on it (EQ8). An empty function claimed
    as empty survives, where it was silent."""
    from elenchus.emulation.abi import Placement, Return
    from elenchus.emulation.harness import STACK_TOP
    void = Placement(args=(), ret=Return("void", 0))
    local = done(ranges=[(STACK_TOP - 0x2100, 8)])      # a local, nothing else
    result = _judge(local, local, local, local, void)
    assert result.verdict is Verdict.SURVIVED and result.saw_nothing


def test_doing_nothing_with_a_call_is_not_nothing():
    from elenchus.emulation.abi import Placement, Return
    void = Placement(args=(), ret=Return("void", 0))
    calls = done()
    calls.calls = ("printf",)
    assert _judge(calls, calls, calls, calls, void).verdict is (
        Verdict.INCONCLUSIVE)


def test_doing_nothing_behind_an_unread_pointer_is_not_nothing():
    """A pointer return into the image, not read: the two may return
    different things while storing nothing, so nothing is not everything."""
    pointer = place("pointer", 8)
    q, k = done(ret_int=0x1_4000_2000), done(ret_int=0x2_1000_2000)
    assert _judge(q, q, k, k, pointer).verdict is Verdict.INCONCLUSIVE


def test_both_returning_null_and_doing_nothing_agree():
    pointer = place("pointer", 8)
    null = done(ret_int=0)
    result = _judge(null, null, null, null, pointer)
    assert result.verdict is Verdict.SURVIVED and result.saw_nothing
    assert not result.saw_pointer


def test_the_same_string_returned_is_an_observation():
    """siu_type_name returns "SIU": a pointer into each build's own
    read-only data, at different addresses, holding the same bytes."""
    pointer = place("pointer", 8)
    q, k = done(ret_int=0x1_4000_4000), done(ret_int=0x2_1000_4000)
    q.ret_pointee = k.ret_pointee = b"SIU\0"
    result = _judge(q, q, k, k, pointer)
    assert result.verdict is Verdict.SURVIVED and result.saw_pointer


def test_a_different_string_is_not_held_against_the_claim():
    """Read past a const table's end the bytes are the build's, so a
    different string is no observation either way (EQ8)."""
    pointer = place("pointer", 8)
    q, k = done(ret_int=0x1_4000_4000), done(ret_int=0x2_1000_4000)
    q.ret_pointee, k.ret_pointee = b"SIU\0", b"DSIU\0"
    assert _judge(q, q, k, k, pointer).verdict is Verdict.INCONCLUSIVE


def test_pointers_into_shared_variables_compare_by_name_and_offset():
    from elenchus.emulation.compare import SharedVariable
    pointer = place("pointer", 8)
    shared = (SharedVariable("a", 8, q=0x1_4000_3000, k=0x2_1000_3000,
                             k_b=0x2_1000_3000, element=4),
              SharedVariable("b", 8, q=0x1_4000_3008, k=0x2_1000_3010,
                             k_b=0x2_1000_3010, element=4))
    from elenchus.emulation.compare import variable_fill
    q = done(ret_int=0x1_4000_3004)                    # a + 4
    same, other = done(ret_int=0x2_1000_3004), done(ret_int=0x2_1000_3014)
    untouched = tuple(variable_fill(v, 0, 0, j) for j, v in enumerate(shared))
    for outcome in (q, same, other):
        outcome.globals = untouched                   # nobody wrote them
    agreed = _judge(q, q, same, same, pointer, variables=shared)
    assert agreed.verdict is Verdict.SURVIVED and agreed.saw_pointer
    differs = _judge(q, q, other, other, pointer, variables=shared)
    assert differs.verdict is Verdict.REFUTED
    assert differs.detail == {"Q": ["a", 4], "K": ["b", 4]}


def test_a_written_byte_is_an_observation_even_with_a_void_return():
    from elenchus.emulation.abi import Placement, Return
    void = Placement(args=(), ret=Return("void", 0))
    q_a = q_b = done(writes={0x1000: b"out"})
    k_a = k_b = done(writes={0x1000: b"out"})
    assert _judge(q_a, q_b, k_a, k_b, void).verdict is Verdict.SURVIVED


def test_a_compared_return_is_an_observation_with_no_writes():
    q_a = q_b = done(ret_int=7)
    k_a = k_b = done(ret_int=7)
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED




# ------------------------------------------------ what the census is handed


def test_a_comparison_carries_what_the_census_reads(env):
    """Per input, per fill, four traces; and a survival says how much it
    compared. Neither is read by the verdict."""
    result = compare_named(env, "fill", "fill", [[BUF, 16, 0x41]])
    assert result.verdict is Verdict.SURVIVED
    assert len(result.traces) == 1
    assert len(result.traces[0]) == 2
    assert all(len(fill) == 4 for fill in result.traces[0])
    assert result.inputs[0].compared_bytes == 16
    assert not result.inputs[0].saw_return


def test_v0_hands_the_census_a_summary_only_when_asked(env):
    import json

    from elenchus.emulation.v0 import bucket_pair
    o0, o3, s0, s3 = env
    pair = (o0, s0["fill"].address, o3, s3["fill"].address,
            json.dumps(s0["fill"].abi))
    asked = bucket_pair(*pair, inputs=[[BUF, 16, 0x41]], census=True)
    plain = bucket_pair(*pair, inputs=[[BUF, 16, 0x41]])
    assert asked.census.verdict == "survived"
    assert asked.census.survival_mass == 16
    assert plain.census is None


def test_r0_hands_the_census_a_summary_with_its_verdict():
    import json

    from elenchus.emulation.r0 import judge_false_pair
    s0 = {f.name: f for f in ground_truth(FIXTURES / "cases_O0.dll")}
    s3 = {f.name: f for f in ground_truth(FIXTURES / "cases_O3.dll")}
    verdict, _forced, summary = judge_false_pair(
        (str(FIXTURES / "cases_O0.dll"), s0["add3"].address,
         json.dumps(s0["add3"].abi), str(FIXTURES / "cases_O3.dll"),
         s3["mix64"].address, 5_000))
    assert verdict == "refuted"
    assert summary.verdict == "refuted"


# ------------------------------------------- effects beyond memory (F40)


def pointer_place():
    return placement({"return": {"kind": "pointer", "size": 8},
                      "params": [], "variadic": False})


def with_calls(*names, ret_int=7):
    outcome = done(ret_int=ret_int)
    outcome.calls = tuple(names)
    return outcome


def test_a_stream_write_on_one_side_only_refutes():
    q_a = q_b = with_calls("fputs")
    k_a = k_b = with_calls()
    result = _judge(q_a, q_b, k_a, k_b, place())
    assert result.verdict is Verdict.REFUTED
    assert "calls" in result.reason


def test_a_lock_on_one_side_only_refutes():
    q_a = q_b = with_calls("EnterCriticalSection", "LeaveCriticalSection")
    k_a = k_b = with_calls()
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.REFUTED


def test_stream_output_renamed_by_a_compiler_does_not_refute():
    """GCC rewrites fprintf(f, "%s", s) as fputs(s, f) and not every
    compiler does. The count of stream writes is the function's; the name
    is the compiler's."""
    q_a = q_b = with_calls("fprintf")
    k_a = k_b = with_calls("fputs")
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


def test_a_call_a_compiler_can_add_does_not_refute():
    """-O3 turns a loop into memset (risk 4); that is not evidence."""
    q_a = q_b = with_calls("memset", "memcpy", "strlen")
    k_a = k_b = with_calls()
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


def test_calls_the_seeds_disagree_on_do_not_refute():
    """A call that comes and goes with the seed came out of garbage."""
    q_a = with_calls("fputs")
    q_b = with_calls()
    k_a = k_b = with_calls()
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


def test_calls_after_reading_invented_memory_do_not_refute():
    """F32's asymmetry: the difference may be ours, and the agreement on the
    return still stands."""
    q_a = q_b = with_calls("fputs")
    k_a = k_b = with_calls()
    q_a.read_invented = True
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


def test_an_overflowing_call_list_is_not_compared():
    q_a = q_b = with_calls("fputs")
    k_a = k_b = with_calls()
    q_a.calls_overflow = True
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


def test_a_null_return_against_a_real_pointer_refutes():
    """The pointer's value is never compared (F18); whether it was null is."""
    q_a = q_b = done(ret_int=0)
    k_a = k_b = done(ret_int=0x3000_0000_0010)
    result = _judge(q_a, q_b, k_a, k_b, pointer_place())
    assert result.verdict is Verdict.REFUTED
    assert "null" in result.reason


def test_two_different_non_null_pointers_do_not_refute():
    q_a = q_b = done(ret_int=0x1_4000_1000)
    k_a = k_b = done(ret_int=0x1_8000_1000)
    assert _judge(q_a, q_b, k_a, k_b, pointer_place()).verdict \
        is not Verdict.REFUTED


def test_the_forced_tier_does_not_judge_effects():
    """The second tier only counts agreements; this rule draws refutations,
    so it is left out there."""
    q_a = q_b = with_calls("fputs")
    k_a = k_b = with_calls()
    assert _judge(q_a, q_b, k_a, k_b, place(),
                  effects=False).verdict is Verdict.SURVIVED


# ------------------------------------------- buffers a run changed (F43)


def test_changing_a_buffer_the_other_left_alone_refutes():
    """_judge compares bytes both wrote; a buffer only one changed shares no
    byte with the other, and was never seen before this rule."""
    from elenchus.emulation.compare import VARIANT_A
    q_a = q_b = done(ret_int=7, writes={BUF: b"out!"})
    k_a = k_b = done(ret_int=7)
    result = _judge(q_a, q_b, k_a, k_b, place(), variant=VARIANT_A)
    assert result.verdict is Verdict.REFUTED
    assert "buffers" in result.reason


def test_a_store_of_the_value_already_there_does_not_refute():
    """lheapSortStrictOrder (F41): -O0 restores a count, -O3 drops the
    store. Written by one, changed by neither."""
    from elenchus.emulation.compare import VARIANT_A
    from elenchus.emulation.harness import _fill
    same = _fill(BUF, VARIANT_A)[4:8]
    q_a = q_b = done(ret_int=7, writes={BUF: b"\x00" * 4 + same},
                     ranges=[(BUF + 4, 4)])
    k_a = k_b = done(ret_int=7)
    assert _judge(q_a, q_b, k_a, k_b, place(),
                  variant=VARIANT_A).verdict is Verdict.SURVIVED


def test_a_by_value_copy_is_the_callees_own():
    """A struct over eight bytes travels as a pointer to the caller's copy,
    which the callee may use as scratch; -O0 may write it and -O3 not."""
    from elenchus.emulation.compare import VARIANT_A
    q_a = q_b = done(ret_int=7, writes={BUF: b"out!"})
    k_a = k_b = done(ret_int=7)
    assert _judge(q_a, q_b, k_a, k_b, place(), variant=VARIANT_A,
                  copies=frozenset({0})).verdict is Verdict.SURVIVED


def test_the_copies_are_found_from_the_placement():
    """A hidden return buffer first, then a pointer, then a by-value copy:
    only the copy is the callee's."""
    from elenchus.emulation.compare import _copies
    from elenchus.emulation.inputs import input_vectors
    abi = {"return": {"kind": "struct", "size": 24},
           "params": [{"kind": "pointer", "size": 8},
                      {"kind": "struct", "size": 24}],
           "variadic": False}
    args = input_vectors(abi, count=1)[0]
    assert _copies(placement(abi), args) == frozenset({2})


def test_without_a_fill_buffers_are_not_judged():
    """The second tier and the older callers judge without the input fill,
    and the observation needs it, so it is left out there."""
    q_a = q_b = done(ret_int=7, writes={BUF: b"out!"})
    k_a = k_b = done(ret_int=7)
    assert _judge(q_a, q_b, k_a, k_b, place()).verdict is Verdict.SURVIVED


# A survival on invented memory is said to be one (EQ5).


def test_an_agreement_on_invented_memory_is_marked():
    """Two runs that read memory only our fill could address and agree: a
    survival, but marked, so a claim resting on nothing else says so."""
    q, k = done(ret_int=7), done(ret_int=7)
    k.read_invented = True
    result = _judge(q, q, k, k, place("int", 4))
    assert result.verdict is Verdict.SURVIVED and result.invented


def test_an_agreement_on_real_inputs_is_not_marked():
    q = done(ret_int=7)
    result = _judge(q, q, q, q, place("int", 4))
    assert result.verdict is Verdict.SURVIVED and not result.invented


def _fake_compare(monkeypatch, invented_on):
    """compare() over three inputs with every run returning 7; the runs of
    the inputs in `invented_on` read invented memory."""
    from types import SimpleNamespace

    import elenchus.emulation.compare as compare_module

    def fake_run(loader, address, placement, args, **_):
        outcome = done(ret_int=7)
        outcome.read_invented = args[0] in invented_on
        return outcome

    monkeypatch.setattr(compare_module, "run", fake_run)
    image = SimpleNamespace(base=0x1_4000_0000, size=0x1000)
    return compare(image, 0x1_4000_0000, image, 0x1_4000_0000,
                   place("int", 4), [[0], [1], [2]],
                   force_when_unjudged=False)


def test_a_claim_agreeing_only_on_invented_memory_is_a_weaker_survival(
        monkeypatch):
    result = _fake_compare(monkeypatch, invented_on={0, 1, 2})
    assert result.verdict is Verdict.SURVIVED and result.invented_only


def test_one_clean_agreement_makes_a_plain_survival(monkeypatch):
    result = _fake_compare(monkeypatch, invented_on={0, 1})
    assert result.verdict is Verdict.SURVIVED and not result.invented_only


def test_doing_nothing_after_reading_an_unmatched_variable_is_not_nothing():
    """Q read a variable of its own that no map ties to the claim: it may
    have done nothing because of the value it found there (EQ8)."""
    from elenchus.emulation.abi import Placement, Return
    void = Placement(args=(), ret=Return("void", 0))
    q, k = done(), done()
    q.read_watched = 0x1_4000_3000
    assert _judge(q, q, k, k, void).verdict is Verdict.INCONCLUSIVE


def test_an_agreement_on_a_weak_input_alone_is_no_survival(monkeypatch):
    """EQ11's NULL vectors are weak: they may add to a survival, never make
    one, and the forced tier is decided as if they had not agreed."""
    from types import SimpleNamespace

    import elenchus.emulation.compare as compare_module

    def fake_run(loader, address, placement, args, **_):
        return done(ret_int=7)

    monkeypatch.setattr(compare_module, "run", fake_run)
    image = SimpleNamespace(base=0x1_4000_0000, size=0x1000)

    def judged(weak):
        return compare(image, 0x1_4000_0000, image, 0x1_4000_0000,
                       place("int", 4), [[0], [1]], force_when_unjudged=False,
                       weak=weak)

    assert judged(frozenset({0, 1})).verdict is Verdict.INCONCLUSIVE
    assert judged(frozenset({1})).verdict is Verdict.SURVIVED
