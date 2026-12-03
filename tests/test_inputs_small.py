"""Tests for the small integer vectors of input_vectors (EQ1)."""

from elenchus.emulation.inputs import input_vectors

ABI = {"return": {"kind": "int", "size": 4, "signed": True},
       "params": [{"kind": "pointer", "size": 8},
                  {"kind": "int", "size": 4, "signed": True},
                  {"kind": "int", "size": 1, "signed": False},
                  {"kind": "float", "size": 8}]}


def test_without_small_values_the_vectors_are_as_they_were():
    assert input_vectors(ABI, small=()) == input_vectors(ABI)


def test_small_values_follow_the_ordinary_vectors_unchanged():
    plain = input_vectors(ABI)
    more = input_vectors(ABI, small=(2, 3, 8))
    assert more[:len(plain)] == plain
    added = more[len(plain):]
    assert [v[1] for v in added] == [2, 3, 8]
    assert [v[2] for v in added] == [2, 3, 8]
    assert all(v[0] == plain[0][0] for v in added)     # the pointer's buffer


def test_a_small_value_is_masked_to_its_parameters_width():
    abi = {"return": {"kind": "void"},
           "params": [{"kind": "int", "size": 1, "signed": False}]}
    assert input_vectors(abi, count=1, small=(0x1FF,))[-1] == [0xFF]


def test_a_function_without_integer_parameters_gains_nothing_twice():
    abi = {"return": {"kind": "int", "size": 4, "signed": True},
           "params": [{"kind": "pointer", "size": 8}]}
    assert input_vectors(abi, small=(2, 3, 8)) == input_vectors(abi)


# EQ12: vectors in which the integer parameters differ from one another.

THREE_INTS = {"params": [{"kind": "int", "size": 4, "signed": True}] * 3,
              "return": {"kind": "int", "size": 4, "signed": True},
              "variadic": False}


def test_mixed_vectors_come_last_and_leave_the_rest_alone():
    plain = input_vectors(THREE_INTS, small=(2, 3, 8))
    mixed = input_vectors(THREE_INTS, small=(2, 3, 8), mixed=True)
    assert mixed[:len(plain)] == plain
    assert mixed[len(plain):] == [[1, 2, 3], [3, 2, 1], [5, 1, 2]]


def test_without_mixed_every_integer_shares_its_value_but_one_vector():
    """What EQ12 found: all but the random vector give every integer
    parameter one value, so `x > hi` with `lo < hi` was never tried."""
    vectors = input_vectors(THREE_INTS, small=(2, 3, 8))
    assert sum(1 for v in vectors if len(set(v)) > 1) == 1


def test_one_integer_parameter_gets_no_mixed_vector():
    one = {"params": [{"kind": "int", "size": 4, "signed": True}],
           "return": {"kind": "void", "size": 0}, "variadic": False}
    assert input_vectors(one, mixed=True) == input_vectors(one)


def test_pointers_keep_their_buffers_in_a_mixed_vector():
    abi = {"params": [{"kind": "pointer", "size": 8},
                      {"kind": "int", "size": 8, "signed": False},
                      {"kind": "int", "size": 1, "signed": False}],
           "return": {"kind": "void", "size": 0}, "variadic": False}
    mixed = input_vectors(abi, mixed=True)
    plain = input_vectors(abi)
    extra = mixed[len(plain):]
    assert [v[1:] for v in extra] == [[1, 2], [2, 1], [4, 1]]
    assert all(v[0] == plain[0][0] for v in extra)
