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
