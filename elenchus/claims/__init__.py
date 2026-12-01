"""Claims about functions in a binary, and what is built to test them.

docs/equivalence.md is the design. A claim names a function in the user's
binary (Q) and says what it is; this package turns the claim into the
reference (K) the verifier runs beside it. The verifier itself - harness,
compare, stubs - lives in elenchus.emulation and does not know where K came
from.
"""
