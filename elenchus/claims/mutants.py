"""Mutants: false claims made by one small change (docs/equivalence.md, R0-E).

A mutant is the claim's source with exactly one change inside the claimed
function's body, of the kinds decompilers and language models get wrong:

    relational   <  <=  >  >=  ==  !=   one replaced by another
    arithmetic   + and -,  * and /,  << and >>   swapped
    logical      && and ||   swapped
    constant     an integer literal moved by one, up or down
    signedness   a local of a signed integer type made unsigned

Changes are made on the syntax tree (pycparser), never on the text, so a
`-` inside `->`, a `<` inside `<<`, or a character in a string literal can
never be hit. The source is preprocessed first (pycparser reads no macros),
and every mutant - like the unchanged round trip, which tests check - is
the whole file regenerated from the tree.

Nothing outside the body changes: not the parameters, not the return type.
The signature defines the experiment, so a mutant must keep it.

Some mutants are equivalent: the change is in dead code, or no input can
show it. R0-E counts their survivals apart and reads a sample by hand; this
module only makes them.
"""

import copy
import random
import re
import subprocess
from dataclasses import dataclass

from pycparser import c_ast, c_generator, c_parser

from elenchus.claims.reference import COMPILER, compiler_env

OPERATORS = ("relational", "arithmetic", "logical", "constant", "signedness")

RELATIONAL = ("<", "<=", ">", ">=", "==", "!=")
SWAPS = {
    "arithmetic": {"+": "-", "-": "+", "*": "/", "/": "*", "<<": ">>", ">>": "<<"},
    "logical": {"&&": "||", "||": "&&"},
}
SIGNED = {"int", "long", "short", "char", "signed"}


class CannotMutate(Exception):
    """The source cannot be mutated; reason says why (for the funnel)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Mutant:
    source: str      # the whole file, regenerated, with the one change
    operator: str    # one of OPERATORS
    change: str      # what changed, e.g. "'<' -> '<=' (line 7)"


# GCC attributes pycparser cannot read, and that change neither what the
# code does nor how its data is laid out; they are removed before parsing.
# AnghaBench marks every static function `used` (26,052 of a 40,000-file
# sample). Any other attribute - `aligned` or `packed` change a struct's
# layout, and a mutant built without one would be refuted for the layout,
# not for the change - leaves the source unmutated.
HARMLESS_ATTRIBUTES = frozenset({
    "used", "unused", "__unused__", "noinline", "always_inline", "noreturn",
    "weak", "format", "cold", "hot", "warn_unused_result", "nonnull",
    "deprecated",
})
_ATTRIBUTE = re.compile(r"__attribute__\s*\(\(\s*([A-Za-z_]\w*)")


def preprocess(source: str, compiler: str = COMPILER) -> str:
    result = subprocess.run([compiler, "-E", "-P", "-x", "c", "-"], input=source,
                            capture_output=True, text=True, timeout=60,
                            env=compiler_env())
    if result.returncode != 0:
        raise CannotMutate("does not preprocess")
    text = result.stdout
    if set(_ATTRIBUTE.findall(text)) - HARMLESS_ATTRIBUTES:
        raise CannotMutate("an attribute that may change behaviour or layout")
    return _strip_attributes(text)


def _strip_attributes(text: str) -> str:
    """Remove every __attribute__((...)), balancing the parentheses."""
    out = []
    i = 0
    while (j := text.find("__attribute__", i)) != -1:
        out.append(text[i:j])
        k = text.index("(", j)
        depth = 0
        while True:
            depth += {"(": 1, ")": -1}.get(text[k], 0)
            k += 1
            if depth == 0:
                break
        i = k
    out.append(text[i:])
    return "".join(out)


def parse(source: str) -> c_ast.FileAST:
    try:
        return c_parser.CParser().parse(preprocess(source))
    except CannotMutate:
        raise
    except Exception as e:   # pycparser raises its own ParseError, and others
        raise CannotMutate("does not parse") from e


def regenerate(tree: c_ast.FileAST) -> str:
    return c_generator.CGenerator().visit(tree)


def _body(tree: c_ast.FileAST, function: str) -> c_ast.Node:
    found = [n for n in tree.ext
             if isinstance(n, c_ast.FuncDef) and n.decl.name == function]
    if len(found) != 1:
        raise CannotMutate("the function is not defined exactly once")
    return found[0].body


def _int_literal(text: str):
    """(value, base prefix, suffix) of an integer literal, or None."""
    lower = text.lower()
    suffix = ""
    while lower and lower[-1] in "ul":
        suffix = text[len(lower) - 1] + suffix
        lower = lower[:-1]
    try:
        if lower.startswith("0x"):
            return int(lower, 16), "0x", suffix
        if lower.startswith("0b"):
            return int(lower, 2), "0b", suffix
        if len(lower) > 1 and lower.startswith("0"):
            return int(lower, 8), "0", suffix
        return int(lower, 10), "", suffix
    except ValueError:
        return None


def _format(value: int, prefix: str, suffix: str) -> str:
    if prefix == "0x":
        return f"0x{value:x}{suffix}"
    if prefix == "0b":
        return f"0b{value:b}{suffix}"
    if prefix == "0":
        return f"0{value:o}{suffix}"
    return f"{value}{suffix}"


class _Sites(c_ast.NodeVisitor):
    """Every (node path, operator, replacement) one change can make, in order."""

    def __init__(self):
        self.sites = []
        self._path = []

    def generic_visit(self, node):
        for name, child in node.children():
            self._path.append(name)
            self.visit(child)
            self._path.pop()

    def _add(self, operator, before, after, node):
        line = node.coord.line if node.coord else "?"
        self.sites.append((tuple(self._path), operator, after,
                           f"{before!r} -> {after!r} (line {line})"))

    def visit_BinaryOp(self, node):
        if node.op in RELATIONAL:
            for other in RELATIONAL:
                if other != node.op:
                    self._add("relational", node.op, other, node)
        for operator, swaps in SWAPS.items():
            if node.op in swaps:
                self._add(operator, node.op, swaps[node.op], node)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if node.type in ("int", "unsigned int", "long int", "unsigned long int",
                         "long long int", "unsigned long long int"):
            parsed = _int_literal(node.value)
            if parsed is not None:
                value, prefix, suffix = parsed
                for delta in (1, -1):
                    if value + delta >= 0:
                        self._add("constant", node.value,
                                  _format(value + delta, prefix, suffix), node)

    def visit_Decl(self, node):
        # Locals only: this visitor walks the body, never the signature.
        kind = node.type
        if (isinstance(kind, c_ast.TypeDecl)
                and isinstance(kind.type, c_ast.IdentifierType)):
            names = kind.type.names
            if "unsigned" not in names and SIGNED & set(names):
                after = " ".join(["unsigned"] + [n for n in names if n != "signed"])
                self._add("signedness", " ".join(names), after, node)
        self.generic_visit(node)


def _node_at(root, path):
    node = root
    for name in path:
        node = dict(node.children())[name]
    return node


def _apply(node, operator, after):
    if operator in ("relational", "arithmetic", "logical"):
        node.op = after
    elif operator == "constant":
        node.value = after
    elif operator == "signedness":
        node.type.type.names = after.split()


def sites(source: str, function: str) -> list[tuple]:
    """Every single change the function's body admits, in tree order."""
    visitor = _Sites()
    visitor.visit(_body(parse(source), function))
    return visitor.sites


def mutants(source: str, function: str, count: int = 3, seed: int = 0) -> list[Mutant]:
    """Up to count mutants, drawn by seed from every change the body admits."""
    tree = parse(source)
    visitor = _Sites()
    visitor.visit(_body(tree, function))
    if not visitor.sites:
        raise CannotMutate("no site to mutate")
    chosen = random.Random(f"elenchus-mutant-{seed}").sample(
        range(len(visitor.sites)), min(count, len(visitor.sites)))
    made = []
    for index in sorted(chosen):
        path, operator, after, change = visitor.sites[index]
        mutated = copy.deepcopy(tree)
        _apply(_node_at(_body(mutated, function), path), operator, after)
        made.append(Mutant(source=regenerate(mutated), operator=operator,
                           change=change))
    return made
