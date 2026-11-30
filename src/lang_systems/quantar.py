"""Parse Quantar source into a parse tree.

Quantar is a superset of Python, so the parser is generated from CPython's
grammar (see lang_systems/pegen_gram_gen.py) plus a small operator overlay. This
module adds the custom-operator token matchers the overlay refers to and a
convenient :func:`parse` entry point.

Binary operators sit between two operands; unary operators may be written before
(``unary_pre``) or after (``unary_post``) an operand. Both symbolic operators
(``<->``) and identifier operators (``CNOT``) are supported.

The result is pegen's raw tree (nested lists of tokens and sub-nodes); turning
it into an AST or executing it is intentionally a separate concern.
"""

import sys
import token

from pegen.tokenizer import Tokenizer

from lang_systems.operators import get_operator_syntax_kind
from lang_systems.quantar_parser import GeneratedParser
from lang_systems.quantar_tokens import tokenize_source

# The generated parser is deep; parsing the CPython grammar needs headroom.
_RECURSION_LIMIT = 200_000

_BINARY_KINDS = frozenset({"binary"})
_PREFIX_KINDS = frozenset({"unary_pre"})
_POSTFIX_KINDS = frozenset({"unary_post"})


class QuantarParser(GeneratedParser):  # type: ignore[misc]
    """The generated Python parser plus Quantar's operator matchers."""

    def _match_operator(self, token_types, kinds):
        """Consume the next token when it is an operator of an accepted kind."""
        peeked = self._tokenizer.peek()
        if peeked.type not in token_types:
            return None
        if peeked.type == token.NAME and peeked.string in self.KEYWORDS:
            return None
        if get_operator_syntax_kind(peeked.string) not in kinds:
            return None
        return self._tokenizer.getnext()

    # Symbolic binary operator, e.g. ``<->``.
    def QUANTUM_OP(self):  # type: ignore[override]
        return self._match_operator((token.OP,), _BINARY_KINDS)

    # Identifier binary operator, e.g. ``CNOT``.
    def QUANTUM_NAME(self):  # type: ignore[override]
        return self._match_operator((token.NAME,), _BINARY_KINDS)

    # Symbolic prefix unary operator, e.g. ``~[x]``.
    def QUANTUM_PREFIX(self):  # type: ignore[override]
        return self._match_operator((token.OP,), _PREFIX_KINDS)

    # Identifier prefix unary operator, e.g. ``h``.
    def QUANTUM_PREFIX_NAME(self):  # type: ignore[override]
        return self._match_operator((token.NAME,), _PREFIX_KINDS)

    # Symbolic postfix unary operator, e.g. ``†``.
    def QUANTUM_POSTFIX(self):  # type: ignore[override]
        return self._match_operator((token.OP,), _POSTFIX_KINDS)

    # Identifier postfix unary operator.
    def QUANTUM_POSTFIX_NAME(self):  # type: ignore[override]
        return self._match_operator((token.NAME,), _POSTFIX_KINDS)


def parse(source: str):
    """Parse `source` and return the raw parse tree (the grammar's `file` rule).

    Raises:
        SyntaxError: If `source` is not valid Quantar.
    """
    sys.setrecursionlimit(max(sys.getrecursionlimit(), _RECURSION_LIMIT))
    tokenizer = Tokenizer(tokenize_source(source))
    parser = QuantarParser(tokenizer)
    tree = parser.file()
    if tree is None:
        # Parsing is backtracking, so peek() may point back at the beginning.
        # The tokenizer retains every token explored; diagnose() returns the
        # furthest token reached by the grammar before it failed.
        bad = parser._tokenizer.diagnose()
        line_text = bad.line or ""
        if not line_text and bad.start:
            lines = source.splitlines()
            if 0 < bad.start[0] <= len(lines):
                line_text = lines[bad.start[0] - 1]
        raise SyntaxError(
            f"invalid Quantar syntax near {bad.string!r}",
            ("<quantar>", bad.start[0], bad.start[1] + 1, line_text),
        )
    return tree
