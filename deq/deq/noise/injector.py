"""Shared noise injection loop for ``.deq`` files.

Subclass :class:`NoiseEmitter` and override the ``emit_*`` methods to
define a custom noise model.  Call :func:`inject_noise` with the emitter
to apply it to a ``.deq`` source string.
"""

from abc import ABC, abstractmethod
import re

from .common import (
    ALL_KNOWN_GADGET_INSTRUCTIONS,
    BLOCK_OPEN_RE,
    INSTRUCTION_RE,
    count_braces,
    extract_targets,
    fmt_prob,
    split_two_qubit_gate_targets,
    strip_comment,
    strip_parens,
)
from deq.transpiler.circuits.metadata import (
    NON_CLIFFORD_PRODUCT_GATES,
    NON_CLIFFORD_THREE_QUBIT_GATES,
    ONE_QUBIT_GATES,
    PAIR_MEASURE_GATES,
    TWO_QUBIT_GATES,
    X_BASIS_MEASURE,
    X_BASIS_RESET,
    Y_BASIS_MEASURE,
    Y_BASIS_RESET,
    Z_BASIS_MEASURE,
    Z_BASIS_RESET,
)


class NoiseEmitter(ABC):
    """Override ``emit_*`` methods to define a noise model."""

    @abstractmethod
    def emit_before_measure(self, name: str) -> float | None:
        """Return measurement flip probability, or ``None`` for no noise.

        The probability is embedded directly in the measurement
        instruction, e.g. ``M(0.001) 0 1``.

        *name* is the uppercased instruction name, e.g. ``"M"``,
        ``"MX"``, ``"MRZ"``, ``"MXX"``, ``"MPP"``.
        """

    @abstractmethod
    def emit_after_gate(
        self, targets: str, gate_kind: str, indent: str, ending: str
    ) -> list[str]:
        """Return noise lines to insert *after* a gate instruction.

        *gate_kind* is ``"1q"`` or ``"2q"``.
        """

    @abstractmethod
    def emit_after_reset(
        self, targets: str, basis: str, indent: str, ending: str
    ) -> list[str]:
        """Return noise lines to insert *after* a reset instruction.

        *basis* is ``"Z"``, ``"X"``, or ``"Y"``.
        """

    def model_name(self) -> str:
        """Human-readable name for error messages."""
        return type(self).__name__

    def skip_gate(self, name_upper: str) -> bool:
        """Return True to skip noise injection for this gate entirely."""
        return False


# Strings, tags and comments are matched as a whole, so that nothing inside them
# is read as a brace or as the start of a statement.
_STRING = r'"(?:\\.|[^"\\])*"'
_TAG = r"\[[^\]]*\]"
_TOKEN_RE = re.compile(rf"{_STRING}|{_TAG}|#.*|(?<![\w.])@?[A-Za-z]\w*|[(){{}}]")
# Words that do not start a statement: targets such as ``X0``, ``M3`` or ``LZ0``,
# and the words that only appear inside a statement.
_INNER_WORD_RE = re.compile(
    r"(?:[MLXYZCR]|SE|CE|L[XYZ]|IN|OUT)\d+|IN|OUT|FLIP|FROM|AUTO|rec|sweep"
)
# The word after one of these is a name, even if it reads like a statement.
_NAMING_KEYWORDS = frozenset(
    {"GADGET", "CODE", "COMPOSE", "PROGRAM", "INPUT", "OUTPUT"}
)


def _split_statements(line: str, newline: str, parens: int) -> tuple[list[str], int]:
    """Split *line* so that every statement and block brace has its own line.

    Returns ``[line]`` when there is nothing to separate, and the number of
    parentheses left open, which is passed back in as *parens* for the next
    line.  *newline* is used between the parts if *line* itself has no line
    ending.
    """
    body = line.rstrip("\r\n")
    ending = line[len(body) :]
    indent = body[: len(body) - len(body.lstrip())]
    # Mako templates are not supported, so their lines stay as they are.
    if "${" in strip_comment(line) or body.lstrip().startswith(("%", "<%")):
        return [line], parens

    pieces: list[str] = []
    comment = ""
    start = 0
    previous = ""
    for match in _TOKEN_RE.finditer(body):
        token = match.group()
        if token == "(":
            parens += 1
        elif token == ")":
            parens -= 1
        elif token.startswith("#"):
            comment = "  " + token
            body = body[: match.start()]
        elif parens > 0 or token.startswith(('"', "[")):
            continue
        elif token == "{":
            pieces.append(body[start : match.end()])
            start = match.end()
        elif token == "}":
            pieces += [body[start : match.start()], token]
            start = match.end()
        else:
            if previous not in _NAMING_KEYWORDS and not _INNER_WORD_RE.fullmatch(token):
                pieces.append(body[start : match.start()])
                start = match.start()
            previous = token
    pieces = [piece.strip() for piece in [*pieces, body[start:]] if piece.strip()]
    if len(pieces) < 2:
        return [line], parens

    segments: list[str] = []
    depth = 0
    for piece in pieces:
        if piece == "}":
            depth -= 1
        pad = indent + "    " * depth if depth >= 0 else indent[: 4 * depth]
        segments.append(pad + piece + (ending or newline))
        if piece.endswith("{"):
            depth += 1
    segments[-1] = segments[-1].rstrip("\r\n") + comment + ending
    return segments, parens


def inject_noise(text: str, emitter: NoiseEmitter) -> str:
    """Walk a ``.deq`` source and insert noise via *emitter* callbacks.

    Statements and block braces that share a line are moved to their own lines
    to get their noise. A line that gets no noise is kept as written.
    """
    result: list[str] = []
    block_stack: list[bool] = []
    pending_kind: list[str] = []
    newline = "\r\n" if "\r\n" in text else "\n"
    parens = 0

    for line in text.splitlines(keepends=True):
        segments, parens = _split_statements(line, newline, parens)
        noisy = _inject_segments(segments, emitter, block_stack, pending_kind)
        result.extend([line] if noisy == segments else noisy)

    return "".join(result)


def _inject_segments(
    lines: list[str],
    emitter: NoiseEmitter,
    block_stack: list[bool],
    pending_kind: list[str],
) -> list[str]:
    """Insert noise into *lines*.

    *block_stack* (the open blocks) and *pending_kind* (a top-level keyword
    whose brace has not been seen yet) carry over between calls.
    """
    result: list[str] = []

    for line in lines:
        # Strings go first: a tag pattern would stop at a "]" inside one.
        opens, closes = count_braces(re.sub(_TAG, "", re.sub(_STRING, "", line)))
        block_kind_match = BLOCK_OPEN_RE.match(strip_comment(line))
        if block_kind_match and not block_stack:
            pending_kind[:] = [block_kind_match.group("kind")]

        if opens:
            if block_kind_match:
                kind = block_kind_match.group("kind")
                if kind == "GADGET":
                    is_gadget = True
                elif kind == "REPEAT":
                    is_gadget = block_stack[-1] if block_stack else False
                else:
                    is_gadget = False
            elif block_stack:
                is_gadget = block_stack[-1]
            else:
                # The brace is on a later line than the block's keyword.
                is_gadget = pending_kind == ["GADGET"]
            pending_kind.clear()
            for _ in range(opens):
                block_stack.append(is_gadget)

        in_gadget = bool(block_stack) and block_stack[-1]

        for _ in range(closes):
            if block_stack:
                block_stack.pop()

        if opens or closes:
            result.append(line)
            continue

        if not in_gadget:
            result.append(line)
            continue

        if line.lstrip().startswith("@"):
            result.append(line)
            continue

        m = INSTRUCTION_RE.match(line.rstrip("\n\r"))
        if not m:
            result.append(line)
            continue

        name_upper = m.group("name").upper()
        indent = m.group("indent")
        after = m.group("after")

        if name_upper not in ALL_KNOWN_GADGET_INSTRUCTIONS:
            raise ValueError(
                f"Unknown instruction '{m.group('name')}' found inside a "
                f"GADGET block.  {emitter.model_name()} noise injection does "
                f"not know how to handle this instruction.  If this is a "
                f"valid Stim gate, please update the gate classification in "
                f"deq/transpiler/circuits/metadata.py."
            )

        targets = extract_targets(after)
        ending = line[len(line.rstrip("\n\r")) :]
        if not ending:
            ending = "\n"

        if emitter.skip_gate(name_upper):
            result.append(line)
            continue
        if name_upper in NON_CLIFFORD_PRODUCT_GATES | NON_CLIFFORD_THREE_QUBIT_GATES:
            raise ValueError(
                f"{emitter.model_name()} has no automatic noise rule for {name_upper}; "
                "add explicit noise instructions or decompose the gate into one- and two-qubit gates"
            )

        # --- Measurement noise (modify the instruction probability) ---
        _ALL_MEASURE = (
            Z_BASIS_MEASURE | X_BASIS_MEASURE | Y_BASIS_MEASURE | PAIR_MEASURE_GATES
        )
        measure_prob: float | None = None
        if name_upper in _ALL_MEASURE or name_upper == "MPP":
            measure_prob = emitter.emit_before_measure(name_upper)

        if measure_prob is not None:
            after_clean = strip_parens(after) if "(" in after else after
            line = f"{indent}{m.group('name')}({fmt_prob(measure_prob)}){after_clean}{ending}"

        # --- The (possibly modified) instruction ---
        result.append(line)

        # --- Gate noise (after the instruction) ---
        if name_upper in TWO_QUBIT_GATES:
            qubit_pairs, single_qubits = split_two_qubit_gate_targets(after)
            if qubit_pairs:
                result.extend(emitter.emit_after_gate(qubit_pairs, "2q", indent, ending))
            if single_qubits:
                result.extend(emitter.emit_after_gate(single_qubits, "1q", indent, ending))
        elif targets and name_upper in ONE_QUBIT_GATES:
            result.extend(emitter.emit_after_gate(targets, "1q", indent, ending))

        # --- Reset noise (after the instruction) ---
        if targets and name_upper in Z_BASIS_RESET:
            result.extend(emitter.emit_after_reset(targets, "Z", indent, ending))
        elif targets and name_upper in X_BASIS_RESET:
            result.extend(emitter.emit_after_reset(targets, "X", indent, ending))
        elif targets and name_upper in Y_BASIS_RESET:
            result.extend(emitter.emit_after_reset(targets, "Y", indent, ending))

    return result
