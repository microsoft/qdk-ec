"""Shared Stim-format constants and conversion helpers for the deq transpiler.

Clifford classification sets are derived from the internal gate registry in
:mod:`deq.transpiler.circuits.gates`, which mirrors Stim's gate data without
importing Stim. QDK-Stim non-Clifford extensions have explicit argument and
target rules.
"""

from collections.abc import Iterable
import math
import re
from typing import Literal, NamedTuple, cast

from paulimer import SparsePauli

from deqagram import (
    Instruction,
    LossTarget,
    PauliProduct,
    PauliTarget,
    QubitTarget,
    Target,
)
from deq.transpiler.circuits.gates import (
    GateData,
    gate_data,
    split_pauli_targets,
    validate_distinct_pair,
    validate_gate_arguments,
    validate_inverted_targets,
)

_GATE_DATA = gate_data()
assert isinstance(_GATE_DATA, dict)

NON_CLIFFORD_AXES: dict[str, Literal["X", "Y", "Z"]] = {
    "R_X": "X",
    "R_Y": "Y",
    "R_Z": "Z",
    "T": "Z",
    "T_DAG": "Z",
}
NON_CLIFFORD_PAIR_AXES: dict[str, Literal["X", "Y", "Z"]] = {
    "R_XX": "X", "R_YY": "Y", "R_ZZ": "Z",
}
NON_CLIFFORD_PRODUCT_GATES = frozenset({"TPP", "TPP_DAG", "R_PAULI"})
NON_CLIFFORD_ONE_QUBIT_GATES = frozenset(NON_CLIFFORD_AXES) | {"U", "U3"}
NON_CLIFFORD_TWO_QUBIT_GATES = frozenset(NON_CLIFFORD_PAIR_AXES) | {"CH"}
NON_CLIFFORD_THREE_QUBIT_GATES = frozenset({"CCX", "CCZ"})
NON_CLIFFORD_INSTRUCTIONS: frozenset[str] = (
    NON_CLIFFORD_ONE_QUBIT_GATES
    | NON_CLIFFORD_TWO_QUBIT_GATES
    | NON_CLIFFORD_THREE_QUBIT_GATES
    | NON_CLIFFORD_PRODUCT_GATES
)
NON_CLIFFORD_ARGUMENT_COUNTS: dict[str, int] = {
    "T": 0,
    "T_DAG": 0,
    "R_X": 1,
    "R_Y": 1,
    "R_Z": 1,
    "TPP": 0,
    "TPP_DAG": 0,
    "R_PAULI": 1,
    "R_XX": 1,
    "R_YY": 1,
    "R_ZZ": 1,
    "CH": 0,
    "CCX": 0,
    "CCZ": 0,
    "U": 3,
    "U3": 3,
}


def non_clifford_pauli_products(instruction: Instruction) -> list[SparsePauli]:
    """Validate and fold Hermitian Pauli products from Pauli-product targets."""
    if not instruction.targets:
        raise ValueError(f"{instruction.name} requires Pauli-product targets")
    products: list[SparsePauli] = []
    for group in split_pauli_targets(
        instruction.targets, instruction_name=instruction.name
    ):
        product = SparsePauli.identity()
        for target in group:
            factor = SparsePauli({target.index: cast(Literal["X", "Y", "Z"], target.pauli)})
            if target.inverted:
                factor = -factor
            product *= factor
        if product.phase not in (1, -1):
            raise ValueError(f"{instruction.name} requires Hermitian Pauli products")
        if not product.support:
            raise ValueError(f"{instruction.name} does not support identity Pauli products")
        products.append(product)
    return products


def validate_non_clifford_instruction(instruction: Instruction) -> None:
    """Validate QDK-Stim non-Clifford arguments and target grouping."""
    name = instruction.name.upper()
    if name not in NON_CLIFFORD_INSTRUCTIONS:
        return
    argument_count = NON_CLIFFORD_ARGUMENT_COUNTS[name]
    if len(instruction.arguments) != argument_count:
        raise ValueError(f"{name} requires {argument_count} angle argument(s)")
    if any(not math.isfinite(value) for value in instruction.arguments):
        raise ValueError(f"{name} requires a finite angle in units of pi")
    if name in NON_CLIFFORD_PRODUCT_GATES:
        non_clifford_pauli_products(instruction)
        return
    if not instruction.targets or any(
        not isinstance(target, QubitTarget) or target.inverted or target.index < 0
        for target in instruction.targets
    ):
        raise ValueError(f"{name} requires non-inverted qubit targets")
    group_size = 1
    if name in NON_CLIFFORD_TWO_QUBIT_GATES:
        group_size = 2
    elif name in NON_CLIFFORD_THREE_QUBIT_GATES:
        group_size = 3
    if len(instruction.targets) % group_size:
        raise ValueError(f"{name} requires groups of {group_size} qubit targets")
    for offset in range(0, len(instruction.targets), group_size):
        group = instruction.targets[offset:offset + group_size]
        if len({target.index for target in group}) != group_size:
            raise ValueError(f"{name} requires distinct qubits within each target group")


# ── Derived from the internal gate registry ─────────────────────────

# Pure noise channels (no measurement side-effects).
# Measurements with optional noise arguments (e.g. M(0.001)) are NOT
# included here — they are in MEASUREMENT_INSTRUCTIONS. Support for
# extracting noise from measurement arguments is a separate concern.
NOISE_INSTRUCTIONS: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if g.is_noisy_gate and not g.produces_measurements
    for alias in g.aliases
)

# Non-Stim noise instructions that deq accepts verbatim inside gadget bodies and
# passes through to the generated ``.stim`` with the usual qubit-target
# relabeling. These instructions:
#
# * are treated the same as :data:`NOISE_INSTRUCTIONS` by every deq
#   transpiler pass that *skips* noise (gate decomposition, hypergraph
#   construction, annotation walks, …),
# * produce **no hyperedges** in the JIT noise builder,
# * are assumed to produce **zero measurement bits** (so any
#   measurement-counting pass returns 0 for them).
#
# ``LOSS_ERROR(p) q...`` is QDK's Stim extension that injects persistent loss at
# that exact circuit location. Adding it here lets users write loss-aware
# circuits directly in ``.deq``; the deq runtime itself does not interpret the
# instruction, but ``qdk.stim`` (driven via ``--simulator python``) does.
PASSTHROUGH_NOISE_INSTRUCTIONS: frozenset[str] = frozenset({"LOSS_ERROR"})
CORRELATED_ERROR_INSTRUCTIONS: frozenset[str] = frozenset({"E", "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR"})

# Union of all instruction names that every deq transpiler pass that
# already skips :data:`NOISE_INSTRUCTIONS` should also skip.  Prefer
# this set in callers that simply want "anything that looks like a
# noise channel" — including QDK-style passthrough extensions.
NOISE_INSTRUCTIONS_ALL: frozenset[str] = (
    NOISE_INSTRUCTIONS | PASSTHROUGH_NOISE_INSTRUCTIONS
)


_STIM_INSTRUCTION_PATTERN = re.compile(
    r"\s*(?P<opcode>[A-Za-z_][A-Za-z_0-9]*)"
    r"(?:\[[^\]\r\n]*\])?"
    r"(?:\((?P<arguments>[^)\r\n]*)\))?"
    r"(?:[ \t]+(?P<targets>[^#\r\n]*?))?"
    r"[ \t]*(?:#(?P<comment>.*))?"
)


class StimInstructionParts(NamedTuple):
    """Fields of one flat Stim-format instruction line."""

    opcode: str
    arguments: str | None
    targets: str
    comment: str | None


def split_stim_instruction(text: str) -> StimInstructionParts | None:
    """Split a flat instruction without treating tag contents as targets/comments.

    This only locates fields; the selected compiler validates gate syntax.
    Comments, braces, and other non-instruction lines do not match.
    """
    match = _STIM_INSTRUCTION_PATTERN.fullmatch(text)
    if match is None:
        return None
    return StimInstructionParts(
        match.group("opcode").upper(),
        match.group("arguments"),
        (match.group("targets") or "").strip(),
        match.group("comment"),
    )


def repeat_block_count(parts: StimInstructionParts | None) -> int | None:
    """Read a tagged or untagged REPEAT header, validating the expanded count."""
    if parts is None or parts.opcode != "REPEAT":
        return None
    header = re.fullmatch(r"(\d+)\s*\{", parts.targets)
    if parts.arguments is not None or header is None:
        raise ValueError("invalid REPEAT block header (expected 'REPEAT <count> {')")
    count = int(header.group(1))
    if count < 1:
        raise ValueError("REPEAT count must be at least 1")
    return count


def _target_qubit(token: str) -> str | None:
    """A plain or inverted qubit target token, else ``None``."""
    return token if token.removeprefix("!").isdigit() else None


def instruction_num_measurements(instruction_text: str) -> int:
    """Count measurement bits produced by one flat Stim-format instruction.

    Uses the internal gate registry, so Stim is not needed. Rotations, loss
    instructions and correlated errors contribute no measurement bits.

    Use this helper anywhere we used to call
    ``stim.CircuitInstruction(str(stmt)).num_measurements`` on a
    user-authored instruction; otherwise circuits containing
    ``LOSS_ERROR`` will crash the transpiler.
    """
    line = instruction_text.strip()
    if not line or line.startswith("#"):
        return 0
    parts = split_stim_instruction(line)
    if parts is None:
        raise ValueError(f"invalid Stim-format instruction: {instruction_text!r}")
    name = parts.opcode
    if name in PASSTHROUGH_NOISE_INSTRUCTIONS | NON_CLIFFORD_INSTRUCTIONS:
        return 0
    try:
        metadata = gate_data(name)
    except IndexError as error:
        raise ValueError(str(error)) from None
    assert isinstance(metadata, GateData)
    try:
        arguments = (
            [float(argument) for argument in parts.arguments.split(",")]
            if parts.arguments is not None and parts.arguments.strip()
            else []
        )
    except ValueError:
        raise ValueError(
            f"invalid parens arguments in Stim-format instruction: {instruction_text!r}"
        ) from None
    validate_gate_arguments(name, metadata, arguments)
    tokens = parts.targets.split()
    if not metadata.takes_pauli_targets:
        validate_inverted_targets(
            name,
            metadata,
            any(token.startswith("!") and _target_qubit(token) for token in tokens),
        )
    if metadata.is_two_qubit_gate:
        for first, second in zip(tokens[::2], tokens[1::2]):
            validate_distinct_pair(name, _target_qubit(first), _target_qubit(second))
    if not metadata.produces_measurements:
        return 0
    if metadata.takes_pauli_targets:
        return len(re.sub(r"\s*\*\s*", "*", parts.targets).split())
    targets = parts.targets.split()
    if metadata.is_two_qubit_gate:
        return len(targets) // 2
    return len(targets)


def circuit_num_measurements(circuit_text: str) -> int:
    """Count measurements in Stim-format text, including nested repeats."""
    lines = circuit_text.splitlines()

    def count_block(index: int, nested: bool) -> tuple[int, int]:
        total = 0
        while index < len(lines):
            raw_line = lines[index]
            line = raw_line.partition("#")[0].strip()
            index += 1
            if not line:
                continue
            if line == "}":
                if not nested:
                    raise ValueError("unexpected closing brace")
                return total, index
            repeat_count = repeat_block_count(split_stim_instruction(raw_line))
            if repeat_count is not None:
                body_total, index = count_block(index, True)
                total += repeat_count * body_total
                continue
            if re.fullmatch(r"(?:SELECT|PREPARE)\s*\{", line, re.IGNORECASE):
                body_total, index = count_block(index, True)
                total += body_total
                continue
            if line.startswith("REQUIRE"):
                continue
            total += instruction_num_measurements(raw_line)
        if nested:
            raise ValueError("unclosed circuit block")
        return total, index

    total, _ = count_block(0, False)
    return total


# Single-qubit gates that produce measurement results (M, MR, MX, etc.).
# Excludes heralded noise channels (HERALDED_ERASE, etc.) which require
# a probability argument (num_parens_arguments_range starts at > 0).
MEASUREMENT_INSTRUCTIONS: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if (
        g.produces_measurements
        and g.is_single_qubit_gate
        and g.num_parens_arguments_range.start == 0
    )
    for alias in g.aliases
)

TWO_QUBIT_MEASUREMENT_INSTRUCTIONS: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if g.produces_measurements and g.is_two_qubit_gate
    for alias in g.aliases
)

# ── Gate classifications (derived from the internal gate registry) ──

# Single-qubit unitary gates, including the non-Clifford extensions.
ONE_QUBIT_GATES: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if g.is_unitary and g.is_single_qubit_gate
    for alias in g.aliases
) | NON_CLIFFORD_ONE_QUBIT_GATES

# Two-qubit unitary (Clifford) gates.
TWO_QUBIT_GATES: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if g.is_unitary and g.is_two_qubit_gate
    for alias in g.aliases
) | NON_CLIFFORD_TWO_QUBIT_GATES

# Pair measurement gates (two-qubit measurements like MXX, MYY, MZZ).
PAIR_MEASURE_GATES: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if g.produces_measurements and g.is_two_qubit_gate
    for alias in g.aliases
)

# Generalized Pauli product gates (MPP, SPP, SPP_DAG).
PAULI_PRODUCT_GATES: frozenset[str] = frozenset(
    alias
    for g in _GATE_DATA.values()
    if g.takes_pauli_targets
    and not g.takes_measurement_record_targets
    and (g.is_unitary or g.produces_measurements)
    for alias in g.aliases
) | NON_CLIFFORD_PRODUCT_GATES

# ── Measurement/reset basis classification ───────────────────────────

MEASUREMENTS_Z: frozenset[str] = frozenset({"M", "MZ"})
MEASUREMENTS_X: frozenset[str] = frozenset({"MX"})
MEASUREMENTS_Y: frozenset[str] = frozenset({"MY"})
MEASURE_RESETS_Z: frozenset[str] = frozenset({"MR", "MRZ"})
MEASURE_RESETS_X: frozenset[str] = frozenset({"MRX"})
MEASURE_RESETS_Y: frozenset[str] = frozenset({"MRY"})
RESETS_Z: frozenset[str] = frozenset({"R", "RZ"})
RESETS_X: frozenset[str] = frozenset({"RX"})
RESETS_Y: frozenset[str] = frozenset({"RY"})

# Combined basis sets (measure-only ∪ measure-reset, reset-only ∪ measure-reset)
Z_BASIS_MEASURE: frozenset[str] = MEASUREMENTS_Z | MEASURE_RESETS_Z
X_BASIS_MEASURE: frozenset[str] = MEASUREMENTS_X | MEASURE_RESETS_X
Y_BASIS_MEASURE: frozenset[str] = MEASUREMENTS_Y | MEASURE_RESETS_Y
Z_BASIS_RESET: frozenset[str] = RESETS_Z | MEASURE_RESETS_Z
X_BASIS_RESET: frozenset[str] = RESETS_X | MEASURE_RESETS_X
Y_BASIS_RESET: frozenset[str] = RESETS_Y | MEASURE_RESETS_Y

# ── Annotation / control-flow instructions (no-ops for gate walkers) ─

ANNOTATION_INSTRUCTIONS: frozenset[str] = frozenset(
    {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE"}
)

# All instructions that produce measurements and may carry an optional
# noise probability argument (e.g. ``M(0.01)``, ``MPP(0.001)``).
NOISY_MEASUREMENT_INSTRUCTIONS: frozenset[str] = (
    MEASUREMENT_INSTRUCTIONS | TWO_QUBIT_MEASUREMENT_INSTRUCTIONS | frozenset({"MPP"})
)


class CorrelatedErrorChain:
    """Track the probability of reaching each branch of a contiguous chain."""

    def __init__(self) -> None:
        self._remaining: float | None = None

    def advance(self, statement: object) -> float:
        """Return the branch's probability factor, or one for unrelated statements.

        Unrelated statements end the chain. An ELSE requires an active chain,
        including when its remaining probability is zero.
        """
        if (
            not isinstance(statement, Instruction)
            or statement.name.upper() not in CORRELATED_ERROR_INSTRUCTIONS
        ):
            self._remaining = None
            return 1.0

        name = statement.name.upper()
        if len(statement.arguments) != 1 or not 0 <= statement.arguments[0] <= 1:
            raise ValueError(f"{name} requires one probability in [0, 1]")
        if name == "ELSE_CORRELATED_ERROR":
            if self._remaining is None:
                raise ValueError(
                    "ELSE_CORRELATED_ERROR must immediately follow E, "
                    "CORRELATED_ERROR, or ELSE_CORRELATED_ERROR"
                )
            remaining = self._remaining
        else:
            remaining = 1.0
        self._remaining = remaining * (1.0 - float(statement.arguments[0]))
        return remaining


# ── Pauli conversion helpers ────────────────────────────────────────

def pauli_terms_as_sparse(
    terms: Iterable[tuple[int, str]], num_qubits: int
) -> SparsePauli:
    """Build a sparse Pauli from ``(qubit, Pauli)`` terms.

    ``I`` terms are ignored; a later non-identity term replaces an earlier one
    on the same qubit.
    """
    characters: dict[int, str] = {}
    for qubit, pauli in terms:
        if qubit < 0 or qubit >= num_qubits:
            raise ValueError(
                f"qubit index {qubit} out of range for gadget with {num_qubits} "
                f"qubit(s) (valid range: 0..{num_qubits - 1})"
            )
        if pauli.upper() != "I":
            characters[qubit] = pauli.upper()
    return SparsePauli(cast(dict, characters))


def single_pauli_as_sparse(pauli: str, qubit: int, num_qubits: int) -> SparsePauli:
    """Build a sparse Pauli containing one specified Pauli."""
    return pauli_terms_as_sparse(((qubit, pauli),), num_qubits)


def pauli_pair_as_sparse(
    first_pauli: str,
    first_qubit: int,
    second_pauli: str,
    second_qubit: int,
    num_qubits: int,
) -> SparsePauli:
    """Build a sparse Pauli containing two specified Paulis."""
    return pauli_terms_as_sparse(
        ((first_qubit, first_pauli), (second_qubit, second_pauli)),
        num_qubits,
    )


def pauli_product_as_sparse(
    product: PauliProduct,
    num_qubits: int,
    local_to_global: dict[int, int] | None = None,
) -> SparsePauli:
    """Convert a circuit-model ``PauliProduct`` to a sparse Pauli."""
    return pauli_terms_as_sparse(
        (
            (
                local_to_global[term.index]
                if local_to_global is not None
                else term.index,
                term.pauli,
            )
            for term in product.terms
        ),
        num_qubits,
    )


def sparse_pauli_to_symplectic(pauli: SparsePauli, num_qubits: int) -> list[int]:
    """Encode a Pauli string as a ``[X | Z]`` symplectic bit vector."""
    result = [0] * (2 * num_qubits)
    for qubit in pauli.support:
        if qubit >= num_qubits:
            continue
        character = pauli[qubit]
        if character in {"X", "Y"}:
            result[qubit] = 1
        if character in {"Z", "Y"}:
            result[num_qubits + qubit] = 1
    return result


def format_sparse_pauli(pauli: SparsePauli) -> str:
    """Format a Hermitian sparse Pauli as indexed Pauli terms."""
    if pauli.phase not in (1, -1):
        raise ValueError(f"expected a Hermitian Pauli, got phase {pauli.phase!r}")
    terms = [f"{pauli[qubit]}{qubit}" for qubit in pauli.support]
    if not terms:
        return "I"
    sign = "-" if pauli.phase == -1 else ""
    return sign + "*".join(terms)

# ── Target helpers ───────────────────────────────────────────────────


def is_loss_instruction(inst: Instruction) -> bool:
    return inst.name.upper() == "LOSS_ERROR" or any(isinstance(target, LossTarget) for target in inst.targets)


def qubit_indices(inst: Instruction) -> list[int]:
    """Extract qubit index integers from an instruction's targets."""
    return [t.index for t in inst.targets if isinstance(t, QubitTarget)]


def split_mpp_targets(targets: list[Target]) -> list[list[PauliTarget]]:
    """Split an MPP instruction's target list into per-product groups.

    Products are separated at boundaries where two consecutive
    ``PauliTarget`` entries are *not* joined by a ``CombinerTarget``.
    Within a product, ``CombinerTarget`` tokens (``*``) link the terms.
    Uses the shared :func:`split_pauli_targets` validation rules.
    """
    return split_pauli_targets(targets, instruction_name="MPP")


def mpp_measurement_count(targets: list[Target]) -> int:
    """Return the number of measurement results an MPP instruction produces."""
    return len(split_mpp_targets(targets))
