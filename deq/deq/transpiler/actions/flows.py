"""Signed physical flows and their projection into declared Pauli bases.

ACTION synthesis, audit, and inspection need these complete signed relations,
including measurement-only checks. Default logical-row inference in
``jit_noise_builder`` instead solves only the selected correction rows.
Both paths use shared signed primitive execution.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from binar import BitMatrix, null_space
from paulimer import Circuit, SparsePauli, action_of

from deq.transpiler.circuits.lowering import (
    DecomposedBody,
    apply_decomposed_instructions,
)
from deq.transpiler.circuits.metadata import sparse_pauli_to_symplectic


@dataclass(frozen=True)
class PauliFlow:
    input_pauli: SparsePauli
    output_pauli: SparsePauli
    measurements: tuple[int, ...]


@dataclass(frozen=True)
class _RawFlow:
    input_pauli: SparsePauli
    output_pauli: SparsePauli
    outcome_sign_mask: frozenset[int]


@dataclass(frozen=True)
class Relation:
    inputs: frozenset[int]
    outputs: frozenset[int]
    flow: PauliFlow


def binary_matrix(rows: Sequence[Sequence[bool]], columns: int) -> BitMatrix:
    """Preserve the column count when a constraint system has no rows."""
    return BitMatrix(rows) if rows else BitMatrix.zeros(0, columns)


def _split_signed_choi_pauli(
    pauli: SparsePauli, num_qubits: int
) -> tuple[SparsePauli, SparsePauli]:
    """Convert a Choi stabilizer into its input-transposed/output flow."""
    input_terms: dict[int, Literal["I", "X", "Y", "Z"]] = {}
    output_terms: dict[int, Literal["I", "X", "Y", "Z"]] = {}
    input_y_count = 0
    for qubit in pauli.support:
        character = pauli[qubit]
        if qubit < num_qubits:
            input_terms[qubit] = character
            input_y_count += character == "Y"
        else:
            output_terms[qubit - num_qubits] = character
    input_pauli = SparsePauli(input_terms)
    output_pauli = SparsePauli(output_terms)
    if input_y_count % 2:
        input_pauli = -input_pauli
    if pauli.phase == -1:
        output_pauli = -output_pauli
    elif pauli.phase != 1:
        raise RuntimeError(
            f"circuit action produced a non-real Choi stabilizer phase {pauli.phase!r}"
        )
    return input_pauli, output_pauli


def circuit_flows(decomposed: DecomposedBody, num_qubits: int) -> list[PauliFlow]:
    """Build a complete visible flow basis, eliminating hidden reset outcomes."""
    circuit = Circuit()
    outcomes = apply_decomposed_instructions(circuit, decomposed.instructions)
    real_index_by_outcome = {
        outcome: index for index, outcome in enumerate(outcomes.measurement_outcomes)
    }
    qubits = list(range(num_qubits))
    action = action_of(circuit, qubits, qubits)
    raw_flows = []
    for signed_pauli in action.signed_choi_state_stabilizers:
        input_pauli, output_pauli = _split_signed_choi_pauli(
            signed_pauli.pauli, num_qubits
        )
        raw_flows.append(
            _RawFlow(input_pauli, output_pauli, frozenset(signed_pauli.sign_support()))
        )
    for outcome_check in null_space(action.outcome_matrix.T).rows:
        mask = frozenset(outcome_check.support)
        output_pauli = SparsePauli.identity()
        if sum(action.outcome_shift[index] for index in mask) % 2:
            output_pauli = -output_pauli
        raw_flows.append(_RawFlow(SparsePauli.identity(), output_pauli, mask))
    if not raw_flows:
        return []
    if outcomes.reset_outcomes:
        constraints = BitMatrix(
            [
                [outcome in flow.outcome_sign_mask for flow in raw_flows]
                for outcome in outcomes.reset_outcomes
            ]
        )
        coefficient_rows = null_space(constraints).rows
    else:
        coefficient_rows = BitMatrix.identity(len(raw_flows)).rows
    hidden = set(outcomes.reset_outcomes)
    flows = []
    for coefficients in coefficient_rows:
        input_pauli = SparsePauli.identity()
        output_pauli = SparsePauli.identity()
        outcome_set: set[int] = set()
        for index in coefficients.support:
            flow = raw_flows[index]
            input_pauli *= flow.input_pauli
            output_pauli *= flow.output_pauli
            outcome_set.symmetric_difference_update(flow.outcome_sign_mask)
        if outcome_set & hidden:
            raise RuntimeError("failed to eliminate hidden reset outcomes")
        flows.append(
            PauliFlow(
                input_pauli,
                output_pauli,
                tuple(
                    sorted(real_index_by_outcome[outcome] for outcome in outcome_set)
                ),
            )
        )
    return flows


def combine_relations(
    relations: Sequence[Relation], indices: Sequence[int]
) -> Relation:
    inputs: set[int] = set()
    outputs: set[int] = set()
    measurements: set[int] = set()
    input_pauli = SparsePauli.identity()
    output_pauli = SparsePauli.identity()
    for index in indices:
        relation = relations[index]
        inputs ^= relation.inputs
        outputs ^= relation.outputs
        measurements.symmetric_difference_update(relation.flow.measurements)
        input_pauli *= relation.flow.input_pauli
        output_pauli *= relation.flow.output_pauli
    return Relation(
        frozenset(inputs),
        frozenset(outputs),
        PauliFlow(input_pauli, output_pauli, tuple(sorted(measurements))),
    )


def project_flows(
    flows: Sequence[PauliFlow],
    input_basis: Sequence[SparsePauli],
    output_basis: Sequence[SparsePauli],
    qubits: int,
) -> list[Relation]:
    """Intersect the flow space with the two code-operator spans."""
    input_columns = [
        sparse_pauli_to_symplectic(flow.input_pauli, qubits) for flow in flows
    ] + [sparse_pauli_to_symplectic(pauli, qubits) for pauli in input_basis]
    output_columns = [
        sparse_pauli_to_symplectic(flow.output_pauli, qubits) for flow in flows
    ] + [sparse_pauli_to_symplectic(pauli, qubits) for pauli in output_basis]
    flow_count = len(flows)
    input_count = len(input_basis)
    output_count = len(output_basis)
    rows = [
        [bool(column[bit]) for column in input_columns] + [False] * output_count
        for bit in range(2 * qubits)
    ] + [
        [bool(column[bit]) for column in output_columns[:flow_count]]
        + [False] * input_count
        + [bool(column[bit]) for column in output_columns[flow_count:]]
        for bit in range(2 * qubits)
    ]
    kernel = null_space(binary_matrix(rows, flow_count + input_count + output_count))
    raw = [Relation(frozenset(), frozenset(), flow) for flow in flows]
    result = []
    for vector in kernel.rows:
        support = vector.support
        combined = combine_relations(
            raw, [index for index in support if index < flow_count]
        )
        result.append(
            Relation(
                frozenset(
                    index - flow_count
                    for index in support
                    if flow_count <= index < flow_count + input_count
                ),
                frozenset(
                    index - flow_count - input_count
                    for index in support
                    if index >= flow_count + input_count
                ),
                combined.flow,
            )
        )
    return result


def logical_representative(
    support: frozenset[int],
    basis: Sequence[SparsePauli],
    pairs: Sequence[tuple[int, int]],
) -> SparsePauli:
    result = SparsePauli.identity()
    for index in sorted(support):
        result *= basis[index]
    # Logical Y is i X Z, including when its physical representatives overlap.
    for x_column, z_column in pairs:
        if x_column in support and z_column in support:
            result *= SparsePauli("i")
    return result


def relation_sign(
    relation: Relation,
    input_basis: Sequence[SparsePauli],
    output_basis: Sequence[SparsePauli],
    input_pairs: Sequence[tuple[int, int]],
    output_pairs: Sequence[tuple[int, int]],
) -> bool:
    """Compare phases in Hermitian logical coordinates, including physical Y phases."""
    input_phase = logical_representative(
        relation.inputs, input_basis, input_pairs
    ).phase
    output_phase = logical_representative(
        relation.outputs, output_basis, output_pairs
    ).phase
    phase = (
        relation.flow.output_pauli.phase
        / relation.flow.input_pauli.phase
        * input_phase
        / output_phase
    )
    if phase not in (1, -1):
        raise ValueError(f"ACTION flow has a non-Hermitian relative phase: {phase}")
    return phase == -1
