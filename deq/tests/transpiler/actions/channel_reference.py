"""Independent measured-channel reference extraction and dense oracle.

The target is the normalized quantum/classical Choi state, including one Z-only
register per ordered READOUT. Reference extraction uses signed flows with the
documented maximally mixed gauge convention; production extraction additionally
checks gauge independence. The verified resource synthesizer is imported from
production, while branch-density simulation below remains independent of native
tableau simulation.

References:
  Kliuchnikov, Beverland, Paetznick, arXiv:2309.08676, Theorem 4.2,
  Algorithm 6.2 and Section 8 (general-form circuits and affine outcome maps).
  Yashin and Elovenkova, arXiv:2311.06133, Theorem 1 (mixed stabilizer
  Choi states and Clifford dilations).

The dense oracle below is independent of native tableau simulation. It retains
unnormalized density matrices for every physical branch, then sums hidden
outcomes into each declared readout sector. Equality checks both probabilities
and conditional quantum maps on an entangled reference, not sampled inputs.
The numerical tests are bounded evidence, not a completeness proof for this
particular implementation.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from binar import null_space
from paulimer import PauliGroup, SparsePauli
from deqagram import (
    CodeDefinition,
    ConditionalStatement,
    DestabilizerTarget,
    GadgetDefinition,
    GadgetStatement,
    InputPort,
    Instruction,
    LogicalPauliTarget,
    OutputPort,
    PreselectStatement,
    PropagateStatement,
    ReadoutStatement,
    VirtualLogicalStatement,
)

from deq.transpiler.actions.channels import (
    InstrumentChoi,
    _validate_target,
    synthesize_instrument,
)
from deq.transpiler.circuits.lowering import (
    build_decomposed_body,
    flatten_body,
    resolve_record_outcome,
)
from deq.transpiler.jit_library_builder import build_readouts
from deq.transpiler.jit_transpiler import compute_layout
from deq.transpiler.actions.flows import binary_matrix
from deq.transpiler.actions.analysis import _analyze
from deq.transpiler.circuits.metadata import (
    NON_CLIFFORD_INSTRUCTIONS,
)

ComplexMatrix = NDArray[np.complex128]


def _shift(pauli: SparsePauli, offset: int) -> SparsePauli:
    terms = [f"{pauli[index]}{index + offset}" for index in pauli.support]
    return SparsePauli(("-" if pauli.phase == -1 else "") + (" ".join(terms) or "I"))


def _transpose(pauli: SparsePauli) -> SparsePauli:
    return -pauli if sum(pauli[index] == "Y" for index in pauli.support) % 2 else pauli


def instrument_choi(
    gadget: GadgetDefinition, codes: dict[str, CodeDefinition]
) -> InstrumentChoi:
    """Project a physical Clifford circuit onto logicals and explicit READOUTs.

    This test-only reference excludes author overrides and postselection. Gauge degrees
    are traced with a maximally mixed input convention, not certified irrelevant
    for every possible gauge state. Full ACTION verification remains necessary.
    """
    flat = flatten_body(gadget.body)
    if any(
        isinstance(
            statement,
            (
                VirtualLogicalStatement,
                ConditionalStatement,
                PropagateStatement,
                PreselectStatement,
            ),
        )
        for statement in flat
    ):
        raise ValueError(
            "the reference extractor requires an unconditional physical channel without frame overrides"
        )
    if any(
        isinstance(statement, Instruction)
        and statement.name.upper() in NON_CLIFFORD_INSTRUCTIONS
        for for_simulate in (False, True)
        for statement in flatten_body(gadget.body, for_simulate=for_simulate)
    ):
        raise ValueError(
            "the reference extractor does not treat dephasing as exact non-Clifford semantics"
        )
    if any(
        isinstance(statement, ReadoutStatement) and statement.auto for statement in flat
    ):
        raise ValueError("READOUT AUTO does not specify the target instrument")
    if any(
        isinstance(statement, ReadoutStatement)
        and any(
            isinstance(term, (LogicalPauliTarget, DestabilizerTarget))
            for term in statement.targets
        )
        for statement in flat
    ):
        raise ValueError(
            "explicit incoming-frame readout overrides require additional frame-aware projection"
        )
    body = build_decomposed_body(flat)
    layout = compute_layout(gadget, codes)
    readouts, propagation = build_readouts(
        gadget,
        codes,
        layout.input_virtual_count,
        gadget.input_ports,
        gadget.output_ports,
        body.total_measurements,
    )
    action = _analyze(body, gadget.input_ports, gadget.output_ports, codes, 0)
    flows = (
        *action.mapping_flows,
        *action.observable_flows,
        *action.stabilizer_flows,
        *action.measurement_checks,
    )
    input_count = sum(codes[port.code_name].k for port in gadget.input_ports)
    output_count = sum(codes[port.code_name].k for port in gadget.output_ports)
    signs = {
        row
        for row, column in zip(propagation.i, propagation.j)
        if column == propagation.cols - 1
    }
    constraints = binary_matrix(
        [
            [measurement in flow.measurements for flow in flows]
            + [measurement in readout.measurement_indices for readout in readouts]
            for measurement in range(body.total_measurements)
        ],
        len(flows) + len(readouts),
    )
    generators = []
    for coefficients in null_space(constraints).rows:
        pauli = SparsePauli.identity()
        for index in coefficients.support:
            if index < len(flows):
                flow = flows[index]
                pauli *= _transpose(flow.input_pauli) * _shift(
                    flow.output_pauli, input_count
                )
            else:
                readout = index - len(flows)
                pauli *= SparsePauli.z(input_count + output_count + readout)
                if readout in signs:
                    pauli = -pauli
        generators.append(pauli)
    group = PauliGroup(generators)
    return InstrumentChoi(
        input_count, output_count, len(readouts), tuple(group.generators)
    )


def candidate_gadget(
    source: GadgetDefinition, codes: dict[str, CodeDefinition], target: InstrumentChoi
) -> GadgetDefinition:
    instructions, outputs = synthesize_instrument(target)
    body: list[GadgetStatement] = []
    cursor = 0
    for input_port in source.input_ports:
        count = codes[input_port.code_name].k
        body.append(
            InputPort(input_port.code_name, list(range(cursor, cursor + count)))
        )
        cursor += count
    body.extend(instructions)
    cursor = 0
    for output_port in source.output_ports:
        count = codes[output_port.code_name].k
        body.append(
            OutputPort(output_port.code_name, list(outputs[cursor : cursor + count]))
        )
        cursor += count
    return GadgetDefinition("Candidate", body=body)


_MATRICES: dict[str, ComplexMatrix] = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1, -1]).astype(complex),
    "H": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "S": np.diag([1, 1j]).astype(complex),
}


def pauli_matrix(pauli: SparsePauli, count: int) -> ComplexMatrix:
    matrix = np.ones((1, 1), dtype=complex)
    for index in range(count):
        matrix = np.kron(matrix, _MATRICES[pauli[index]])
    return matrix * pauli.phase


def choi_matrix(target: InstrumentChoi) -> ComplexMatrix:
    identity = np.eye(2**target.qubit_count, dtype=complex)
    density = identity / 2**target.qubit_count
    for pauli in _validate_target(target).generators:
        density = density @ (identity + pauli_matrix(pauli, target.qubit_count))
    return density


def _trace_keep(
    density: ComplexMatrix, keep: Sequence[int], count: int
) -> ComplexMatrix:
    discard = [index for index in range(count) if index not in keep]
    order = [
        *keep,
        *discard,
        *(index + count for index in keep),
        *(index + count for index in discard),
    ]
    tensor = density.reshape([2] * (2 * count)).transpose(order)
    tensor = tensor.reshape(
        2 ** len(keep), 2 ** len(discard), 2 ** len(keep), 2 ** len(discard)
    )
    return np.trace(tensor, axis1=1, axis2=3)


def dense_instrument(
    instructions: Sequence[Instruction],
    input_count: int,
    outputs: Sequence[int],
    readouts: Sequence[tuple[tuple[int, ...], bool]] | None = None,
    *,
    corrections: Sequence[tuple[str, int, tuple[int, ...], bool]] = (),
) -> ComplexMatrix:
    """Independent branch-density Choi oracle for small, bounded circuits."""
    body = build_decomposed_body(instructions)
    physical_count = max(body.qubit_count, input_count, max(outputs, default=-1) + 1)
    count = input_count + physical_count
    if count > 10:
        raise ValueError("dense oracle is intentionally bounded to ten total qubits")
    dimension = 2**count
    vector = np.zeros(dimension, dtype=complex)
    for basis in range(2**input_count):
        index = (basis << physical_count) | (basis << (physical_count - input_count))
        vector[index] = 1 / np.sqrt(2**input_count)
    branches: dict[tuple[int, ...], ComplexMatrix] = {
        (): np.outer(vector, vector.conj())
    }
    bit_patterns = np.arange(dimension)

    def conjugate(
        density: ComplexMatrix, gate: ComplexMatrix, target: int
    ) -> ComplexMatrix:
        target += input_count
        tensor = density.reshape([2] * (2 * count))
        tensor = np.moveaxis(
            np.tensordot(gate, tensor, axes=([1], [target])), 0, target
        )
        tensor = np.moveaxis(
            np.tensordot(gate.conj(), tensor, axes=([1], [count + target])),
            0,
            count + target,
        )
        return tensor.reshape(dimension, dimension)

    def project(density: ComplexMatrix, target: int, outcome: int) -> ComplexMatrix:
        mask = ((bit_patterns >> (physical_count - target - 1)) & 1) == outcome
        return density * mask[:, None] * mask[None, :]

    for instruction in body.instructions:
        targets = instruction.targets
        if instruction.name in ("H", "S"):
            for target in targets:
                branches = {
                    record: conjugate(
                        density, _MATRICES[instruction.name], target.value
                    )
                    for record, density in branches.items()
                }
        elif instruction.name == "CX":
            for index in range(0, len(targets), 2):
                control, target = targets[index : index + 2]
                if control.is_measurement_record_target:
                    for record, density in list(branches.items()):
                        if resolve_record_outcome(record, control.value):
                            branches[record] = conjugate(
                                density, _MATRICES["X"], target.value
                            )
                else:
                    control_mask = 1 << (physical_count - control.value - 1)
                    target_mask = 1 << (physical_count - target.value - 1)
                    permutation = bit_patterns ^ np.where(
                        bit_patterns & control_mask, target_mask, 0
                    )
                    for record, density in list(branches.items()):
                        branches[record] = density[np.ix_(permutation, permutation)]
        elif instruction.name in ("M", "MPAD", "R"):
            for target in targets:
                if instruction.name == "MPAD":
                    branches = {
                        (*record, target.value): density
                        for record, density in branches.items()
                    }
                    continue
                updated: dict[tuple[int, ...], ComplexMatrix] = {}
                for record, density in branches.items():
                    if instruction.name == "R":
                        updated[record] = project(density, target.value, 0) + conjugate(
                            project(density, target.value, 1),
                            _MATRICES["X"],
                            target.value,
                        )
                    else:
                        for outcome in (0, 1):
                            projected = project(
                                density, target.value, outcome ^ target.inverted
                            )
                            if np.trace(projected).real > 1e-12:
                                updated[(*record, outcome)] = projected
                branches = updated
        else:
            raise ValueError(f"unsupported oracle primitive {instruction.name}")
    if readouts is None:
        readouts = [((index,), False) for index in range(body.total_measurements)]
    quantum_count = input_count + len(outputs)
    readout_count = len(readouts)
    result = np.zeros((2 ** (quantum_count + readout_count),) * 2, dtype=complex)
    for record, density in branches.items():
        for axis, qubit, parity, flip in corrections:
            if (sum(record[index] for index in parity) + flip) % 2:
                density = conjugate(density, _MATRICES[axis], qubit)
        kept = _trace_keep(
            density,
            [*range(input_count), *(input_count + index for index in outputs)],
            count,
        )
        classical = 0
        for parity, flip in readouts:
            classical = (classical << 1) | (
                (sum(record[index] for index in parity) + flip) % 2
            )
        classical_projector = np.zeros((2**readout_count,) * 2, dtype=complex)
        classical_projector[classical, classical] = 1
        result += np.kron(kept, classical_projector)
    return result
