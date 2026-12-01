"""Signed quantum/readout Choi channels and Clifford instrument synthesis.

Classical outputs are explicit Z-only registers. Hidden outcomes are eliminated
before synthesis, so readout order and joint quantum/classical correlations are
preserved. See arXiv:2309.08676, Theorem 4.2 and Algorithm 6.2, and
arXiv:2311.06133, Theorem 1, for constructive stabilizer-channel characterizations.

The general construction prepares a mixed stabilizer Choi resource, teleports
the input coherently, and resets discarded registers before measuring readouts.
Every emitted candidate is also audited by the caller against the source.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from binar import BitMatrix, BitVector, EchelonForm, null_space
from paulimer import PauliGroup, SparsePauli, centralizer_of, encoding_clifford_of
from deqagram import (
    CodeDefinition,
    CombinerTarget,
    GadgetDefinition,
    Instruction,
    PauliTarget,
    QubitTarget,
    ReadoutStatement,
    Target,
)

import deq.proto.deq_bin_pb2 as pb
from deq.transpiler.actions.analysis import LogicalAction, _analyze, _split_relations
from deq.transpiler.actions.validation import _frame_parities
from deq.transpiler.actions.flows import (
    binary_matrix,
    circuit_flows,
    combine_relations,
    project_flows,
)
from deq.transpiler.circuits.clifford import synthesize_clifford
from deq.transpiler.circuits.faults import build_port_paulis
from deq.transpiler.circuits.lowering import build_decomposed_body, flatten_body
from deq.transpiler.circuits.metadata import sparse_pauli_to_symplectic
from deq.transpiler.compose_builder import _remap_instruction
from deq.transpiler.jit_transpiler import PortColumnLayout


def _shift(pauli: SparsePauli, offset: int) -> SparsePauli:
    if pauli.phase not in (1, -1):
        raise ValueError("channel flows must have Hermitian Pauli factors")
    terms = [f"{pauli[index]}{index + offset}" for index in pauli.support]
    return SparsePauli(("-" if pauli.phase == -1 else "") + (" ".join(terms) or "I"))


def _transpose(pauli: SparsePauli) -> SparsePauli:
    return -pauli if sum(pauli[index] == "Y" for index in pauli.support) % 2 else pauli


def _record_kernel(
    flow_parities: Sequence[Sequence[int]],
    readout_parities: Sequence[Sequence[int]],
    measurement_count: int,
) -> BitMatrix:
    return null_space(
        binary_matrix(
            [
                [measurement in parity for parity in flow_parities]
                + [measurement in parity for parity in readout_parities]
                for measurement in range(measurement_count)
            ],
            len(flow_parities) + len(readout_parities),
        )
    )


def analyze_instrument(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    compiled: pb.GadgetType,
) -> tuple["InstrumentChoi", LogicalAction]:
    """Extract the frame-corrected channel with resolved, ordered readouts.

    Physical inputs start in their declared code with zero incoming Pauli frame.
    The caller separately audits arbitrary incoming frames against the compiled
    propagation rows. Gauge/ancilla independence is checked after corrections.
    """
    flat = flatten_body(gadget.body)
    if any(
        isinstance(statement, ReadoutStatement) and statement.auto for statement in flat
    ):
        raise ValueError("READOUT AUTO does not specify a target readout instrument")
    body = build_decomposed_body(flat)
    readouts = compiled.readouts
    propagation = compiled.readout_propagation
    input_count = sum(codes[port.code_name].k for port in gadget.input_ports)
    output_count = sum(codes[port.code_name].k for port in gadget.output_ports)
    output_layout = PortColumnLayout(gadget.output_ports, codes)
    output_columns = sorted(output_layout.logical_columns)
    if compiled.physical_correction.cols != body.total_measurements:
        raise ValueError("compiled measurements do not match the physical channel")
    frame_rows, _ = _frame_parities(
        compiled.correction_propagation,
        compiled.physical_correction,
        compiled.logical_correction,
        compiled.readouts,
        compiled.readout_propagation,
    )
    frame_width = compiled.correction_propagation.cols - 1
    constant = frame_width + body.total_measurements
    corrections = [
        (
            {
                column - frame_width
                for column in frame_rows[row]
                if frame_width <= column < constant
            },
            constant in frame_rows[row],
        )
        for row in output_columns
    ]

    def corrected(
        parity: Sequence[int], columns: Sequence[int]
    ) -> tuple[tuple[int, ...], bool]:
        measurements = set(parity)
        flip = False
        for column in columns:
            bits, sign = corrections[column]
            measurements ^= bits
            flip ^= sign
        return tuple(sorted(measurements)), flip

    raw_action = _analyze(body, gadget.input_ports, gadget.output_ports, codes, 0)
    raw_flows = (
        *raw_action.mapping_flows,
        *raw_action.observable_flows,
        *raw_action.stabilizer_flows,
        *raw_action.measurement_checks,
    )
    corrected_flows = []
    for flow in raw_flows:
        columns = [
            2 * qubit + bit
            for qubit in flow.output_pauli.support
            for bit, axes in ((0, "XY"), (1, "ZY"))
            if flow.output_pauli[qubit] in axes
        ]
        measurements, flip = corrected(flow.measurements, columns)
        corrected_flows.append(
            replace(
                flow,
                measurements=measurements,
                output_pauli=-flow.output_pauli if flip else flow.output_pauli,
            )
        )
    action = _split_relations(
        corrected_flows, input_count, output_count, body.total_measurements, 0
    )
    flows = (
        *action.mapping_flows,
        *action.observable_flows,
        *action.stabilizer_flows,
        *action.measurement_checks,
    )
    readout_parities = [tuple(readout.measurement_indices) for readout in readouts]

    input_stabilizers, input_basis = build_port_paulis(
        gadget.input_ports, codes, body.qubit_count
    )
    _, output_frame_basis = build_port_paulis(
        gadget.output_ports, codes, body.qubit_count
    )
    output_basis = [
        output_frame_basis[index] for index in sorted(output_layout.logical_columns)
    ]
    # Keep gauge references until checking the complete retained instrument.
    # Removing them first would incorrectly certify only their maximally mixed average.
    centralizer = [
        abs(pauli)
        for pauli in centralizer_of(
            PauliGroup(input_stabilizers), range(body.qubit_count)
        ).generators
        if pauli.weight
    ]
    if len(centralizer) > len(input_basis):
        relations = project_flows(
            circuit_flows(body, body.qubit_count),
            centralizer,
            output_basis,
            body.qubit_count,
        )
        kernel = _record_kernel(
            [
                corrected(relation.flow.measurements, sorted(relation.outputs))[0]
                for relation in relations
            ],
            readout_parities,
            body.total_measurements,
        )
        allowed = EchelonForm(
            binary_matrix(
                [
                    [
                        bool(bit)
                        for bit in sparse_pauli_to_symplectic(pauli, body.qubit_count)
                    ]
                    for pauli in input_basis
                ],
                2 * body.qubit_count,
            ).T
        )
        for vector in kernel.rows:
            relation = combine_relations(
                relations, [index for index in vector.support if index < len(relations)]
            )
            support = BitVector(
                [
                    bool(bit)
                    for bit in sparse_pauli_to_symplectic(
                        relation.flow.input_pauli, body.qubit_count
                    )
                ]
            )
            if allowed.solve(support) is None:
                raise ValueError(
                    "the output/readout channel depends on unspecified input gauge or uninitialized ancillary state"
                )

    signs = {
        row
        for row, column in zip(propagation.i, propagation.j)
        if column == propagation.cols - 1
    }
    generators = []
    for coefficients in _record_kernel(
        [flow.measurements for flow in flows], readout_parities, body.total_measurements
    ).rows:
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
    target = InstrumentChoi(
        input_count,
        output_count,
        len(readouts),
        tuple(PauliGroup(generators).generators),
    )
    _validate_target(target)
    return target, action


def measurement_circuit(target: "InstrumentChoi") -> list[Instruction] | None:
    """Emit short MPP/MPAD when it reproduces the complete retained instrument."""
    if target.output_count not in (0, target.input_count):
        return None
    group = _validate_target(target)
    generators = group.generators
    output_columns = [
        column
        for index in range(target.input_count, target.input_count + target.output_count)
        for column in (index, index + target.qubit_count)
    ]
    symplectic = [
        sparse_pauli_to_symplectic(generator, target.qubit_count)
        for generator in generators
    ]
    equations = binary_matrix(
        [[bool(row[column]) for row in symplectic] for column in output_columns]
        + [
            [
                generator[target.input_count + target.output_count + index] == "Z"
                for generator in generators
            ]
            for index in range(target.readout_count)
        ],
        len(generators),
    )
    solver = EchelonForm(equations)
    observables = []
    for readout in range(target.readout_count):
        solution = solver.solve(
            BitVector(
                [False] * len(output_columns)
                + [index == readout for index in range(target.readout_count)]
            )
        )
        if solution is None:
            return None
        pauli = SparsePauli.identity()
        for index in solution.support:
            pauli *= generators[index]
        pauli *= SparsePauli.z(target.input_count + target.output_count + readout)
        observables.append(_transpose(pauli))
    if any(
        not first.commutes_with(second)
        for index, first in enumerate(observables)
        for second in observables[:index]
    ):
        return None
    result: list[Instruction] = []
    pending: list[Target] = []
    for observable in observables:
        if not observable.weight:
            if pending:
                result.append(Instruction("MPP", targets=pending))
                pending = []
            result.append(
                Instruction("MPAD", targets=[QubitTarget(int(observable.phase == -1))])
            )
            continue
        for index, qubit in enumerate(observable.support):
            if index:
                pending.append(CombinerTarget())
            pending.append(
                PauliTarget(
                    observable[qubit],
                    qubit,
                    inverted=index == 0 and observable.phase == -1,
                )
            )
    if pending:
        result.append(Instruction("MPP", targets=pending))
    if target.output_count:
        body = build_decomposed_body(result)
        flows = circuit_flows(body, target.input_count)
        generated = []
        for coefficients in _record_kernel(
            [flow.measurements for flow in flows],
            [(index,) for index in range(target.readout_count)],
            body.total_measurements,
        ).rows:
            pauli = SparsePauli.identity()
            for index in coefficients.support:
                if index < len(flows):
                    flow = flows[index]
                    pauli *= _transpose(flow.input_pauli) * _shift(
                        flow.output_pauli, target.input_count
                    )
                else:
                    pauli *= SparsePauli.z(
                        target.input_count + target.output_count + index - len(flows)
                    )
            generated.append(pauli)
        if PauliGroup(generated) != group:
            return None
    return result


def preparation_circuit(target: "InstrumentChoi") -> list[Instruction] | None:
    """Emit reset plus a signed encoder for a pure stabilizer preparation."""
    if target.input_count or target.readout_count:
        return None
    group = _validate_target(target)
    if group.binary_rank != target.output_count:
        return None
    if not target.output_count:
        return []
    encoder = encoding_clifford_of(group.generators, target.output_count)
    return [
        Instruction(
            "R", targets=[QubitTarget(index) for index in range(target.output_count)]
        ),
        *synthesize_clifford(encoder),
    ]


@dataclass(frozen=True)
class InstrumentChoi:
    input_count: int
    output_count: int
    readout_count: int
    generators: tuple[SparsePauli, ...]

    @property
    def qubit_count(self) -> int:
        return self.input_count + self.output_count + self.readout_count


def _validate_target(target: InstrumentChoi) -> PauliGroup:
    if min(target.input_count, target.output_count, target.readout_count) < 0:
        raise ValueError("negative register size")
    if any(
        pauli.phase not in (1, -1)
        or any(qubit >= target.qubit_count for qubit in pauli.support)
        for pauli in target.generators
    ):
        raise ValueError("invalid signed generator or qubit support")
    group = PauliGroup(target.generators)
    if not group.is_stabilizer_group:
        raise ValueError("Choi generators must define a nonzero stabilizer state")
    readout_start = target.input_count + target.output_count
    if any(
        pauli[index] in ("X", "Y")
        for pauli in group.generators
        for index in range(readout_start, target.qubit_count)
    ):
        raise ValueError("readout registers must be classical (Z-only)")
    discarded_columns = [
        column
        for index in range(target.input_count, target.qubit_count)
        for column in (index, index + target.qubit_count)
    ]
    rows = [
        [bool(bit) for bit in sparse_pauli_to_symplectic(pauli, target.qubit_count)]
        for pauli in group.generators
    ]
    projection = binary_matrix(
        [[row[column] for row in rows] for column in discarded_columns], len(rows)
    )
    if null_space(projection).row_count:
        raise ValueError(
            "Choi input marginal must be maximally mixed (trace preserving)"
        )
    return group


def synthesize_instrument(
    target: InstrumentChoi,
) -> tuple[list[Instruction], tuple[int, ...]]:
    """Synthesize only from a signed quantum/classical Choi specification."""
    group = _validate_target(target)
    generators = group.generators
    resource_count = target.qubit_count
    offset = target.input_count
    rank = group.binary_rank
    purification_count = int(rank < resource_count)
    total = offset + resource_count + purification_count
    instructions: list[Instruction] = []

    def append(name: str, *qubits: int) -> None:
        if qubits:
            instructions.append(
                Instruction(name, targets=[QubitTarget(index) for index in qubits])
            )

    append("R", *range(offset, total))
    for index in range(rank, resource_count):
        purifier = offset + resource_count
        append("H", offset + index)
        append("CX", offset + index, purifier)
        append("R", purifier)
    if generators:
        encoder = encoding_clifford_of(generators, resource_count)
        initial_group = PauliGroup([SparsePauli.z(index) for index in range(rank)])
        if (
            PauliGroup(
                [
                    SparsePauli.from_dense(encoder.preimage_of(pauli))
                    for pauli in generators
                ]
            )
            != initial_group
        ):
            raise ValueError(
                "encoder did not map the signed stabilizer group correctly"
            )
        instructions.extend(
            _remap_instruction(
                instruction, {index: offset + index for index in range(resource_count)}
            )
            for instruction in synthesize_clifford(encoder)
        )

    complement = list(range(target.input_count, resource_count))
    constraints = binary_matrix(
        [
            [
                not pauli.commutes_with(operator)
                for index in complement
                for operator in (SparsePauli.x(index), SparsePauli.z(index))
            ]
            for pauli in generators
        ],
        2 * len(complement),
    )
    solver = EchelonForm(constraints)
    for index in range(target.input_count):
        append("CX", index, offset + index)
        append("H", index)
    for index in range(target.input_count):
        for control, reference_pauli in (
            (index, SparsePauli.z(index)),
            (offset + index, SparsePauli.x(index)),
        ):
            correction = solver.solve(
                BitVector(
                    [not pauli.commutes_with(reference_pauli) for pauli in generators]
                )
            )
            if correction is None:
                raise ValueError(
                    "no Pauli teleportation correction on the output/readout registers"
                )
            for column in correction.support:
                destination = offset + complement[column // 2]
                append("CX" if column % 2 == 0 else "CZ", control, destination)
    outputs = tuple(range(2 * offset, 2 * offset + target.output_count))
    records = tuple(
        range(
            2 * offset + target.output_count,
            2 * offset + target.output_count + target.readout_count,
        )
    )
    retained = set(outputs) | set(records)
    append("R", *(index for index in range(total) if index not in retained))
    append("M", *records)
    return instructions, outputs
