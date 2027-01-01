"""Synthesize and verify Pauli frames against an explicit logical channel.

Restrict signed circuit flows to the input/output code bases. Match each ideal
logical relation to a physical relation, then solve its output-sign equations
over GF(2), modulo physical check parities. The unknowns are input-frame,
measurement, and constant contributions to the output frame. Readout constants
are solved jointly with output constants. Free input-frame entries are anchored
to the declared circuit, not to the physical simulator's generator ordering.
Explicit PROPAGATE rows are fixed constraints. Their decoded-readout terms
participate in the joint solve, but remain separate in the runtime matrices.
READOUT AUTO parities are solved with the output frames. Remaining free
measurement coefficients, including those of unpinned output frames, are
completed without collapsing available randomness or selecting parities fixed
by unspecified input state, then audited against the declared channel.
The ACTION itself must not depend on undeclared qubits: they are unspecified,
not maximally mixed, so it must reset them before use.

Finally compare signed Choi stabilizer groups, retaining declared readouts and
incoming-frame sign references while tracing out other outcomes. Check input
gauge independence after corrections in both physical views, which differ when
their lowered gates or resolved PRESELECT records differ. This checks joint
correlations, not just individual output rows. Output code stabilizers must also
have their declared corrected signs. Noise is omitted from this ideal-channel
check, not from error analysis.
Non-Clifford instructions are rejected in both the implementation and the action.
"""

from itertools import chain
from typing import Mapping, Sequence

from binar import BitMatrix, BitVector, EchelonForm, null_space
from paulimer import PauliGroup, SparsePauli
from deqagram import (
    CodeDefinition,
    ConditionalStatement,
    GadgetDefinition,
    InputPort,
    Instruction,
    MeasurementRecordTarget,
    OutputPort,
    PhysicalMeasurementTarget,
    PreselectStatement,
    ReadoutStatement,
    VirtualLogicalStatement,
)

import deq.proto.deq_bin_pb2 as pb
import deq.proto.util_pb2 as util_pb
from deq.circuit.body_validation import validate_definitions
from deq.spec.common import bitmatrix_from_sparse
from deq.transpiler.circuits.lowering import (
    DecomposedBody,
    build_decomposed_body,
    flatten_body,
)
from deq.transpiler.circuits.faults import (
    build_port_paulis,
    propagate_pauli_mechanisms,
)
from deq.transpiler.jit_noise_builder import ResolvedPropagation
from deq.transpiler.actions.flows import (
    PauliFlow,
    Relation,
    binary_matrix,
    circuit_flows,
    combine_relations,
    project_flows,
    record_kernel,
    relation_sign,
    unspecified_input_parities,
    validate_input_independence,
)
from deq.transpiler.jit_transpiler import PortColumnLayout
from deq.transpiler.circuits.metadata import (
    ANNOTATION_INSTRUCTIONS,
    NON_CLIFFORD_INSTRUCTIONS,
    NOISE_INSTRUCTIONS_ALL,
    instruction_num_measurements,
)


def _logical_basis(ports: Sequence[InputPort | OutputPort]) -> list[SparsePauli]:
    return list(
        chain.from_iterable(
            (SparsePauli.x(qubit), SparsePauli.z(qubit))
            for port in ports
            for qubit in port.qubit_indices
        )
    )


def _action_gadget(
    gadget: GadgetDefinition, codes: dict[str, CodeDefinition]
) -> GadgetDefinition:
    assert gadget.action is not None
    action = GadgetDefinition(name=f"{gadget.name} ACTION", body=gadget.action)
    validate_definitions([action])
    for physical_ports, logical_ports, kind in (
        (gadget.input_ports, action.input_ports, "INPUT"),
        (gadget.output_ports, action.output_ports, "OUTPUT"),
    ):
        if [port.code_name for port in physical_ports] != [
            port.code_name for port in logical_ports
        ]:
            raise ValueError(f"{kind} codes and port order must match the gadget")
        indices = []
        for port in logical_ports:
            count = codes[port.code_name].k
            if len(port.qubit_indices) != count:
                raise ValueError(
                    f"{kind} {port.code_name} needs {count} logical qubit indices"
                )
            indices.extend(port.qubit_indices)
        if len(set(indices)) != len(indices):
            raise ValueError(f"{kind} logical qubit indices must be disjoint")
    for statement in flatten_body(gadget.body):
        if isinstance(
            statement,
            (VirtualLogicalStatement, ConditionalStatement),
        ):
            raise ValueError(
                "ACTION cannot be combined with VIRTUAL or CONDITIONAL; "
                "use PROPAGATE constraints to pin explicit frame rows"
            )
    for statement in chain(
        flatten_body(action.body), flatten_body(action.body, for_simulate=True)
    ):
        if isinstance(statement, (InputPort, OutputPort)):
            continue
        if not isinstance(statement, Instruction):
            raise ValueError("ACTION accepts only ports and ideal circuit instructions")
        if statement.decorators or statement.name.upper() in (
            NOISE_INSTRUCTIONS_ALL | ANNOTATION_INSTRUCTIONS
        ):
            raise ValueError(f"ACTION does not support {statement}")
        if (
            statement.arguments
            and statement.name.upper() not in NON_CLIFFORD_INSTRUCTIONS
        ):
            raise ValueError(f"ACTION instructions must be noiseless: {statement}")
    return action


def _preselect_flows(
    gadget: GadgetDefinition, *, for_simulate: bool = False
) -> list[PauliFlow]:
    """Resolve each PRESELECT against the measurements of one instruction view."""
    flows = []
    measurements = 0
    for statement in flatten_body(gadget.body, for_simulate=for_simulate):
        if isinstance(statement, Instruction):
            measurements += instruction_num_measurements(str(statement))
        elif isinstance(statement, PreselectStatement):
            selected: set[int] = set()
            for target in statement.conditions:
                if isinstance(target, MeasurementRecordTarget):
                    index = measurements - target.offset
                elif isinstance(target, PhysicalMeasurementTarget):
                    index = target.index
                else:
                    raise ValueError(
                        "PRESELECT requires physical measurement references"
                    )
                if not 0 <= index < measurements:
                    raise ValueError(f"PRESELECT {target} has no preceding outcome")
                selected ^= {index}
            sign = SparsePauli.identity()
            if statement.expected_value:
                sign = -sign
            flows.append(
                PauliFlow(
                    SparsePauli.identity(),
                    sign,
                    tuple(sorted(selected)),
                )
            )
    return flows


def _selected_flows(
    gadget: GadgetDefinition,
    body: DecomposedBody,
    *,
    for_simulate: bool = False,
) -> list[PauliFlow]:
    return circuit_flows(body, body.qubit_count) + _preselect_flows(
        gadget, for_simulate=for_simulate
    )


def _choi(
    inputs: frozenset[int], outputs: frozenset[int], input_count: int
) -> SparsePauli:
    """Encode a relation as input-transposed/output Pauli tensor factors."""
    result = SparsePauli.identity()
    for offset, support in ((0, inputs), (input_count // 2, outputs)):
        for column in sorted(support):
            qubit = offset + column // 2
            result *= SparsePauli.x(qubit) if column % 2 == 0 else SparsePauli.z(qubit)
        for column in support:
            if column % 2 == 0 and column + 1 in support:
                result *= SparsePauli("-i" if offset == 0 and input_count else "i")
    return result


def synthesize_action(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    readouts: Sequence[pb.GadgetType.Readout],
    readout_propagation: util_pb.BitMatrix,
    correction: util_pb.BitMatrix,
    physical: util_pb.BitMatrix,
    logical: util_pb.BitMatrix,
    propagations: Mapping[int, ResolvedPropagation],
) -> tuple[
    util_pb.BitMatrix, util_pb.BitMatrix, util_pb.BitMatrix, list[pb.GadgetType.Readout]
]:
    """Complete unpinned frame rows and verify the joint ACTION with all fixed rows."""
    try:
        return _synthesize(
            gadget,
            codes,
            readouts,
            readout_propagation,
            correction,
            physical,
            logical,
            propagations,
        )
    except ValueError as error:
        inference = [
            f"R{index}"
            for index, statement in enumerate(
                item
                for item in flatten_body(gadget.body)
                if isinstance(item, ReadoutStatement)
            )
            if statement.auto
        ]
        context = (
            f" while inferring READOUT AUTO {', '.join(inference)}" if inference else ""
        )
        raise ValueError(f"GADGET {gadget.name!r} ACTION{context}: {error}") from error


def _propagation_error(
    message: str, propagations: Mapping[int, ResolvedPropagation]
) -> ValueError:
    declarations = []
    for propagation in propagations.values():
        statement = propagation.statement
        terms = " ".join(map(str, statement.terms))
        declaration = f"PROPAGATE {statement.target} FROM {terms}".rstrip()
        if statement.flip:
            declaration += " FLIP"
        if statement.source_line is not None:
            declaration += f" (line {statement.source_line})"
        if declaration not in declarations:
            declarations.append(declaration)
    if declarations:
        message += "; fixed rows: " + "; ".join(declarations)
    return ValueError(message)


def _frame_parities(
    correction: util_pb.BitMatrix,
    physical: util_pb.BitMatrix,
    logical: util_pb.BitMatrix,
    readouts: Sequence[pb.GadgetType.Readout],
    readout_propagation: util_pb.BitMatrix,
) -> tuple[list[set[int]], list[set[int]]]:
    """Expand decoded-readout terms into input, measurement, and constant bits."""
    input_count = correction.cols - 1
    constant = input_count + physical.cols
    frame_rows: list[set[int]] = [set() for _ in range(correction.rows)]
    for row, column in zip(correction.i, correction.j):
        frame_rows[row].symmetric_difference_update(
            [column if column < input_count else constant]
        )
    for row, column in zip(physical.i, physical.j):
        frame_rows[row].symmetric_difference_update([input_count + column])
    readout_rows = [
        {input_count + index for index in readout.measurement_indices}
        for readout in readouts
    ]
    for row, column in zip(readout_propagation.i, readout_propagation.j):
        readout_rows[row].symmetric_difference_update(
            [column if column < input_count else constant]
        )
    for row, readout in zip(logical.i, logical.j):
        frame_rows[row] ^= readout_rows[readout]
    return frame_rows, readout_rows


def validate_compiled_action(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    compiled: pb.GadgetType,
) -> None:
    """Audit an inferred contract without changing any compiled frame or readout."""
    correction, physical, readouts, resolved = _synthesize(
        gadget,
        codes,
        compiled.readouts,
        compiled.readout_propagation,
        compiled.correction_propagation,
        compiled.physical_correction,
        compiled.logical_correction,
        {},
        fixed_outputs=True,
    )
    for name, actual, expected in (
        ("correction propagation", correction, compiled.correction_propagation),
        ("physical correction", physical, compiled.physical_correction),
        ("readout propagation", readouts, compiled.readout_propagation),
    ):
        if (actual.rows, actual.cols) != (expected.rows, expected.cols) or set(
            zip(actual.i, actual.j)
        ) != set(zip(expected.i, expected.j)):
            raise ValueError(f"ACTION verification would change the compiled {name}")
    if [list(readout.measurement_indices) for readout in resolved] != [
        list(readout.measurement_indices) for readout in compiled.readouts
    ]:
        raise ValueError(
            "ACTION verification would change the compiled readout equations"
        )


def automatic_readouts(gadget: GadgetDefinition) -> list[int]:
    """Validate explicit inference requests and return their ordered readout indices."""
    automatic = []
    readout_index = 0
    for statement in flatten_body(gadget.body):
        if not isinstance(statement, ReadoutStatement):
            continue
        if statement.auto:
            if gadget.action is None:
                raise ValueError(
                    f"GADGET {gadget.name!r}: READOUT AUTO requires ACTION"
                )
            if statement.targets or statement.flip:
                raise ValueError(
                    f"GADGET {gadget.name!r}: READOUT AUTO cannot include targets or FLIP"
                )
            automatic.append(readout_index)
        readout_index += 1
    return automatic


def _complete_measurement_rank(masks: BitMatrix, variations: BitMatrix) -> BitMatrix:
    """Choose deterministic free parities without collapsing available randomness.

    Independent rows of variations may change arbitrarily. Eliminate their
    contribution from the other rows, then complete that fixed row space with
    independent measurement vectors. Avoid a square transformation matrix over
    all physical relations: only the small independent row basis is solved.
    """
    selected = EchelonForm(variations.T).pivots
    result = BitMatrix.zeros(variations.column_count, masks.column_count)
    if not selected:
        return result
    variation_rows = list(variations.rows)
    mask_rows = list(masks.rows)
    basis = EchelonForm(BitMatrix([variation_rows[index] for index in selected]))
    coefficients = []
    for row in variation_rows:
        solution = basis.transpose_solve(row)
        assert solution is not None, "selected variation rows must span all variations"
        coefficients.append(solution)
    fixed = masks ^ (
        BitMatrix(coefficients) @ BitMatrix([mask_rows[index] for index in selected])
    )
    fixed_form = EchelonForm(fixed)
    for index, source_row in enumerate(selected):
        desired = mask_rows[source_row]
        if fixed_form.transpose_solve(desired) is not None:
            missing = next(
                (
                    column
                    for column in range(masks.column_count)
                    if column not in fixed_form.pivots
                ),
                None,
            )
            if missing is None:
                break
            desired = BitVector(
                [column == missing for column in range(masks.column_count)]
            )
        selector = basis.solve(
            BitVector([position == index for position in range(len(selected))])
        )
        assert (
            selector is not None
        ), "independent variation rows must admit every right-hand side"
        delta = desired ^ mask_rows[source_row]
        for variable in selector.support:
            for column in delta.support:
                result[variable, column] = not result[variable, column]
        fixed_form = EchelonForm(
            BitMatrix(
                [
                    *list(fixed_form.matrix.rows)[: len(fixed_form.pivots)],
                    desired,
                ]
            )
        )
    return result


def _synthesize(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    readouts: Sequence[pb.GadgetType.Readout],
    readout_propagation: util_pb.BitMatrix,
    correction: util_pb.BitMatrix,
    physical: util_pb.BitMatrix,
    logical: util_pb.BitMatrix,
    propagations: Mapping[int, ResolvedPropagation],
    *,
    fixed_outputs: bool = False,
) -> tuple[
    util_pb.BitMatrix, util_pb.BitMatrix, util_pb.BitMatrix, list[pb.GadgetType.Readout]
]:
    action = _action_gadget(gadget, codes)
    inferred_readouts = automatic_readouts(gadget)
    frame_rows, readout_rows = _frame_parities(
        correction, physical, logical, readouts, readout_propagation
    )
    for statement in chain(
        flatten_body(gadget.body),
        flatten_body(gadget.body, for_simulate=True),
        flatten_body(action.body),
    ):
        if (
            isinstance(statement, Instruction)
            and statement.name.upper() in NON_CLIFFORD_INSTRUCTIONS
        ):
            raise ValueError(
                f"non-Clifford instruction {statement.name!r} is not supported with ACTION; mark the gadget "
                "(for a COMPOSE, its gadgets) with @CLIFFORD_PROXY if it prepares a magic state by rotations of pi/4, "
                "or else omit ACTION and specify PROPAGATE rules explicitly"
            )
    body = build_decomposed_body(flatten_body(gadget.body))
    ideal_body = build_decomposed_body(flatten_body(action.body))
    if ideal_body.total_measurements != len(readouts):
        raise ValueError(
            f"{ideal_body.total_measurements} logical measurements require "
            f"{ideal_body.total_measurements} READOUTs, got {len(readouts)}"
        )
    input_layout = PortColumnLayout(gadget.input_ports, codes)
    output_layout = PortColumnLayout(gadget.output_ports, codes)
    input_columns = sorted(input_layout.logical_columns)
    output_columns = sorted(output_layout.logical_columns)
    input_stabilizers, input_basis = build_port_paulis(
        gadget.input_ports, codes, body.qubit_count
    )
    _, output_basis = build_port_paulis(gadget.output_ports, codes, body.qubit_count)
    ideal_input = _logical_basis(action.input_ports)
    ideal_output = _logical_basis(action.output_ports)
    ideal_input_pairs = [(index, index + 1) for index in range(0, len(ideal_input), 2)]
    ideal_output_pairs = [
        (index, index + 1) for index in range(0, len(ideal_output), 2)
    ]
    flows = _selected_flows(gadget, body)
    relations = project_flows(flows, input_basis, output_basis, body.qubit_count)
    ideal_flows = circuit_flows(ideal_body, ideal_body.qubit_count)
    try:
        validate_input_independence(
            ideal_flows,
            [],
            ideal_input,
            ideal_output,
            [set() for _ in ideal_output],
            [{index} for index in range(ideal_body.total_measurements)],
            ideal_body.qubit_count,
            ideal_body.total_measurements,
        )
    except ValueError as error:
        raise ValueError(
            "ACTION depends on the state of undeclared qubits; "
            "reset them or declare them in INPUT"
        ) from error
    expected = project_flows(
        ideal_flows,
        ideal_input,
        ideal_output,
        ideal_body.qubit_count,
    )
    signatures = [
        [column in relation.inputs for column in input_columns]
        + [column in relation.outputs for column in output_columns]
        for relation in relations
    ]
    signature_form = EchelonForm(
        binary_matrix(signatures, len(ideal_input) + len(ideal_output))
    )
    input_count = input_layout.num_columns
    measurement_count = body.total_measurements
    width = input_count + measurement_count + 1
    constant = width - 1
    fixed_rows = set(output_columns) if fixed_outputs else set(propagations)
    free_outputs = [
        index for index, row in enumerate(output_columns) if row not in fixed_rows
    ]
    readouts_by_row: dict[int, set[int]] = {}
    for row, readout in zip(logical.i, logical.j):
        readouts_by_row.setdefault(row, set()).symmetric_difference_update([readout])

    def residual(relation: Relation) -> set[int]:
        value = set(relation.inputs)
        value.update(input_count + index for index in relation.flow.measurements)
        for column in relation.outputs - output_layout.logical_columns:
            value ^= frame_rows[column]
        if relation_sign(
            relation,
            input_basis,
            output_basis,
            input_layout.logical_qubit_columns,
            output_layout.logical_qubit_columns,
        ):
            value ^= {constant}
        return value

    check_relations = [
        combine_relations(relations, vector.support)
        for vector in null_space(
            binary_matrix(signatures, len(ideal_input) + len(ideal_output)).T
        ).rows
    ]
    check_values = [residual(relation) for relation in check_relations]
    check_form = EchelonForm(
        binary_matrix(
            [[index in value for index in range(width)] for value in check_values],
            width,
        )
    )
    check_rows = [set(row.support) for row in check_form.matrix.rows]

    def reduce_checks(value: set[int]) -> set[int]:
        result = set(value)
        for pivot, row in zip(check_form.pivots, check_rows):
            if pivot in result:
                result ^= row
        return result

    constraints: list[list[bool]] = []
    sign_constraints: list[list[bool]] = []
    right_sides: list[set[int]] = []
    for relation in expected:
        signature = [index in relation.inputs for index in range(len(ideal_input))] + [
            index in relation.outputs for index in range(len(ideal_output))
        ]
        solution = signature_form.transpose_solve(BitVector(signature))
        if solution is None:
            raise ValueError(
                "physical circuit cannot realize the declared logical channel"
            )
        value = residual(combine_relations(relations, solution.support))
        for readout in relation.flow.measurements:
            value ^= readout_rows[readout]
        if relation_sign(
            relation, ideal_input, ideal_output, ideal_input_pairs, ideal_output_pairs
        ):
            value ^= {constant}
        sign_readouts = set(relation.flow.measurements)
        for index in relation.outputs:
            row = output_columns[index]
            if row in fixed_rows:
                value ^= frame_rows[row]
                sign_readouts ^= readouts_by_row.get(row, set())
        free_coefficients = [index in relation.outputs for index in free_outputs]
        constraints.append(
            free_coefficients + [index in sign_readouts for index in inferred_readouts]
        )
        sign_constraints.append(
            free_coefficients
            + [index in sign_readouts for index in range(len(readouts))]
        )
        right_sides.append(reduce_checks(value))
    variable_count = len(free_outputs) + len(inferred_readouts)
    constraint_matrix = binary_matrix(constraints, variable_count)
    constraint_form = EchelonForm(constraint_matrix)
    sign_form = EchelonForm(
        binary_matrix(sign_constraints, len(free_outputs) + len(readouts))
    )
    ideal_frames = propagate_pauli_mechanisms(
        [(0, ideal_input[index ^ 1]) for index in range(len(ideal_input))],
        ideal_body,
        [],
        ideal_output,
    )
    preferred_columns = {}
    for column, flips in zip(input_columns, ideal_frames):
        flipped_columns = set(flips.flipped_frame_columns)
        preferred_columns[column] = [
            index in flipped_columns for index in free_outputs
        ] + [False] * len(inferred_readouts)
    for column in range(width):
        preferred = preferred_columns.get(column, [False] * variable_count)
        right_side = BitVector([column in value for value in right_sides])
        right_side ^= constraint_matrix @ BitVector(preferred)
        solution = (
            sign_form.solve(right_side)
            if column == constant
            else constraint_form.solve(right_side)
        )
        if solution is None:
            raise _propagation_error(
                "no propagation satisfies the declared logical action and READOUTs",
                propagations,
            )
        if column == constant:
            for row in solution.support:
                if row < len(free_outputs):
                    frame_rows[output_columns[free_outputs[row]]].add(column)
                else:
                    readout_index = row - len(free_outputs)
                    readout_rows[readout_index] ^= {constant}
                    for fixed_row, readout_indices in readouts_by_row.items():
                        if readout_index in readout_indices:
                            frame_rows[fixed_row] ^= {constant}
            continue
        for row in (solution ^ BitVector(preferred)).support:
            if row < len(free_outputs):
                frame_rows[output_columns[free_outputs[row]]].add(column)
            else:
                readout_index = inferred_readouts[row - len(free_outputs)]
                readout_rows[readout_index] ^= {column}
                for fixed_row, readout_indices in readouts_by_row.items():
                    if readout_index in readout_indices:
                        frame_rows[fixed_row] ^= {column}

    def measurement_masks(actual_relations: Sequence[Relation]) -> list[set[int]]:
        masks = []
        for relation in actual_relations:
            value = residual(relation)
            for column in relation.outputs & output_layout.logical_columns:
                value ^= frame_rows[column]
            masks.append(
                {
                    index - input_count
                    for index in value
                    if input_count <= index < constant  # pytestmut: skip[cmp.boundary] -- the constant column maps to measurement_count, which every consumer ignores
                }
            )
        return masks + [
            {index - input_count for index in value if input_count <= index < constant}  # pytestmut: skip[cmp.boundary] -- the constant column maps to measurement_count, which every consumer ignores
            for value in readout_rows
        ]

    if variable_count:
        freedom = null_space(constraint_matrix)
        variation_rows = []
        for relation in relations:
            readout_effect: set[int] = set()
            for column in relation.outputs & fixed_rows:
                readout_effect ^= readouts_by_row.get(column, set())
            variation_rows.append(
                [output_columns[index] in relation.outputs for index in free_outputs]
                + [index in readout_effect for index in inferred_readouts]
            )
        variation_rows.extend(
            [False] * len(free_outputs) + [index == row for index in inferred_readouts]
            for row in range(len(readouts))
        )
        # Keep parities that may reveal unspecified input state out of completion.
        unspecified = unspecified_input_parities(
            flows, input_stabilizers, input_basis, body.qubit_count
        )
        variation_rows.extend([False] * variable_count for _ in unspecified)
        variations = binary_matrix(variation_rows, variable_count) @ freedom.T
        masks = binary_matrix(
            [
                [column in mask for column in range(measurement_count)]
                for mask in measurement_masks(relations) + unspecified
            ],
            measurement_count,
        )
        completion = freedom.T @ _complete_measurement_rank(masks, variations)
        for variable, row in enumerate(completion.rows):
            delta = {input_count + column for column in row.support}
            if variable < len(free_outputs):
                frame_rows[output_columns[free_outputs[variable]]] ^= delta
            else:
                readout_index = inferred_readouts[variable - len(free_outputs)]
                readout_rows[readout_index] ^= delta
                for fixed_row, readout_indices in readouts_by_row.items():
                    if readout_index in readout_indices:
                        frame_rows[fixed_row] ^= delta

    # Audit the complete joint channel, tracing out unretained physical outcomes.
    logical_width = len(ideal_input) + len(ideal_output)
    quantum_count = logical_width // 2  # pytestmut: skip[arith.mul_div] -- a wider layout only leaves unused audit qubits
    stabilizer_columns = sorted(output_layout.generator_map)
    readout_offset = quantum_count + len(stabilizer_columns)
    frame_offset = readout_offset + len(readouts)
    expected_generators = [
        SparsePauli.z(quantum_count + index) for index in range(len(stabilizer_columns))
    ]
    for relation in expected:
        pauli = _choi(relation.inputs, relation.outputs, len(ideal_input))
        for readout in relation.flow.measurements:
            pauli *= SparsePauli.z(readout_offset + readout)
        if relation_sign(
            relation, ideal_input, ideal_output, ideal_input_pairs, ideal_output_pairs
        ):
            pauli = -pauli
        expected_generators.append(pauli)
    expected_group = PauliGroup(expected_generators)

    def frame_sign(value: set[int]) -> SparsePauli:
        sign = SparsePauli.identity()
        for column in value:
            if column < input_count:
                sign *= SparsePauli.z(frame_offset + column)
        return -sign if constant in value else sign

    def audit(
        actual_relations: Sequence[Relation],
        actual_flows: Sequence[PauliFlow],
        qubits: int,
    ) -> None:
        validate_input_independence(
            actual_flows,
            input_stabilizers,
            input_basis,
            output_basis,
            [
                {
                    index - input_count
                    for index in row
                    if input_count <= index < constant  # pytestmut: skip[cmp.boundary] -- the constant column maps to measurement_count, which every consumer ignores
                }
                for row in frame_rows
            ],
            [
                {
                    index - input_count
                    for index in row
                    if input_count <= index < constant  # pytestmut: skip[cmp.boundary] -- the constant column maps to measurement_count, which every consumer ignores
                }
                for row in readout_rows
            ],
            qubits,
            measurement_count,
        )
        corrected = []
        for relation in actual_relations:
            value = residual(relation)
            for column in relation.outputs & output_layout.logical_columns:
                value ^= frame_rows[column]
            inputs = frozenset(
                index
                for index, column in enumerate(input_columns)
                if column in relation.inputs
            )
            outputs = frozenset(
                index
                for index, column in enumerate(output_columns)
                if column in relation.outputs
            )
            pauli = _choi(inputs, outputs, len(ideal_input))
            for index, column in enumerate(stabilizer_columns):
                if column in relation.outputs:
                    pauli *= SparsePauli.z(quantum_count + index)
            corrected.append(pauli * frame_sign(value))
        masks = measurement_masks(actual_relations)
        actual_generators = []
        for vector in record_kernel(
            masks[: len(actual_relations)],
            masks[len(actual_relations) :],
            measurement_count,
        ).rows:
            pauli = SparsePauli.identity()
            for index in vector.support:
                if index < len(actual_relations):
                    pauli *= corrected[index]
                else:
                    readout = index - len(actual_relations)
                    pauli *= SparsePauli.z(readout_offset + readout)
                    pauli *= frame_sign(readout_rows[readout])
            actual_generators.append(pauli)
        if PauliGroup(actual_generators) != expected_group:
            raise _propagation_error(
                "corrected physical channel differs from ACTION "
                "(including output stabilizers and readout correlations)",
                propagations,
            )

    audit(relations, flows, body.qubit_count)
    simulation_body = build_decomposed_body(
        flatten_body(gadget.body, for_simulate=True)
    )
    if simulation_body.instructions != body.instructions or _preselect_flows(
        gadget, for_simulate=True
    ) != _preselect_flows(gadget):
        simulation_flows = _selected_flows(gadget, simulation_body, for_simulate=True)
        audit(
            project_flows(
                simulation_flows,
                input_basis,
                output_basis,
                simulation_body.qubit_count,
            ),
            simulation_flows,
            simulation_body.qubit_count,
        )

    # Keep authored R terms in logical_correction instead of flattening them into cp/pc.
    for row, readout in zip(logical.i, logical.j):
        frame_rows[row] ^= readout_rows[readout]
    resolved_readouts = [
        (
            pb.GadgetType.Readout(
                tag=readout.tag,
                metadata=readout.metadata if readout.HasField("metadata") else None,
                measurement_indices=sorted(
                    column - input_count
                    for column in readout_rows[index]
                    if input_count <= column < constant
                ),
            )
            if index in inferred_readouts
            else readout
        )
        for index, readout in enumerate(readouts)
    ]
    correction_entries = {
        (row, column if column < input_count else input_count)  # pytestmut: skip[cmp.boundary] -- the filter admits input_count only as the constant column
        for row, value in enumerate(frame_rows)
        for column in value
        if column < input_count or column == constant
    }
    physical_entries = {
        (row, column - input_count)
        for row, value in enumerate(frame_rows)
        for column in value
        if input_count <= column < constant
    }
    return (
        bitmatrix_from_sparse(
            correction_entries, rows=correction.rows, cols=correction.cols
        ),
        bitmatrix_from_sparse(physical_entries, rows=physical.rows, cols=physical.cols),
        bitmatrix_from_sparse(
            {
                (row, column if column < input_count else input_count)  # pytestmut: skip[cmp.boundary] -- the filter admits input_count only as the constant column
                for row, value in enumerate(readout_rows)
                for column in value
                if column < input_count or column == constant
            },
            rows=readout_propagation.rows,
            cols=readout_propagation.cols,
        ),
        resolved_readouts,
    )
