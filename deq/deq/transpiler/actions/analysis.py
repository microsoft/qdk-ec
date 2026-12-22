"""Code-relative Pauli action of the decode-visible physical circuit.

This is circuit inspection, not ACTION verification or decoder construction.
Degrees of freedom not fixed by the input code have unspecified initial states.
In particular, scratch qubits are not assumed to start in |0>; any required
initialization must be explicit. Signed relations retain their
physical-measurement parity.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
import warnings

from binar import EchelonForm
from paulimer import PauliGroup, SparsePauli
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    ComposeStatement,
    ConditionalCorrection,
    ConditionalStatement,
    GadgetApplication,
    GadgetDefinition,
    GadgetStatement,
    InputPort,
    Instruction,
    OutputPort,
    QubitTarget,
    RepeatBlock,
    VirtualLogicalStatement,
)

from deq.transpiler.circuits.lowering import (
    DecomposedBody,
    build_decomposed_body,
    flatten_body,
)
from deq.transpiler.code_validation import (
    MissingDefinitionError,
    port_code,
    validate_code,
    validate_gadget_ports,
)
from deq.transpiler.compose_builder import (
    _collect_qubit_indices_from_stmts,
    _flatten_compose_apps_with_bindings,
    _remap_instruction,
    expand_compose_circuit,
    validated_compose_body,
)
from deq.transpiler.circuits.faults import build_port_paulis
from deq.transpiler.jit_noise_builder import (
    _resolve_logical_target_to_columns,
)
from deq.transpiler.jit_transpiler import PortColumnLayout
from deq.transpiler.actions.flows import (
    binary_matrix,
    circuit_flows,
    logical_representative,
    project_flows,
    relation_sign,
)
from deq.transpiler.circuits.metadata import (
    ANNOTATION_INSTRUCTIONS,
    NON_CLIFFORD_INSTRUCTIONS,
    NOISE_INSTRUCTIONS_ALL,
)
from deq.transpiler.circuits.gates import PrimitiveInstruction, gate_data


@dataclass(frozen=True)
class LogicalPauliFlow:
    """``input_pauli -> (-1)**parity(measurements) * output_pauli``.

    Qubit indices are concatenated declared logical indices on each side.
    Measurement indices count the decode-visible circuit's physical records,
    including MPAD, but excluding hidden reset and dephasing outcomes.
    """

    input_pauli: SparsePauli
    output_pauli: SparsePauli
    measurements: tuple[int, ...] = ()


@dataclass(frozen=True)
class LogicalAction:
    """Native logical result with explicit outcome-dependent signs.

    ``mapping``, ``observables``, and ``stabilizers`` give the fixed Pauli
    factors. Their associated flows must also be consulted for branch parities;
    evaluating only the fixed factors is not a choice of a valid sample.
    """

    #: Input-to-output logical relations not implied by the other categories, e.g. X -> Z.
    mapping_flows: tuple[LogicalPauliFlow, ...]
    #: Input logical observables recorded by measurements, e.g. Z -> (-1)^m I.
    observable_flows: tuple[LogicalPauliFlow, ...]
    #: Output logical-state constraints, possibly outcome-dependent, e.g. I -> -Z.
    stabilizer_flows: tuple[LogicalPauliFlow, ...]
    #: Measurement-only parity constraints, e.g. I -> (-1)^(m0 XOR m1) I.
    measurement_checks: tuple[LogicalPauliFlow, ...]
    location_count: int
    applications: tuple[str, ...] = ()

    @property
    def mapping(self) -> dict[SparsePauli, SparsePauli]:
        return {flow.input_pauli: flow.output_pauli for flow in self.mapping_flows}

    @property
    def observables(self) -> PauliGroup:
        """Transfer each output's scalar sign to its measured input observable."""
        for flow in self.observable_flows:
            if flow.output_pauli.weight or flow.output_pauli.phase not in (1, -1):
                raise ValueError("observable flows require output_pauli to be +I or -I")
        return PauliGroup(
            flow.input_pauli * flow.output_pauli for flow in self.observable_flows
        )

    @property
    def stabilizers(self) -> PauliGroup:
        """Return output constraints whose input factor is exactly positive identity."""
        for flow in self.stabilizer_flows:
            if flow.input_pauli.weight or flow.input_pauli.phase != 1:
                raise ValueError("stabilizer flows require input_pauli to be +I")
        return PauliGroup(flow.output_pauli for flow in self.stabilizer_flows)


def _multiply(left: LogicalPauliFlow, right: LogicalPauliFlow) -> LogicalPauliFlow:
    input_pauli = left.input_pauli * right.input_pauli
    output_pauli = left.output_pauli * right.output_pauli
    phase = output_pauli.phase / input_pauli.phase
    if phase not in (1, -1):
        raise ValueError("logical action has a non-Hermitian relative phase")
    return LogicalPauliFlow(
        abs(input_pauli),
        -abs(output_pauli) if phase == -1 else abs(output_pauli),
        tuple(sorted(set(left.measurements) ^ set(right.measurements))),
    )


def _bits(flow: LogicalPauliFlow, input_count: int, output_count: int) -> int:
    bits = 0
    for pauli, offset in ((flow.input_pauli, 0), (flow.output_pauli, 2 * input_count)):
        for qubit in pauli.support:
            if pauli[qubit] in ("X", "Y"):
                bits |= 1 << (offset + 2 * qubit)
            if pauli[qubit] in ("Z", "Y"):
                bits |= 1 << (offset + 2 * qubit + 1)
    for measurement in flow.measurements:
        bits |= 1 << (2 * (input_count + output_count) + measurement)
    return bits


def _echelon(
    flows: Sequence[LogicalPauliFlow],
    columns: Sequence[int],
    input_count: int,
    output_count: int,
) -> list[LogicalPauliFlow]:
    if not flows:
        return []
    bits = [_bits(flow, input_count, output_count) for flow in flows]
    echelon = EchelonForm(
        binary_matrix(
            [[bool(support & (1 << column)) for column in columns] for support in bits],
            len(columns),
        )
    )
    result = []
    for coefficients, support in zip(echelon.transform.rows, echelon.matrix.rows):
        row = LogicalPauliFlow(SparsePauli.identity(), SparsePauli.identity())
        for index in coefficients.support:
            row = _multiply(row, flows[index])
        if any(support):
            result.append(row)
        elif row.output_pauli.phase == -1:
            raise ValueError(
                "inconsistent signed logical relations or input stabilizers"
            )
    return result


def _split_relations(
    flows: Sequence[LogicalPauliFlow],
    input_count: int,
    output_count: int,
    measurement_count: int,
    location_count: int,
) -> LogicalAction:
    input_columns = list(range(2 * input_count))
    output_columns = list(range(2 * input_count, 2 * (input_count + output_count)))
    record_columns = list(
        range(
            2 * (input_count + output_count),
            2 * (input_count + output_count) + measurement_count,
        )
    )
    input_first = _echelon(
        flows,
        input_columns + output_columns + record_columns,
        input_count,
        output_count,
    )
    output_first = _echelon(
        flows,
        output_columns + input_columns + record_columns,
        input_count,
        output_count,
    )
    observables = [
        flow
        for flow in output_first
        if flow.input_pauli.weight and not flow.output_pauli.weight
    ]
    stabilizers = [
        flow
        for flow in input_first
        if not flow.input_pauli.weight and flow.output_pauli.weight
    ]
    checks = [
        flow
        for flow in input_first
        if not flow.input_pauli.weight and not flow.output_pauli.weight
    ]

    remaining = list(flows)
    for basis in observables + stabilizers + checks:
        support = _bits(basis, input_count, output_count)
        pivot = support & -support
        remaining = [
            (
                _multiply(flow, basis)
                if _bits(flow, input_count, output_count) & pivot
                else flow
            )
            for flow in remaining
        ]
    mappings = _echelon(
        remaining,
        input_columns + output_columns + record_columns,
        input_count,
        output_count,
    )
    return LogicalAction(
        tuple(mappings),
        tuple(observables),
        tuple(stabilizers),
        tuple(checks),
        location_count,
    )


def _virtual_instructions(
    statements: Sequence[GadgetStatement],
    ports: list[OutputPort],
    codes: dict[str, CodeDefinition],
    num_qubits: int,
) -> list[Instruction]:
    if not any(
        isinstance(statement, VirtualLogicalStatement) for statement in statements
    ):
        return []
    layout = PortColumnLayout(ports, codes)
    _, basis = build_port_paulis(ports, codes, num_qubits)
    conjugate_columns = {
        column: conjugate
        for x_column, z_column in layout.logical_qubit_columns
        for column, conjugate in ((x_column, z_column), (z_column, x_column))
    }
    result = []
    for statement in statements:
        if not isinstance(statement, VirtualLogicalStatement):
            continue
        for target in statement.targets:
            if target.index < 0:
                raise ValueError(f"VIRTUAL {target} logical index is out of range")
            for column in _resolve_logical_target_to_columns(
                target, ports, codes, "OUT"
            ):
                observable = basis[conjugate_columns[column]]
                for qubit in observable.support:
                    result.append(
                        Instruction(observable[qubit], targets=[QubitTarget(qubit)])
                    )
    return result


def gadget_action(
    gdef: GadgetDefinition, all_code_defs: Mapping[str, CodeDefinition]
) -> LogicalAction:
    """Analyze the physical circuit, not its ACTION/PROPAGATE declarations.

    Legacy omissions are intentional: record-controlled gates and CONDITIONAL
    are warned about and ignored; only top-level VIRTUAL is applied.
    Non-Clifford instructions use conservative dephasing, not exact rotations.
    """
    inputs, outputs = gdef.input_ports, gdef.output_ports
    if not inputs and not outputs:
        raise ValueError(f"GADGET {gdef.name!r} has neither INPUT nor OUTPUT ports")
    validate_gadget_ports(gdef, all_code_defs)
    for name in {
        port.code_name for port in chain[InputPort | OutputPort](inputs, outputs)
    }:
        validate_code(all_code_defs[name])
    flat = flatten_body(gdef.body)
    for statement in flat:
        if isinstance(statement, ConditionalStatement):
            warnings.warn(
                f"{gdef.name}: CONDITIONAL is omitted by logical-action", stacklevel=2
            )
    top_level_ids = {id(statement) for statement in gdef.body}
    if any(
        isinstance(statement, VirtualLogicalStatement)
        for statement in flat
        if id(statement) not in top_level_ids
    ):
        warnings.warn(
            f"{gdef.name}: nested VIRTUAL is omitted by logical-action", stacklevel=2
        )
    instructions = [
        statement
        for statement in flat
        if isinstance(statement, Instruction)
        and statement.name.upper()
        not in NOISE_INSTRUCTIONS_ALL | ANNOTATION_INSTRUCTIONS
    ]
    if any(
        statement.name.upper() in NON_CLIFFORD_INSTRUCTIONS
        for statement in instructions
    ):
        warnings.warn(
            f"{gdef.name}: non-Clifford instructions use conservative dephasing, not exact rotation semantics",
            stacklevel=2,
        )
    labels = _collect_qubit_indices_from_stmts(instructions)
    labels.update(
        qubit
        for port in chain[InputPort | OutputPort](inputs, outputs)
        for qubit in port.qubit_indices
    )
    remapping = {label: index for index, label in enumerate(sorted(labels))}
    dense_inputs = [
        replace(port, qubit_indices=[remapping[q] for q in port.qubit_indices])
        for port in inputs
    ]
    dense_outputs = [
        replace(port, qubit_indices=[remapping[q] for q in port.qubit_indices])
        for port in outputs
    ]
    # Without its decorator, a @CLIFFORD_PROXY rotation is dephased, not replaced by its proxy.
    dense_instructions = [
        replace(_remap_instruction(statement, remapping), decorators=[])
        for statement in instructions
    ]
    dense_instructions.extend(
        _virtual_instructions(
            gdef.body, dense_outputs, dict(all_code_defs), len(labels)
        )
    )
    body = build_decomposed_body(
        [
            *dense_inputs,
            *dense_instructions,
            *dense_outputs,
        ]
    )
    primitives = []
    locations = 0
    for instruction in body.instructions:
        if any(target.is_sweep_bit_target for target in instruction.targets):
            raise ValueError("logical-action does not support sweep-bit controls")
        if instruction.name == "CX":
            for index in range(0, len(instruction.targets), 2):
                targets = instruction.targets[index : index + 2]
                if targets[0].is_measurement_record_target:
                    warnings.warn(
                        f"{gdef.name}: measurement-record-controlled CX is omitted by logical-action",
                        stacklevel=2,
                    )
                    continue
                primitives.append(PrimitiveInstruction("CX", targets))
                locations += 1
        else:
            primitives.append(instruction)
            if instruction.name != "MPAD":
                locations += len(instruction.targets)
    body = replace(body, instructions=tuple(primitives))
    return _analyze(body, dense_inputs, dense_outputs, dict(all_code_defs), locations)


def _analyze(
    body: DecomposedBody,
    inputs: list[InputPort],
    outputs: list[OutputPort],
    codes: dict[str, CodeDefinition],
    locations: int,
) -> LogicalAction:
    input_layout = PortColumnLayout(inputs, codes)
    output_layout = PortColumnLayout(outputs, codes)
    _, input_basis = build_port_paulis(inputs, codes, body.qubit_count)
    _, all_output_basis = build_port_paulis(outputs, codes, body.qubit_count)
    output_basis = [
        all_output_basis[index] for index in sorted(output_layout.logical_columns)
    ]
    input_coordinates = [SparsePauli.identity() for _ in input_basis]
    for logical, (x_column, z_column) in enumerate(input_layout.logical_qubit_columns):
        input_coordinates[x_column] = SparsePauli.x(logical)
        input_coordinates[z_column] = SparsePauli.z(logical)
    output_coordinates = [
        operator
        for logical in range(len(output_basis) // 2)  # pytestmut: skip[arith.mul_div] -- coordinates are indexed by output column, so surplus entries are never read
        for operator in (SparsePauli.x(logical), SparsePauli.z(logical))
    ]
    output_pairs = [(index, index + 1) for index in range(0, len(output_basis), 2)]
    flows = []
    for relation in project_flows(
        circuit_flows(body, body.qubit_count),
        input_basis,
        output_basis,
        body.qubit_count,
    ):
        input_pauli = logical_representative(
            relation.inputs, input_coordinates, input_layout.logical_qubit_columns
        )
        output_pauli = logical_representative(
            relation.outputs, output_coordinates, output_pairs
        )
        if relation_sign(
            relation,
            input_basis,
            output_basis,
            input_layout.logical_qubit_columns,
            output_pairs,
        ):
            output_pauli = -output_pauli
        flows.append(
            LogicalPauliFlow(input_pauli, output_pauli, relation.flow.measurements)
        )
    return _split_relations(
        flows,
        len(input_layout.logical_qubit_columns),
        len(output_pairs),
        body.total_measurements,
        locations,
    )


def compose_action(
    compose: ComposeDefinition,
    all_code_defs: Mapping[str, CodeDefinition],
    gadget_defs: Mapping[str, GadgetDefinition],
    compose_defs: Mapping[str, ComposeDefinition],
) -> LogicalAction:
    """Analyze one inlined physical circuit, omitting child frame declarations."""
    known_names = set(gadget_defs) | set(compose_defs)
    applications: list[str] = []
    checked_codes: set[str] = set()

    def check_codes(definition: GadgetDefinition | ComposeDefinition) -> None:
        owner = f"{'GADGET' if isinstance(definition, GadgetDefinition) else 'COMPOSE'} {definition.name!r}"
        for port in chain[InputPort | OutputPort](
            definition.input_ports, definition.output_ports
        ):
            code = port_code(port, all_code_defs, owner)
            if code.name not in checked_codes:
                validate_code(code)
                checked_codes.add(code.name)

    def visit(definition: ComposeDefinition, ancestors: tuple[str, ...]) -> None:
        if definition.name in ancestors:
            raise ValueError(
                "circular COMPOSE reference: "
                + " -> ".join((*ancestors, definition.name))
            )
        check_codes(definition)

        def check(statements: Sequence[ComposeStatement]) -> list[ComposeStatement]:
            retained: list[ComposeStatement] = []
            for statement in statements:
                if isinstance(statement, RepeatBlock):
                    retained.append(replace(statement, body=check(statement.body)))
                    continue
                elif isinstance(statement, GadgetApplication):
                    if statement.gadget_name not in known_names:
                        raise MissingDefinitionError(
                            f"missing gadget {statement.gadget_name!r}"
                        )
                elif (
                    isinstance(statement, Instruction)
                    and statement.name not in known_names
                ):
                    if statement.name.upper() not in NON_CLIFFORD_INSTRUCTIONS:
                        try:
                            gate_data(statement.name)
                        except IndexError as error:
                            raise MissingDefinitionError(
                                f"missing gadget {statement.name!r}"
                            ) from error
                    warnings.warn(
                        f"{definition.name}: compose {statement.name} correction is omitted by logical-action",
                        stacklevel=3,
                    )
                    continue
                elif isinstance(statement, ConditionalCorrection):
                    warnings.warn(
                        f"{definition.name}: compose CONDITIONAL is omitted by logical-action",
                        stacklevel=3,
                    )
                    continue
                retained.append(statement)
            return retained

        filtered = replace(definition, body=check(definition.body))
        for name, _, _ in _flatten_compose_apps_with_bindings(
            definition.body, known_names
        ):
            if name in compose_defs:
                visit(compose_defs[name], (*ancestors, definition.name))
            else:
                applications.append(name)
                validate_gadget_ports(gadget_defs[name], all_code_defs)
                check_codes(gadget_defs[name])
                if any(
                    isinstance(
                        statement, (VirtualLogicalStatement, ConditionalStatement)
                    )
                    for statement in flatten_body(gadget_defs[name].body)
                ):
                    warnings.warn(
                        f"{definition.name}: child {name} VIRTUAL/CONDITIONAL is omitted by logical-action",
                        stacklevel=3,
                    )
        validated_compose_body(
            filtered, gadget_definitions=gadget_defs, compose_definitions=compose_defs
        )

    visit(compose, ())
    inputs, circuit, outputs = expand_compose_circuit(
        compose, gadget_defs, compose_defs, known_names, all_code_defs
    )
    synthetic = GadgetDefinition(compose.name, body=[*inputs, *circuit, *outputs])
    return replace(
        gadget_action(synthetic, all_code_defs), applications=tuple(applications)
    )
