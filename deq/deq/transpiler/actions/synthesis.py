"""Synthesize and verify copy-paste logical ACTION circuits."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from itertools import chain

from paulimer import CliffordUnitary, DensePauli, SparsePauli
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    ComposeStatement,
    ConditionalStatement,
    Definition,
    DeqFile,
    GadgetApplication,
    GadgetDefinition,
    GadgetStatement,
    InputPort,
    Instruction,
    OutputPort,
    PreselectStatement,
    RepeatBlock,
    VirtualLogicalStatement,
)

from deq.transpiler.circuits.lowering import flatten_body
from deq.transpiler.compose_builder import (
    _collect_qubit_indices_from_stmts,
    _flatten_body_all_views,
    _remap_instruction,
    bind_composed_readouts,
    compose_to_synthetic_gadget,
    validated_compose_body,
)
from deq.transpiler.jit_library_builder import (
    build_jit_library,
    build_jit_library_artifacts,
)
from deq.transpiler.code_validation import (
    port_code,
    validate_code,
    validate_gadget_ports,
)
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.actions.analysis import LogicalAction
from deq.transpiler.actions.validation import validate_compiled_action
from deq.transpiler.actions.channels import (
    analyze_instrument,
    measurement_circuit,
    preparation_circuit,
    synthesize_instrument,
)
from deq.transpiler.circuits.clifford import synthesize_clifford as synthesize_clifford
from deq.transpiler.circuits.metadata import NON_CLIFFORD_INSTRUCTIONS


class UnsupportedActionSynthesis(ValueError):
    """The inspected circuit cannot yet be emitted as a verified ACTION."""


def _unitary(
    action: LogicalAction, input_count: int, output_count: int
) -> CliffordUnitary:
    if input_count != output_count:
        raise UnsupportedActionSynthesis(
            "only unitary actions with equal input/output logical-qubit counts are supported"
        )
    if action.observable_flows or action.stabilizer_flows:
        raise UnsupportedActionSynthesis(
            "measurement and preparation action synthesis is not supported yet"
        )
    if any(flow.measurements for flow in action.mapping_flows):
        raise UnsupportedActionSynthesis(
            "the logical mapping has measurement-dependent signs"
        )
    basis = [
        operator
        for index in range(input_count)
        for operator in (SparsePauli.x(index), SparsePauli.z(index))
    ]
    mapping = action.mapping
    if len(action.mapping_flows) != len(basis) or set(mapping) != set(basis):
        raise UnsupportedActionSynthesis(
            "the logical mapping is not a complete unitary Clifford"
        )
    images = [mapping[operator] for operator in basis]
    for index, image in enumerate(images):
        if image.phase not in (1, -1) or any(
            qubit >= output_count for qubit in image.support
        ):
            raise UnsupportedActionSynthesis(
                "the logical mapping has invalid signed Pauli images"
            )
        for other_index, other in enumerate(images[:index]):
            anticommutes = index // 2 == other_index // 2
            if image.commutes_with(other) == anticommutes:
                raise UnsupportedActionSynthesis(
                    "the logical mapping does not preserve Pauli commutation"
                )
    if not input_count:
        return CliffordUnitary.identity(0)
    return CliffordUnitary.from_images(
        [DensePauli.from_sparse(image, output_count) for image in images]
    )


def _dependencies(
    definition: GadgetDefinition | ComposeDefinition,
    gadget_defs: Mapping[str, GadgetDefinition],
    compose_defs: Mapping[str, ComposeDefinition],
) -> list[GadgetDefinition | ComposeDefinition]:
    """Collect dependencies without imposing inference-only restrictions on contracts."""
    definitions: dict[str, GadgetDefinition | ComposeDefinition] = {
        **gadget_defs,
        **compose_defs,
        definition.name: definition,
    }
    ordered: list[GadgetDefinition | ComposeDefinition] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def visit(current: GadgetDefinition | ComposeDefinition) -> None:
        if current.name in visited:
            return
        if current.name in visiting:
            raise ValueError(f"circular COMPOSE reference: {current.name}")
        visiting.add(current.name)
        if isinstance(current, ComposeDefinition):

            def walk(statements: Sequence[ComposeStatement]) -> None:
                for statement in statements:
                    if isinstance(statement, RepeatBlock):
                        if statement.count:
                            walk(statement.body)
                    elif isinstance(statement, (GadgetApplication, Instruction)):
                        name = (
                            statement.gadget_name
                            if isinstance(statement, GadgetApplication)
                            else statement.name
                        )
                        if name not in definitions:
                            raise UnsupportedActionSynthesis(
                                f"{current.name}: unsupported or omitted compose instruction {name!r}"
                            )
                        visit(definitions[name])

            walk(current.body)
        visiting.remove(current.name)  # pytestmut: skip[stmt.call_remove] -- visited is checked first, so a finished name never reaches the visiting check
        visited.add(current.name)
        ordered.append(current)

    visit(definition)
    return ordered


def _verification_gadget(gadget: GadgetDefinition) -> GadgetDefinition:
    """Keep both instruction views and metadata while bounding physical labels."""
    flat = _flatten_body_all_views(gadget.body)
    labels = _collect_qubit_indices_from_stmts(flat)
    labels.update(
        qubit
        for statement in flat
        if isinstance(statement, (InputPort, OutputPort))
        for qubit in statement.qubit_indices
    )
    remapping = {label: index for index, label in enumerate(sorted(labels))}
    body: list[GadgetStatement] = []
    for statement in flat:
        if isinstance(statement, Instruction):
            body.append(_remap_instruction(statement, remapping))
        elif isinstance(statement, (InputPort, OutputPort)):
            body.append(
                replace(
                    statement,
                    qubit_indices=[
                        remapping[qubit] for qubit in statement.qubit_indices
                    ],
                )
            )
        else:
            body.append(statement)
    return replace(gadget, body=body)


def synthesize_action_circuit(
    definition: GadgetDefinition | ComposeDefinition,
    codes: Mapping[str, CodeDefinition],
    gadget_defs: Mapping[str, GadgetDefinition],
    compose_defs: Mapping[str, ComposeDefinition],
) -> list[GadgetStatement]:
    """Validate and retain an authored ACTION, or infer the compiled logical channel.

    No source definitions or files are rewritten. Validation retains explicit
    PROPAGATE constraints and child contracts. An inferred circuit is audited
    against the frames compiled without it, then compiled as the definition's
    ACTION together with its codes and dependencies. Loss analysis is disabled
    only for these in-memory verification builds, not for the authored physical
    circuit.
    """
    dependencies = _dependencies(definition, gadget_defs, compose_defs)
    for dependency in dependencies:
        owner = f"{'GADGET' if isinstance(dependency, GadgetDefinition) else 'COMPOSE'} {dependency.name!r}"
        for port in chain[InputPort | OutputPort](
            dependency.input_ports, dependency.output_ports
        ):
            port_code(port, codes, owner)
    required_codes = {
        port.code_name
        for dependency in dependencies
        for port in chain[InputPort | OutputPort](
            dependency.input_ports, dependency.output_ports
        )
    }
    selected_codes = {name: codes[name] for name in codes if name in required_codes}
    for code in selected_codes.values():
        validate_code(code)
    prepared: list[GadgetDefinition | ComposeDefinition] = []
    prepared_gadgets: dict[str, GadgetDefinition] = {}
    prepared_composes: dict[str, ComposeDefinition] = {}
    for dependency in dependencies:
        if isinstance(dependency, GadgetDefinition):
            validate_gadget_ports(dependency, selected_codes)
            dependency = _verification_gadget(dependency)
            prepared_gadgets[dependency.name] = dependency
        else:
            validated_compose_body(
                dependency,
                gadget_definitions=prepared_gadgets,
                compose_definitions=prepared_composes,
            )
            prepared_composes[dependency.name] = dependency
        prepared.append(dependency)
    baseline: list[Definition] = [*selected_codes.values(), *prepared]
    try:
        compiled = build_jit_library_artifacts(
            DeqFile(definitions=baseline), loss_model=NoLossModel()
        )
    except ValueError as error:
        raise UnsupportedActionSynthesis(
            f"definition validation failed: {error}"
        ) from error
    if definition.action is not None:
        return deepcopy(definition.action)

    for dependency in prepared:
        if not isinstance(dependency, GadgetDefinition):
            continue
        for for_simulate in (False, True):
            for statement in flatten_body(dependency.body, for_simulate=for_simulate):
                if isinstance(statement, PreselectStatement):
                    raise UnsupportedActionSynthesis(
                        f"{dependency.name}: PRESELECT inference requires an authored ACTION"
                    )
                if (
                    isinstance(statement, Instruction)
                    and statement.name.upper() in NON_CLIFFORD_INSTRUCTIONS
                ):
                    raise UnsupportedActionSynthesis(
                        f"{dependency.name}: non-Clifford dephasing analysis cannot be emitted as an exact ACTION"
                    )
                if dependency.name == definition.name and isinstance(
                    statement, (VirtualLogicalStatement, ConditionalStatement)
                ):
                    raise UnsupportedActionSynthesis(
                        f"{dependency.name}: migrate VIRTUAL/CONDITIONAL to PROPAGATE before adding ACTION"
                    )

    effective = compiled.gadget_artifacts_by_name[definition.name].jit_type.base
    if isinstance(definition, GadgetDefinition):
        physical = prepared_gadgets[definition.name]
    else:
        physical = compose_to_synthetic_gadget(
            prepared_composes[definition.name],
            prepared_gadgets,
            prepared_composes,
            selected_codes,
        )
    physical = replace(physical, body=list(physical.body))
    bind_composed_readouts(
        physical,
        selected_codes,
        readouts=effective.readouts,
        readout_propagation=effective.readout_propagation,
    )
    try:
        target, action = analyze_instrument(physical, selected_codes, effective)
    except ValueError as error:
        raise UnsupportedActionSynthesis(str(error)) from error
    inputs: list[InputPort] = []
    outputs: list[OutputPort] = []
    input_count = output_count = 0
    for input_port in definition.input_ports:
        count = codes[input_port.code_name].k
        inputs.append(
            InputPort(
                input_port.code_name, list(range(input_count, input_count + count))
            )
        )
        input_count += count
    for output_port in definition.output_ports:
        count = codes[output_port.code_name].k
        outputs.append(
            OutputPort(
                output_port.code_name, list(range(output_count, output_count + count))
            )
        )
        output_count += count
    operations = measurement_circuit(target)
    if operations is None:
        operations = preparation_circuit(target)
    if operations is None and not target.readout_count:
        try:
            unitary = _unitary(action, input_count, output_count)
        except UnsupportedActionSynthesis:
            unitary = None
        if unitary is not None:
            operations = synthesize_clifford(unitary)
    if operations is None:
        operations, retained = synthesize_instrument(target)
        outputs = [
            replace(
                port, qubit_indices=[retained[index] for index in port.qubit_indices]
            )
            for port in outputs
        ]
    circuit: list[GadgetStatement] = [*inputs, *operations, *outputs]
    try:
        validate_compiled_action(
            replace(physical, action=circuit), selected_codes, effective
        )
    except ValueError as error:
        raise UnsupportedActionSynthesis(
            f"the inferred ACTION does not match the compiled frame convention: {error}"
        ) from error
    verification_definitions: list[Definition] = [*selected_codes.values()]
    # The emitted ACTION supersedes @REPROPAGATE, which cannot be combined with it.
    verification_definitions.extend(
        (
            replace(
                dependency,
                action=circuit,
                decorators=[
                    decorator
                    for decorator in dependency.decorators
                    if decorator.name != "REPROPAGATE"
                ],
            )
            if dependency.name == definition.name
            else dependency
        )
        for dependency in prepared
    )
    try:
        build_jit_library(
            DeqFile(definitions=verification_definitions), loss_model=NoLossModel()
        )
    except ValueError as error:
        raise UnsupportedActionSynthesis(
            f"the synthesized ACTION did not pass validation: {error}"
        ) from error
    return circuit
