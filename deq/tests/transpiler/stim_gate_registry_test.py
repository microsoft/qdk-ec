"""Optional parity tests against Stim's gate registry and flow verifier."""

from __future__ import annotations

import pytest

stim = pytest.importorskip("stim")

from deqagram import (
    CombinerTarget,
    Instruction,
    PauliTarget,
    QubitTarget,
)
from deq.circuit.parser import parse
from deq.transpiler.circuits.metadata import circuit_num_measurements
from deq.transpiler.circuits.gates import (
    GATE_DATA,
    GateData,
    decompose_instruction,
    gate_data,
)


def _primitive_text(instruction: Instruction) -> str:
    return "\n".join(str(item) for item in decompose_instruction(instruction))


def _assert_flow_equivalent(source: stim.Circuit, lowered_text: str) -> None:
    lowered = stim.Circuit(lowered_text)
    assert lowered.num_measurements == source.num_measurements
    for flow in source.flow_generators():
        assert lowered.has_flow(flow), (flow, lowered_text)


def test_registry_matches_stim_main() -> None:
    expected = stim.gate_data()
    assert set(GATE_DATA) == set(expected)

    attributes = (
        "is_unitary",
        "is_noisy_gate",
        "produces_measurements",
        "is_reset",
        "is_single_qubit_gate",
        "is_two_qubit_gate",
        "takes_pauli_targets",
        "takes_measurement_record_targets",
        "num_parens_arguments_range",
    )
    for name, expected_gate in expected.items():
        actual = gate_data(name)
        assert isinstance(actual, GateData)
        assert actual.aliases == tuple(expected_gate.aliases)
        for attribute in attributes:
            assert getattr(actual, attribute) == getattr(expected_gate, attribute), (
                name,
                attribute,
            )


@pytest.mark.parametrize(
    "name",
    [
        name
        for name, metadata in sorted(stim.gate_data().items())
        if (
            (metadata.is_unitary or metadata.produces_measurements or metadata.is_reset)
            and (metadata.is_single_qubit_gate or metadata.is_two_qubit_gate)
            and not metadata.takes_pauli_targets
            and not name.startswith("HERALDED")
        )
    ],
)
def test_fixed_arity_decomposition_preserves_flows(name: str) -> None:
    metadata = stim.gate_data(name)
    arity = 2 if metadata.is_two_qubit_gate else 1
    source = stim.Circuit()
    source.append(name, range(arity))
    instruction = Instruction(
        name=name,
        targets=[QubitTarget(index) for index in range(arity)],
    )
    _assert_flow_equivalent(source, _primitive_text(instruction))


@pytest.mark.parametrize(
    "source_text",
    [
        "MPP X0*X1*X2 Z3*Z4*Z5 X2*Y4 Z3 Z3 Z4*Z5",
        "MPP X0*Z1*Y2 X3*X4 Y0*Y1*Y2*Y3*Y4",
        "MPP X0*X0 X0*!X0 X0*Y0*Z0*X1*Y1*Z1",
        "SPP X0*Y1*Z2",
        "SPP_DAG !X0*Y1*Z2",
    ],
)
def test_pauli_product_decomposition_preserves_flows(source_text: str) -> None:
    source = stim.Circuit(source_text)
    stim_instruction = source[0]
    targets = []
    for target in stim_instruction.targets_copy():
        if target.is_combiner:
            targets.append(CombinerTarget())
        else:
            targets.append(
                PauliTarget(
                    target.pauli_type,
                    target.value,
                    inverted=target.is_inverted_result_target,
                )
            )
    instruction = Instruction(
        name=stim_instruction.name,
        arguments=stim_instruction.gate_args_copy(),
        targets=targets,
    )
    _assert_flow_equivalent(source, _primitive_text(instruction))


def test_repeat_aware_measurement_count_matches_stim() -> None:
    circuit_text = """
    REPEAT 3 {
        M 0 1
        REPEAT 2 {
            MXX 0 1
            MPP X0*X1 Z2
        }
    }
    """
    assert (
        circuit_num_measurements(circuit_text)
        == stim.Circuit(circuit_text).num_measurements
    )


def _primitive_order_by_qubit(
    instructions: list[tuple[str, list[str]]],
) -> dict[str, list[tuple[str, ...]]]:
    order: dict[str, list[tuple[str, ...]]] = {}
    for name, targets in instructions:
        if name == "CX":
            for control, target in zip(targets[::2], targets[1::2]):
                qubits = [target] if control.startswith("rec") else [control, target]
                for qubit in qubits:
                    order.setdefault(qubit, []).append((name, control, target))
        else:
            for target in targets:
                order.setdefault(target.lstrip("!"), []).append((name, target))
    return order


def _stim_target_text(target: stim.GateTarget) -> str:
    if target.is_measurement_record_target:
        return f"rec[{target.value}]"
    return ("!" if target.is_inverted_result_target else "") + str(target.value)


@pytest.mark.parametrize(
    "source_text",
    [
        "SQRT_X 0 1 0",
        "C_XYZ 0 0",
        "MY 0 1 0",
        "MRX 0 0",
        "RY 0 1 0",
        "ISWAP 0 1 1 2 0 2",
        "MYY 0 1 1 2",
        "CZ rec[-1] 1 rec[-2] 0",
        "MPP X0*Y1*Z2 Z3 !Y4*X5 X0*X0 Z0 Z1 X0*X1",
        "SPP X5*Y4*!Z2 X0*X0 Y0",
        "SPP_DAG !Y0 Z0*Z1 X2",
    ],
)
def test_decomposition_matches_stim_order_on_each_qubit(source_text: str) -> None:
    prefix = "M 0 1 2\n" if "rec" in source_text else ""
    expected = [
        (operation.name, [_stim_target_text(t) for t in operation.targets_copy()])
        for operation in stim.Circuit(prefix + source_text).decomposed()
    ][1 if prefix else 0 :]
    (instruction,) = parse(f"GADGET G {{ {source_text} }}").definitions[0].body
    actual = [
        (operation.name, [str(target) for target in operation.targets])
        for operation in decompose_instruction(instruction)
    ]
    assert _primitive_order_by_qubit(actual) == _primitive_order_by_qubit(expected)


def _validation_cases(name: str, gate: GateData) -> list[str]:
    if gate.takes_pauli_targets:
        targets = "rec[-1]" if name == "OBSERVABLE_INCLUDE" else "X0*Z1" if name in {"MPP", "SPP", "SPP_DAG"} else "X0 Z1"
        pairs = [targets]
    elif name in {"DETECTOR"}:
        pairs = ["rec[-1]"]
    elif name in {"TICK", "SHIFT_COORDS"}:
        pairs = [""]
    elif gate.is_two_qubit_gate:
        pairs = ["0 1", "0 0", "!0 0", "0 1 1 2", "0 1 2 2"]
    else:
        pairs = ["0", "0 0", "!0"]
    argument_sets = [[]] + [[value] for value in (0, 0.25, 1, 1.5, -0.1, 2)]
    argument_sets += [[0.25] * count for count in (2, 3, 4, 15)]
    argument_sets += [[0.5, 0.5, 1e-7], [0.5, 0.5, 1e-6], [0.6, 0.6, 0], [0.5, 0.5, 0, 0]]
    cases = []
    for arguments in argument_sets:
        for targets in pairs:
            parens = f"({','.join(str(value) for value in arguments)})" if arguments else ""
            cases.append(f"{name}{parens} {targets}".strip())
    return cases


def test_argument_and_pair_validation_matches_stim() -> None:
    from deq.transpiler.circuits.metadata import instruction_num_measurements

    checked = 0
    for name, gate in sorted(GATE_DATA.items()):
        if name == "REPEAT":
            continue
        for text in _validation_cases(name, gate):
            prefix = "M 0\n" if "rec[" in text else ""
            try:
                stim.Circuit(prefix + text)
                stim_accepts = True
            except ValueError:
                stim_accepts = False
            try:
                instruction_num_measurements(text)
                text_accepts = True
            except ValueError:
                text_accepts = False
            assert text_accepts == stim_accepts, (text, stim_accepts)
            if "rec[" in text or not text.split()[1:]:
                continue
            try:
                (instruction,) = [
                    statement
                    for statement in parse(f"GADGET G {{\n    {text}\n}}").definitions[0].body
                    if isinstance(statement, Instruction)
                ]
                decompose_instruction(instruction)
                lowered_accepts = True
            except (SyntaxError, ValueError):
                lowered_accepts = False
            assert lowered_accepts == stim_accepts, (text, stim_accepts)
            checked += 1
    assert checked > 500
