"""Shared ideal-circuit construction preserves visible record and sign semantics."""

import pytest
from paulimer import Circuit, OutcomeCompleteSimulation, SparsePauli
from deqagram import GadgetDefinition

from deq.circuit.parser import parse
from deq.transpiler.circuits.lowering import (
    apply_decomposed_instructions,
    build_decomposed_body,
    flatten_body,
)
from deq.transpiler.circuits.faults import propagate_pauli_mechanisms
from deq.transpiler.actions.flows import circuit_flows
from deq.transpiler.jit_transpiler import checks_equivalent, derive_checks_auto
from deq.transpiler.circuits.gates import PrimitiveInstruction


def _gadget(text: str) -> GadgetDefinition:
    definition = parse(f"GADGET G {{ {text} }}").definitions[0]
    assert isinstance(definition, GadgetDefinition)
    return definition


@pytest.mark.parametrize("backend", [Circuit, lambda: OutcomeCompleteSimulation(2)])
def test_hidden_outcomes_do_not_shift_measurement_record_indices(backend):
    circuit = backend()
    existing = circuit.measure(SparsePauli.identity())
    body = build_decomposed_body(
        flatten_body(
            _gadget("R 0 MPAD 1 R 1 CX rec[-1] 0 M 0 R 0 CX rec[-2] 0 M 0").body
        )
    )
    outcomes = apply_decomposed_instructions(circuit, body.instructions)
    assert existing == 0
    assert outcomes.measurement_outcomes == (2, 4, 6)
    assert outcomes.reset_outcomes == (1, 3, 5)
    assert circuit.outcome_count == 7
    if isinstance(circuit, OutcomeCompleteSimulation):
        assert [
            circuit.outcome_shift[index] for index in outcomes.measurement_outcomes
        ] == [
            True,
            True,
            True,
        ]


@pytest.mark.parametrize(
    "prefix",
    [
        "R 0 1 M !0",
        "R 0 1 MPAD 1",
    ],
)
def test_check_discovery_uses_the_signed_feedback_bit(prefix):
    gadget = _gadget(prefix + " CX rec[-1] 1 M 1")
    checks, count = derive_checks_auto(gadget, {})
    assert count == 2
    assert checks_equivalent(
        checks, [(frozenset({0}), True), (frozenset({1}), True)], count
    )


@pytest.mark.parametrize("feedback,basis", [("CX", "Z"), ("CY", "Z"), ("CZ", "X")])
@pytest.mark.parametrize("measurement", ["M !0", "MPAD 1"])
def test_signed_feedback_survives_basis_changes_and_repeated_targets(
    feedback, basis, measurement
):
    gadget = _gadget(
        f"R 0 R{basis} 1 2 {measurement} {feedback} rec[-1] 1 rec[-1] 2 M{basis} 1 2"
    )
    checks, count = derive_checks_auto(gadget, {})
    assert count == 3
    assert checks_equivalent(
        checks,
        [
            (frozenset({0}), True),
            (frozenset({1}), True),
            (frozenset({2}), True),
        ],
        count,
    )


def test_check_discovery_with_input_virtuals_and_inverted_feedback():
    document = parse("""
        CODE Q [[2,1]] { LOGICAL X0 Z0 STABILIZER Z1 }
        GADGET G { INPUT Q 0 1 R 2 MPAD 1 CX rec[-1] 2 M 2 OUTPUT Q 0 1 }
    """)
    code, gadget = document.definitions
    checks, count = derive_checks_auto(gadget, {code.name: code})
    assert count == 4
    assert checks_equivalent(
        checks,
        [
            (frozenset({1}), True),
            (frozenset({2}), True),
            (frozenset({0, 3}), False),
        ],
        count,
    )


@pytest.mark.parametrize(
    "text",
    [
        "R 0 CX rec[-1] 0",
        "MPAD 1 R 0 CX rec[-2] 0",
        "MPAD 1 R 0 CX rec[-3] 0",
    ],
)
def test_all_analyses_reject_missing_visible_feedback_outcomes(text):
    gadget = _gadget(text)
    body = build_decomposed_body(flatten_body(gadget.body))
    consumers = [
        lambda: circuit_flows(body, body.qubit_count),
        lambda: derive_checks_auto(gadget, {}),
        lambda: propagate_pauli_mechanisms([], body, [], []),
    ]
    for consume in consumers:
        with pytest.raises(
            ValueError, match="measurement reference.*no preceding outcome"
        ):
            consume()


@pytest.mark.parametrize("backend", [Circuit, lambda: OutcomeCompleteSimulation(1)])
def test_unknown_primitive_is_rejected(backend):
    with pytest.raises(ValueError, match="unexpected primitive T"):
        apply_decomposed_instructions(backend(), [PrimitiveInstruction("T")])


@pytest.mark.parametrize("backend", [Circuit, lambda: OutcomeCompleteSimulation(1)])
def test_empty_circuit_has_no_visible_or_hidden_outcomes(backend):
    outcomes = apply_decomposed_instructions(backend(), [])
    assert outcomes.measurement_outcomes == ()
    assert outcomes.reset_outcomes == ()


def test_padding_bits_do_not_allocate_physical_qubits():
    body = build_decomposed_body(flatten_body(_gadget("MPAD 0 1").body))
    assert body.qubit_count == 0
    assert body.total_measurements == 2
    simulation = OutcomeCompleteSimulation(0)
    outcomes = apply_decomposed_instructions(simulation, body.instructions)
    assert [
        simulation.outcome_shift[index] for index in outcomes.measurement_outcomes
    ] == [False, True]


@pytest.mark.parametrize("boundary", [-1, 2])
def test_invalid_pauli_fault_boundaries_are_rejected(boundary):
    body = build_decomposed_body(flatten_body(_gadget("H 0").body))
    with pytest.raises(ValueError, match="fault boundary.*outside"):
        propagate_pauli_mechanisms([(boundary, SparsePauli.x(0))], body, [], [])
