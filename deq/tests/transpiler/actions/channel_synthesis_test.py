"""Executable evidence for general Clifford quantum/readout channel synthesis.

These tests distinguish observable equality from equality of the complete
instrument, and verify production synthesis using independent dense outcome
sectors and generated ACTION acceptance. Seeded numerical comparisons are not
a formal completeness proof.
"""

from dataclasses import replace
from itertools import product
from pathlib import Path
import random

import numpy as np
import pytest
from paulimer import PauliGroup, SparsePauli
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    DeqFile,
    GadgetDefinition,
    Instruction,
)

from deq.circuit.parser import parse, parse_file
from deq.transpiler.circuits.lowering import build_decomposed_body, flatten_body
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.actions.channels import (
    InstrumentChoi,
    measurement_circuit,
    preparation_circuit,
    synthesize_instrument,
)
from deq.transpiler.actions.synthesis import synthesize_action_circuit
from deq.transpiler.loss.model_none import NoLossModel
from tests.transpiler.actions.channel_reference import (
    candidate_gadget,
    choi_matrix,
    dense_instrument,
    instrument_choi,
    pauli_matrix,
)


def _source(
    circuit: str,
    inputs: int,
    outputs: tuple[int, ...],
    readouts: tuple[tuple[tuple[int, ...], bool], ...],
) -> tuple[GadgetDefinition, dict[str, CodeDefinition]]:
    source = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\nGADGET G {\n"
    source += "\n".join(f"INPUT Q {index}" for index in range(inputs)) + "\n"
    source += circuit + "\n"
    for parity, flip in readouts:
        source += "READOUT " + (" ".join(f"M{index}" for index in parity) or "_")
        source += " FLIP\n" if flip else "\n"
    source += "\n".join(f"OUTPUT Q {index}" for index in outputs) + "\n}"
    code, gadget = parse(source).definitions
    assert isinstance(code, CodeDefinition) and isinstance(gadget, GadgetDefinition)
    return gadget, {code.name: code}


def _audit(gadget, codes, action):
    """Compile the gadget with the contract, as the library builder does."""
    build_jit_library(
        DeqFile(definitions=[*codes.values(), replace(gadget, action=action)]),
        loss_model=NoLossModel(),
    )


CASES = [
    ("identity", "", 1, (0,), ()),
    ("signed-y", "S_DAG 0", 1, (0,), ()),
    ("measure-x", "MX 0", 1, (), (((0,), False),)),
    ("measure-minus-y", "MY !0", 1, (), (((0,), False),)),
    ("nondestructive-z", "M 0", 1, (0,), (((0,), False),)),
    ("nondestructive-y", "MY !0", 1, (0,), (((0,), False),)),
    ("reset", "R 0", 1, (0,), ()),
    ("reset-after-readout", "MR 0", 1, (0,), (((0,), False),)),
    ("measure-then-change-output", "M 0 H 0", 1, (0,), (((0,), False),)),
    ("hidden-dephasing", "M 0", 1, (0,), ()),
    ("discard", "", 1, (), ()),
    ("prepare-one", "R 0 X 0", 0, (0,), ()),
    ("prepare-minus-y", "RY 0 Z 0", 0, (0,), ()),
    ("maximally-mixed", "RX 0 M 0", 0, (0,), ()),
    ("fair-bit", "RX 0 M 0", 0, (), (((0,), False),)),
    ("constant-zero-one", "MPAD 0 1", 0, (), (((0,), False), ((1,), False))),
    ("empty-parity-flip", "", 0, (), (((), False), ((), True))),
    ("duplicate-bit", "RX 0 M 0", 0, (), (((0,), False), ((0,), False))),
    ("complementary-bits", "RX 0 M 0", 0, (), (((0,), False), ((0,), True))),
    ("independent-bits", "RX 0 M 0 RX 0 M 0", 0, (), (((0,), False), ((1,), False))),
    ("reordered-readouts", "M 0 MX 0", 1, (), (((1,), False), ((0,), False))),
    ("incompatible-sequence", "M 0 MX 0", 1, (0,), (((0,), False), ((1,), False))),
    ("readout-xor", "M 0 MX 0", 1, (0,), (((0, 1), False),)),
    ("reset-between-feedback", "M 0 R 0 CX rec[-1] 0", 1, (0,), (((0,), False),)),
    ("xor-feedback", "M 0 MX 0 CX rec[-1] 0 CX rec[-2] 0", 1, (0,), (((0, 1), True),)),
    (
        "four-correlated-readouts",
        "RX 0 M 0 RX 0 M 0",
        0,
        (),
        (((0,), False), ((1,), False), ((0, 1), False), ((0,), True)),
    ),
    ("duplicated-terms-cancel", "M 0", 1, (0,), (((0, 0), False),)),
    ("pauli-feedback", "M 0 CX rec[-1] 0", 1, (0,), (((0,), False),)),
    ("negative-feedback", "M !0 CX rec[-1] 0", 1, (0,), (((0,), False),)),
    ("hidden-feedback", "RX 1 M 1 CZ rec[-1] 0", 1, (0,), ()),
    ("heralded-pauli", "RX 1 M 1 CY rec[-1] 0", 1, (0,), (((0,), True),)),
    ("pad-feedback", "MPAD 1 CX rec[-1] 0", 1, (0,), (((0,), False),)),
    ("joint-zz", "MPP Z0*Z1", 2, (0, 1), (((0,), False),)),
    ("individual-z-parity-only", "M 0 1", 2, (0, 1), (((0, 1), False),)),
    ("joint-xy-destructive", "MPP X0*Y1", 2, (), (((0,), True),)),
    ("bell-preparation", "RX 0 R 1 CX 0 1", 0, (0, 1), ()),
    ("teleportation", "R 1 CX 0 1 MX 0", 1, (1,), (((0,), False),)),
    (
        "corrected-teleportation",
        "R 1 CX 0 1 MX 0 CZ rec[-1] 1",
        1,
        (1,),
        (((0,), False),),
    ),
]


@pytest.mark.parametrize(
    "name,circuit,inputs,outputs,readouts", CASES, ids=[case[0] for case in CASES]
)
def test_synthesized_instrument_matches_every_dense_choi_sector(
    name, circuit, inputs, outputs, readouts
):
    gadget, codes = _source(circuit, inputs, outputs, readouts)
    target = instrument_choi(gadget, codes)
    source_instructions = [
        statement
        for statement in flatten_body(gadget.body)
        if isinstance(statement, Instruction)
    ]
    expected = dense_instrument(source_instructions, inputs, outputs, readouts)
    np.testing.assert_allclose(
        choi_matrix(target), expected, atol=2e-10, rtol=0, err_msg=name
    )
    synthesized, quantum_outputs = synthesize_instrument(target)
    assert build_decomposed_body(synthesized).total_measurements == len(readouts)
    actual = dense_instrument(synthesized, inputs, quantum_outputs)
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=0, err_msg=name)
    assert np.isclose(np.trace(actual), 1)
    emitted = synthesize_action_circuit(gadget, codes, {gadget.name: gadget}, {})
    candidate = GadgetDefinition("Candidate", body=emitted)
    emitted_instructions = [
        statement for statement in emitted if isinstance(statement, Instruction)
    ]
    emitted_outputs = tuple(
        qubit for port in candidate.output_ports for qubit in port.qubit_indices
    )
    compiled = (
        build_jit_library(
            DeqFile(definitions=[*codes.values(), gadget]), loss_model=NoLossModel()
        )
        .gadget_types[0]
        .base
    )
    resolved_readouts = [
        (
            tuple(readout.measurement_indices),
            (row, compiled.readout_propagation.cols - 1)
            in set(zip(compiled.readout_propagation.i, compiled.readout_propagation.j)),
        )
        for row, readout in enumerate(compiled.readouts)
    ]
    corrections = []
    for row in range(compiled.correction_propagation.rows):
        parity = {
            column
            for index, column in zip(
                compiled.physical_correction.i, compiled.physical_correction.j
            )
            if index == row
        }
        flip = (row, compiled.correction_propagation.cols - 1) in set(
            zip(compiled.correction_propagation.i, compiled.correction_propagation.j)
        )
        for index, readout in zip(
            compiled.logical_correction.i, compiled.logical_correction.j
        ):
            if index == row:
                terms, sign = resolved_readouts[readout]
                parity ^= set(terms)
                flip ^= sign
        corrections.append(
            (
                "Z" if row % 2 == 0 else "X",
                outputs[row // 2],
                tuple(sorted(parity)),
                flip,
            )
        )
    effective = dense_instrument(
        source_instructions,
        inputs,
        outputs,
        resolved_readouts,
        corrections=corrections,
    )
    np.testing.assert_allclose(
        dense_instrument(emitted_instructions, inputs, emitted_outputs),
        effective,
        atol=2e-10,
        rtol=0,
        err_msg=name,
    )


@pytest.mark.parametrize(
    "name,circuit,inputs,outputs,readouts", CASES, ids=[case[0] for case in CASES]
)
def test_generated_action_passes_existing_full_contract_validation(
    name, circuit, inputs, outputs, readouts
):
    gadget, codes = _source(circuit, inputs, outputs, readouts)
    circuit = synthesize_action_circuit(gadget, codes, {gadget.name: gadget}, {})
    library = build_jit_library(
        DeqFile(definitions=[*codes.values(), replace(gadget, action=circuit)]),
        loss_model=NoLossModel(),
    )
    assert len(library.gadget_types[0].base.readouts) == len(readouts), name


def test_same_readout_observable_does_not_imply_same_retained_channel():
    joint, codes = _source("MPP Z0*Z1", 2, (0, 1), (((0,), False),))
    individual, _ = _source("M 0 1", 2, (0, 1), (((0, 1), False),))
    joint_target = instrument_choi(joint, codes)
    individual_target = instrument_choi(individual, codes)
    assert PauliGroup(joint_target.generators) != PauliGroup(
        individual_target.generators
    )
    assert not np.allclose(choi_matrix(joint_target), choi_matrix(individual_target))
    wrong_action = candidate_gadget(joint, codes, joint_target)
    with pytest.raises(ValueError, match="ACTION"):
        _audit(individual, codes, wrong_action.body)


def test_same_unconditional_channel_does_not_imply_same_instrument():
    measure, codes = _source("M 0", 1, (0,), (((0,), False),))
    randomize, _ = _source("RX 1 M 1 CZ rec[-1] 0", 1, (0,), (((0,), False),))
    measured = choi_matrix(instrument_choi(measure, codes)).reshape(4, 2, 4, 2)
    randomized = choi_matrix(instrument_choi(randomize, codes)).reshape(4, 2, 4, 2)
    np.testing.assert_allclose(
        np.trace(measured, axis1=1, axis2=3),
        np.trace(randomized, axis1=1, axis2=3),
        atol=1e-12,
    )
    assert not np.allclose(measured, randomized)


def test_conditional_cliffords_can_leave_the_mixed_stabilizer_channel_class():
    zero = np.diag([1, 0]).astype(complex)
    one = np.diag([0, 1]).astype(complex)
    plus = np.ones((2, 2), dtype=complex) / 2
    conditional_h = (np.kron(zero, zero) + np.kron(plus, one)) / 2
    deterministic_paulis = []
    for characters in product("IXYZ", repeat=2):
        pauli = SparsePauli("".join(characters))
        expectation = np.trace(conditional_h @ pauli_matrix(pauli, 2)).real
        if abs(expectation) > 1 - 1e-12:
            deterministic_paulis.append(-pauli if expectation < 0 else pauli)
    assert PauliGroup(deterministic_paulis).binary_rank == 0
    assert not np.allclose(conditional_h, np.eye(4) / 4)


@pytest.mark.parametrize("mutant", ["record-sign", "record-order", "correlation"])
def test_wrong_classical_labeling_is_detectable_even_without_quantum_outputs(mutant):
    correct = (((0,), False), ((1,), False))
    changed = {
        "record-sign": (((0,), True), ((1,), False)),
        "record-order": (((1,), False), ((0,), False)),
        "correlation": (((0,), False), ((0,), False)),
    }[mutant]
    source, codes = _source("M 0 1", 2, (), correct)
    wrong, _ = _source("M 0 1", 2, (), changed)
    assert not np.allclose(
        choi_matrix(instrument_choi(source, codes)),
        choi_matrix(instrument_choi(wrong, codes)),
    )


@pytest.mark.parametrize("seed", range(40))
def test_seeded_one_qubit_instruments_preserve_hidden_records_and_parities(seed):
    generator = random.Random(seed)
    gates = []
    measurement_count = 0
    for _ in range(6):
        options = ["H 0", "S 0", "X 0", "Y 0", "M 0", "MY !0", "RX 0"]
        if measurement_count:
            options.append("CX rec[-1] 0")
        gate = generator.choice(options)
        gates.append(gate)
        if gate.startswith(("M ", "MY ")):
            measurement_count += 1
    readouts = tuple(
        (
            tuple(
                index for index in range(measurement_count) if generator.randrange(2)
            ),
            bool(generator.randrange(2)),
        )
        for _ in range(generator.randrange(3))
    )
    outputs = (0,) if generator.randrange(2) else ()
    gadget, codes = _source("\n".join(gates), 1, outputs, readouts)
    target = instrument_choi(gadget, codes)
    expected = dense_instrument(
        [statement for statement in gadget.body if isinstance(statement, Instruction)],
        1,
        outputs,
        readouts,
    )
    np.testing.assert_allclose(choi_matrix(target), expected, atol=2e-10, rtol=0)
    generated, retained = synthesize_instrument(target)
    np.testing.assert_allclose(
        dense_instrument(generated, 1, retained), expected, atol=2e-10, rtol=0
    )


@pytest.mark.parametrize(
    "first,second",
    tuple(product(["H 0", "S 0", "X 0", "R 0", "M 0", "MX 0", "MY !0"], repeat=2)),
)
def test_all_two_operation_single_qubit_circuits_with_full_and_coarse_records(
    first, second
):
    circuit = f"{first}\n{second}"
    count = sum(gate.startswith(("M ", "MX ", "MY ")) for gate in (first, second))
    choices = [
        tuple(((index,), False) for index in range(count)),
        ((tuple(range(count)), True),),
        (),
    ]
    for readouts in choices:
        gadget, codes = _source(circuit, 1, (0,), readouts)
        target = instrument_choi(gadget, codes)
        source_instructions = [
            statement for statement in gadget.body if isinstance(statement, Instruction)
        ]
        expected = dense_instrument(source_instructions, 1, (0,), readouts)
        np.testing.assert_allclose(choi_matrix(target), expected, atol=2e-10, rtol=0)
        generated, retained = synthesize_instrument(target)
        np.testing.assert_allclose(
            dense_instrument(generated, 1, retained), expected, atol=2e-10, rtol=0
        )


@pytest.mark.parametrize("seed", range(12))
def test_larger_entangling_instruments_pass_native_channel_audit(seed):
    generator = random.Random(seed + 810)
    gates = []
    measurements = 0
    for _ in range(18):
        name = generator.choice(["H", "S", "CX", "MPP", "M", "RX"])
        target = generator.randrange(3)
        if name == "CX":
            first, second = generator.sample(range(3), 2)
            gates.append(f"CX {first} {second}")
        elif name == "MPP":
            first, second = generator.sample(range(3), 2)
            gates.append(f"MPP X{first}*Y{second}")
            measurements += 1
        else:
            gates.append(f"{name} {target}")
            measurements += name == "M"
        if measurements and generator.randrange(4) == 0:
            gates.append(f"CY rec[-1] {target}")
    readouts = tuple(
        (
            tuple(index for index in range(measurements) if generator.randrange(2)),
            bool(generator.randrange(2)),
        )
        for _ in range(3)
    )
    gadget, codes = _source("\n".join(gates), 3, (2, 0), readouts)
    target = instrument_choi(gadget, codes)
    candidate = candidate_gadget(gadget, codes, target)
    assert build_decomposed_body(flatten_body(candidate.body)).total_measurements == 3
    _audit(gadget, codes, candidate.body)


def test_encoded_measure_xx_uses_declared_logical_basis_and_readout_order():
    path = Path(__file__).parents[2] / "circuit/fixtures/code422.deq"
    document = parse_file(path)
    codes = {
        definition.name: definition
        for definition in document.definitions
        if isinstance(definition, CodeDefinition)
    }
    gadget = next(
        definition
        for definition in document.definitions
        if isinstance(definition, GadgetDefinition) and definition.name == "MeasureXX"
    )
    target = instrument_choi(gadget, codes)
    logical, logical_codes = _source("MX 0 1", 2, (), (((0,), False), ((1,), False)))
    assert PauliGroup(target.generators) == PauliGroup(
        instrument_choi(logical, logical_codes).generators
    )
    candidate = candidate_gadget(gadget, codes, target)
    _audit(gadget, codes, candidate.body)


@pytest.mark.parametrize(
    "readout", ["READOUT M0", "READOUT M0 FLIP", "READOUT M0 READOUT M0"]
)
def test_encoded_nondestructive_measurement(readout):
    document = parse("""
        CODE Rep [[2,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }
        GADGET G { INPUT Rep 0 1 MPP X0*X1
    """ + readout + " OUTPUT Rep 0 1 }")
    code, gadget = document.definitions
    assert isinstance(code, CodeDefinition) and isinstance(gadget, GadgetDefinition)
    target = instrument_choi(gadget, {code.name: code})
    candidate = candidate_gadget(gadget, {code.name: code}, target)
    _audit(gadget, {code.name: code}, candidate.body)


def test_multiple_code_ports_and_distinct_output_register():
    document = parse("""
        CODE Rep [[2,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET G {
            INPUT Rep 0 1 INPUT Q 2
            MPP X0*X1 R 3 CX 2 3 MX 2
            READOUT M1 READOUT M0 OUTPUT Q 3
        }
    """)
    codes = {
        definition.name: definition
        for definition in document.definitions
        if isinstance(definition, CodeDefinition)
    }
    gadget = document.definitions[-1]
    assert isinstance(gadget, GadgetDefinition)
    candidate = candidate_gadget(gadget, codes, instrument_choi(gadget, codes))
    assert [port.code_name for port in candidate.input_ports] == ["Rep", "Q"]
    assert [port.qubit_indices for port in candidate.input_ports] == [[0], [1]]
    _audit(gadget, codes, candidate.body)


def test_nested_composition_preserves_the_resolved_readout_stream():
    from deq.transpiler.compose_builder import (
        bind_composed_readouts,
        compose_to_synthetic_gadget,
    )

    document = parse("""
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET RandomBit { RX 1 M 1 READOUT M0 }
        GADGET Measure { INPUT Q 0 M 0 READOUT M0 }
        COMPOSE Inner { RandomBit }
        COMPOSE G { INPUT Q 0 REPEAT 2 { Inner } Measure 0 }
    """)
    codes = {
        definition.name: definition
        for definition in document.definitions
        if isinstance(definition, CodeDefinition)
    }
    gadgets = {
        definition.name: definition
        for definition in document.definitions
        if isinstance(definition, GadgetDefinition)
    }
    composes = {
        definition.name: definition
        for definition in document.definitions
        if isinstance(definition, ComposeDefinition)
    }
    library = build_jit_library(document, loss_model=NoLossModel())
    compiled = next(
        gadget.base for gadget in library.gadget_types if gadget.base.name == "G"
    )
    synthetic = compose_to_synthetic_gadget(composes["G"], gadgets, composes, codes)
    bind_composed_readouts(
        synthetic,
        codes,
        readouts=compiled.readouts,
        readout_propagation=compiled.readout_propagation,
    )
    target = instrument_choi(synthetic, codes)
    assert target.readout_count == 3
    candidate = candidate_gadget(synthetic, codes, target)
    definitions = [
        (
            replace(definition, action=candidate.body)
            if definition.name == "G"
            else definition
        )
        for definition in document.definitions
    ]
    build_jit_library(DeqFile(definitions=definitions), loss_model=NoLossModel())


def test_gauge_projection_is_a_mixed_gauge_convention_not_gauge_independence():
    document = parse("""
        CODE Gauge [[2,1]] { LOGICAL X0 Z0 }
        GADGET G { INPUT Gauge 0 1 CX 1 0 OUTPUT Gauge 0 1 }
    """)
    code, gadget = document.definitions
    assert isinstance(code, CodeDefinition) and isinstance(gadget, GadgetDefinition)
    projected = choi_matrix(instrument_choi(gadget, {code.name: code}))
    zero_gauge, _ = _source("CX 1 0", 1, (0,), ())
    one_gauge, _ = _source("X 1 CX 1 0", 1, (0,), ())
    zero = dense_instrument(
        [
            statement
            for statement in zero_gauge.body
            if isinstance(statement, Instruction)
        ],
        1,
        (0,),
        (),
    )
    one = dense_instrument(
        [
            statement
            for statement in one_gauge.body
            if isinstance(statement, Instruction)
        ],
        1,
        (0,),
        (),
    )
    np.testing.assert_allclose(projected, (zero + one) / 2, atol=1e-12)
    assert not np.allclose(projected, zero)
    assert not np.allclose(projected, one)


def test_simulation_view_cannot_infer_fair_readout_from_uninitialized_ancilla():
    document = parse("""
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET G {
            INPUT Q 0 @DECODE_ONLY RX 1 M 1 READOUT M0 OUTPUT Q 0
        }
    """)
    code, gadget = document.definitions
    with pytest.raises(ValueError, match="^the output/readout channel depends on unspecified"):
        synthesize_action_circuit(gadget, {code.name: code}, {gadget.name: gadget}, {})


def test_synthesis_depends_on_signed_group_not_the_choice_of_generators():
    targets = [
        InstrumentChoi(0, 2, 0, tuple(SparsePauli(text) for text in generators))
        for generators in [
            ("X0 X1", "Z0 Z1"),
            ("Z0 Z1", "X0 X1"),
            ("X0 X1", "-Y0 Y1"),
        ]
    ]
    expected = choi_matrix(targets[0])
    for target in targets:
        generated, outputs = synthesize_instrument(target)
        np.testing.assert_allclose(
            dense_instrument(generated, 0, outputs), expected, atol=2e-10, rtol=0
        )


@pytest.mark.parametrize(
    "registers,independent,redundant",
    [
        ((0, 1, 0), ("Z0",), ("Z0", "Z0")),
        ((0, 1, 0), ("-Z0",), ("I", "-Z0")),
        ((0, 2, 0), ("X0 X1", "Z0 Z1"), ("X0 X1", "Z0 Z1", "-Y0 Y1")),
        ((1, 1, 0), ("X0 X1", "Z0 Z1"), ("X0 X1", "Z0 Z1", "X0 X1", "-Y0 Y1")),
        ((1, 0, 1), ("Z0 Z1",), ("Z0 Z1", "Z0 Z1")),
        ((1, 1, 1), ("Z0 Z1", "Z0 Z2"), ("Z0 Z1", "Z0 Z2", "Z1 Z2")),
    ],
)
def test_redundant_generators_specify_the_same_instrument(
    registers, independent, redundant
):
    canonical, target = (
        InstrumentChoi(*registers, tuple(SparsePauli(text) for text in generators))
        for generators in (independent, redundant)
    )
    expected = choi_matrix(canonical)
    np.testing.assert_allclose(choi_matrix(target), expected, atol=2e-10, rtol=0)
    input_count = registers[0]
    generated, outputs = synthesize_instrument(target)
    np.testing.assert_allclose(
        dense_instrument(generated, input_count, outputs), expected, atol=2e-10, rtol=0
    )
    for short_form in (measurement_circuit, preparation_circuit):
        circuit = short_form(target)
        assert (circuit is None) == (short_form(canonical) is None)
        if circuit is not None:
            np.testing.assert_allclose(
                dense_instrument(circuit, input_count, range(registers[1])),
                expected,
                atol=2e-10,
                rtol=0,
            )


def test_many_dependent_readouts_do_not_get_extra_hidden_measurements():
    readouts = tuple(((index % 2,), bool(index % 3)) for index in range(8))
    gadget, codes = _source("RX 0 M 0 RX 0 M 0", 0, (), readouts)
    target = instrument_choi(gadget, codes)
    candidate = candidate_gadget(gadget, codes, target)
    assert build_decomposed_body(flatten_body(candidate.body)).total_measurements == 8
    _audit(gadget, codes, candidate.body)


@pytest.mark.parametrize(
    "target,message",
    [
        (InstrumentChoi(1, 0, 0, (SparsePauli.z(0),)), "trace preserving"),
        (InstrumentChoi(0, 0, 1, (SparsePauli.x(0),)), "classical"),
        (
            InstrumentChoi(0, 1, 0, (SparsePauli.x(0), SparsePauli.z(0))),
            "nonzero stabilizer",
        ),
        (InstrumentChoi(0, 1, 0, (SparsePauli("iX0"),)), "invalid signed"),
        (InstrumentChoi(0, 1, 0, (-SparsePauli.identity(),)), "nonzero stabilizer"),
        (
            InstrumentChoi(0, 1, 0, (SparsePauli.z(0), -SparsePauli.z(0))),
            "nonzero stabilizer",
        ),
        (
            InstrumentChoi(
                0, 2, 0, tuple(SparsePauli(text) for text in ("X0 X1", "Z0 Z1", "Y0 Y1"))
            ),
            "nonzero stabilizer",
        ),
    ],
)
def test_invalid_or_non_channel_choi_specifications_are_rejected(target, message):
    with pytest.raises(ValueError, match=message):
        synthesize_instrument(target)


@pytest.mark.parametrize(
    "body,message",
    [
        ("RX 0 T 0", "non-Clifford"),
        ("@SIMULATE_ONLY T 0", "non-Clifford"),
        ("R 1 M 1 PRESELECT M0", "unconditional"),
        ("M 0 READOUT AUTO", "READOUT AUTO"),
        ("M 0 READOUT M0 IN0.LX0", "frame-aware"),
    ],
)
def test_reference_excludes_non_cliffords_postselection_and_unbound_readouts(
    body, message
):
    document = parse(
        "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 " + body + " }"
    )
    code, gadget = document.definitions
    assert isinstance(code, CodeDefinition) and isinstance(gadget, GadgetDefinition)
    with pytest.raises(ValueError, match=message):
        instrument_choi(gadget, {code.name: code})
