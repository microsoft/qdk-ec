"""Synthesis and verification of emitted logical contracts."""

import warnings
from pathlib import Path

import pytest
from paulimer import CliffordUnitary, DensePauli, SparsePauli, UnitaryOpcode
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    GadgetDefinition,
    Instruction,
    ReadoutStatement,
)

from deq.circuit.parser import DefinitionIndex, parse, render_and_parse_file
from deq.transpiler.actions.synthesis import (
    UnsupportedActionSynthesis,
    synthesize_action_circuit,
)
from deq.transpiler.compose_builder import (
    bind_composed_readouts,
    compose_to_synthetic_gadget,
)
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.actions.analysis import compose_action, gadget_action

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"
OPCODES = {
    "H": UnitaryOpcode.Hadamard,
    "S": UnitaryOpcode.SqrtZ,
    "S_DAG": UnitaryOpcode.SqrtZInv,
    "CX": UnitaryOpcode.ControlledX,
    "SWAP": UnitaryOpcode.Swap,
    "X": UnitaryOpcode.X,
    "Z": UnitaryOpcode.Z,
}


def _replay(instructions, count):
    replay = CliffordUnitary.identity(count)
    for instruction in instructions:
        replay.left_mul(
            OPCODES[instruction.name], [target.index for target in instruction.targets]
        )
    return replay


def _synthesize(document, name="G"):
    codes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, CodeDefinition)
    }
    gadgets = {
        item.name: item
        for item in document.definitions
        if isinstance(item, GadgetDefinition)
    }
    composes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, ComposeDefinition)
    }
    definition = gadgets[name] if name in gadgets else composes[name]
    with warnings.catch_warnings(record=True):
        action = (
            gadget_action(definition, codes)
            if isinstance(definition, GadgetDefinition)
            else compose_action(definition, codes, gadgets, composes)
        )
    circuit = synthesize_action_circuit(definition, codes, gadgets, composes)
    return definition, action, circuit


def _action_text(circuit):
    return "ACTION {\n" + "\n".join(str(statement) for statement in circuit) + "\n}"


def test_identity_gadget_action_is_synthesized():
    code, gadget = parse(QUBIT + "GADGET G { INPUT Q 0 OUTPUT Q 0 }").definitions
    assert isinstance(code, CodeDefinition) and isinstance(gadget, GadgetDefinition)
    circuit = synthesize_action_circuit(
        gadget, {code.name: code}, {gadget.name: gadget}, {}
    )
    assert [str(statement) for statement in circuit] == ["INPUT Q 0", "OUTPUT Q 0"]


@pytest.mark.parametrize("gate", ["", "H 0", "S 0", "S_DAG 0", "X 0", "Y 0", "Z 0"])
def test_candidate_round_trips_into_a_gadget(gate):
    source = QUBIT + f"GADGET G {{ INPUT Q 0 {gate} OUTPUT Q 0 }}"
    document = parse(source)
    definition, action, circuit = _synthesize(document)
    assert definition.action is None
    rebuilt = parse(source + _action_text(circuit))
    original = (
        build_jit_library(document, loss_model=NoLossModel()).gadget_types[0].base
    )
    compiled = build_jit_library(rebuilt, loss_model=NoLossModel()).gadget_types[0].base
    for field in (
        "correction_propagation",
        "physical_correction",
        "readout_propagation",
    ):
        before, after = getattr(original, field), getattr(compiled, field)
        assert set(zip(before.i, before.j)) == set(zip(after.i, after.j))
    instructions = [
        statement for statement in circuit if isinstance(statement, Instruction)
    ]
    replay = _replay(instructions, 1)
    constant_rows = {
        row
        for row, column in zip(
            original.correction_propagation.i, original.correction_propagation.j
        )
        if column == 2
    }
    for pauli, image in (
        (SparsePauli.x(0), replay.image_x(0)),
        (SparsePauli.z(0), replay.image_z(0)),
    ):
        expected = action.mapping[pauli]
        flip = (
            sum(
                (2 * qubit + bit) in constant_rows
                for qubit in expected.support
                for bit, axes in ((0, "XY"), (1, "ZY"))
                if expected[qubit] in axes
            )
            % 2
        )
        assert image == DensePauli.from_sparse(-expected if flip else expected, 1)


@pytest.mark.parametrize(
    "filename",
    [
        "0000_syndrome",
        "0005_cx_all",
        "0035_fold_s_9",
        "0045_fold_h_9",
        "0075_permute_0",
    ],
)
def test_beryllium_unitary_action_candidates(filename):
    path = (
        Path(__file__).parents[2]
        / "documents/examples/beryllium_code"
        / f"{filename}.deq"
    )
    document = render_and_parse_file(path, mako_defs={})
    definition = next(
        item for item in document.definitions if isinstance(item, GadgetDefinition)
    )
    authored_action = definition.action
    _, _, circuit = _synthesize(document, definition.name)
    assert definition.action is authored_action
    assert circuit == authored_action
    assert circuit is not authored_action
    parsed = parse("GADGET Candidate {} " + _action_text(circuit)).definitions[0]
    assert isinstance(parsed, GadgetDefinition)
    assert parsed.action is not None
    assert [str(statement) for statement in parsed.action] == [
        str(statement) for statement in authored_action
    ]


def test_port_names_and_logical_indices_survive_code_changes_and_permutations():
    document = parse(QUBIT + """
        CODE Pair [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
        GADGET Split { INPUT Pair 4 9 OUTPUT Q 9 OUTPUT Q 4 }
        COMPOSE Inner { INPUT Pair 8 Split IN(8) OUT(7 2) OUTPUT Q 7 OUTPUT Q 2 }
        COMPOSE G { INPUT Pair 11 Inner IN(11) OUT(4 5) OUTPUT Q 4 OUTPUT Q 5 }
    """)
    _, _, circuit = _synthesize(document)
    assert str(circuit[0]) == "INPUT Pair 0 1"
    assert [str(statement) for statement in circuit[-2:]] == [
        "OUTPUT Q 0",
        "OUTPUT Q 1",
    ]
    instructions = [
        statement for statement in circuit if isinstance(statement, Instruction)
    ]
    assert _replay(instructions, 2) == CliffordUnitary.from_name("Swap", [0, 1], 2)


def test_sparse_physical_labels_stay_bounded_during_candidate_validation():
    document = parse(QUBIT + """
        GADGET G {
            INPUT Q 1000000000
            REPEAT 2 { @SIMULATE_ONLY X_ERROR(0.01) 2000000000 H 1000000000 }
            OUTPUT Q 1000000000
        }
    """)
    definition, _, circuit = _synthesize(document)
    assert [str(statement) for statement in circuit] == ["INPUT Q 0", "OUTPUT Q 0"]
    assert definition.input_ports[0].qubit_indices == [1000000000]
    assert len(definition.body) == 3


def test_sparse_labels_keep_padding_values():
    document = parse(QUBIT + "GADGET G { INPUT Q 5 MPAD 1 READOUT M0 OUTPUT Q 5 }")
    _, _, circuit = _synthesize(document)
    assert [str(statement) for statement in circuit] == [
        "INPUT Q 0",
        "MPAD 1",
        "OUTPUT Q 0",
    ]


def test_only_selected_dependency_graph_is_validated():
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 H 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 6 REPEAT 2 { Child 6 } OUTPUT Q 6 }
        GADGET Unrelated { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 M 0 }
    """)
    _, _, circuit = _synthesize(document)
    assert [str(statement) for statement in circuit] == ["INPUT Q 0", "OUTPUT Q 0"]


@pytest.mark.parametrize(
    "body,message",
    [
        ("INPUT Q 0 OUTPUT Q 1", "uninitialized ancillary"),
        ("INPUT Q 0 MPAD 0 READOUT AUTO OUTPUT Q 0", "READOUT"),
        ("INPUT Q 0 R_Z(0) 0 OUTPUT Q 0", "non-Clifford"),
        ("INPUT Q 0 @SIMULATE_ONLY T 0 OUTPUT Q 0", "non-Clifford"),
        ("INPUT Q 0 @DECODE_ONLY T 0 OUTPUT Q 0", "non-Clifford"),
        ("INPUT Q 0 MPAD 0 PRESELECT M0 OUTPUT Q 0", "PRESELECT"),
        ("INPUT Q 0 OUTPUT Q 0 VIRTUAL LZ0", "VIRTUAL/CONDITIONAL"),
        ("INPUT Q 0 REPEAT 2 { VIRTUAL LZ0 } OUTPUT Q 0", "VIRTUAL/CONDITIONAL"),
        ("INPUT Q 0 MPAD 0 OUTPUT Q 0 CONDITIONAL M0 LX0", "VIRTUAL/CONDITIONAL"),
    ],
)
def test_unsupported_sources_are_not_emitted(body, message):
    source = QUBIT + f"GADGET G {{ {body} }}"
    with pytest.raises(UnsupportedActionSynthesis, match=message):
        _synthesize(parse(source))


@pytest.mark.parametrize("suffix", ["VIRTUAL LZ0", ""])
def test_nested_compose_corrections_are_not_hidden(suffix):
    correction = "" if suffix else "CX rec[-1] 0"
    document = parse(QUBIT + f"""
            GADGET Child {{ INPUT Q 0 OUTPUT Q 0 {suffix} }}
            COMPOSE Inner {{ INPUT Q 0 Child 0 {correction} OUTPUT Q 0 }}
            COMPOSE G {{ INPUT Q 0 Inner 0 OUTPUT Q 0 }}
        """)
    if suffix:
        _, _, circuit = _synthesize(document)
        assert _replay(
            [s for s in circuit if isinstance(s, Instruction)], 1
        ) == CliffordUnitary.from_name("Z", [0], 1)
    else:
        with pytest.raises(UnsupportedActionSynthesis, match="omitted compose"):
            _synthesize(document)


def test_existing_propagation_constraints_are_validated_not_dropped():
    document = parse(QUBIT + """
        GADGET G {
            INPUT Q 0 OUTPUT Q 0 PROPAGATE OUT0.LZ0 FROM IN0.LZ0 FLIP
        }
    """)
    _, _, circuit = _synthesize(document)
    assert _replay(
        [s for s in circuit if isinstance(s, Instruction)], 1
    ) == CliffordUnitary.from_name("Z", [0], 1)


def test_simulation_view_must_also_satisfy_the_candidate():
    document = parse(QUBIT + """
        GADGET G { INPUT Q 0 @SIMULATE_ONLY H 0 OUTPUT Q 0 }
    """)
    with pytest.raises(UnsupportedActionSynthesis, match="compiled frame convention"):
        _synthesize(document)


def test_inconsistent_child_action_prevents_emission():
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 H 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 OUTPUT Q 0 PROPAGATE LZ0 FROM }
        COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }
    """)
    with pytest.raises(UnsupportedActionSynthesis, match="validation"):
        _synthesize(document)


def test_repropagated_composition_gets_an_action():
    document = parse(QUBIT + """
        GADGET Identity { INPUT Q 0 OUTPUT Q 0 }
        @REPROPAGATE COMPOSE G { INPUT Q 0 Identity 0 OUTPUT Q 0 }
    """)
    definition, _, circuit = _synthesize(document)
    assert [decorator.name for decorator in definition.decorators] == ["REPROPAGATE"]
    assert [str(statement) for statement in circuit] == ["INPUT Q 0", "OUTPUT Q 0"]


def test_emitted_action_is_compiled_with_its_dependencies(monkeypatch):
    from deq.transpiler.actions import synthesis

    compiled = []

    def reject(document, **options):
        compiled.append(document)
        raise ValueError("rejected by the compiler")

    monkeypatch.setattr(synthesis, "build_jit_library", reject)
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 H 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }
    """)
    with pytest.raises(
        UnsupportedActionSynthesis,
        match="synthesized ACTION did not pass validation: rejected by the compiler",
    ):
        _synthesize(document)
    (verification,) = compiled
    definitions = {item.name: item for item in verification.definitions}
    assert list(definitions) == ["Q", "Child", "G"]
    assert definitions["Child"].action is None
    assert [str(statement) for statement in definitions["G"].action] == [
        "INPUT Q 0",
        "H 0",
        "OUTPUT Q 0",
    ]


def test_non_symplectic_map_is_rejected_before_native_tableau_construction():
    from deq.transpiler.actions.synthesis import _unitary
    from deq.transpiler.actions.analysis import LogicalAction, LogicalPauliFlow

    action = LogicalAction(
        (
            LogicalPauliFlow(SparsePauli.x(0), SparsePauli.z(0)),
            LogicalPauliFlow(SparsePauli.z(0), SparsePauli.z(0)),
        ),
        (),
        (),
        (),
        0,
    )
    with pytest.raises(UnsupportedActionSynthesis, match="commutation"):
        _unitary(action, 1, 1)


def test_zero_logical_qubits_give_the_empty_unitary():
    from deq.transpiler.actions.synthesis import _unitary
    from deq.transpiler.actions.analysis import LogicalAction

    action = LogicalAction((), (), (), (), 0)
    assert _unitary(action, 0, 0) == CliffordUnitary.identity(0)


@pytest.mark.parametrize("basis,inverted", [("X", False), ("Y", False), ("Z", True)])
@pytest.mark.parametrize("retained", [False, True])
def test_simple_measurements_emit_short_mpp(basis, inverted, retained):
    pins = (
        "PROPAGATE OUT0.LX0 FROM IN0.LX0 PROPAGATE OUT0.LZ0 FROM IN0.LZ0"
        if retained
        else ""
    )
    source = QUBIT + f"""
        GADGET G {{
            INPUT Q 8 M{basis} {'!' if inverted else ''}8 READOUT M0
            {'OUTPUT Q 8' if retained else ''} {pins}
        }}
    """
    _, _, circuit = _synthesize(parse(source))
    instructions = [
        str(statement) for statement in circuit if isinstance(statement, Instruction)
    ]
    assert instructions == [f"MPP {'!' if inverted else ''}{basis}0"]
    assert str(circuit[0]) == "INPUT Q 0"
    if retained:
        assert str(circuit[-1]) == "OUTPUT Q 0"


def test_joint_measurement_is_not_replaced_by_individual_measurements():
    source = """
        CODE Q2 [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
        GADGET G {
            INPUT Q2 0 1 MPP Z0*Z1 READOUT M0 OUTPUT Q2 0 1
            PROPAGATE OUT0.LX0 FROM IN0.LX0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0
            PROPAGATE OUT0.LX1 FROM IN0.LX1
            PROPAGATE OUT0.LZ1 FROM IN0.LZ1
        }
    """
    _, _, circuit = _synthesize(parse(source))
    assert [
        str(statement) for statement in circuit if isinstance(statement, Instruction)
    ] == ["MPP Z0*Z1"]


def test_discarded_individual_measurements_are_not_lost():
    source = """
        CODE Q2 [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
        GADGET G {
            INPUT Q2 0 1 M 0 1 READOUT M0 M1 OUTPUT Q2 0 1
        }
    """
    _, _, circuit = _synthesize(parse(source))
    instructions = [
        statement for statement in circuit if isinstance(statement, Instruction)
    ]
    assert any(statement.name == "R" for statement in instructions)
    assert [str(statement) for statement in instructions] != ["MPP Z0*Z1"]


@pytest.mark.parametrize(
    "body",
    [
        "INPUT Gauge 0 1 CX 1 0 OUTPUT Gauge 0 1",
        "INPUT Gauge 0 1 M 1 READOUT M0 OUTPUT Gauge 0 1",
        "INPUT Gauge 0 1 CX 2 0 OUTPUT Gauge 0 1",
    ],
)
def test_unknown_gauge_or_ancilla_dependence_cannot_be_averaged_away(body):
    document = parse(f"CODE Gauge [[2,1]] {{ LOGICAL X0 Z0 }} GADGET G {{ {body} }}")
    with pytest.raises(UnsupportedActionSynthesis, match="unspecified input gauge"):
        _synthesize(document)


@pytest.mark.parametrize(
    "body",
    [
        "INPUT Gauge 0 1 H 0 OUTPUT Gauge 0 1",
        "INPUT Gauge 0 1 R 1 CX 1 0 OUTPUT Gauge 0 1",
        "INPUT Gauge 0 1 R 1 M 1 READOUT M0 OUTPUT Gauge 0 1",
    ],
)
def test_unused_or_reset_gauge_does_not_prevent_synthesis(body):
    document = parse(f"CODE Gauge [[2,1]] {{ LOGICAL X0 Z0 }} GADGET G {{ {body} }}")
    _, _, circuit = _synthesize(document)
    assert circuit


@pytest.mark.parametrize("qubits", [0, 1])
def test_scalar_and_constant_readout_channels(qubits):
    source = (
        QUBIT + """
        GADGET G { MPAD 1 0 READOUT M0 READOUT M1 }
    """
        if not qubits
        else QUBIT + """
        GADGET G { INPUT Q 0 MPAD 1 READOUT M0 OUTPUT Q 0 }
    """
    )
    document = parse(source)
    codes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, CodeDefinition)
    }
    gadget = document.definitions[-1]
    assert isinstance(gadget, GadgetDefinition)
    circuit = synthesize_action_circuit(gadget, codes, {gadget.name: gadget}, {})
    instructions = [
        statement for statement in circuit if isinstance(statement, Instruction)
    ]
    assert [statement.name for statement in instructions] == (
        ["MPAD"] if qubits else ["MPAD", "MPAD"]
    )


def test_resolved_readout_order_survives_nested_composition():
    source = QUBIT + """
        GADGET Random { RX 0 M 0 READOUT M0 }
        GADGET Measure { INPUT Q 0 M !0 READOUT M0 }
        COMPOSE Inner { Random }
        COMPOSE G { INPUT Q 4 REPEAT 2 { Inner } Measure 4 }
    """
    document = parse(source)
    _, _, circuit = _synthesize(document)
    assert (
        sum(
            len(statement.targets)
            for statement in circuit
            if isinstance(statement, Instruction) and statement.name == "M"
        )
        == 3
    )


def test_measured_composition_includes_inherited_frame_parities():
    source = QUBIT + """
        GADGET Teleport {
            INPUT Q 0 R 1 CX 0 1 MX 0 READOUT M0 OUTPUT Q 1
        }
        GADGET ReadX { INPUT Q 0 MX 0 READOUT M0 }
        COMPOSE Inner { INPUT Q 0 Teleport 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 0 Inner 0 ReadX 0 }
    """
    document = parse(source)
    library = build_jit_library(document, loss_model=NoLossModel())
    compiled = next(item.base for item in library.gadget_types if item.base.name == "G")
    assert [list(readout.measurement_indices) for readout in compiled.readouts] == [
        [0],
        [0, 1],
    ]
    _, _, circuit = _synthesize(document)
    assert circuit


READOUT_TERMS = QUBIT + """
    CODE Rep [[2,1]] { STABILIZER Z0*Z1 LOGICAL X0*X1 Z0 }
    GADGET Read {
        INPUT Rep 0 1 INPUT Q 2 M 0 1 2
        @TAG READOUT M1 IN0.DS0
        READOUT M2 IN1.LX0 FLIP
        READOUT M0 IN0.LZ0 IN0.DS0
    }
    COMPOSE G { INPUT Rep 0 INPUT Q 1 Read 0 1 }
"""


def _synthetic_readouts():
    document = parse(READOUT_TERMS)
    definitions = DefinitionIndex.from_file(document)
    library = build_jit_library(document, loss_model=NoLossModel())
    compiled = next(item.base for item in library.gadget_types if item.base.name == "G")
    synthetic = compose_to_synthetic_gadget(
        definitions.composes["G"],
        definitions.gadgets,
        definitions.composes,
        definitions.codes,
    )
    authored = [
        statement
        for statement in definitions.gadgets["Read"].body
        if isinstance(statement, ReadoutStatement)
    ]
    return synthetic, definitions.codes, compiled, authored


def test_bound_readouts_restore_logical_and_destabilizer_terms():
    synthetic, codes, compiled, authored = _synthetic_readouts()
    bind_composed_readouts(
        synthetic,
        codes,
        readouts=compiled.readouts,
        readout_propagation=compiled.readout_propagation,
    )
    bound = [
        statement
        for statement in synthetic.body
        if isinstance(statement, ReadoutStatement)
    ]
    assert bound == authored


@pytest.mark.parametrize("extra", [True, False])
def test_bound_readouts_must_match_the_child_readout_count(extra):
    synthetic, codes, compiled, _ = _synthetic_readouts()
    last = max(
        index
        for index, statement in enumerate(synthetic.body)
        if isinstance(statement, ReadoutStatement)
    )
    if extra:
        synthetic.body.insert(last, synthetic.body[last])
    else:
        del synthetic.body[last]
    with pytest.raises(ValueError, match="inconsistent child readout count"):
        bind_composed_readouts(
            synthetic,
            codes,
            readouts=compiled.readouts,
            readout_propagation=compiled.readout_propagation,
        )
