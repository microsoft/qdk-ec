"""Authored contracts take precedence; inference preserves the compiled convention."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from deqagram import GadgetDefinition, Instruction

from deq.circuit.parser import DefinitionIndex, parse
from deq.transpiler.actions import synthesis
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel
from tests.transpiler.actions.channel_reference import dense_instrument

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"


def _emit(document, name="G"):
    index = DefinitionIndex.from_file(document)
    definition = index.gadgets.get(name) or index.composes[name]
    return synthesis.synthesize_action_circuit(
        definition, index.codes, index.gadgets, index.composes
    )


@pytest.mark.parametrize("pins", ["", "PROPAGATE OUT0.LX0 FROM IN0.LX0 FLIP"])
@pytest.mark.parametrize("composite", [False, True])
def test_authored_channel_wins_over_the_raw_physical_channel(
    monkeypatch, pins, composite
):
    source = QUBIT + f"GADGET Child {{ INPUT Q 0 OUTPUT Q 0 {pins} }}"
    if composite:
        source += " COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }"
    else:
        source = source.replace("Child", "G")
    source += " ACTION { INPUT Q 9 X 9 REPEAT 2 { H 9 } OUTPUT Q 9 }"
    document = parse(source)
    original = deepcopy(document)
    declared = document.definitions[-1].action

    def forbidden(*_args, **_kwargs):
        raise AssertionError("an authored ACTION must not run channel inference")

    monkeypatch.setattr(synthesis, "analyze_instrument", forbidden)
    emitted = _emit(document)
    assert emitted == declared
    assert emitted is not declared
    assert document == original
    emitted.clear()
    assert document == original


@pytest.mark.parametrize(
    "source",
    [
        "GADGET G { INPUT Q 0 OUTPUT Q 0 } ACTION { INPUT Q 0 M 0 OUTPUT Q 0 }",
        "GADGET G { INPUT Q 0 H 0 OUTPUT Q 0 } ACTION { INPUT Q 0 OUTPUT Q 0 }",
        "GADGET G { INPUT Q 0 OUTPUT Q 0 PROPAGATE OUT0.LX0 FROM IN0.LX0 } ACTION { INPUT Q 0 X 0 OUTPUT Q 0 }",
        "GADGET Child { INPUT Q 0 OUTPUT Q 0 } COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 } ACTION { INPUT Q 0 M 0 OUTPUT Q 0 }",
    ],
)
def test_invalid_authored_action_is_never_replaced(monkeypatch, source):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("invalid contracts must not fall through to inference")

    monkeypatch.setattr(synthesis, "analyze_instrument", forbidden)
    with pytest.raises(
        synthesis.UnsupportedActionSynthesis, match="validation.*ACTION"
    ):
        _emit(parse(QUBIT + source))


@pytest.mark.parametrize(
    "source",
    [
        "GADGET G { INPUT Q 0 M 0 READOUT AUTO } ACTION { INPUT Q 4 M !4 }",
        "GADGET G { RX 0 M 0 PRESELECT M0 1 OUTPUT Q 0 } ACTION { R 5 X 5 OUTPUT Q 5 }",
        "GADGET G {} ACTION {}",
        """GADGET Child { RX 0 M 0 PRESELECT M0 1 OUTPUT Q 0 }
       ACTION { R 7 X 7 OUTPUT Q 7 }
       COMPOSE G { Child 0 OUTPUT Q 0 } ACTION { R 3 X 3 OUTPUT Q 3 }""",
        """GADGET Child { INPUT Q 0 M 0 READOUT AUTO }
       ACTION { INPUT Q 6 M !6 }
       COMPOSE G { INPUT Q 0 Child 0 } ACTION { INPUT Q 3 M !3 }""",
    ],
)
def test_valid_authored_special_cases_bypass_inference_restrictions(
    monkeypatch, source
):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("an authored ACTION must bypass inference restrictions")

    monkeypatch.setattr(synthesis, "analyze_instrument", forbidden)
    document = parse(QUBIT + source)
    assert _emit(document) == document.definitions[-1].action


def test_outer_contract_wins_over_child_frame_conventions():
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 1 X 1 OUTPUT Q 1 }
        COMPOSE Inner { INPUT Q 0 Child 0 OUTPUT Q 0 }
        ACTION { INPUT Q 2 Y 2 OUTPUT Q 2 }
        COMPOSE G { INPUT Q 0 Inner 0 OUTPUT Q 0 }
        ACTION { INPUT Q 3 Z 3 OUTPUT Q 3 }
    """)
    assert _emit(document) == document.definitions[-1].action


def test_missing_outer_action_preserves_nested_child_contracts():
    document = parse(QUBIT + """
        GADGET XFrame { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 8 X 8 OUTPUT Q 8 }
        GADGET HGate { INPUT Q 0 H 0 OUTPUT Q 0 }
        ACTION { INPUT Q 7 H 7 OUTPUT Q 7 }
        COMPOSE Inner { INPUT Q 0 XFrame 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 0 Inner 0 HGate 0 OUTPUT Q 0 }
    """)
    emitted = _emit(document)
    operations = [
        statement for statement in emitted if isinstance(statement, Instruction)
    ]
    expected = parse("GADGET Expected { X 0 H 0 }").definitions[0].body
    np.testing.assert_allclose(
        dense_instrument(operations, 1, (0,), ()),
        dense_instrument(expected, 1, (0,), ()),
        atol=1e-12,
        rtol=0,
    )


def test_inference_preserves_child_auto_readout_signs():
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 M 0 READOUT AUTO }
        ACTION { INPUT Q 4 M !4 }
        COMPOSE G { INPUT Q 0 Child 0 }
    """)
    assert [str(statement) for statement in _emit(document)] == ["INPUT Q 0", "MPP !Z0"]


def test_inference_preserves_child_readout_controlled_frame():
    document = parse(QUBIT + """
        GADGET Child {
            INPUT Q 0 RX 1 M 1 READOUT M0 OUTPUT Q 0
        } ACTION {
            INPUT Q 7 RX 9 M 9 CZ rec[-1] 7 OUTPUT Q 7
        }
        COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }
    """)
    emitted = _emit(document)
    candidate = GadgetDefinition("Candidate", body=emitted)
    operations = [
        statement for statement in emitted if isinstance(statement, Instruction)
    ]
    expected = parse("GADGET Expected { RX 1 M 1 CZ rec[-1] 0 }").definitions[0].body
    np.testing.assert_allclose(
        dense_instrument(operations, 1, candidate.output_ports[0].qubit_indices),
        dense_instrument(expected, 1, (0,)),
        atol=1e-12,
        rtol=0,
    )


def test_inference_preserves_composition_conditional_correction():
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 RX 1 M 1 READOUT M0 OUTPUT Q 0 }
        COMPOSE G {
            INPUT Q 0 Child 0 CONDITIONAL rec[-1] X0 0 OUTPUT Q 0
        }
    """)
    emitted = _emit(document)
    candidate = GadgetDefinition("Candidate", body=emitted)
    expected = parse("GADGET Expected { RX 1 M 1 CX rec[-1] 0 }").definitions[0].body
    np.testing.assert_allclose(
        dense_instrument(
            [s for s in emitted if isinstance(s, Instruction)],
            1,
            candidate.output_ports[0].qubit_indices,
        ),
        dense_instrument(expected, 1, (0,)),
        atol=1e-12,
        rtol=0,
    )


def test_inference_does_not_change_explicit_readout_frame_or_flip():
    document = parse(QUBIT + """
        GADGET G {
            INPUT Q 0 RX 1 M 1 READOUT M0 FLIP OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 R0
        }
    """)
    original = (
        build_jit_library(document, loss_model=NoLossModel()).gadget_types[0].base
    )
    emitted = _emit(document)
    gadget = document.definitions[-1]
    rebuilt = (
        build_jit_library(
            replace(
                document,
                definitions=[
                    document.definitions[0],
                    replace(gadget, action=emitted),
                ],
            ),
            loss_model=NoLossModel(),
        )
        .gadget_types[0]
        .base
    )
    for field in (
        "correction_propagation",
        "physical_correction",
        "logical_correction",
        "readout_propagation",
    ):
        before, after = getattr(original, field), getattr(rebuilt, field)
        assert set(zip(before.i, before.j)) == set(zip(after.i, after.j))
    expected = parse("GADGET Expected { RX 1 M !1 CZ rec[-1] 0 }").definitions[0].body
    candidate = GadgetDefinition("Candidate", body=emitted)
    np.testing.assert_allclose(
        dense_instrument(
            [s for s in emitted if isinstance(s, Instruction)],
            1,
            candidate.output_ports[0].qubit_indices,
        ),
        dense_instrument(expected, 1, (0,)),
        atol=1e-12,
        rtol=0,
    )


def test_incoming_frame_rule_cannot_be_silently_rechosen():
    document = parse(QUBIT + """
        GADGET G { INPUT Q 0 OUTPUT Q 0 PROPAGATE OUT0.LZ0 FROM IN0.LX0 }
    """)
    with pytest.raises(
        synthesis.UnsupportedActionSynthesis, match="compiled frame convention"
    ):
        _emit(document)


def test_invalid_child_contract_blocks_outer_authored_contract():
    document = parse(QUBIT + """
        GADGET Child { INPUT Q 0 H 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 H 0 OUTPUT Q 0 }
    """)
    with pytest.raises(synthesis.UnsupportedActionSynthesis, match="Child.*ACTION"):
        _emit(document)


@pytest.mark.parametrize("readout", ["M0", "AUTO"])
@pytest.mark.parametrize("initialization", ["", "@DECODE_ONLY RX 1"])
def test_authored_fair_readout_must_be_independent_of_input_gauge(
    readout, initialization
):
    document = parse(f"""
        CODE Gauge [[2,1]] {{ LOGICAL X0 Z0 }}
        GADGET G {{
            INPUT Gauge 0 1 {initialization} M 1 READOUT {readout}
            OUTPUT Gauge 0 1
        }} ACTION {{ INPUT Gauge 0 RX 1 M 1 OUTPUT Gauge 0 }}
    """)
    # Completion never selects a gauge-revealing parity, so an AUTO readout
    # that has no other choice fails the channel audit instead.
    message = (
        "ACTION while inferring READOUT AUTO R0: corrected physical channel differs"
        if readout == "AUTO" and not initialization
        else "ACTION.*unspecified input gauge"
    )
    with pytest.raises(ValueError, match=message):
        build_jit_library(document, loss_model=NoLossModel())


@pytest.mark.parametrize("authored", [False, True])
@pytest.mark.parametrize("simulation_gate", ["", "@SIMULATE_ONLY X 1"])
def test_frame_corrections_can_remove_gauge_dependence_before_inference(
    authored, simulation_gate
):
    source = f"""
        CODE Gauge [[2,1]] {{ LOGICAL X0 Z0 }}
        GADGET G {{
            INPUT Gauge 0 1 {simulation_gate} M 1 CX 1 0 OUTPUT Gauge 0 1
            PROPAGATE OUT0.LX0 FROM IN0.LX0 M0
        }}
    """
    if authored:
        source += " ACTION { INPUT Gauge 0 OUTPUT Gauge 0 }"
    document = parse(source)
    assert [str(statement) for statement in _emit(document)] == [
        "INPUT Gauge 0",
        "OUTPUT Gauge 0",
    ]


@pytest.mark.parametrize(
    "readout,message",
    [
        ("M0", "ACTION: .*uninitialized ancillary"),
        ("AUTO", "ACTION while inferring READOUT AUTO R0: corrected physical channel differs"),
    ],
)
def test_authored_fair_readout_rejects_uninitialized_ancilla(readout, message):
    document = parse(QUBIT + f"""
        GADGET G {{ INPUT Q 0 M 1 READOUT {readout} OUTPUT Q 0 }}
        ACTION {{ INPUT Q 0 RX 1 M 1 OUTPUT Q 0 }}
    """)
    with pytest.raises(ValueError, match=message):
        build_jit_library(document, loss_model=NoLossModel())


def test_frame_corrections_preserve_readout_gauge_correlations():
    document = parse("""
        CODE Gauge [[2,1]] { LOGICAL X0 Z0 }
        GADGET G {
            INPUT Gauge 0 1 M 1 READOUT M0 CX 1 0 OUTPUT Gauge 0 1
            PROPAGATE OUT0.LX0 FROM IN0.LX0 M0
        } ACTION { INPUT Gauge 0 RX 1 M 1 OUTPUT Gauge 0 }
    """)
    with pytest.raises(ValueError, match="ACTION.*unspecified input gauge"):
        build_jit_library(document, loss_model=NoLossModel())


def test_private_authored_contract_is_validated_and_returned():
    document = parse(QUBIT + """
        @PRIVATE
        GADGET G { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 5 X 5 OUTPUT Q 5 }
    """)
    assert _emit(document) == document.definitions[-1].action
