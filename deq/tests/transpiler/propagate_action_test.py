"""Explicit frame rows constrain the joint ACTION, not a preferred solution."""

import pytest

from deq.circuit.parser import parse
from deq.cli.strip_tags import strip_jit_library
from deq.transpiler.jit_annotate import annotate
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"


def _build(source):
    return build_jit_library(parse(source), loss_model=NoLossModel())


def _entries(matrix):
    return set(zip(matrix.i, matrix.j))


@pytest.mark.parametrize(
    "pins",
    [
        "PROPAGATE OUT0.LZ0 FROM IN0.LZ0",
        "PROPAGATE OUT0.LX0 FROM IN0.LX0",
        "PROPAGATE OUT0.LZ0 FROM IN0.LZ0 PROPAGATE OUT0.LX0 FROM IN0.LX0",
    ],
)
def test_identity_constraints(pins):
    library = _build(QUBIT + f"""
        GADGET G {{ INPUT Q 0 OUTPUT Q 0 {pins} }}
        ACTION {{ INPUT Q 0 OUTPUT Q 0 }}
    """)
    assert _entries(library.gadget_types[0].base.correction_propagation) == {
        (0, 0),
        (1, 1),
    }


def test_partial_constraint_solves_remaining_hadamard_row():
    library = _build(QUBIT + """
        GADGET G { INPUT Q 0 H 0 OUTPUT Q 0 PROPAGATE OUT0.LZ0 FROM IN0.LX0 }
        ACTION { INPUT Q 0 H 0 OUTPUT Q 0 }
    """)
    assert _entries(library.gadget_types[0].base.correction_propagation) == {
        (0, 1),
        (1, 0),
    }


@pytest.mark.parametrize("terms", ["IN0.LX0", "IN0.LZ0 FLIP", ""])
def test_incompatible_constraint_names_declaration(terms):
    source = QUBIT + f"""
        GADGET Wrong {{ INPUT Q 0 OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM {terms}
        }} ACTION {{ INPUT Q 0 OUTPUT Q 0 }}
    """
    with pytest.raises(ValueError, match="Wrong.*ACTION.*PROPAGATE OUT0.LZ0.*line"):
        _build(source)


def test_joint_measurement_can_use_a_nondefault_anchor():
    library = _build(QUBIT + """
        GADGET Merge {
            INPUT Q 0 INPUT Q 1 MZZ 0 1 READOUT M0 OUTPUT Q 0 OUTPUT Q 1
            PROPAGATE OUT0.LZ0 FROM
        } ACTION { INPUT Q 0 INPUT Q 1 MZZ 0 1 OUTPUT Q 0 OUTPUT Q 1 }
    """)
    assert _entries(library.gadget_types[0].base.correction_propagation) == {
        (1, 1),
        (2, 0),
        (2, 2),
        (3, 3),
    }


def test_constraints_must_be_jointly_consistent():
    with pytest.raises(ValueError, match="ACTION.*PROPAGATE"):
        _build(QUBIT + """
            GADGET Merge {
                INPUT Q 0 INPUT Q 1 MZZ 0 1 READOUT M0 OUTPUT Q 0 OUTPUT Q 1
                PROPAGATE OUT0.LZ0 FROM
                PROPAGATE OUT1.LZ0 FROM
            } ACTION { INPUT Q 0 INPUT Q 1 MZZ 0 1 OUTPUT Q 0 OUTPUT Q 1 }
        """)


@pytest.mark.parametrize(
    "circuit,terms",
    [
        ("R 1 M 1 M 1", "M0 M1"),
        ("MPAD 1", "M0 FLIP"),
    ],
)
def test_constraints_are_compared_modulo_actual_check_parities(circuit, terms):
    source = QUBIT + f"""
        GADGET G {{ INPUT Q 0 {circuit} OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 {terms}
        }} ACTION {{ INPUT Q 0 OUTPUT Q 0 }}
    """
    gadget = _build(source).gadget_types[0].base
    assert (0, 0) in _entries(gadget.physical_correction)
    if "FLIP" in terms:
        assert (0, 2) in _entries(gadget.correction_propagation)
    else:
        assert (0, 1) in _entries(gadget.physical_correction)


def test_declared_but_unphysical_check_cannot_validate_a_constraint():
    with pytest.raises(ValueError, match="ACTION.*PROPAGATE"):
        _build(QUBIT + """
            @CHECKS("manual", verify=0)
            GADGET G {
                INPUT Q 0 RX 1 M 1 CHECK M0 OUTPUT Q 0
                PROPAGATE OUT0.LZ0 FROM IN0.LZ0 M0
            } ACTION { INPUT Q 0 OUTPUT Q 0 }
        """)


def test_readout_terms_remain_in_logical_correction():
    library = _build(QUBIT + """
        GADGET G {
            INPUT Q 0 RX 1 M 1 READOUT M0 OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 R0
        } ACTION {
            INPUT Q 0 RX 1 M 1 CZ rec[-1] 0 OUTPUT Q 0
        }
    """)
    gadget = library.gadget_types[0].base
    assert _entries(gadget.correction_propagation) == {(0, 0), (1, 1)}
    assert _entries(gadget.logical_correction) == {(0, 0)}
    assert not _entries(gadget.physical_correction)


def test_readout_terms_include_synthesized_readout_signs():
    library = _build(QUBIT + """
        GADGET G {
            INPUT Q 0 MPAD 0 READOUT M0 OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 R0
        } ACTION { INPUT Q 0 MPAD 1 Z 0 OUTPUT Q 0 }
    """)
    gadget = library.gadget_types[0].base
    assert _entries(gadget.correction_propagation) == {(0, 0), (1, 1)}
    assert _entries(gadget.readout_propagation) == {(0, 2)}
    assert _entries(gadget.logical_correction) == {(0, 0)}


def test_readout_terms_include_incoming_frame_corrections():
    source = QUBIT + """
        GADGET Teleport {
            INPUT Q 0 R 1 CX 0 1 MX 0 READOUT M0 OUTPUT Q 1
            PROPAGATE OUT0.LZ0 FROM R0
        } ACTION { INPUT Q 0 RX 1 M 1 OUTPUT Q 0 }
    """
    gadget = _build(source).gadget_types[0].base
    assert _entries(gadget.readout_propagation) == {(0, 0)}
    assert _entries(gadget.correction_propagation) == {(1, 1)}
    assert _entries(gadget.logical_correction) == {(0, 0)}
    assert not _entries(gadget.physical_correction)


def test_stabilizer_check_can_change_the_representative_of_a_pinned_row():
    library = _build("""
        CODE Rep [[2,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }
        GADGET G {
            INPUT Rep 0 1 MPP Z0*Z1 OUTPUT Rep 0 1
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 IN0.DS0 M0
        } ACTION { INPUT Rep 0 OUTPUT Rep 0 }
    """)
    gadget = library.gadget_types[0].base
    assert {(0, 0), (0, 2)} <= _entries(gadget.correction_propagation)
    assert (0, 0) in _entries(gadget.physical_correction)


@pytest.mark.parametrize("decorator", ["@SIMULATE_ONLY", "@DECODE_ONLY"])
@pytest.mark.parametrize(
    "physical_tail,action_tail",
    [
        ("M 0 READOUT M0", "M 0"),
        ("OUTPUT Rep 0 1", "OUTPUT Rep 0"),
    ],
)
def test_both_views_must_preserve_incoming_stabilizer_frame(
    decorator, physical_tail, action_tail
):
    with pytest.raises(ValueError, match="ACTION.*corrected physical channel"):
        _build(f"""
            CODE Rep [[2,1]] {{ LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }}
            GADGET G {{
                INPUT Rep 0 1 {decorator} SWAP 0 1 {physical_tail}
            }} ACTION {{ INPUT Rep 0 {action_tail} }}
        """)


@pytest.mark.parametrize(
    "pins,message",
    [
        ("PROPAGATE LZ0 FROM LZ0 PROPAGATE LZ0 FROM LZ0", "duplicate PROPAGATE"),
        ("PROPAGATE LZ0 FROM R0", "readout index R0 out of range"),
        ("PROPAGATE LZ0 FROM IN0.DS0", "out of range"),
    ],
)
def test_action_keeps_propagation_input_validation(pins, message):
    with pytest.raises(ValueError, match=message):
        _build(QUBIT + f"""
            GADGET G {{ INPUT Q 0 OUTPUT Q 0 {pins} }}
            ACTION {{ INPUT Q 0 OUTPUT Q 0 }}
        """)


@pytest.mark.parametrize("gate", ["I", "H", "S", "S_DAG", "X", "Y", "SQRT_X"])
def test_uncommented_annotation_is_checked_not_resynthesized(gate):
    source = QUBIT + f"""
        GADGET G {{ INPUT Q 0 {gate} 0 OUTPUT Q 0 }}
        ACTION {{ INPUT Q 0 {gate} 0 OUTPUT Q 0 }}
    """
    annotated = annotate(parse(source), loss_model=NoLossModel())
    for row in annotated.splitlines():
        if row.lstrip().startswith("PROPAGATE "):
            corrupted = annotated.replace(row, row + " FLIP")
            with pytest.raises(ValueError, match="ACTION.*PROPAGATE"):
                _build(corrupted)


def test_annotated_composite_pins_correlated_readouts_and_error_metadata():
    source = QUBIT + """
        GADGET Split {
            INPUT Q 0 R 1 X_ERROR(0.01) 1 CX 0 1 MX(0.01) 0
            READOUT M0 READOUT M0 OUTPUT Q 1
        } ACTION { INPUT Q 0 RX 2 M 2 M 2 OUTPUT Q 0 }
        COMPOSE Inner { INPUT Q 0 Split 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 RX 2 M 2 M 2 OUTPUT Q 0 }
        COMPOSE Outer { INPUT Q 0 REPEAT 2 { Inner 0 } OUTPUT Q 0 }
        ACTION { INPUT Q 0 REPEAT 2 { RX 2 M 2 M 2 } OUTPUT Q 0 }
    """
    annotated = annotate(parse(source), loss_model=NoLossModel())
    original = _build(source)
    rebuilt = _build(annotated)
    assert "# PROPAGATE" not in annotated
    assert strip_jit_library(original)[0] == strip_jit_library(rebuilt)[0]
    assert len(rebuilt.gadget_types[-1].base.readouts) == 4


def test_annotation_pins_error_model_frame_convention():
    source = QUBIT + """
        GADGET G {
            INPUT Q 0 R 1 M(0.1) 1 OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 M0
        } ACTION { INPUT Q 0 OUTPUT Q 0 }
    """
    document = parse(source)
    original = _build(source)
    annotated = annotate(document, loss_model=NoLossModel())
    assert "    PROPAGATE OUT0.LZ0 FROM IN0.LZ0 M0" in annotated
    assert "# PROPAGATE" not in annotated
    rebuilt = _build(annotated)
    assert strip_jit_library(original)[0] == strip_jit_library(rebuilt)[0]
    assert (0, 0) in _entries(rebuilt.gadget_types[0].base.physical_correction)
    assert "ERROR(0.1) C0 OUT0.LZ0" in annotated
    corrupted = annotated.replace(
        "PROPAGATE OUT0.LZ0 FROM IN0.LZ0 M0",
        "PROPAGATE OUT0.LZ0 FROM IN0.LX0 M0",
    )
    with pytest.raises(ValueError, match="ACTION.*PROPAGATE OUT0.LZ0"):
        _build(corrupted)


def test_generated_action_is_not_invented_for_legacy_gadgets():
    annotated = annotate(
        parse(QUBIT + "GADGET G { INPUT Q 0 OUTPUT Q 0 }"),
        loss_model=NoLossModel(),
    )
    assert "ACTION" not in annotated
    assert "    PROPAGATE" in annotated


def test_non_clifford_annotation_preserves_manual_propagation_without_action():
    source = QUBIT + """
        GADGET Prep {
            RX 0 T 0 OUTPUT Q 0
            PROPAGATE OUT0.LX0 FROM
            PROPAGATE OUT0.LZ0 FROM
        }
    """
    annotated = annotate(parse(source), loss_model=NoLossModel())
    assert "ACTION" not in annotated
    assert "# PROPAGATE" not in annotated
    assert "PROPAGATE OUT0.LX0 FROM\n" in annotated
    assert (
        strip_jit_library(_build(source))[0] == strip_jit_library(_build(annotated))[0]
    )


def test_annotation_rejects_non_clifford_action():
    with pytest.raises(ValueError, match="ACTION.*non-Clifford.*PROPAGATE"):
        annotate(
            parse(QUBIT + """
            GADGET Prep { RX 0 T 0 OUTPUT Q 0 }
            ACTION { RX 0 T 0 OUTPUT Q 0 }
        """),
            loss_model=NoLossModel(),
        )


def test_non_clifford_nonzero_constraints_are_not_silently_trusted():
    with pytest.raises(ValueError, match="ACTION.*non-Clifford.*PROPAGATE"):
        _build(QUBIT + """
            GADGET Prep { RX 0 T 0 OUTPUT Q 0 PROPAGATE OUT0.LX0 FROM FLIP }
            ACTION { RX 0 T 0 OUTPUT Q 0 }
        """)


def test_non_clifford_zero_effective_readout_constraint_is_also_rejected():
    source = QUBIT + """
        GADGET Prep {
            RX 0 T 0 RX 1 M 1 READOUT M0 OUTPUT Q 0
            PROPAGATE OUT0.LX0 FROM M0 R0
        } ACTION { RX 0 T 0 RX 1 M 1 OUTPUT Q 0 }
    """
    with pytest.raises(ValueError, match="ACTION.*non-Clifford.*PROPAGATE"):
        _build(source)


def test_readout_constraint_end_to_end(tmp_path, capsys):
    from deq.cli.simulate import simulate__ler

    source = QUBIT + """
        GADGET Prepare { RX 0 OUTPUT Q 0 } ACTION { RX 0 OUTPUT Q 0 }
        GADGET Teleport {
            INPUT Q 0 R 1 CX 0 1 MX 0 READOUT M0 OUTPUT Q 1
            PROPAGATE OUT0.LZ0 FROM R0
            PROPAGATE OUT0.LX0 FROM IN0.LX0
        } ACTION { INPUT Q 0 RX 1 M 1 OUTPUT Q 0 }
        GADGET Measure { INPUT Q 0 MX 0 READOUT M0 }
        ACTION { INPUT Q 0 MX 0 }
        PROGRAM Run {
            Prepare 0 VIRTUAL Z0 0 Teleport 0 Measure 0 ASSERT_EQ rec[-1] 1
        }
    """
    path = tmp_path / "pinned.deq"
    path.write_text(annotate(parse(source), loss_model=NoLossModel()))
    simulate__ler(
        str(path),
        program="Run",
        shots=32,
        batch_size=32,
        errors=1,
        jobs=1,
        seed=5,
        simulator="qdk",
        loss_model="none",
    )
    output = capsys.readouterr().out
    assert "Logical errors: 0" in output
    assert "Failed shots:   0" in output
    assert "Shots:          32" in output
